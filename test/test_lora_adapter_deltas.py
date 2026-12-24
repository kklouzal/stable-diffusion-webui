from types import SimpleNamespace

import pytest
import torch


def _adapter(networks, module_type, layer, key, tensors):
    net = networks.network.Network("adapter", SimpleNamespace(filename="adapter.safetensors"))
    weights = networks.network.NetworkWeights("adapter." + key, key, tensors, layer)
    net.modules[key] = module_type(net, weights)
    return net


@pytest.mark.parametrize("variant,weight_key", [("full", "diff"), ("norm", "w_norm")])
def test_repeated_adapter_delta_keeps_the_shared_tensors_immutable(lora_networks, variant, weight_key):
    networks = lora_networks
    values = torch.tensor([2.0, 3.0, 4.0, 5.0])
    adjustment = torch.tensor([0.25, 0.5, 0.75, 1.0])
    if variant == "norm":
        layer = torch.nn.LayerNorm(4)
        cls = networks.network_norm.NetworkModuleNorm
    else:
        layer = torch.nn.Linear(1, 4)
        cls = networks.network_full.NetworkModuleFull
        values = values[:, None]
        adjustment = adjustment[:, None]
    tensors = {weight_key: values.clone(), "bias": adjustment}
    key = "diffusion_model_layer"
    original = _adapter(networks, cls, layer, key, tensors)
    clone = networks.clone_network_for_use(original)
    clone.unet_multiplier = 0.5

    for _ in range(2):
        first, _ = original.modules[key].calc_updown(layer.weight)
        second, _ = clone.modules[key].calc_updown(layer.weight)
        assert torch.equal(first, values + adjustment)
        assert torch.equal(second, (values + adjustment) * 0.5)
        assert torch.equal(tensors[weight_key], values)


def test_full_delta_rejects_a_transposed_matrix_even_when_element_counts_match(lora_networks):
    networks = lora_networks
    layer = torch.nn.Linear(4, 8)
    key = "diffusion_model_layer"
    adapter = _adapter(networks, networks.network_full.NetworkModuleFull, layer, key, {"diff": torch.ones(4, 8)})

    with pytest.raises(RuntimeError, match=r"delta shape \(4, 8\) != weight shape \(8, 4\)"):
        networks.network_layer_delta(adapter, key, adapter.modules[key], layer.weight)


def test_pointwise_convolution_accepts_an_equivalent_matrix_delta(lora_networks):
    networks = lora_networks
    layer = torch.nn.Conv2d(4, 8, 1)
    source = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    key = "diffusion_model_layer"
    adapter = _adapter(networks, networks.network_full.NetworkModuleFull, layer, key, {"diff": source})
    delta, _ = networks.network_layer_delta(adapter, key, adapter.modules[key], layer.weight)
    assert torch.equal(delta, source[:, :, None, None])


@pytest.mark.parametrize("dora", [False, True])
@pytest.mark.parametrize("layer", [torch.nn.Linear(12, 8), torch.nn.Conv2d(12, 8, 1), torch.nn.Conv2d(12, 8, 3)], ids=["linear", "conv1x1", "conv3x3"])
def test_loha_without_tucker_factors_matches_its_formula(lora_networks, layer, dora):
    """LyCORIS stores the kernel dimensions of w1b/w2b flat; on 3x3 convolutions that failed the request."""
    networks, key, rank, alpha = lora_networks, "diffusion_model_layer", 4, 2.0
    generator = torch.Generator().manual_seed(3)
    flat = layer.weight[0].numel()
    a1, b1, a2, b2 = (torch.randn(shape, generator=generator) * 0.3 for shape in ((8, rank), (rank, flat), (8, rank), (rank, flat)))
    tensors = {"hada_w1_a": a1, "hada_w1_b": b1, "hada_w2_a": a2, "hada_w2_b": b2, "alpha": torch.tensor(alpha)}
    weight = layer.weight.detach().double()
    expected = ((a1.double() @ b1.double()) * (a2.double() @ b2.double())).reshape(weight.shape) * alpha / rank
    if dora:
        per_input = (1, 12, *[1] * (weight.ndim - 2))
        tensors["dora_scale"] = torch.rand(per_input, generator=generator) + 0.5
        merged = weight + expected
        expected = merged * tensors["dora_scale"].double() / merged.transpose(0, 1).flatten(1).norm(dim=1).reshape(per_input) - weight

    adapter = _adapter(networks, networks.network_hada.NetworkModuleHada, layer, key, tensors)
    delta, _ = networks.network_layer_delta(adapter, key, adapter.modules[key], layer.weight.detach())

    torch.testing.assert_close(delta.double(), expected, atol=2e-6, rtol=0)


def test_lora_factors_are_the_files_own_values(lora_networks):
    """Bits (NaN payloads included), dtype and shape as stored; memory of their own; no random numbers spent on them."""
    networks = lora_networks
    down = torch.arange(-24, 24, dtype=torch.float32).reshape(2, 24).to(torch.bfloat16)
    down.view(torch.int16)[0, 0] = 0x7F81  # a signalling NaN
    linear = {"lora_up.weight": torch.ones(4, 4, dtype=torch.float16)[:, ::2], "lora_down.weight": down[:, :6]}
    conv = {"lora_up.weight": torch.ones(4, 2, dtype=torch.float16), "lora_down.weight": down.reshape(2, 6, 2, 2)}
    rng = torch.get_rng_state()

    for layer, tensors, shapes in (
        (torch.nn.Linear(6, 4), linear, ((4, 2), (2, 6))),
        (torch.nn.Conv2d(6, 4, 2), {**conv, "lora_up.weight": conv["lora_up.weight"][:, :, None, None]}, ((4, 2, 1, 1), (2, 6, 2, 2))),
    ):
        rng = torch.get_rng_state()
        module = _adapter(networks, networks.network_lora.NetworkModuleLora, layer, "layer", dict(tensors)).modules["layer"]
        assert torch.equal(torch.get_rng_state(), rng)
        for factor, source, shape in zip((module.up_model.weight, module.down_model.weight), (tensors["lora_up.weight"], tensors["lora_down.weight"]), shapes):
            assert (factor.dtype, tuple(factor.shape), factor.device.type, factor.requires_grad) == (source.dtype, shape, "cpu", False)
            assert factor.is_contiguous() and factor.data_ptr() != source.data_ptr()
            assert torch.equal(factor.view(torch.int16), source.contiguous().view(torch.int16).reshape(shape))


@pytest.mark.parametrize("kind", ["mha", "sd3"])
@pytest.mark.parametrize("split", [False, True])
def test_oft_rescales_output_rows_of_packed_or_split_attention(lora_networks, kind, split):
    networks = lora_networks
    if kind == "mha":
        layer = torch.nn.MultiheadAttention(4, 1)
        target = layer.in_proj_weight
    else:
        from modules.models.sd3.mmdit import QkvLinear
        layer = QkvLinear(4, 12)
        target = layer.weight
    layer.network_layer_name = "diffusion_model_attn"
    key = f"{layer.network_layer_name}_q_proj" if split else layer.network_layer_name
    if split:
        target = target.chunk(3)[0]
    scale = torch.arange(1, target.shape[0] + 1, dtype=torch.float32)
    tensors = {"oft_blocks": torch.zeros(target.shape[0] // 2, 2, 2), "rescale": scale}
    adapter = _adapter(networks, networks.network_oft.NetworkModuleOFT, layer, key, tensors)
    delta, _ = networks.network_layer_delta(adapter, key, adapter.modules[key], target)
    expected_delta = target * scale[:, None] - target
    assert torch.equal(delta, expected_delta)


@pytest.mark.parametrize("name", ["alpha", "scale"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_scaling_metadata_fails_before_an_adapter_is_used(lora_networks, name, value):
    networks = lora_networks
    with pytest.raises(ValueError, match=f"non-finite or non-real {name}"):
        _adapter(networks, networks.network_full.NetworkModuleFull, torch.nn.Linear(4, 4),
                 "diffusion_model_layer", {"diff": torch.ones(4, 4), name: torch.tensor(value)})


def test_functional_glora_builds_its_dense_delta_in_fp32_under_autocast(lora_networks):
    networks = lora_networks
    generator = torch.Generator().manual_seed(18)
    layer = torch.nn.Linear(5, 7, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(layer.weight.shape, generator=generator))
    a1 = torch.randn((5, 2), generator=generator)
    a2 = torch.randn((2, 5), generator=generator)
    b1 = torch.randn((7, 2), generator=generator)
    b2 = torch.randn((2, 5), generator=generator)
    tensors = {"a1.weight": a1, "a2.weight": a2, "b1.weight": b1, "b2.weight": b2, "alpha": torch.tensor(2.0)}
    key = "diffusion_model_layer"
    adapter = _adapter(networks, networks.network_glora.NetworkModuleGLora, layer, key, tensors)
    x = torch.randn((2, 5), generator=generator).bfloat16()
    y = torch.zeros(2, 7, dtype=torch.bfloat16)
    delta = ((layer.weight @ a1) @ a2 + b1 @ b2).bfloat16()

    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = adapter.modules[key].forward(x, y)
        expected = torch.nn.functional.linear(x, delta)

    assert torch.equal(result, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA matmul precision")
def test_cuda_merge_uses_ieee_fp32_factors_even_when_inference_enables_tf32(lora_networks):
    networks = lora_networks
    generator = torch.Generator(device="cuda").manual_seed(13)
    up = torch.randn((128, 64), device="cuda", generator=generator)
    down = torch.randn((64, 128), device="cuda", generator=generator)
    layer = torch.nn.Linear(128, 128, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.network_layer_name = "diffusion_model_layer"
    with torch.no_grad():
        layer.weight.zero_()
    tensors = {"lora_up.weight": up, "lora_down.weight": down}
    adapter = _adapter(networks, networks.network_lora.NetworkModuleLora, layer, layer.network_layer_name, tensors)
    backends = torch.backends
    saved = (torch.get_float32_matmul_precision(), backends.cuda.matmul.fp32_precision,
             backends.mkldnn.matmul.fp32_precision)

    try:
        torch.set_float32_matmul_precision("highest")
        expected = (up @ down).bfloat16()
        torch.set_float32_matmul_precision("high")
        networks._set_loaded_networks([adapter])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            networks.network_apply_weights(layer)
        assert backends.cuda.matmul.fp32_precision == "tf32"
        assert torch.equal(layer.weight, expected)
    finally:
        torch.set_float32_matmul_precision(saved[0])
        backends.cuda.matmul.fp32_precision, backends.mkldnn.matmul.fp32_precision = saved[1:]
