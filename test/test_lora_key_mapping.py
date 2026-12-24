"""LoRA key -> model layer resolution (networks.load_network) against real torch/transformers module names."""
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
import transformers


def _layer_mapping(**roots):
    """network_layer_mapping as assign_network_names_to_compvis_modules names it: dotted module names with "_"."""
    mapping = {}
    for name, module in torch.nn.ModuleDict(roots).named_modules():
        mapping[name.replace(".", "_")] = module
        module.network_layer_name = name.replace(".", "_")
    return mapping


class _Block(torch.nn.Sequential):
    """An output block: resnet stand-in, optional attention stand-in, then the upsampler (Upsample has .conv)."""

    def __init__(self, attention):
        upsample = torch.nn.Module()
        upsample.conv = torch.nn.Conv2d(4, 4, 3, padding=1)
        super().__init__(torch.nn.Identity(), *([torch.nn.Identity()] if attention else []), upsample)


def _unet(first_block_has_attention):
    """output_blocks 0..5 with the upsamplers of up blocks 0 and 1 where SD1 (no attention in up block 0) and SDXL
    (attention in up blocks 0 and 1) put them."""
    return torch.nn.ModuleDict({"output_blocks": torch.nn.ModuleList([
        torch.nn.Identity(), torch.nn.Identity(), _Block(first_block_has_attention),
        torch.nn.Identity(), torch.nn.Identity(), _Block(True),
    ])})


def _lora_file(tmp_path, bases, out=4, inp=4, kernel=()):
    tensors = {}
    for base in bases:
        tensors[f"{base}.lora_down.weight"] = torch.full((1, inp, *kernel), 0.5)
        tensors[f"{base}.lora_up.weight"] = torch.full((out, 1, *([1] * len(kernel))), 0.25)
        tensors[f"{base}.alpha"] = torch.tensor(1.0)
    path = tmp_path / "net.safetensors"
    safetensors.torch.save_file(tensors, str(path))
    return SimpleNamespace(filename=str(path))


@pytest.fixture
def load(lora_networks, monkeypatch):
    networks = lora_networks
    monkeypatch.setattr(networks.devices, "dtype", torch.float32)
    monkeypatch.setitem(networks.shared.opts.data, "disable_mmap_load_safetensors", False)

    def load(mapping, on_disk):
        monkeypatch.setattr(networks.shared, "sd_model", SimpleNamespace(network_layer_mapping=mapping), raising=False)
        return networks.load_network("net", on_disk)
    return load


@pytest.mark.parametrize("sdxl", [False, True])
def test_diffusers_upsampler_keys_resolve_to_the_upsampler_of_either_unet_layout(load, tmp_path, sdxl):
    mapping = _layer_mapping(diffusion_model=_unet(first_block_has_attention=sdxl))
    on_disk = _lora_file(tmp_path, ["lora_unet_up_blocks_0_upsamplers_0_conv", "lora_unet_up_blocks_1_upsamplers_0_conv"], kernel=(3, 3))

    net = load(mapping, on_disk)

    first = "diffusion_model_output_blocks_2_2_conv" if sdxl else "diffusion_model_output_blocks_2_1_conv"
    assert sorted(net.modules) == sorted([first, "diffusion_model_output_blocks_5_2_conv"])
    assert net.modules[first].sd_module is mapping[first]


def test_text_model_layout_keys_resolve_to_the_flat_transformers_clip_layers(load, tmp_path):
    config = transformers.CLIPTextConfig(vocab_size=16, hidden_size=4, intermediate_size=8, num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=8)
    clip_l = transformers.CLIPTextModel(config)
    mapping = _layer_mapping(**{"0": torch.nn.ModuleDict({"transformer": clip_l})})
    flat = not hasattr(clip_l, "text_model")  # transformers 5: the encoder sits directly under the model
    on_disk = _lora_file(tmp_path, ["lora_te1_text_model_encoder_layers_0_self_attn_q_proj", "lora_te1_text_model_encoder_layers_0_mlp_fc1"])
    net = load(mapping, on_disk)

    prefix = "0_transformer_" if flat else "0_transformer_text_model_"
    q_proj = f"{prefix}encoder_layers_0_self_attn_q_proj"
    assert sorted(net.modules) == sorted([q_proj, f"{prefix}encoder_layers_0_mlp_fc1"])
    assert net.modules[q_proj].sd_module is mapping[q_proj]


def test_adapter_without_applicable_weights_is_rejected(load, tmp_path):
    on_disk = _lora_file(tmp_path, ["lora_unet_nonexistent"])
    with pytest.raises(ValueError, match="no weights or bundled embeddings apply"):
        load({}, on_disk)


def test_conflicting_alias_keys_do_not_overwrite_a_layer(load, tmp_path):
    clip = transformers.CLIPTextModel(transformers.CLIPTextConfig(
        vocab_size=16, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=8,
    ))
    mapping = _layer_mapping(**{"0": torch.nn.ModuleDict({"transformer": clip})})
    if hasattr(clip, "text_model"):
        pytest.skip("Tests aliases of the flat Transformers CLIP layout")
    key = "lora_te1_text_model_encoder_layers_0_self_attn_q_proj"
    flat_key = "0_transformer_encoder_layers_0_self_attn_q_proj"
    on_disk = _lora_file(tmp_path, [key, flat_key])
    tensors = safetensors.torch.load_file(on_disk.filename)
    tensors[f"{flat_key}.lora_down.weight"] = torch.ones((1, 4))
    safetensors.torch.save_file(tensors, on_disk.filename)
    with pytest.raises(ValueError, match="conflicting lora_down.weight"):
        load(mapping, on_disk)


@pytest.mark.parametrize(("native", "diffusers", "target", "expected_rank", "expected_alpha"), [
    (
        "lora_unet_input_blocks_1_0_emb_layers_1",
        "lora_unet_down_blocks_0_resnets_0_time_emb_proj",
        "diffusion_model_input_blocks_1_0_emb_layers_1",
        8, 4.0,
    ),
    (
        "lora_unet_output_blocks_0_0_emb_layers_1",
        "lora_unet_up_blocks_0_resnets_0_time_emb_proj",
        "diffusion_model_output_blocks_0_0_emb_layers_1",
        4, 1.0,
    ),
])
def test_complete_unet_aliases_preserve_legacy_factors_and_scale(load, tmp_path, native, diffusers, target, expected_rank, expected_alpha):
    layer = torch.nn.Linear(4, 4, bias=False)
    layer.network_layer_name = target
    tensors = {}
    for stem, rank, alpha, value in ((native, 8, 4.0, 0.5), (diffusers, 4, 1.0, 0.25)):
        tensors[f"{stem}.alpha"] = torch.tensor(alpha)
        tensors[f"{stem}.lora_down.weight"] = torch.full((rank, 4), value)
        tensors[f"{stem}.lora_up.weight"] = torch.full((4, rank), value)
    path = tmp_path / "mixed.safetensors"
    safetensors.torch.save_file(tensors, str(path))

    net = load({target: layer}, SimpleNamespace(filename=str(path)))
    module = net.modules[target]
    assert module.dim == expected_rank and module.alpha == expected_alpha
    value = 0.5 if expected_rank == 8 else 0.25
    delta, bias = module.calc_updown(layer.weight.detach())
    assert bias is None
    assert torch.equal(delta, torch.full((4, 4), expected_alpha * value ** 2))


def test_unet_alias_compatibility_rejects_incomplete_conflicting_group(load, tmp_path):
    target = "diffusion_model_input_blocks_1_0_emb_layers_1"
    native = "lora_unet_input_blocks_1_0_emb_layers_1"
    diffusers = "lora_unet_down_blocks_0_resnets_0_time_emb_proj"
    on_disk = _lora_file(tmp_path, [native, diffusers])
    tensors = safetensors.torch.load_file(on_disk.filename)
    tensors.pop(f"{native}.alpha")
    tensors[f"{native}.lora_down.weight"] = torch.ones((1, 4))
    safetensors.torch.save_file(tensors, on_disk.filename)
    with pytest.raises(ValueError, match="conflicting lora_down.weight"):
        load({target: torch.nn.Linear(4, 4)}, on_disk)


def test_every_diffusers_sd3_name_maps_to_a_layer(initialize):
    """The text stream's q/k/v targets had a "." no layer name has, so those parts of an SD3 LoRA were dropped."""
    import re

    from modules import sd_models  # noqa: F401
    from modules.models.sd3 import mmdit, sd3_model

    transformer = mmdit.MMDiT(patch_size=2, in_channels=16, depth=2, input_size=None, pos_embed_max_size=8, num_patches=64, adm_in_channels=8, device="meta",
                              context_embedder_config={"target": "torch.nn.Linear", "params": {"in_features": 8, "out_features": 128}})
    layers = {"diffusion_model_" + name.replace(".", "_"): layer for name, layer in transformer.named_modules()}
    mapping = dict(sd3_model.SD3Inferencer.diffusers_weight_mapping(SimpleNamespace(model=SimpleNamespace(depth=2))))

    last_text_block_has_no_output = {"transformer.transformer_blocks.1.attn.to_add_out"}
    unresolved = {name for name, target in mapping.items() if re.sub(r"(?<=_qkv)_[qkv]_proj$", "", target) not in layers}
    assert unresolved == last_text_block_has_no_output
    assert isinstance(layers["diffusion_model_joint_blocks_0_context_block_attn_qkv"], mmdit.QkvLinear)
