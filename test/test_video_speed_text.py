"""The products of MiniMax-H3's text model with its NVFP4 weights (modules/video/speed/kernels/text.cu), against exact maths, and its whole layer (text.py), against the engine's.  Needs a GPU;
the layer also the video engine (repositories/ComfyUI) and its packages on PYTHONPATH, which takes a pytest process of its own."""
import dataclasses
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
SPEED = Path(__file__).resolve().parents[1] / "modules" / "video" / "speed"


@pytest.fixture(scope="module")
def native():
    if not torch.cuda.is_available() or not (SPEED / "kernels.so").is_file():
        pytest.skip("needs a GPU and the built kernels")
    spec = importlib.util.spec_from_file_location("video_speed_native", SPEED / "native.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def matrix(n, k, whole):
    """A random NVFP4 matrix as the kernel reads it, and its values: each is an e2m1 number, times the e4m3 number of its 16 neighbours, times the number of the whole."""
    codes, scales = torch.randint(16, (n, k)), torch.randint(1, 120, (n, k // 16))
    value = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)[codes & 7] * torch.where(codes > 7, -1, 1)
    e, m = scales >> 3, scales & 7
    scale = torch.where(e > 0, (1 + m / 8).double() * 2.0 ** (e - 7), m.double() * 2.0 ** -9)
    row, block = torch.arange(n)[:, None], torch.arange(k // 16)[None]
    at = (row // 128 * (k // 64) + block // 4) * 512 + row % 32 * 16 + row % 128 // 32 * 4 + block % 4
    stored = torch.zeros(n * k // 16, dtype=torch.uint8)
    stored[at.flatten()] = scales.flatten().to(torch.uint8)
    packed = (codes[:, ::2] << 4 | codes[:, 1::2]).to(torch.uint8)
    return (packed.cuda(), stored.cuda(), torch.tensor(whole, device="cuda")), value * scale.repeat_interleave(16, 1) * whole


def far(got, exact):
    return ((got.double().cpu() - exact).norm(dim=1) / exact.norm(dim=1)).max().item()


@pytest.mark.parametrize("tokens", [1, 128, 301])
def test_products_with_packed_weights_are_as_exact_as_fp16_tokens(native, tokens):
    torch.manual_seed(1)
    x = torch.randn(tokens, 320) * 10.0 ** torch.randint(-6, 7, (tokens, 1))  # each token has its own factor
    weight, plain = matrix(384, 320, 0.03)
    ready = native.ready(x.cuda())
    exact = x.double() @ plain.T
    assert far(native.product4(*ready, [weight]), exact) < 1e-3
    before = torch.randn(tokens, 384) * exact.abs().mean(1, keepdim=True).float()
    out = before.cuda()
    assert native.product4(*ready, [weight], out) is out and far(out, before + exact) < 1e-3


def test_a_row_is_normalised_and_weighed_before_its_products(native):
    torch.manual_seed(2)
    x, by = torch.randn(150, 320) * 40, torch.randn(320).bfloat16()
    (gate, exact_gate), (up, exact_up) = matrix(256, 320, 0.02), matrix(256, 320, 0.05)
    normal = x.double() / (x.double().square().mean(1, keepdim=True) + 1e-6).sqrt() * by.double()
    exact = torch.nn.functional.silu(normal @ exact_gate.T) * (normal @ exact_up.T)
    assert far(native.product4(*native.ready(x.cuda(), by.cuda(), 1e-6), [gate, up]), exact) < 2e-3
    assert far(native.product4(*native.ready(x.cuda(), by.cuda()), [gate]), x.double() * by.double() @ exact_gate.T) < 1e-3


@pytest.mark.usefixtures("native")
def test_a_layer_gives_what_the_engine_makes_of_it_or_leaves_it_to_the_engine(monkeypatch):
    pytest.importorskip("comfy.options").enable_args_parsing(False)
    from comfy import ops
    from comfy.ldm.modules.attention import optimized_attention_for_device
    from comfy.text_encoders import llama
    package = types.ModuleType("speed_text")
    package.__path__ = [str(SPEED)]
    monkeypatch.setitem(sys.modules, "speed_text", package)
    text = importlib.import_module("speed_text.text")
    torch.manual_seed(3)
    config = dataclasses.replace(llama.Qwen3_06BConfig(), hidden_size=512, intermediate_size=768, num_attention_heads=4, num_key_value_heads=2)
    block, state = llama.TransformerBlock(config, 0, device="cuda", dtype=torch.bfloat16, ops=ops.mixed_precision_ops()), {}
    kind = torch.tensor(list(b'{"format": "nvfp4", "full_precision_matrix_mult": true}'), dtype=torch.uint8)
    for name, n, k in (("self_attn.q_proj", 512, 512), ("self_attn.k_proj", 256, 512), ("self_attn.v_proj", 256, 512), ("self_attn.o_proj", 512, 512), ("mlp.gate_proj", 768, 512), ("mlp.up_proj", 768, 512), ("mlp.down_proj", 512, 768)):
        (values, scales, whole), _ = matrix(n, k, 1e-3)
        state |= {f"{name}.weight": values, f"{name}.weight_scale": scales.view(n, -1), f"{name}.weight_scale_2": whole, f"{name}.comfy_quant": kind}
    for name, size in (("self_attn.o_proj.pre_quant_scale", 512), ("mlp.down_proj.pre_quant_scale", 768), ("self_attn.q_norm.weight", 128), ("self_attn.k_norm.weight", 128), ("input_layernorm.weight", 512), ("post_attention_layernorm.weight", 512)):
        state[name] = torch.rand(size).bfloat16() + 0.5
    block.load_state_dict(state)

    x, mask = torch.randn(1, 150, 512, device="cuda") * 5, torch.full((150, 150), torch.finfo(torch.float32).min / 4, device="cuda").triu_(1)
    given = mask, llama.precompute_freqs_cis(128, torch.arange(150, device="cuda")[None], config.rope_theta, device="cuda"), optimized_attention_for_device(x.device, mask=True, small_input=True)
    with torch.no_grad():
        exact = text._forward(block, x.clone(), *given)[0]
        monkeypatch.setattr(text, "_forward", lambda *_: "the engine")
        made = text.forward(block, x.clone(), *given)[0]
        assert torch.is_tensor(made) and ((made - exact).norm(dim=2) / (exact - x).norm(dim=2)).max() < 5e-3
        assert text.forward(block, x, mask[None, None], *given[1:]) == text.forward(block, x, *given, ()) == text.forward(block, x.expand(2, -1, -1), *given) == "the engine"
        block.self_attn.q_proj.pre_quant_scale = torch.ones(512)
        assert text.forward(block, x, *given) == "the engine"
