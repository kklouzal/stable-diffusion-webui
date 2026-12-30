"""Layout folds (modules/openclaw_layout_folds.py): SiLU written channels_last for the conv after it, ResBlock
`h + emb_out` written NCHW for the GroupNorm after it, in the sgm ResBlock and the sgm VAE ResnetBlock.

CPU tests: the switch (default on, invalid value fails the import, off installs nothing); with the folds installed,
the sgm ResBlock (identity and conv skip), VAE ResnetBlock (identity and nin shortcut) and a VAE decoder in
channels_last give torch.equal outputs with the same strides as the upstream forwards, while the convs now receive
channels_last input and the out GroupNorm NCHW input (CPU group_norm made to copy like ATen's CUDA one); every fallback
(NCHW conv weights, autograd, hooks, sgm's own swish, the NHWC GroupNorm scopes) runs the upstream forward.
CUDA tests (GPU host): the same blocks at SDXL UNet and VAE production sizes, bitwise against the switch-off forwards:
    python -m pytest -q test/test_openclaw_layout_folds.py -k cuda
Timing and copy-kernel counts: tools/benchmark_layout_folds.py.
"""
import copy
from math import prod
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from test.helpers import ROOT as _ROOT, add_repositories_to_sys_path, randomize

add_repositories_to_sys_path("generative-models", "stable-diffusion-stability-ai")
pytest.importorskip("sgm.modules.attention")

from modules import openclaw_gn_transpose as gn_transpose, openclaw_layout_folds as folds, openclaw_nhwc_groupnorm as nhwc, sd_hijack_unet  # noqa: E402
import sgm.modules.diffusionmodules.model as sgm_vae  # noqa: E402
import sgm.modules.diffusionmodules.openaimodel as sgm_openaimodel  # noqa: E402

BF16 = torch.bfloat16
CL = torch.channels_last
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the production layouts are CUDA's")


def _import_with(value):
    env = {key: item for key, item in os.environ.items() if key != folds.ENV_NAME}
    if value is not None:
        env[folds.ENV_NAME] = value
    code = (
        "import sys; sys.path.insert(0, 'repositories/generative-models'); "
        "from modules import openclaw_layout_folds as f; print(f.ENABLED)"
    )
    return subprocess.run([sys.executable, "-c", code], cwd=_ROOT, env=env, capture_output=True, text=True, timeout=300)


def test_switch_is_on_by_default_and_an_invalid_value_fails_the_import():
    for value, expected in ((None, "True"), ("", "True"), ("0", "False"), ("1", "True"), ("yes", "True")):
        process = _import_with(value)
        assert process.returncode == 0 and process.stdout.split("\n")[-2] == expected, process.stderr[-2000:]
    process = _import_with("2")
    assert process.returncode != 0 and "OPENCLAW_LAYOUT_FOLDS='2' is not a boolean" in process.stderr


def test_off_installs_nothing(monkeypatch):
    monkeypatch.setattr(sgm_openaimodel.ResBlock, "_forward", _below_folds(sgm_openaimodel.ResBlock._forward))
    monkeypatch.setattr(sgm_vae.ResnetBlock, "forward", _below_folds(sgm_vae.ResnetBlock.forward))
    monkeypatch.setattr(folds, "ENABLED", False)
    before = (sgm_openaimodel.ResBlock._forward, sgm_vae.ResnetBlock.forward)
    folds.install()
    assert (sgm_openaimodel.ResBlock._forward, sgm_vae.ResnetBlock.forward) == before


def test_off_keeps_the_convolution_bias_for_the_nhwc_forwards_too(default_runtime, monkeypatch):
    """sd_hijack_unet's NHWC GroupNorm forwards call conv_deferring_bias whether or not the folds are installed."""
    biases = []

    def conv_forward(self, x, weight, bias):
        biases.append(bias)
        return x

    monkeypatch.setattr(torch.nn.Conv2d, "_conv_forward", conv_forward)
    monkeypatch.setattr(folds, "_CONV_FORWARD", conv_forward)
    monkeypatch.setattr(folds.openclaw_gb10_triton, "torch_build_supported", lambda: True)
    conv = torch.nn.Conv2d(64, 64, 3).to(BF16).to(memory_format=CL)
    x = SimpleNamespace(is_cuda=True, dtype=BF16)  # what the gate reads of a CUDA input
    with torch.no_grad():
        monkeypatch.setattr(folds, "ENABLED", True)
        assert folds.conv_deferring_bias(conv, x)[1] is conv.bias and biases == [None]
        monkeypatch.setattr(folds, "ENABLED", False)
        assert folds.conv_deferring_bias(conv, x)[1] is None and biases[1] is conv.bias


def _below_folds(forward):
    """The forward below the folds' CondFunc when OPENCLAW_LAYOUT_FOLDS=1 installed it at import, else `forward`."""
    for cell in forward.__closure__ or ():
        condfunc = cell.cell_contents
        if getattr(condfunc, "_CondFunc__sub_func", None) in (folds.sgm_resblock_forward, folds.sgm_vae_resnet_block_forward):
            return condfunc._CondFunc__orig_func
    return forward


@pytest.fixture
def upstream(monkeypatch):
    """The forwards installed without the folds (restored after the test), to compare the folds against."""
    monkeypatch.setattr(sgm_openaimodel.ResBlock, "_forward", _below_folds(sgm_openaimodel.ResBlock._forward))
    monkeypatch.setattr(sgm_vae.ResnetBlock, "forward", _below_folds(sgm_vae.ResnetBlock.forward))
    monkeypatch.setattr(sgm_vae, "nonlinearity", F.silu)  # what sd_hijack.apply_optimizations installs
    for name, value in (("_SCOPES", frozenset()), ("_STATE_KEY", ())):
        monkeypatch.setattr(nhwc, name, value)
    return monkeypatch


def _install(monkeypatch):
    monkeypatch.setattr(folds, "ENABLED", True)
    folds.install()
    assert _below_folds(sgm_openaimodel.ResBlock._forward) is not sgm_openaimodel.ResBlock._forward


@pytest.fixture
def cuda_like(upstream, default_runtime):
    """CPU group_norm as ATen's CUDA one computes it (an NCHW copy of the input, NCHW output), the fold's device seam,
    and the bf16-native norm eligibility minus its CUDA conditions."""
    group_norm = F.group_norm
    upstream.setattr(F, "group_norm", lambda x, *args, **kwargs: group_norm(x.contiguous(), *args, **kwargs))
    upstream.setattr(folds, "_gn_reads_nchw", lambda x: True)
    upstream.setattr(sd_hijack_unet, "bf16_native_norm_eligible", lambda module, x: x.dtype == BF16 and not torch.is_grad_enabled())
    return upstream


def _layout(t):
    if t.is_contiguous(memory_format=CL) and not t.is_contiguous():
        return "NHWC"
    return "NCHW" if t.is_contiguous() else "other"


def _record_inputs(*modules):
    """Pre-hooks recording each module's input layout; returns (log, remove)."""
    log = []
    handles = [m.register_forward_pre_hook(lambda m, args, name=name: log.append((name, _layout(args[0])))) for name, m in modules]
    return log, lambda: [h.remove() for h in handles]


def _input(shape, memory_format=CL, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=generator) * 2 + 0.5).to(BF16).contiguous(memory_format=memory_format)


def _resblock(channels=64, out_channels=128, memory_format=CL):
    block = randomize(sgm_openaimodel.ResBlock(channels, 128, 0.0, out_channels=out_channels)).eval().to(BF16)
    return block.to(memory_format=memory_format)


def _vae_block(out_channels, memory_format=CL):
    block = sgm_vae.ResnetBlock(in_channels=64, out_channels=out_channels, dropout=0.0, temb_channels=0)
    return randomize(block).eval().to(BF16).to(memory_format=memory_format)


def _resblock_watch(block):
    return (("in_norm", block.in_layers[0]), ("in_conv", block.in_layers[2]), ("out_norm", block.out_layers[0]), ("out_conv", block.out_layers[3]))


def _run(module, args, watch):
    log, remove = _record_inputs(*watch)
    try:
        with torch.no_grad():
            return module(*args), log
    finally:
        remove()


@pytest.mark.parametrize("out_channels", [64, 128], ids=["identity-skip", "conv-skip"])
def test_resblock_folds_are_bitwise_and_remove_both_copies(cuda_like, out_channels):
    block = _resblock(out_channels=out_channels)
    args = (_input((2, 64, 8, 12)), _input((2, 128), torch.contiguous_format, 1))
    off, off_log = _run(block, args, _resblock_watch(block))
    _install(cuda_like)
    on, on_log = _run(block, args, _resblock_watch(block))
    assert torch.equal(off, on) and off.stride() == on.stride()
    assert off_log == [("in_norm", "NHWC"), ("in_conv", "NCHW"), ("out_norm", "NHWC"), ("out_conv", "NCHW")]
    assert on_log == [("in_norm", "NHWC"), ("in_conv", "NHWC"), ("out_norm", "NCHW"), ("out_conv", "NHWC")]


@pytest.mark.parametrize("out_channels", [64, 128], ids=["identity", "nin-shortcut"])
def test_vae_resnet_block_folds_are_bitwise(cuda_like, out_channels):
    block = _vae_block(out_channels)
    watch = (("conv1", block.conv1), ("conv2", block.conv2))
    x = _input((1, 64, 8, 12))
    off, off_log = _run(block, (x, None), watch)
    _install(cuda_like)
    on, on_log = _run(block, (x, None), watch)
    assert torch.equal(off, on) and off.stride() == on.stride()
    assert off_log == [("conv1", "NCHW"), ("conv2", "NCHW")] and on_log == [("conv1", "NHWC"), ("conv2", "NHWC")]


def test_vae_decoder_end_to_end(cuda_like):
    decoder = sgm_vae.Decoder(ch=32, out_ch=3, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=[8], in_channels=3, resolution=16, z_channels=4)
    decoder = randomize(decoder).eval().to(BF16).to(memory_format=CL)
    x = _input((1, 4, 8, 8))
    with torch.no_grad():
        off = decoder(x)
        _install(cuda_like)
        on = decoder(x)
    assert torch.equal(off, on)


def test_cpu_silu_layout_fold_never_probes_the_cuda_kernel(default_runtime, monkeypatch):
    def unexpected_probe():
        pytest.fail("CPU SiLU must stay in the ATen layout fold")

    monkeypatch.setattr(folds, "_layout_fold_kernels", unexpected_probe)
    x = _input((1, 64, 8, 12), torch.contiguous_format)
    conv = torch.nn.Conv2d(64, 64, 3).to(BF16).to(memory_format=CL)
    expected = torch.ops.aten.silu.out(x, out=torch.empty_like(x, memory_format=CL))
    actual = folds.silu_for_conv(x, conv)
    assert torch.equal(actual, expected) and actual.stride() == expected.stride()


def test_cpu_standin_add_keeps_aten_nchw_fold(monkeypatch):
    def unexpected_probe():
        pytest.fail("The CPU stand-in for the CUDA layout policy must stay on ATen")

    monkeypatch.setattr(folds, "_gn_reads_nchw", lambda _x: True)
    monkeypatch.setattr(folds, "_layout_fold_kernels", unexpected_probe)
    h = _input((2, 64, 8, 12))
    bias = _input((2, 64, 1, 1), torch.contiguous_format)
    norm = torch.nn.GroupNorm(32, 64)
    with torch.inference_mode():
        expected = torch.add(h, bias, out=torch.empty(h.shape, dtype=BF16))
        actual = folds.add_for_group_norm(h, bias, norm)
    assert torch.equal(actual, expected) and actual.stride() == expected.stride()


def test_folds_compose_with_the_fast_transpose(cuda_like):
    """With both switches the out GroupNorm already gets NCHW input: only in_layers[0] still needs the transpose."""
    calls = []
    cuda_like.setattr(gn_transpose, "ENABLED", True)
    cuda_like.setattr(gn_transpose, "_on_cuda", lambda x: True)
    cuda_like.setattr(gn_transpose, "transpose", lambda x: calls.append(x.shape) or x.contiguous())
    block = _resblock()
    args = (_input((2, 64, 8, 12)), _input((2, 128), torch.contiguous_format, 1))
    with torch.no_grad():
        off = block(*args)
        assert calls == [(2, 64, 8, 12), (2, 128, 8, 12)]
        _install(cuda_like)
        on = block(*args)
    assert torch.equal(off, on) and calls[2:] == [(2, 64, 8, 12)]


def test_nchw_conv_weights_keep_the_upstream_layouts(cuda_like):
    block = _resblock(memory_format=torch.contiguous_format)
    args = (_input((2, 64, 8, 12), torch.contiguous_format), _input((2, 128), torch.contiguous_format, 1))
    off, off_log = _run(block, args, _resblock_watch(block))
    _install(cuda_like)
    on, on_log = _run(block, args, _resblock_watch(block))
    assert torch.equal(off, on) and on_log == off_log and all(layout == "NCHW" for _, layout in on_log)


def test_functional_lora_keeps_the_upstream_conv_inputs(cuda_like):
    """lora_functional runs each network's down/up convs (NCHW weights) on the conv input: the SiLU fold stands aside
    so they get the NCHW input they get upstream; the add fold for the GroupNorm still applies."""
    cuda_like.setattr(folds.shared.opts, "lora_functional", True)
    block = _resblock()
    args = (_input((2, 64, 8, 12)), _input((2, 128), torch.contiguous_format, 1))
    off, off_log = _run(block, args, _resblock_watch(block))
    _install(cuda_like)
    on, on_log = _run(block, args, _resblock_watch(block))
    assert off_log == _UPSTREAM_LOG
    assert torch.equal(off, on) and on_log == [("in_norm", "NHWC"), ("in_conv", "NCHW"), ("out_norm", "NCHW"), ("out_conv", "NCHW")]
    x = _input((2, 64, 8, 12), torch.contiguous_format)
    assert not folds.silu_for_conv(x, block.in_layers[2]).is_contiguous(memory_format=CL)
    cuda_like.setattr(folds.shared.opts, "lora_functional", False)
    assert folds.silu_for_conv(x, block.in_layers[2]).is_contiguous(memory_format=CL)


@pytest.mark.parametrize("operation", ["silu", "add"])
def test_layout_fold_preserves_forward_ad_under_no_grad(cuda_like, operation):
    x = torch.randn((2, 8, 3, 4))
    if operation == "add":
        x = x.contiguous(memory_format=CL)
    conv = torch.nn.Conv2d(8, 8, 3).to(memory_format=CL)
    norm = torch.nn.GroupNorm(2, 8)
    other = torch.randn(2, 8, 1, 1)
    with torch.no_grad(), torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
        if operation == "silu":
            result = folds.silu_for_conv(dual, conv)
            expected = F.silu(dual)
            assert result.is_contiguous(memory_format=CL)
        else:
            result = folds.add_for_group_norm(dual, other, norm)
            expected = dual + other
            assert result.is_contiguous()
        actual = torch.autograd.forward_ad.unpack_dual(result)
        reference = torch.autograd.forward_ad.unpack_dual(expected)
        assert torch.equal(actual.primal, reference.primal)
        assert torch.equal(actual.tangent, reference.tangent)


def test_cpu_group_norm_keeps_the_upstream_add(upstream, default_runtime):
    """On CPU ATen's group_norm reads channels_last as it is: the add stays channels_last (the SiLU fold still applies)."""
    upstream.setattr(sd_hijack_unet, "bf16_native_norm_eligible", lambda module, x: x.dtype == BF16 and not torch.is_grad_enabled())
    block = _resblock()
    args = (_input((2, 64, 8, 12)), _input((2, 128), torch.contiguous_format, 1))
    off, _ = _run(block, args, ())
    _install(upstream)
    on, log = _run(block, args, _resblock_watch(block))
    assert torch.equal(off, on) and ("out_norm", "NHWC") in log


def _assert_upstream(block, args, monkeypatch, expected_log):
    off, _ = _run(block, args, ())
    _install(monkeypatch)
    on, log = _run(block, args, _resblock_watch(block))
    assert torch.equal(off, on) and log == expected_log


_UPSTREAM_LOG = [("in_norm", "NHWC"), ("in_conv", "NCHW"), ("out_norm", "NHWC"), ("out_conv", "NCHW")]


def test_hooked_silu_runs_the_upstream_forward(cuda_like):
    block = _resblock()
    seen = []
    block.in_layers[1].register_forward_hook(lambda m, args, out: seen.append(out.shape))
    _assert_upstream(block, (_input((2, 64, 8, 12)), _input((2, 128), torch.contiguous_format, 1)), cuda_like, _UPSTREAM_LOG)
    assert len(seen) == 2


def test_nhwc_groupnorm_unet_scope_runs_the_upstream_forward(cuda_like):
    block = _resblock()
    args = (_input((2, 64, 8, 12)), _input((2, 128), torch.contiguous_format, 1))
    cuda_like.setattr(nhwc, "_SCOPES", frozenset({nhwc.UNET}))
    cuda_like.setattr(nhwc, "group_norm", lambda module, x, act=None: None)  # the kernels' "not taken" answer
    _assert_upstream(block, args, cuda_like, _UPSTREAM_LOG)


def test_autograd_runs_the_upstream_forward(cuda_like):
    block = _resblock().float()
    x = _input((2, 64, 8, 12)).float().requires_grad_()
    emb = _input((2, 128), torch.contiguous_format, 1).float()
    off = block(x, emb)
    _install(cuda_like)
    log, remove = _record_inputs(*_resblock_watch(block))
    on = block(x, emb)
    remove()
    assert torch.equal(off, on) and on.requires_grad and log == _UPSTREAM_LOG


def test_vae_block_with_sgm_swish_runs_the_upstream_forward(cuda_like):
    swish = sd_hijack_unet._VAE_SWISH_FUNCTIONS[0]
    cuda_like.setattr(sgm_vae, "nonlinearity", swish)
    block = _vae_block(64)
    watch = (("conv1", block.conv1), ("conv2", block.conv2))
    x = _input((1, 64, 8, 12))
    off, _ = _run(block, (x, None), watch)
    _install(cuda_like)
    on, log = _run(block, (x, None), watch)
    assert torch.equal(off, on) and log == [("conv1", "NCHW"), ("conv2", "NCHW")]


# --- CUDA ---------------------------------------------------------------------------------------------------------

def _cuda(module):
    return randomize(module).eval().to("cuda", BF16).to(memory_format=CL)


def _cuda_input(shape, seed=0, memory_format=CL):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, generator=generator, device="cuda") * 2 + 0.5).to(BF16).contiguous(memory_format=memory_format)


@needs_cuda
@pytest.mark.parametrize("residual_format", [torch.contiguous_format, CL])
@pytest.mark.parametrize("n,rows,cols,left_format,skip_format", [
    (2, 40, 40, torch.contiguous_format, torch.contiguous_format),
    (1, 40, 41, CL, torch.contiguous_format),
    (1, 41, 40, torch.contiguous_format, CL),
    (2, 80, 80, CL, CL),
])
def test_cuda_controlnet_decoder_join_preserves_raw_bits_and_layout(n, rows, cols, left_format, skip_format, residual_format):
    if (not folds.openclaw_gb10_triton.torch_build_supported()
            or torch.cuda.get_device_capability() != (12, 1)):
        pytest.skip("Requires the qualified GB10 specialization")

    def raw_values(channels, step, memory_format):
        raw = torch.arange(n * channels * rows * cols, device="cuda", dtype=torch.int32) * step
        return raw.to(torch.int16).view(BF16).reshape(n, channels, rows, cols).contiguous(memory_format=memory_format)

    left = raw_values(640, 3, left_format)
    skip = raw_values(320, 1, skip_format)
    residual = raw_values(320, 419, residual_format)
    with torch.inference_mode(), torch.autocast("cuda", dtype=BF16):
        expected = torch.cat([left, skip + residual], dim=1)
        actual = folds.controlnet_decoder_join(left, skip, residual)
    assert actual is not None and actual.stride() == expected.stride()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@needs_cuda
def test_cuda_controlnet_decoder_join_defers_to_aten_for_unqualified_inputs(monkeypatch):
    if (not folds.openclaw_gb10_triton.torch_build_supported()
            or torch.cuda.get_device_capability() != (12, 1)):
        pytest.skip("Requires the qualified GB10 specialization")

    left = _cuda_input((1, 640, 40, 40))
    skip = _cuda_input((1, 320, 40, 40))
    residual = _cuda_input((1, 320, 40, 40), memory_format=torch.contiguous_format)
    assert folds.controlnet_decoder_join(left, skip, residual) is None  # Autograd enabled.
    with torch.inference_mode():
        assert folds.controlnet_decoder_join(left, skip, residual[:, :, :1, :1]) is None
        assert folds.controlnet_decoder_join(left, skip, residual.transpose(2, 3)) is None
        assert folds.controlnet_decoder_join(left, skip, residual.float()) is None
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            assert folds.controlnet_decoder_join(left, skip, residual) is None


@needs_cuda
def test_cuda_tiled_silu_matches_aten_bits_through_graph_replay(default_runtime, monkeypatch):
    if (
        not folds.openclaw_gb10_triton.torch_build_supported()
        or torch.cuda.get_device_capability() != (12, 1) or folds._layout_fold_kernels() is None
    ):
        pytest.skip("the tiled specialization requires the validated GB10 build and toolkit")

    # Repeat every BF16 encoding to the measured UNet shape, including signed zeros and nonfinite bit patterns.
    bit_patterns = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(BF16)
    shape = (2, 320, 128, 128)
    x = bit_patterns.repeat(prod(shape) // bit_patterns.numel()).reshape(shape)
    conv = torch.nn.Conv2d(320, 32, 3, device="cuda", dtype=BF16).to(memory_format=CL)
    selected = []
    tiled = folds._tiled_silu

    def track_dispatch(value):
        result = tiled(value)
        selected.append(result is not None)
        return result

    monkeypatch.setattr(folds, "_tiled_silu", track_dispatch)

    def check_against_aten(actual):
        expected = torch.ops.aten.silu.out(x, out=torch.empty_like(x, memory_format=CL))
        assert actual.stride() == expected.stride()
        actual_bits = actual.permute(0, 2, 3, 1).view(torch.int16)
        expected_bits = expected.permute(0, 2, 3, 1).view(torch.int16)
        assert torch.equal(actual_bits, expected_bits)

    with torch.inference_mode():
        assert tiled(x.view(256, 320, 8, 16)) is None
        current = torch.cuda.current_stream()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(current)
        with torch.cuda.stream(warmup):
            eager = folds.silu_for_conv(x, conv)
        current.wait_stream(warmup)
        check_against_aten(eager)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = folds.silu_for_conv(x, conv)
        graph.replay()
        check_against_aten(captured)
        x.copy_(x.flip(-1))
        graph.replay()
        check_against_aten(captured)

        # The kernel sees physical storage. PyTorch must handle a virtual negation on that same storage.
        assert tiled(torch._neg_view(x)) is None

    assert selected == [True, True]


@needs_cuda
def test_cuda_tiled_group_norm_add_matches_aten_bits_through_graph_replay(monkeypatch):
    if (
        not folds.openclaw_gb10_triton.torch_build_supported()
        or torch.cuda.get_device_capability() != (12, 1) or folds._layout_fold_kernels() is None
    ):
        pytest.skip("the tiled specialization requires the validated GB10 build and toolkit")

    # Every BF16 input encoding over an odd spatial tile tail; broadcast critical BF16 values in both rows.
    shape = (2, 1280, 41, 41)
    bit_patterns = torch.arange(-32768, 32768, device="cuda", dtype=torch.int32).to(torch.int16).view(BF16)
    h = bit_patterns.repeat((prod(shape) + len(bit_patterns) - 1) // len(bit_patterns))[:prod(shape)]
    h = h.reshape(shape).contiguous(memory_format=CL)
    bias_bits = (0x0000, 0x8000, 0x0001, 0x807F, 0x0080, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7F81, 0xFFD2, 0x7FFF)
    bias = torch.tensor(bias_bits, dtype=torch.int32, device="cuda").to(torch.int16).view(BF16)
    bias = bias.repeat((2 * 1280 + len(bias) - 1) // len(bias))[:2 * 1280].reshape(2, 1280, 1, 1)
    norm = torch.nn.GroupNorm(32, 1280)
    tiled = folds._tiled_group_norm_add
    selected = []

    def track_dispatch(*args):
        out = tiled(*args)
        selected.append(out is not None)
        return out

    monkeypatch.setattr(folds, "_tiled_group_norm_add", track_dispatch)

    def check_against_aten(actual):
        expected = torch.add(h, bias, out=torch.empty(shape, device=h.device, dtype=BF16))
        assert actual.stride() == expected.stride()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    with torch.inference_mode(), torch.autocast("cuda", dtype=BF16):
        current = torch.cuda.current_stream()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(current)
        with torch.cuda.stream(warmup):
            eager = folds.add_for_group_norm(h, bias, norm)
        current.wait_stream(warmup)
        check_against_aten(eager)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = folds.add_for_group_norm(h, bias, norm)
        graph.replay()
        check_against_aten(captured)
        h.copy_(h.flip(-1))
        bias.neg_()
        graph.replay()
        check_against_aten(captured)

    assert selected == [True, True]


@needs_cuda
def test_cuda_tiled_group_norm_add_ineligible_broadcasts_still_use_aten_nchw(monkeypatch):
    if (
        not folds.openclaw_gb10_triton.torch_build_supported()
        or torch.cuda.get_device_capability() != (12, 1) or folds._layout_fold_kernels() is None
    ):
        pytest.skip("the tiled specialization requires the validated GB10 build and toolkit")

    tiled = folds._tiled_group_norm_add
    selected = []

    def track_dispatch(*args):
        out = tiled(*args)
        selected.append(out is not None)
        return out

    monkeypatch.setattr(folds, "_tiled_group_norm_add", track_dispatch)
    h = _cuda_input((2, 640, 80, 80))
    bias = _cuda_input((2, 640, 1, 1), 1, torch.contiguous_format)
    non_dense_bias = _cuda_input((2, 1280, 1, 1), 1, torch.contiguous_format)[:, ::2]
    norm = torch.nn.GroupNorm(32, 640)
    cases = [(h, bias[:1]), (h, non_dense_bias), (h, bias.float()), (h[:1, :, :40, :40].contiguous(memory_format=CL), bias[:1])]
    with torch.inference_mode():
        for value, emb in cases:
            expected = torch.add(value, emb, out=torch.empty(value.shape, device=value.device, dtype=torch.result_type(value, emb)))
            actual = folds.add_for_group_norm(value, emb, norm)
            assert torch.equal(actual, expected) and actual.stride() == expected.stride()
    assert selected == [False] * len(cases)


@needs_cuda
@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("latent", [128, 160])
@pytest.mark.parametrize("channels,out_channels,scale", [(320, 320, 1), (320, 640, 2), (640, 640, 2), (640, 1280, 4), (1280, 1280, 4), (2560, 1280, 4), (1920, 1280, 4)])
def test_cuda_resblock_is_bitwise_unchanged(upstream, default_runtime, channels, out_channels, scale, latent, rows):
    """SDXL UNet/ControlNet ResBlocks at 1024² and 1280², with and without a negative row, bf16 autocast, bf16-native norms."""
    size = latent // scale
    block = _cuda(sgm_openaimodel.ResBlock(channels, 1280, 0.0, out_channels=out_channels))
    reference = copy.deepcopy(block)
    x = _cuda_input((rows, channels, size, size))
    emb = _cuda_input((rows, 1280), 1, torch.contiguous_format)
    with torch.inference_mode(), torch.autocast("cuda", dtype=BF16):
        off = reference(x, emb)
        _install(upstream)
        on = block(x, emb)
    assert on.stride() == off.stride() and torch.equal(on, off)


@needs_cuda
@pytest.mark.parametrize("image", [1024, 1280])
@pytest.mark.parametrize("channels,out_channels,scale", [(128, 128, 1), (256, 128, 1), (256, 256, 2), (512, 256, 2), (512, 512, 4), (512, 512, 8)])
def test_cuda_vae_resnet_block_is_bitwise_unchanged(upstream, channels, out_channels, scale, image):
    """sgm VAE ResnetBlocks at the 1024² and 1280² decode sizes, autocast off as the VAE runs."""
    size = image // scale
    block = _cuda(sgm_vae.ResnetBlock(in_channels=channels, out_channels=out_channels, dropout=0.0, temb_channels=0))
    reference = copy.deepcopy(block)
    x = _cuda_input((1, channels, size, size))
    with torch.inference_mode():
        off = reference(x, None)
        _install(upstream)
        on = block(x, None)
    assert on.stride() == off.stride() and torch.equal(on, off)


@needs_cuda
@pytest.mark.parametrize("kind", ["bias", "bias, embedding", "bias, NHWC skip", "bias, NCHW skip", "bias, NHWC skip with bias", "bias, NCHW skip with bias"])
@pytest.mark.parametrize("batch", [1, 2, 3])
def test_cuda_tiled_bias_folds_match_aten_bits(kind, batch):
    """The convolution's bias is added first and rounded, as ATen does, over an odd spatial tail and every finite bf16 value."""
    if not folds.openclaw_gb10_triton.torch_build_supported() or torch.cuda.get_device_capability() != (12, 1) or folds._layout_fold_kernels() is None:
        pytest.skip("the tiled specialization requires the validated GB10 build and toolkit")
    shape = (batch, 1280, 41, 41)
    values = torch.arange(-32768, 32768, device="cuda", dtype=torch.int32).to(torch.int16).view(BF16)
    values = values[values.isfinite()]

    def tensor(shape, step, memory_format=torch.contiguous_format):
        index = torch.arange(prod(shape), device="cuda") * step % len(values)
        return values[index].reshape(shape).contiguous(memory_format=memory_format)

    h, bias = tensor(shape, 1, CL), tensor((1280,), 7919)
    with torch.inference_mode(), torch.autocast("cuda", dtype=BF16):
        biased = h + bias.view(1, -1, 1, 1)
        if "skip" in kind:
            skip = tensor(shape, 104729, CL if "NHWC" in kind else torch.contiguous_format)
            skip_bias = tensor((1280,), 15485863) if "with bias" in kind else None
            expected = (skip if skip_bias is None else skip + skip_bias.view(1, -1, 1, 1)) + biased
            actual = folds._tiled_bias_and_skip(skip, h, bias, skip_bias)
        else:
            other = tensor((batch, 1280, 1, 1), 15485863) if "embedding" in kind else None
            expected, actual = (biased if other is None else biased + other).contiguous(), folds._tiled_group_norm_add(h, other, bias)
    assert actual is not None and actual.stride() == expected.stride()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@needs_cuda
def test_cuda_tiled_bias_folds_decline_a_strided_bias():
    if not folds.openclaw_gb10_triton.torch_build_supported() or torch.cuda.get_device_capability() != (12, 1) or folds._layout_fold_kernels() is None:
        pytest.skip("the tiled specialization requires the validated GB10 build and toolkit")
    h, skip = _cuda_input((2, 1280, 32, 32)), _cuda_input((2, 1280, 32, 32), 1)
    dense, strided = _cuda_input((1280,), 2, torch.contiguous_format), _cuda_input((2560,), 3, torch.contiguous_format)[::2]
    with torch.inference_mode():
        assert folds._tiled_bias_and_skip(skip, h, dense, dense) is not None
        for bias, skip_bias in ((strided, None), (strided, dense), (dense, strided)):
            assert folds._tiled_bias_and_skip(skip, h, bias, skip_bias) is None
            expected = (skip if skip_bias is None else skip + skip_bias.view(1, -1, 1, 1)) + (h + bias.view(1, -1, 1, 1))
            assert torch.equal(folds.add_skip(skip.clone(), h.clone(), bias, skip_bias), expected)
        assert folds._tiled_group_norm_add(h, None, strided) is None


@needs_cuda
def test_cuda_conv_defers_its_bias_only_when_nothing_else_reads_the_output(default_runtime, monkeypatch):
    if not folds.openclaw_gb10_triton.torch_build_supported():
        pytest.skip("requires the validated GB10 build")
    conv = _cuda(torch.nn.Conv2d(320, 320, 3, padding=1))
    x = _cuda_input((2, 320, 32, 32))
    with torch.inference_mode():
        expected = conv(x)
        y, bias = folds.conv_deferring_bias(conv, x)
        assert bias is conv.bias and not torch.equal(y, expected)
        assert torch.equal(folds.add_bias(y, bias), expected)
        assert "_conv_forward" not in vars(conv)

        seen = []
        handle = conv.register_forward_hook(lambda _m, _args, out: seen.append(out.clone()))
        y, bias = folds.conv_deferring_bias(conv, x)
        handle.remove()
        assert bias is None and torch.equal(y, expected) and torch.equal(seen[0], expected)

        monkeypatch.setattr(folds.shared.opts, "lora_functional", True)
        assert folds.conv_deferring_bias(conv, x)[1] is None
    assert folds.conv_deferring_bias(conv, x)[1] is None  # autograd records the stock convolution


@needs_cuda
def test_cuda_1x1_skip_conv_defers_its_bias(default_runtime):
    if not folds.openclaw_gb10_triton.torch_build_supported():
        pytest.skip("requires the validated GB10 build")
    conv = _cuda(torch.nn.Conv2d(640, 320, 1))
    for memory_format in (CL, torch.contiguous_format):
        x = _cuda_input((2, 640, 32, 32), memory_format=memory_format)
        with torch.inference_mode():
            y, bias = folds.conv_deferring_bias(conv, x)
            expected = conv(x)
            assert bias is conv.bias and y.stride() == expected.stride() and torch.equal(folds.add_bias(y, bias), expected)


def test_cpu_conv_keeps_its_bias():
    conv = torch.nn.Conv2d(64, 64, 3).to(BF16).to(memory_format=CL)
    x = _input((1, 64, 8, 12))
    with torch.no_grad():
        y, bias = folds.conv_deferring_bias(conv, x)
        assert bias is None and torch.equal(y, conv(x))
