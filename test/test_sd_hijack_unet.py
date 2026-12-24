"""sd_hijack_unet: bf16-native UNet norms and the sgm SpatialTransformer.forward hijack.

CPU tests cover which norms take the bf16-native path and when, and the SpatialTransformer hijack against the upstream
forward. The CUDA tests check the numerical claims in
modules/sd_hijack_unet.py on device; run them on the GPU host with:
    python -m pytest -q test/test_sd_hijack_unet.py -k cuda
"""
import contextlib
from types import MethodType, SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange

from test.helpers import add_repositories_to_sys_path, error_over_rms, random_activations, randomize

add_repositories_to_sys_path("generative-models", "stable-diffusion-stability-ai")
pytest.importorskip("sgm.modules.attention")
pytest.importorskip("ldm.modules.attention")

from modules import devices, sd_hijack_unet  # noqa: E402
import ldm.modules.attention as ldm_attention  # noqa: E402
import ldm.modules.diffusionmodules.model as ldm_vae  # noqa: E402
import ldm.modules.diffusionmodules.util as ldm_util  # noqa: E402
import sgm.modules.attention as sgm_attention  # noqa: E402
import sgm.modules.diffusionmodules.model as sgm_vae  # noqa: E402
import sgm.modules.diffusionmodules.openaimodel as sgm_openaimodel  # noqa: E402
import sgm.modules.diffusionmodules.util as sgm_util  # noqa: E402

BF16 = torch.bfloat16
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16-native norms only run on CUDA")


def _cuda_autocast_state(enabled=True, dtype=BF16):
    return mock.patch.multiple(torch, is_autocast_enabled=mock.Mock(return_value=enabled), get_autocast_dtype=mock.Mock(return_value=dtype))


class _RecordingAutocast:
    """Stands in for torch.autocast so CPU tests can see whether the bf16-native path disabled CUDA autocast."""

    def __init__(self):
        self.calls = []
        self.active = False

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))

        @contextlib.contextmanager
        def context():
            self.active = True
            try:
                yield
            finally:
                self.active = False

        return context()


def _record_class_forward(monkeypatch, cls, autocast):
    """Replace cls.forward the way the Lora extension does and record each call's input dtype and autocast state."""
    seen = []
    original = cls.forward

    def lora_like_forward(self, input):
        seen.append((self, input.dtype, autocast.active))
        return original(self, input)

    monkeypatch.setattr(cls, "forward", lora_like_forward)
    return seen


def test_unet_norms_get_the_dispatching_classes_without_changing_state_dict_or_isinstance():
    for attention in (sgm_attention, ldm_attention):
        block = attention.BasicTransformerBlock(64, 2, 32, context_dim=32, checkpoint=False)
        assert [type(block.norm1), type(block.norm2), type(block.norm3)] == [sd_hijack_unet.UnetLayerNorm] * 3
        assert all(isinstance(norm, torch.nn.LayerNorm) for norm in (block.norm1, block.norm2, block.norm3))

        transformer = attention.SpatialTransformer(64, 2, 32, depth=2, context_dim=[32, 32], use_linear=True, use_checkpoint=False)
        assert type(transformer.norm) is sd_hijack_unet.UnetGroupNorm
        assert isinstance(transformer.norm, torch.nn.GroupNorm)
        assert all(type(b.norm1) is sd_hijack_unet.UnetLayerNorm for b in transformer.transformer_blocks)
        assert {"norm.weight", "norm.bias", "transformer_blocks.1.norm3.weight"} <= set(transformer.state_dict())

    for util in (sgm_util, ldm_util):
        assert type(util.normalization(64)) is util.GroupNorm32


def test_vae_and_clip_norms_keep_their_classes():
    # The bf16-native path never reaches VAE norms. sgm's carry the NHWC GroupNorm switch's VaeGroupNorm, which runs the
    # plain class-level GroupNorm.forward while the switch is off (test/test_openclaw_nhwc_groupnorm.py).
    for vae, norm_class in ((sgm_vae, sd_hijack_unet.VaeGroupNorm), (ldm_vae, torch.nn.GroupNorm)):
        encoder = vae.Encoder(ch=32, out_ch=3, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=[4], in_channels=3, resolution=8, z_channels=4, double_z=False)
        norms = [m for m in encoder.modules() if isinstance(m, torch.nn.GroupNorm)]
        assert norms and all(type(m) is norm_class for m in norms)

    open_clip_transformer = pytest.importorskip("open_clip.transformer")
    block = open_clip_transformer.ResidualAttentionBlock(64, 2)
    layer_norms = [m for m in block.modules() if isinstance(m, torch.nn.LayerNorm)]
    assert layer_norms and not any(isinstance(m, sd_hijack_unet.UnetLayerNorm) for m in layer_norms)


def test_eligibility_requires_every_condition(default_runtime, monkeypatch):
    norm = torch.nn.GroupNorm(32, 64).to(BF16)
    x = SimpleNamespace(is_cuda=True, dtype=BF16)

    def eligible():
        with _cuda_autocast_state(), torch.no_grad():
            return sd_hijack_unet.bf16_native_norm_eligible(norm, x)

    assert eligible()

    with _cuda_autocast_state(enabled=False), torch.no_grad():
        assert not sd_hijack_unet.bf16_native_norm_eligible(norm, x)
    with _cuda_autocast_state(dtype=torch.float16), torch.no_grad():
        assert not sd_hijack_unet.bf16_native_norm_eligible(norm, x)
    with _cuda_autocast_state(), torch.enable_grad():
        assert not sd_hijack_unet.bf16_native_norm_eligible(norm, x)

    for attribute, value in (("is_cuda", False), ("dtype", torch.float32), ("dtype", torch.float16)):
        changed = SimpleNamespace(**{**vars(x), attribute: value})
        with _cuda_autocast_state(), torch.no_grad():
            assert not sd_hijack_unet.bf16_native_norm_eligible(norm, changed), attribute

    for flag in ("unet_needs_upcast", "fp8", "mxfp8", "nvfp4"):
        with monkeypatch.context() as patch:
            patch.setattr(devices, flag, True)
            assert not eligible(), flag

    with monkeypatch.context() as patch:
        patch.setattr(sd_hijack_unet.shared.opts, "lora_functional", True)
        assert not eligible()

    with monkeypatch.context() as patch:
        patch.setattr(sd_hijack_unet, "UNET_BF16_NATIVE_NORMS", False)
        assert not eligible()

    for name in ("weight", "bias"):
        mixed = torch.nn.GroupNorm(32, 64).to(BF16)
        getattr(mixed, name).data = getattr(mixed, name).data.float()
        with _cuda_autocast_state(), torch.no_grad():
            assert not sd_hijack_unet.bf16_native_norm_eligible(mixed, x), name

    no_affine = torch.nn.GroupNorm(32, 64, affine=False)
    with _cuda_autocast_state(), torch.no_grad():
        assert sd_hijack_unet.bf16_native_norm_eligible(no_affine, x)


def test_group_norm32_native_path_runs_class_forward_in_bf16_with_autocast_off(default_runtime, monkeypatch):
    autocast = _RecordingAutocast()
    seen = _record_class_forward(monkeypatch, torch.nn.GroupNorm, autocast)
    monkeypatch.setattr(torch, "autocast", autocast)
    x = torch.randn(2, 64, 4, 4, dtype=BF16)

    for util in (sgm_util, ldm_util):
        norm = util.normalization(64).to(BF16)
        torch.nn.init.normal_(norm.weight)
        torch.nn.init.normal_(norm.bias)
        expected = F.group_norm(x, 32, norm.weight, norm.bias, norm.eps)

        seen.clear()
        with mock.patch.object(sd_hijack_unet, "bf16_native_norm_eligible", return_value=True):
            out = norm(x)
        assert seen == [(norm, BF16, True)]
        assert autocast.calls[-1] == (("cuda",), {"enabled": False})
        assert out.dtype == BF16 and torch.equal(out, expected)

        # Not eligible: the original GroupNorm32 path (fp32 input, result cast back), still through the class forward.
        # (fp32 weights: on CPU nothing casts the bf16 weights for the fp32 input the way CUDA autocast does.)
        norm.float()
        seen.clear()
        calls_before = len(autocast.calls)
        with mock.patch.object(sd_hijack_unet, "bf16_native_norm_eligible", return_value=False):
            out = norm(x)
        assert seen == [(norm, torch.float32, False)]
        assert len(autocast.calls) == calls_before
        assert out.dtype == BF16


@pytest.mark.parametrize("attention", [sgm_attention, ldm_attention], ids=["sgm", "ldm"])
def test_spatial_transformer_and_block_norms_dispatch(default_runtime, monkeypatch, attention):
    autocast = _RecordingAutocast()
    monkeypatch.setattr(torch, "autocast", autocast)
    group_seen = _record_class_forward(monkeypatch, torch.nn.GroupNorm, autocast)
    layer_seen = _record_class_forward(monkeypatch, torch.nn.LayerNorm, autocast)
    transformer = attention.SpatialTransformer(64, 2, 32, depth=1, context_dim=32, use_linear=True, use_checkpoint=False).to(BF16)
    layer_norm = transformer.transformer_blocks[0].norm2
    x4 = torch.randn(2, 64, 4, 4, dtype=BF16)
    x3 = torch.randn(2, 16, 64, dtype=BF16)

    with mock.patch.object(sd_hijack_unet, "bf16_native_norm_eligible", return_value=True):
        assert torch.equal(transformer.norm(x4), F.group_norm(x4, 32, transformer.norm.weight, transformer.norm.bias, 1e-6))
        assert torch.equal(layer_norm(x3), F.layer_norm(x3, (64,), layer_norm.weight, layer_norm.bias, 1e-5))
    assert group_seen == [(transformer.norm, BF16, True)]
    assert layer_seen == [(layer_norm, BF16, True)]

    group_seen.clear()
    layer_seen.clear()
    with mock.patch.object(sd_hijack_unet, "bf16_native_norm_eligible", return_value=False):
        transformer.norm(x4)
        layer_norm(x3)
    assert group_seen == [(transformer.norm, BF16, False)]
    assert layer_seen == [(layer_norm, BF16, False)]


def test_layer_norm_keeps_autocast_path_with_hypernetworks_or_misaligned_operands(default_runtime, monkeypatch):
    autocast = _RecordingAutocast()
    monkeypatch.setattr(torch, "autocast", autocast)
    layer_seen = _record_class_forward(monkeypatch, torch.nn.LayerNorm, autocast)
    norm = torch.nn.LayerNorm(64).to(BF16)
    norm.__class__ = sd_hijack_unet.UnetLayerNorm
    storage = torch.randn(4 * 64 + 8, dtype=BF16)
    aligned = storage[:4 * 64].view(4, 64)
    misaligned = storage[1:1 + 4 * 64].view(4, 64)  # 2-byte offset
    non_contiguous_misaligned = storage[1:1 + 4 * 64].view(64, 4).t()  # LayerNorm copies it to an aligned buffer first

    def native(x):
        layer_seen.clear()
        with mock.patch.object(sd_hijack_unet, "bf16_native_norm_eligible", return_value=True):
            out = norm(x)
        assert torch.equal(out, F.layer_norm(x, (64,), norm.weight, norm.bias, norm.eps))
        return layer_seen[0][2]

    assert native(aligned)
    assert not native(misaligned)
    assert native(non_contiguous_misaligned)
    monkeypatch.setattr(sd_hijack_unet.shared, "loaded_hypernetworks", [object()])
    assert not native(aligned)


def upstream_sgm_spatial_transformer_forward(self, x, context=None):
    """Verbatim generative-models sgm/modules/attention.py SpatialTransformer.forward: the oracle for the hijack."""
    # note: if no context is given, cross-attention defaults to self-attention
    if not isinstance(context, list):
        context = [context]
    b, c, h, w = x.shape
    x_in = x
    x = self.norm(x)
    if not self.use_linear:
        x = self.proj_in(x)
    x = rearrange(x, "b c h w -> b (h w) c").contiguous()
    if self.use_linear:
        x = self.proj_in(x)
    for i, block in enumerate(self.transformer_blocks):
        if i > 0 and len(context) == 1:
            i = 0  # use same context for each block
        x = block(x, context=context[i])
    if self.use_linear:
        x = self.proj_out(x)
    x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w).contiguous()
    if not self.use_linear:
        x = self.proj_out(x)
    return x + x_in


@pytest.mark.parametrize("use_linear", [True, False], ids=["linear", "conv"])
@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last], ids=["nchw", "nhwc"])
def test_sgm_spatial_transformer_forward_matches_upstream(use_linear, memory_format):
    torch.manual_seed(0)
    transformer = sgm_attention.SpatialTransformer(64, 2, 32, depth=2, context_dim=48, use_linear=use_linear, use_checkpoint=False)
    with torch.no_grad():
        for parameter in transformer.parameters():
            parameter.normal_(0.0 if parameter.dim() > 1 else 1.0, 0.2)  # proj_out starts zeroed
    transformer = transformer.eval().to(memory_format=memory_format)
    x = torch.randn(2, 64, 6, 10).contiguous(memory_format=memory_format)
    first, second = torch.randn(2, 7, 48), torch.randn(2, 5, 48)

    for context in (first, [first], [first, second]):
        with torch.no_grad():
            hijacked = transformer(x, context=context)
            upstream = upstream_sgm_spatial_transformer_forward(transformer, x, context=context)
        assert torch.equal(hijacked, upstream)
        assert hijacked.stride() == upstream.stride()  # same result layout for whatever comes next

    # Autograd (training) takes the original expression; out= does not differentiate.
    with torch.enable_grad():
        x_grad = x.clone().requires_grad_(True)
        hijacked = transformer(x_grad, context=[first])
        hijacked.sum().backward()
    assert torch.equal(hijacked.detach(), upstream_sgm_spatial_transformer_forward(transformer, x, context=[first]).detach())
    assert x_grad.grad is not None


def test_sgm_spatial_transformer_single_context_feeds_every_block():
    transformer = sgm_attention.SpatialTransformer(64, 2, 32, depth=3, context_dim=48, use_linear=True, use_checkpoint=False).eval()
    seen = []
    for block in transformer.transformer_blocks:
        block.register_forward_pre_hook(lambda _module, _args, kwargs: seen.append(kwargs["context"]), with_kwargs=True)
    context = torch.randn(1, 3, 48)

    with torch.no_grad():
        transformer(torch.randn(1, 64, 4, 4), context=[context])

    assert len(seen) == 3 and all(c is context for c in seen)


# --- CUDA: numerical contract (path taken, dtype, error vs a float64 reference; LayerNorm bitwise) ---
# Distances in bf16 ULPs are meaningless for outputs near zero, where the affine terms cancel; errors are measured
# against a float64 reference relative to the output RMS, as consumed downstream (rounded to bf16).

def _assert_native_error_within_autocast_plus_rounding(native, autocast, reference):
    """The native output may not be worse than the autocast path's (both as consumed, i.e. rounded to bf16) by more
    than the reference's own bf16 rounding error."""
    native_max, native_mean = error_over_rms(native, reference)
    autocast_max, autocast_mean = error_over_rms(autocast.to(BF16), reference)
    floor_max, floor_mean = error_over_rms(reference.to(BF16), reference)
    assert native_max <= autocast_max + floor_max, (native_max, autocast_max, floor_max)
    assert native_mean <= autocast_mean + 0.01 * floor_mean, (native_mean, autocast_mean, floor_mean)


def _stock_bf16_group_norm(norm, x):
    # Use the framework's contiguous copy instead of the UNet layout kernel. CUDA uses dtype-specific reduction
    # vector widths, so a float32 kernel with rounded epsilon is not a bitwise reference for a bf16 kernel.
    with torch.autocast("cuda", enabled=False):
        return F.group_norm(x.contiguous(), norm.num_groups, norm.weight, norm.bias, norm.eps)


def _run(module, *args, native, **kwargs):
    with mock.patch.object(sd_hijack_unet, "UNET_BF16_NATIVE_NORMS", native), torch.no_grad(), torch.autocast("cuda", dtype=BF16):
        return module(*args, **kwargs)


@needs_cuda
@pytest.mark.parametrize("channels,size", [(320, 128), (640, 64), (1280, 32)])
@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last], ids=["nchw", "nhwc"])
@pytest.mark.parametrize("kind", ["GroupNorm32", "SpatialTransformer.norm"])
def test_cuda_bf16_group_norm_native_path_matches_float64_like_autocast(default_runtime, channels, size, memory_format, kind):
    if kind == "GroupNorm32":
        norm = sgm_util.normalization(channels)
    else:
        norm = sgm_attention.Normalize(channels)
        norm.__class__ = sd_hijack_unet.UnetGroupNorm
    norm = randomize(norm).to("cuda", BF16).to(memory_format=memory_format)
    x = random_activations((2, channels, size, size), memory_format)

    with torch.no_grad(), torch.autocast("cuda", dtype=BF16):
        assert sd_hijack_unet.bf16_native_norm_eligible(norm, x)
    native = _run(norm, x, native=True)
    autocast = _run(norm, x, native=False)
    with torch.no_grad():
        oracle = _stock_bf16_group_norm(norm, x)
        grouped = x.double().contiguous().view(x.shape[0], norm.num_groups, -1)
        variance, mean = torch.var_mean(grouped, dim=2, correction=0, keepdim=True)
        normalized = ((grouped - mean) * torch.rsqrt(variance + norm.eps)).view(x.shape)
        reference = normalized * norm.weight.double()[None, :, None, None] + norm.bias.double()[None, :, None, None]

    assert native.dtype == BF16  # the native path ran (autocast leaves fp32 for SpatialTransformer.norm)
    assert torch.equal(native, oracle)
    _assert_native_error_within_autocast_plus_rounding(native, autocast, reference)


@needs_cuda
@pytest.mark.parametrize("channels,tokens", [(640, 4096), (1280, 1024)])
@pytest.mark.parametrize("offset", [0, 2, 4, 8])
def test_cuda_bf16_layer_norm_is_bitwise_equal_to_autocast_when_aligned(default_runtime, channels, tokens, offset):
    norm = torch.nn.LayerNorm(channels)
    norm.__class__ = sd_hijack_unet.UnetLayerNorm
    norm = randomize(norm).to("cuda", BF16)
    full = random_activations((2, tokens, channels))
    storage = torch.empty(full.numel() + offset, device="cuda", dtype=BF16)
    x = storage[offset:].view_as(full)
    x.copy_(full)
    aligned = x.data_ptr() % 16 == 0

    native = _run(norm, x, native=True)
    autocast = _run(norm, x, native=False)
    with torch.no_grad():
        reference = F.layer_norm(x.double(), (channels,), norm.weight.double(), norm.bias.double(), norm.eps)

    assert autocast.dtype == torch.float32
    if aligned:
        assert native.dtype == BF16  # the native path ran
        assert torch.equal(native, autocast.to(BF16))  # the consumer Linear's autocast cast
        _assert_native_error_within_autocast_plus_rounding(native, autocast, reference)
    else:
        # A misaligned bf16 operand would vectorize differently from autocast's aligned fp32 copy: keep autocast.
        assert native.dtype == torch.float32 and torch.equal(native, autocast)


@needs_cuda
def test_cuda_transformer_block_is_bitwise_equal_to_autocast(default_runtime):
    block = randomize(sgm_attention.BasicTransformerBlock(640, 10, 64, context_dim=2048, checkpoint=False)).to("cuda", BF16)
    x = random_activations((2, 1024, 640))
    context = random_activations((2, 77, 2048))

    assert torch.equal(_run(block, x, context=context, native=True), _run(block, x, context=context, native=False))


@needs_cuda
@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last], ids=["nchw", "nhwc"])
def test_cuda_spatial_transformer_and_resblock_match_stock_bf16_group_norm(default_runtime, memory_format):
    import copy

    from sgm.modules.diffusionmodules.openaimodel import ResBlock

    transformer = sgm_attention.SpatialTransformer(640, 10, 64, depth=2, context_dim=2048, use_linear=True, use_checkpoint=False)
    resblock = ResBlock(640, 1280, 0.0, out_channels=640)
    x = random_activations((2, 640, 32, 32), memory_format)
    context = random_activations((2, 77, 2048))
    emb = random_activations((2, 1280))

    for module, args in ((transformer, (x, [context])), (resblock, (x, emb))):
        module = randomize(module).to("cuda", BF16).to(memory_format=memory_format)
        reference = copy.deepcopy(module)
        for norm in reference.modules():
            if isinstance(norm, torch.nn.GroupNorm):
                norm.forward = MethodType(_stock_bf16_group_norm, norm)

        assert torch.equal(_run(module, *args, native=True), _run(reference, *args, native=False))


def test_apply_model_passes_float32_timesteps_to_a_bf16_unet(monkeypatch):
    """bfloat16 would round t=257 to 256 and t=999 to 1000; the UNet embeds timesteps in float32 itself."""
    seen = {}

    def unet(_self, x, t, cond):
        seen.update(x=x, t=t, cond=cond)
        return x

    monkeypatch.setattr(devices, "dtype_unet", torch.bfloat16)
    monkeypatch.setattr(devices, "unet_needs_upcast", False)
    monkeypatch.setattr(devices, "autocast", lambda disable=False: contextlib.nullcontext())
    t = torch.tensor([999.0, 513.0, 257.0, 1.5])

    sd_hijack_unet.apply_model(unet, None, torch.zeros(4, 4, 8, 8), t, {"c_crossattn": [torch.zeros(4, 77, 8)], "y": torch.zeros(4, 8)})

    assert seen["t"].dtype == torch.float32 and torch.equal(seen["t"], t)
    assert seen["x"].dtype == torch.bfloat16
    assert seen["cond"]["c_crossattn"][0].dtype == torch.bfloat16 and seen["cond"]["y"].dtype == torch.bfloat16


def test_sdxl_size_and_aesthetic_conditioning_values_stay_exact_float32(monkeypatch):
    """SDXL embeds sizes with float32 sinusoids; a bfloat16 detour would turn 1500 into 1504."""
    from modules import prompt_parser, sd_models_xl

    captured = {}

    class Conditioner:
        embedders = []

        def __call__(self, conds, force_zero_embeddings=None):
            captured.update(conds)
            return {}

    monkeypatch.setattr(sd_models_xl.devices, "device", torch.device("cpu"))
    monkeypatch.setattr(sd_models_xl.devices, "dtype", torch.bfloat16)
    monkeypatch.setattr(sd_models_xl.shared, "opts", SimpleNamespace(
        sdxl_refiner_low_aesthetic_score=2.5, sdxl_refiner_high_aesthetic_score=6.0, sdxl_crop_top=3, sdxl_crop_left=1001,
    ))
    batch = prompt_parser.SdConditioning(["a", "b"], width=1500, height=1217)

    sd_models_xl.get_learned_conditioning(SimpleNamespace(conditioner=Conditioner()), batch)

    for key, expected in {
        "original_size_as_tuple": [[1217.0, 1500.0]] * 2,
        "target_size_as_tuple": [[1217.0, 1500.0]] * 2,
        "crop_coords_top_left": [[3.0, 1001.0]] * 2,
        "aesthetic_score": [[6.0]] * 2,
    }.items():
        assert captured[key].dtype == torch.float32, key
        assert torch.equal(captured[key], torch.tensor(expected)), key


def test_open_clip_gelu_upcast_returns_the_input_dtype(monkeypatch):
    # OpenCLIP's MLP activation under --upcast-sampling: a float32 text encoder (sd_models.float32_text_encoder_names)
    # must get float32 back for its float32 c_proj; a bf16 one gets bf16 as before.
    from modules import devices, sd_hijack_unet

    monkeypatch.setattr(devices, "unet_needs_upcast", True)
    monkeypatch.setattr(devices, "dtype_unet", torch.bfloat16)
    gelu = sd_hijack_unet.GELUHijack()
    x = torch.randn(4, 8)

    assert gelu(x).dtype == torch.float32
    torch.testing.assert_close(gelu(x), torch.nn.functional.gelu(x))
    assert gelu(x.to(torch.bfloat16)).dtype == torch.bfloat16


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("rows,channels,size", [(2, 1280, 32), (2, 1280, 40), (2, 640, 64), (1, 640, 80)])
def test_unet_upsample_keeps_the_values_without_a_float32_round_trip(default_runtime, monkeypatch, device, rows, channels, size):
    if device == "cpu":
        channels, size = channels // 20, size // 4
    layer = sgm_openaimodel.Upsample(channels, True).eval()
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=torch.Generator().manual_seed(3)) * 0.05)
    layer = layer.to(device, torch.bfloat16).to(memory_format=torch.channels_last)
    x = torch.randn(rows, channels, size, size, generator=torch.Generator().manual_seed(4)).to(device, torch.bfloat16)
    interpolate, dtypes = torch.nn.functional.interpolate, []
    monkeypatch.setattr(torch.nn.functional, "interpolate", lambda x, **kwargs: dtypes.append(x.dtype) or interpolate(x, **kwargs))
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        expected = layer.conv(interpolate(x.float(), scale_factor=2, mode="nearest"))
        actual = layer(x)
    assert dtypes == [torch.bfloat16]
    assert torch.equal(actual, expected) and actual.dtype == expected.dtype
