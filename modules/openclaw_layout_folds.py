"""Layout folds: elementwise ops write the memory format their consumer reads, so the consumer does not copy (H-2).

Under --opt-channelslast the convolutions read and write channels_last. The deployed GroupNorm policy selects
NCHW on the covered CUDA paths. The folds write each elementwise result in the layout selected for its consumer:
- silu_for_conv: SiLU written channels_last when the following conv reads channels_last. ATen's convolution (cuDNN's
  cudnn_conv_suggest_memory_format, oneDNN likewise) computes channels_last whenever its weight is channels_last and
  copies an NCHW input with input.contiguous(channels_last) first; on a channels_last input that is a no-op, so the conv
  runs the same call on the same values. Stands aside under functional LoRA (lora_functional; see silu_for_conv).
- add_for_group_norm: `h + other` written NCHW for the selected CUDA GroupNorm path (see modules/openclaw_gn_transpose.py).
- conv_deferring_bias: ATen adds a cuDNN convolution's bias in a pass of its own over the whole output. The blocks take
  the output without it, and the pass that reads the output next (add_for_group_norm, add_skip, or the NHWC GroupNorm
  kernels) adds it first, with the same intermediate rounding.
- controlnet_decoder_join: write the decoder skip sum into the same output layout as the stock concatenation.
The folded ops keep the ATen values while writing the consumer's layout. For eligible BF16 tensors on the validated
GB10 build, tiled SiLU and timestep-add kernels replace the strided writes with coalesced loads and stores.
Block outputs keep their layouts. The folds defer to the enabled NHWC GroupNorm scope for each block.

Where: sgm ResBlock._forward (SDXL UNet and the ControlNets built from sgm) and the sgm VAE ResnetBlock.forward, as
CondFuncs installed by sd_hijack_unet after the NHWC GroupNorm ones (so these run first and defer to them). Only for the
configurations that run in production, op for op the upstream forward otherwise: no up/down sampling, no scale-shift
norm, timestep embedding added, plain Sequential/SiLU modules without hooks (their module calls are the ones skipped;
every GroupNorm, conv, dropout, embedding and skip module is still called as a module), torch's silu as the VAE
nonlinearity (what sd_hijack.apply_optimizations installs), no autograd, dropout inactive. Anything else runs the forward
installed below these.

Switch (default on since the 2026-10-10 GPU A/B, see openclaw_gn_transpose): OPENCLAW_LAYOUT_FOLDS, read once at import (startup) with the openclaw_env grammar; an invalid
value fails the import. Off, nothing is installed, and the NHWC GroupNorm forwards, which call conv_deferring_bias and
add_skip as well, get stock convolutions and adds. The state is fixed for the process, so CUDA graph keys need not
include it.
"""

from __future__ import annotations

from functools import cache

import sgm.modules.diffusionmodules.model as sgm_vae
import torch
import torch.nn.functional as F

from modules import openclaw_env, openclaw_gb10_triton, openclaw_gn_transpose as gn_transpose, openclaw_nhwc_groupnorm as nhwc_group_norm, shared
from modules.sd_hijack_utils import CondFunc

ENV_NAME = "OPENCLAW_LAYOUT_FOLDS"
ENABLED = openclaw_env.env_bool(ENV_NAME, True)

_CL = torch.channels_last
_TORCH_SILU_FORWARD = torch.nn.SiLU.forward
_SILU_BLOCK_C = 64
_SILU_BLOCK_HW = 128
# The kernels win from this many elements on (320 to 1280 channels, one and two rows); at half of it ATen does.
_SILU_MIN_ELEMENTS = 1280 * 32 * 32
_SILU_MIN_PIXELS = 24 * 24  # Smallest measured spatial extent above it.
_ADD_TILE = 64
_ADD_MIN_ELEMENTS = 1280 * 32 * 32
_ADD_MIN_PIXELS = 24 * 24
_CONV_FORWARD = torch.nn.Conv2d._conv_forward
_DECODER_MIN_PIXELS = (40 * 40, 24 * 24)  # For one and two samples. One small NCHW sample is faster in ATen.


@cache
def _layout_fold_kernels():
    """The validated Triton kernels and toolkit, fixed for this process by the runtime image."""
    extern_libs = openclaw_gb10_triton.toolkit_libraries()
    if extern_libs is None:
        return None

    from modules import openclaw_layout_folds_kernel

    return openclaw_layout_folds_kernel, extern_libs


def _decoder_nhwc(tensor):
    _, channels, rows, cols = tensor.shape
    pixels = rows * cols
    if tensor.stride() == (pixels * channels, 1, cols * channels, channels):
        return True
    if tensor.stride() == (pixels * channels, pixels, cols, 1):
        return False
    return None


def controlnet_decoder_join(left, skip, residual):
    """Write the two decoder inputs straight into the qualified concatenation output."""
    # The qualified Torch build has no named-tensor API, and subclasses use the stock path.
    if (
        not ENABLED or type(residual) is not torch.Tensor
        or not openclaw_gb10_triton.torch_build_supported() or torch.is_grad_enabled()
        or openclaw_gb10_triton.torch_dispatch_intercepted()
        or any(type(t) is not torch.Tensor or t.ndim != 4 or t.layout != torch.strided
               or t.dtype != torch.bfloat16 or t.is_neg() for t in (left, skip, residual))
    ):
        return None

    n, left_c, rows, cols = left.shape
    skip_c = skip.shape[1]
    pixels = rows * cols
    device = left.device
    if (
        n not in (1, 2) or rows <= 1 or cols <= 1 or pixels < _DECODER_MIN_PIXELS[n - 1]
        or left_c not in (320, 640, 1280) or skip_c not in (320, 640, 1280)
        or skip.shape != (n, skip_c, rows, cols) or residual.shape != skip.shape
        or not left.is_cuda or skip.device != device or residual.device != device
    ):
        return None

    left_nhwc, skip_nhwc = _decoder_nhwc(left), _decoder_nhwc(skip)
    if left_nhwc is None or skip_nhwc is None or _decoder_nhwc(residual) is None:
        return None
    if device.index != torch.cuda.current_device() or not openclaw_gb10_triton.device_supported(device.index):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    # With ordinary dense inputs of the same shape, the add keeps the skip operand's layout.
    # ATen cat uses NCHW if either operand is NCHW and keeps NHWC when both operands are NHWC.
    memory_format = _CL if left_nhwc and skip_nhwc else torch.contiguous_format
    out = torch.empty((n, left_c + skip_c, rows, cols), device=device, dtype=left.dtype, memory_format=memory_format)
    out[:, :left_c].copy_(left)
    torch.add(skip, residual, out=out[:, left_c:])
    return out


def _tiled_silu(x: torch.Tensor) -> torch.Tensor | None:
    """Try the validated CUDA specialization on the layout fold's 4D input."""
    if (
        not openclaw_gb10_triton.torch_build_supported()
        or type(x) is not torch.Tensor or x.layout != torch.strided or not x.is_cuda or x.dtype != torch.bfloat16
        or torch.is_grad_enabled() or x.is_neg()
    ):
        return None

    elements = x.numel()
    if elements < _SILU_MIN_ELEMENTS:
        return None
    n, c, h, w = x.shape
    pixels = h * w
    if pixels < _SILU_MIN_PIXELS or c < 128 or c % _SILU_BLOCK_C or x.stride() != (c * pixels, pixels, w, 1):
        return None
    grid = ((pixels + _SILU_BLOCK_HW - 1) // _SILU_BLOCK_HW, c // _SILU_BLOCK_C, n)
    # Positive dimensions follow from the minimum element count. Keep all grid dimensions in CUDA's range.
    if grid[0] >= 2**31 or grid[1] > 65535 or grid[2] > 65535 or x.data_ptr() % 16:
        return None
    if (x.storage_offset() + elements) * x.element_size() > x.untyped_storage().nbytes():
        return None
    if x.device.index != torch.cuda.current_device() or not openclaw_gb10_triton.device_supported(x.device.index):
        return None
    config = _layout_fold_kernels()
    if config is None:
        return None

    kernels, extern_libs = config
    out = torch.empty_like(x, memory_format=_CL)
    # Both graph caches run a key once before they capture it, so this dispatch is compiled by then.
    kernels.nchw_to_channels_last_silu[grid](
        x, out, c, pixels, BLOCK_C=_SILU_BLOCK_C, BLOCK_HW=_SILU_BLOCK_HW, num_warps=8,
        extern_libs=extern_libs, enable_reflect_ftz=False, enable_fp_fusion=False,
    )
    return out


def _tiled_add_grid(h: torch.Tensor, *others: torch.Tensor):
    """The add kernels and their grid for a dense channels_last CUDA BF16 `h` and its dense BF16 addends, else None."""
    if (
        not openclaw_gb10_triton.torch_build_supported() or type(h) is not torch.Tensor
        or torch.is_grad_enabled() or h.ndim != 4 or h.numel() < _ADD_MIN_ELEMENTS or not h.is_cuda
        or any(type(t) not in (torch.Tensor, torch.nn.Parameter) or t.device != h.device or t.dtype != torch.bfloat16
               or t.layout != torch.strided or t.is_neg() for t in (h, *others))
        or any(t.ndim == 1 and not t.is_contiguous() for t in others)  # The kernels read a bias at unit stride.
    ):
        return None

    n, c, rows, cols = h.shape
    pixels = rows * cols
    if pixels < _ADD_MIN_PIXELS or c % _ADD_TILE or h.stride() != (pixels * c, 1, cols * c, c):
        return None
    grid = ((pixels + _ADD_TILE - 1) // _ADD_TILE, c // _ADD_TILE, n)
    if grid[0] >= 2**31 or grid[1] > 65535 or grid[2] > 65535:
        return None
    if any(
        t.data_ptr() % 16 or (t.storage_offset() + t.numel()) * t.element_size() > t.untyped_storage().nbytes()
        for t in (h, *others)
    ):
        return None
    if h.device.index != torch.cuda.current_device() or not openclaw_gb10_triton.device_supported(h.device.index):
        return None
    config = _layout_fold_kernels()
    if config is None:
        return None
    return *config, grid


def _tiled_group_norm_add(h: torch.Tensor, other: torch.Tensor | None, bias: torch.Tensor | None = None) -> torch.Tensor | None:
    """Try the CUDA BF16 bias and timestep adds (either can be absent) using the stock fold's dense NCHW destination."""
    if other is not None and (other.ndim != 4 or other.shape != (*h.shape[:2], 1, 1) or other.stride() != (h.shape[1], 1, 1, 1)):
        return None
    ready = _tiled_add_grid(h, *(t for t in (other, bias) if t is not None))
    if ready is None:
        return None

    kernels, extern_libs, grid = ready
    _, c, rows, cols = h.shape
    # Allocating a new contiguous destination keeps it disjoint from both inputs and in the current stream's pool.
    out = torch.empty(h.shape, dtype=h.dtype, device=h.device)
    kernels.channels_last_add_to_nchw[grid](
        h, h if bias is None else bias, h if other is None else other, out, c, rows * cols,
        BIAS=bias is not None, EMBEDDING=other is not None, BLOCK_C=_ADD_TILE, BLOCK_HW=_ADD_TILE, num_warps=4,
        extern_libs=extern_libs, enable_reflect_ftz=False, enable_fp_fusion=False,
    )
    return out


def _tiled_bias_and_skip(skip: torch.Tensor, h: torch.Tensor, bias: torch.Tensor, skip_bias: torch.Tensor | None) -> torch.Tensor | None:
    """Try (skip + skip_bias) + (h + bias) for a dense skip operand of h's shape in either layout, which the result keeps."""
    if skip.shape != h.shape or (skip_nhwc := _decoder_nhwc(skip)) is None:
        return None
    ready = _tiled_add_grid(h, skip, bias, *(() if skip_bias is None else (skip_bias,)))
    if ready is None:
        return None

    kernels, extern_libs, grid = ready
    _, c, rows, cols = h.shape
    out = torch.empty(h.shape, dtype=h.dtype, device=h.device, memory_format=_CL if skip_nhwc else torch.contiguous_format)
    kernels.channels_last_bias_and_skip[grid](
        h, bias, skip, bias if skip_bias is None else skip_bias, out, c, rows * cols,
        SKIP_NCHW=not skip_nhwc, SKIP_BIAS=skip_bias is not None, BLOCK_C=_ADD_TILE, BLOCK_HW=_ADD_TILE, num_warps=4,
        extern_libs=extern_libs, enable_reflect_ftz=False, enable_fp_fusion=False,
    )
    return out


def conv_deferring_bias(conv: torch.nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """conv(x) without its bias, and the bias that is still to be added; None where conv(x) is complete.

    Only the innermost call loses the bias: the Lora extension's Conv2d patch (which can replace the bias) and circular
    padding run. Hooks and functional LoRA read the finished output, so they keep the stock call."""
    if (
        not ENABLED or type(conv) is not torch.nn.Conv2d or conv.bias is None or not x.is_cuda or x.dtype != torch.bfloat16
        or conv.weight.dtype != torch.bfloat16 or conv.bias.dtype != torch.bfloat16 or conv.out_channels % _ADD_TILE
        or not (nhwc_group_norm.is_nhwc(conv.weight) or conv.kernel_size == (1, 1))  # A 1x1 weight is dense in both layouts.
        or torch.is_grad_enabled() or getattr(shared.opts, "lora_functional", False)
        or nhwc_group_norm.has_forward_hooks(conv) or "_conv_forward" in vars(conv) or torch.nn.Conv2d._conv_forward is not _CONV_FORWARD
        or not openclaw_gb10_triton.torch_build_supported() or openclaw_gb10_triton.torch_dispatch_intercepted()
    ):
        return conv(x), None

    deferred = None

    def without_bias(x, weight, bias):
        nonlocal deferred
        deferred = bias
        return _CONV_FORWARD(conv, x, weight, None)

    conv.__dict__["_conv_forward"] = without_bias
    try:
        y = conv(x)
    finally:
        del conv.__dict__["_conv_forward"]
    return y, deferred


def add_bias(h: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """What ATen's convolution does with the bias."""
    return h if bias is None else h.add_(bias.view(1, -1, 1, 1))


def _gn_reads_nchw(x: torch.Tensor) -> bool:
    """Whether the fold prepares a CUDA NCHW GroupNorm input. A seam for CPU tests."""
    return x.is_cuda


def silu_for_conv(x: torch.Tensor, conv: torch.nn.Module) -> torch.Tensor:
    """F.silu(x), written channels_last when `conv` (called next on it) reads a channels_last input.

    Not under functional LoRA (lora_functional): the Lora extension's Conv2d forward then also runs each network's
    down/up convs on this input, and those keep NCHW weights, so a channels_last input would pick another conv kernel
    for them than the NCHW input they get upstream."""
    if (
        x.dim() == 4 and not x.is_contiguous(memory_format=_CL) and isinstance(conv, torch.nn.Conv2d)
        and nhwc_group_norm.is_nhwc(conv.weight) and not getattr(shared.opts, "lora_functional", False)
    ):
        if openclaw_gb10_triton.torch_dispatch_intercepted():
            return F.silu(x).contiguous(memory_format=_CL)
        tiled = _tiled_silu(x)
        if tiled is not None:
            return tiled
        return torch.ops.aten.silu.out(x, out=torch.empty_like(x, memory_format=_CL))
    return F.silu(x)


def add_for_group_norm(h: torch.Tensor, other: torch.Tensor, norm: torch.nn.Module, bias: torch.Tensor | None = None) -> torch.Tensor:
    """(h + bias) + other, written NCHW when GroupNorm `norm` (called next on it) reads an NCHW copy of a channels_last h."""
    if (
        isinstance(norm, torch.nn.GroupNorm)
        and nhwc_group_norm.is_nhwc(h)
        and _gn_reads_nchw(h)
    ):
        if openclaw_gb10_triton.torch_dispatch_intercepted():
            return (add_bias(h, bias) + other).contiguous()
        tiled = _tiled_group_norm_add(h, other, bias)
        if tiled is not None:
            return tiled
        h = add_bias(h, bias)
        if torch.broadcast_shapes(h.shape, other.shape) == h.shape:
            return torch.add(h, other, out=torch.empty(h.shape, dtype=torch.result_type(h, other), device=h.device))
        return h + other
    return add_bias(h, bias) + other


def bias_for_group_norm(h: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """h + bias for a GroupNorm that reads an NCHW copy of a channels_last h (modules/openclaw_gn_transpose.py makes it)."""
    if bias is not None and gn_transpose.ENABLED and (tiled := _tiled_group_norm_add(h, None, bias)) is not None:
        return tiled
    return add_bias(h, bias)


def add_skip(skip: torch.Tensor, h: torch.Tensor, bias: torch.Tensor | None, skip_bias: torch.Tensor | None = None) -> torch.Tensor:
    """(skip + skip_bias) + (h + bias)"""
    if bias is not None and (tiled := _tiled_bias_and_skip(skip, h, bias, skip_bias)) is not None:
        return tiled
    return add_bias(skip, skip_bias) + add_bias(h, bias)


def _plain_silu(module: torch.nn.Module) -> bool:
    return type(module) is torch.nn.SiLU and not module.inplace and torch.nn.SiLU.forward is _TORCH_SILU_FORWARD


def _inactive_dropout(module: torch.nn.Module) -> bool:
    return type(module) is torch.nn.Dropout and (not module.training or module.p == 0)


def sgm_resblock_forward(orig_func, self, x, emb):
    """sgm ResBlock._forward with both SiLUs written channels_last for their convs and `h + emb_out` written NCHW for
    the out GroupNorm. Skips only the in/out Sequential and SiLU module calls (checked for hooks and overrides)."""
    in_layers, out_layers = self.in_layers, self.out_layers
    if (
        self.updown or self.use_scale_shift_norm or getattr(self, "skip_t_emb", False) or getattr(self, "exchange_temb_dims", False)
        or torch.is_grad_enabled()
        or type(in_layers) is not torch.nn.Sequential or type(out_layers) is not torch.nn.Sequential
        or len(in_layers) != 3 or len(out_layers) != 4
        or not _plain_silu(in_layers[1]) or not _plain_silu(out_layers[1]) or not _inactive_dropout(out_layers[2])
        or nhwc_group_norm.has_forward_hooks(in_layers, out_layers, in_layers[1], out_layers[1])
    ):
        return orig_func(self, x, emb)
    h, bias = conv_deferring_bias(in_layers[2], silu_for_conv(in_layers[0](x), in_layers[2]))
    emb_out = self.emb_layers(emb).type(h.dtype)
    while len(emb_out.shape) < len(h.shape):
        emb_out = emb_out[..., None]
    h = add_for_group_norm(h, emb_out, out_layers[0], bias)
    h, bias = conv_deferring_bias(out_layers[3], out_layers[2](silu_for_conv(out_layers[0](h), out_layers[3])))
    skip, skip_bias = conv_deferring_bias(self.skip_connection, x)
    return add_skip(skip, h, bias, skip_bias)


def sgm_vae_resnet_block_forward(orig_func, self, x, temb, **kwargs):
    """sgm VAE ResnetBlock.forward with each nonlinearity written channels_last for the conv after it. Needs torch's
    silu as the nonlinearity (production; sgm's own swish is a different op) and no timestep embedding (the VAE)."""
    # sgm_vae.nonlinearity is read per call: sd_hijack.apply_optimizations swaps it.
    if kwargs or temb is not None or sgm_vae.nonlinearity is not F.silu or torch.is_grad_enabled() or not _inactive_dropout(self.dropout):
        return orig_func(self, x, temb, **kwargs)
    h, bias = conv_deferring_bias(self.conv1, silu_for_conv(self.norm1(x), self.conv1))
    h = bias_for_group_norm(h, bias)
    h, bias = conv_deferring_bias(self.conv2, self.dropout(silu_for_conv(self.norm2(h), self.conv2)))
    skip_bias = None
    if self.in_channels != self.out_channels:
        x, skip_bias = conv_deferring_bias(self.conv_shortcut if self.use_conv_shortcut else self.nin_shortcut, x)
    return add_skip(x, h, bias, skip_bias)


def install():
    """Install the folds (called once from sd_hijack_unet, after the NHWC GroupNorm CondFuncs); nothing while off."""
    if not ENABLED:
        return
    CondFunc(
        'sgm.modules.diffusionmodules.openaimodel.ResBlock._forward', sgm_resblock_forward,
        lambda *args, **kwargs: nhwc_group_norm.UNET not in nhwc_group_norm.scopes(),
    )
    CondFunc(
        'sgm.modules.diffusionmodules.model.ResnetBlock.forward', sgm_vae_resnet_block_forward,
        lambda *args, **kwargs: nhwc_group_norm.VAE not in nhwc_group_norm.scopes(),
    )
