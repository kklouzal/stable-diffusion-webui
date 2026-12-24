"""Fast NHWC -> NCHW copy for the deployed CUDA GroupNorm path.

With --opt-channelslast the convolutions write channels_last activations. The default here selects NCHW for the
covered CUDA GroupNorm call sites. It preserves the NCHW reduction and output layout used by the original NGC 26.08
deployment. PyTorch in NGC 26.11 can normalize channels_last directly with a different reduction and output layout.
The tiled transpose in modules/openclaw_gn_transpose_kernel.py replaces the generic strided copy used to prepare
NCHW inputs (coalesced loads along C, coalesced stores along H*W).

For eligible tensors, for_group_norm(x) returns x.contiguous() bit for bit, including NaN payloads and signed zeros,
with the same dtype and device. GroupNorm uses the same NCHW kernel after either copy.

Scope: CUDA channels_last tensors that are not also NCHW-contiguous, bf16/fp16/fp32, no active autograd for the input.
Outside that scope or with the switch off, the caller receives the original tensor and ATen chooses its layout path.

Callers: sd_hijack_unet.group_norm32_bf16_forward (UNet/ControlNet GroupNorm32 and SpatialTransformer.norm on the
bf16-native path) and VaeGroupNorm.forward (every sgm VAE GroupNorm), right before the class-level GroupNorm.forward
(the Lora extension's patch stays in the chain and receives the NCHW tensor; its merged mode only touches weights).

Switch (default on since the 2026-10-10 GPU A/B: bit-identical output, n-w1 -8.7%, plain txt2img -14% together with
OPENCLAW_LAYOUT_FOLDS): OPENCLAW_GN_FAST_TRANSPOSE, read once at import (startup) with the openclaw_env grammar; an
invalid value, or a missing Triton while it is on, fails the import. The state is fixed for the process, so CUDA graph
keys need not include it.
"""

from __future__ import annotations

import torch

from modules import openclaw_env, openclaw_gb10_triton
from modules.openclaw_nhwc_groupnorm import is_nhwc

ENV_NAME = "OPENCLAW_GN_FAST_TRANSPOSE"
ENABLED = openclaw_env.env_bool(ENV_NAME, True)

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Tile: 128 channels x 128 pixels (32 KiB bf16, 64 KiB fp32 through shared memory), 8 warps: the fastest in the GB10
# sweep of tools/benchmark_gn_transpose.py at the VAE full-resolution and UNet shapes.
BLOCK_C = 128
BLOCK_HW = 128
NUM_WARPS = 8
_MAX_GRID_YZ = 65535  # CUDA grid y/z limit: channel tiles and samples


def _load_kernel():
    from modules.openclaw_gn_transpose_kernel import nhwc_to_nchw_kernel

    return nhwc_to_nchw_kernel


_KERNEL = _load_kernel() if ENABLED else None


def nchw_to_tokens(x: torch.Tensor) -> torch.Tensor:
    """x.permute(0, 2, 3, 1).reshape(b, h * w, c).contiguous() of an [N, C, H, W] tensor: the kernel with the roles of
    channels and pixels exchanged when x is dense NCHW, ATen's copy (or view, for channels_last) otherwise. For one
    sample ATen has a transpose of its own, which is faster."""
    b, c, h, w = x.shape
    pixels = h * w
    if (
        not ENABLED or b == 1 or type(x) is not torch.Tensor or not _on_cuda(x) or not x.is_contiguous() or is_nhwc(x) or not x.numel()
        or x.dtype not in _DTYPES or x.is_neg() or (x.requires_grad and torch.is_grad_enabled())
        or openclaw_gb10_triton.torch_dispatch_intercepted() or (x.is_cuda and x.device.index != torch.cuda.current_device())
        or b > _MAX_GRID_YZ or -(-pixels // BLOCK_C) > _MAX_GRID_YZ
    ):
        return x.permute(0, 2, 3, 1).reshape(b, pixels, c).contiguous()
    y = torch.empty((b, pixels, c), dtype=x.dtype, device=x.device)
    _KERNEL[(-(-c // BLOCK_HW), -(-pixels // BLOCK_C), b)](
        x, y, pixels, c, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW, num_warps=NUM_WARPS, enable_fp_fusion=False,
    )
    return y


def _on_cuda(x: torch.Tensor) -> bool:
    """The kernel's device requirement (one seam, so CPU tests can drive the wrapper through Triton's interpreter)."""
    return x.is_cuda


def transpose(x: torch.Tensor, block_c: int | None = None, block_hw: int | None = None, num_warps: int | None = None) -> torch.Tensor:
    """x.contiguous() of a channels_last [N, C, H, W] tensor (is_nhwc(x)) on the kernel; the tile defaults to the module
    constants and is a parameter for the benchmark's sweep. Requires the kernel to be loaded (the switch on)."""
    block_c, block_hw, num_warps = block_c or BLOCK_C, block_hw or BLOCK_HW, num_warps or NUM_WARPS
    n, c, h, w = x.shape
    hw = h * w
    y = torch.empty((n, c, h, w), dtype=x.dtype, device=x.device)
    if y.numel():
        # is_nhwc: every dimension of size > 1 has its dense channels_last stride and the others are only ever indexed
        # at 0, so the kernel can address x as a dense [N, HW, C] array from its data pointer.
        _KERNEL[(-(-hw // block_hw), -(-c // block_c), n)](
            x, y, c, hw, BLOCK_C=block_c, BLOCK_HW=block_hw, num_warps=num_warps, enable_fp_fusion=False,
        )
    return y


def for_group_norm(x: torch.Tensor) -> torch.Tensor:
    """The tensor to hand ATen's group_norm instead of x: x.contiguous() on the kernel when the switch covers x, else x."""
    if (
        not ENABLED
        or not _on_cuda(x)
        or not is_nhwc(x)
        or x.dtype not in _DTYPES
        or (x.requires_grad and torch.is_grad_enabled())
        or x.shape[0] > _MAX_GRID_YZ
        or -(-x.shape[1] // BLOCK_C) > _MAX_GRID_YZ
    ):
        return x
    # Preserve the NCHW reduction for these covered layouts. ATen's logical copy observes tensor
    # overrides, active transforms and lazy sign bits that a Triton pointer cannot represent.
    if (
        type(x) is not torch.Tensor or x.is_neg()
        or openclaw_gb10_triton.torch_dispatch_intercepted()
        or (x.is_cuda and x.device.index != torch.cuda.current_device())
        or -(-(x.shape[2] * x.shape[3]) // BLOCK_HW) >= 2**31
    ):
        return x.contiguous()
    return transpose(x)
