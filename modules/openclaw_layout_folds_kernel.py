"""Tiled BF16 layout folds for SiLU and broadcast timestep addition."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def nchw_to_channels_last_silu(source, target, channels, pixels, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    base = tl.program_id(2).to(tl.int64) * channels * pixels
    hw = tl.program_id(0).to(tl.int64) * BLOCK_HW + tl.arange(0, BLOCK_HW)
    c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (c[:, None] < channels) & (hw[None, :] < pixels)
    value = tl.load(source + base + c[:, None] * pixels + hw[None, :], mask=mask, other=0).to(tl.float32)
    # ATen widens BF16 and finishes the entire SiLU expression in FP32 before rounding at the store.
    value = tl.div_rn(value, libdevice.add_rn(1.0, libdevice.exp(-value)))
    tl.store(target + base + c[:, None] + hw[None, :] * channels, value.to(tl.bfloat16), mask=mask)


@triton.jit
def channels_last_add_to_nchw(source, embedding, target, channels, pixels, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # Coalesced channels-last loads and NCHW stores, with the embedding broadcast over pixels.
    sample = tl.program_id(2).to(tl.int64)
    hw = tl.program_id(0).to(tl.int64) * BLOCK_HW + tl.arange(0, BLOCK_HW)
    c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    base = sample * channels * pixels
    mask = (hw[:, None] < pixels) & (c[None, :] < channels)
    value = tl.load(source + base + hw[:, None] * channels + c[None, :], mask=mask, other=0).to(tl.float32)
    bias = tl.load(embedding + sample * channels + c, mask=c < channels, other=0).to(tl.float32)
    # Match ATen's alpha=1 BF16 add: widen, add in operand order, round once at the store.
    result = libdevice.add_rn(value, bias[None, :])
    tl.store(target + base + c[None, :] * pixels + hw[:, None], result.to(tl.bfloat16), mask=mask)
