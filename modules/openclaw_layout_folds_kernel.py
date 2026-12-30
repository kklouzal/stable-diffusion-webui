"""Tiled BF16 layout folds for SiLU, the timestep and skip additions and the convolution biases before them."""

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
def _add_conv_bias(value, bias, c, channels):
    # The convolution's own bias pass: a BF16 add over [pixels, channels], rounded before the next operation reads it.
    addend = tl.load(bias + c, mask=c < channels, other=0).to(tl.float32)
    return libdevice.add_rn(value, addend[None, :]).to(tl.bfloat16).to(tl.float32)


@triton.jit
def channels_last_add_to_nchw(
    source, bias, embedding, target, channels, pixels,
    BIAS: tl.constexpr, EMBEDDING: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr,
):
    # Coalesced channels-last loads and NCHW stores, with the bias and the embedding broadcast over pixels.
    sample = tl.program_id(2).to(tl.int64)
    hw = tl.program_id(0).to(tl.int64) * BLOCK_HW + tl.arange(0, BLOCK_HW)
    c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    base = sample * channels * pixels
    mask = (hw[:, None] < pixels) & (c[None, :] < channels)
    value = tl.load(source + base + hw[:, None] * channels + c[None, :], mask=mask, other=0).to(tl.float32)
    if BIAS:
        value = _add_conv_bias(value, bias, c, channels)
    if EMBEDDING:
        # Match ATen's alpha=1 BF16 add: widen, add in operand order, round once at the store.
        addend = tl.load(embedding + sample * channels + c, mask=c < channels, other=0).to(tl.float32)
        value = libdevice.add_rn(value, addend[None, :])
    tl.store(target + base + c[None, :] * pixels + hw[:, None], value.to(tl.bfloat16), mask=mask)


@triton.jit
def channels_last_bias_and_skip(
    source, bias, skip, skip_bias, target, channels, pixels,
    SKIP_NCHW: tl.constexpr, SKIP_BIAS: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr,
):
    # (skip + skip_bias) + (source + bias), written in the layout of the skip operand, as ATen does.
    hw = tl.program_id(0).to(tl.int64) * BLOCK_HW + tl.arange(0, BLOCK_HW)
    c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    base = tl.program_id(2).to(tl.int64) * channels * pixels
    mask = (hw[:, None] < pixels) & (c[None, :] < channels)
    channels_last = base + hw[:, None] * channels + c[None, :]
    value = _add_conv_bias(tl.load(source + channels_last, mask=mask, other=0).to(tl.float32), bias, c, channels)
    position = base + c[None, :] * pixels + hw[:, None] if SKIP_NCHW else channels_last
    skipped = tl.load(skip + position, mask=mask, other=0).to(tl.float32)
    if SKIP_BIAS:
        skipped = _add_conv_bias(skipped, skip_bias, c, channels)
    value = libdevice.add_rn(skipped, value)
    tl.store(target + position, value.to(tl.bfloat16), mask=mask)
