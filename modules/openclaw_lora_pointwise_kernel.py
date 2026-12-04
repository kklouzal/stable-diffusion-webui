"""FP32 pointwise update of the ordered LoRA merge's private accumulator."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=("scale_bits", "multiplier_bits"))
def merge_dense_lora_pointwise(weight, delta, elements, scale_bits, multiplier_bits, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    base = tl.load(weight + offsets, mask=mask, other=0.0)
    value = tl.load(delta + offsets, mask=mask, other=0.0)
    scale = tl.full((1,), scale_bits, tl.int32).to(tl.float32, bitcast=True)
    multiplier = tl.full((1,), multiplier_bits, tl.int32).to(tl.float32, bitcast=True)
    # CUDA TensorIterator puts each wrapped scalar first. Preserve both rounded products and the weight-left add.
    value = libdevice.mul_rn(scale, value)
    value = libdevice.mul_rn(multiplier, value)
    tl.store(weight + offsets, libdevice.add_rn(base, value), mask=mask)
