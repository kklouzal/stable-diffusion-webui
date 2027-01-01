"""int8 weights of the engine's linear layers for the own matrix product."""
import torch
from comfy.ops import CastBiasWeightContext
from comfy_kitchen.tensor import QuantizedTensor

from . import native


def rotated_int8(linear):
    """Whether the layer holds plain int8 weights rotated in groups of 256: the format the row kernels prepare tokens for."""
    weight = linear.weight
    params = getattr(weight, "_params", None)
    return isinstance(weight, QuantizedTensor) and weight._qdata.dtype == torch.int8 and getattr(params, "convrot", False) and getattr(params, "convrot_groupsize", 0) == 256


def project(linear, q, s, like, residual=None, gate=None, row=None, act=None, heads=None, sums=None, packed=False, out=None):
    """linear(x), or act(linear(x)), for a token matrix that native.quantize has prepared.  With a residual: residual += gate[row] * linear(x).  packed: heads for native.attention8."""
    with CastBiasWeightContext(linear, like, offloadable=True, compute_dtype=like.dtype, want_requant=True) as (weight, bias):
        data, scale = weight._qdata, weight._params.scale.reshape(-1).to(q.device, torch.float32)
        return native.product(q, s, data, scale, bias, gate, row, residual, act, heads, like.dtype, sums, packed, out)
