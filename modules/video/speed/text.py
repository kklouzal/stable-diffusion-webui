"""The layers of MiniMax-H3's text model, whose weights are NVFP4 and whose values are fp32.

The engine unpacks every weight to fp32 and multiplies with half of the matrix units' speed.  kernels/text.cu unpacks the weights on their way into the processors and multiplies in fp16, where they are
exact and a token with a factor of its own is as exact as in the engine's product.
"""
import contextlib

import torch
from comfy.ops import CastBiasWeightContext
from comfy.text_encoders import llama
from comfy_kitchen.tensor import QuantizedTensor

from . import native

Block = llama.TransformerBlock
_forward = Block.forward


def packed(linear):
    """Whether the layer multiplies plain values with unpacked NVFP4 weights, in sizes that the kernel takes."""
    weight = linear.weight
    return (isinstance(weight, QuantizedTensor) and linear.quant_format == "nvfp4" and linear._full_precision_mm and linear.bias is None and not linear.weight_function
            and weight._qdata.shape[0] % 128 == 0 and weight._qdata.shape[1] % 32 == 0)


def fits(block):
    attn, mlp = block.self_attn, block.mlp
    if attn.merged_qkv or mlp.merged_mlp:
        return False
    after_norm = attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj  # share their tokens, which carry the norm's weights: a vector of their own is not provided for
    return (mlp.merged_input_act == "swiglu" and attn.q_norm is not None and attn.k_norm is not None
            and all(norm.weight.dtype == torch.bfloat16 and not norm.add for norm in (block.input_layernorm, block.post_attention_layernorm))
            and all(packed(layer) for layer in (*after_norm, attn.o_proj, mlp.down_proj)) and all(getattr(layer, "pre_quant_scale", None) is None for layer in after_norm))


def normed(x, norm):
    return native.ready(x, norm.weight.to(x.device), norm.eps)


def weighed(x, layer):
    """The tokens for the layer, times its own vector, if it has one."""
    by = getattr(layer, "pre_quant_scale", None)
    return native.ready(x, None if by is None else by.to(x.device, torch.bfloat16))


@contextlib.contextmanager
def stored(layer, like):
    """The layer's weight on the GPU as it is stored: values, their scales, and the scale of the whole."""
    with CastBiasWeightContext(layer, like, dtype=layer.weight.dtype, offloadable=True, want_requant=True) as (weight, _):
        yield weight._qdata, weight._params.block_scale, weight._params.scale


def product(ready, layer, add_to=None):
    with stored(layer, ready[1]) as weight:
        return native.product4(*ready, [weight], add_to)


def forward(self, x, attention_mask=None, freqs_cis=None, optimized_attention=None, past_key_value=None):
    # A mask of two dimensions is the plain one of the engine: no token sees a later one.
    if past_key_value is not None or not x.is_cuda or x.dtype != torch.float32 or x.shape[0] != 1 or attention_mask is None or attention_mask.ndim != 2 or not fits(self):
        return _forward(self, x, attention_mask, freqs_cis, optimized_attention, past_key_value)
    attn, mlp, rows = self.self_attn, self.mlp, x[0]
    tokens = normed(rows, self.input_layernorm)
    q, k, v = (product(tokens, layer).view(1, len(rows), -1, attn.head_dim).transpose(1, 2) for layer in (attn.q_proj, attn.k_proj, attn.v_proj))
    q, k = llama.apply_rope(attn.q_norm(q), attn.k_norm(k), freqs_cis)
    most = v.abs().amax() / 1024  # keeps them within fp16
    seen = torch.nn.functional.scaled_dot_product_attention(q.half(), k.half(), (v / most).half(), is_causal=True, enable_gqa=True)
    product(weighed(seen.transpose(1, 2).reshape(len(rows), -1).float().mul_(most), attn.o_proj), attn.o_proj, add_to=rows)
    tokens = normed(rows, self.post_attention_layernorm)
    with stored(mlp.gate_proj, rows) as gate, stored(mlp.up_proj, rows) as up:
        wide = native.product4(*tokens, [gate, up])
    product(weighed(wide, mlp.down_proj), mlp.down_proj, add_to=rows)
    return x, None


def install():
    Block.forward = forward
