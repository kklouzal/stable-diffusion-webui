"""MiniMax-H3's video decoder: its transformer block on the fused kernels, with exact attention.

The formulas are those of comfy.ldm.minimax.vae.TransformerBlock.  The engine runs this decoder's attention on queries, keys and values rounded to int8; here
it runs in the decoder's own fp16, which takes no longer once the norm and the rotation are part of the product before it.
"""
import torch
import torch.nn.functional as F
from comfy.ldm.minimax import vae
from comfy.ops import CastBiasWeightContext

from . import native
from .weights import project, rotated_int8

Block = vae.TransformerBlock
_before = Block.forward


def turn_of(rope):
    """Cosines, then sines, per token from the engine's 2x2 rotations [clips, tokens, 1, 24, 2, 2]; made once per call of the decoder."""
    if not hasattr(rope, "_speed_turn"):
        rope._speed_turn = rope[:, :, 0, :, :, 0].transpose(2, 3).flatten(2).flatten(0, 1).contiguous()
    return rope._speed_turn


def fits(block, x, rope):
    if not hasattr(block, "_speed_fits"):
        attn = block.attn
        block._speed_fits = (attn.dim_head == 64 and attn.heads * 64 % 256 == 0 and attn.norm_q.weight is None and attn.norm_k.weight is None
                             and all(rotated_int8(layer) for layer in (attn.to_qkv, attn.to_out, block.ff.w1, block.ff.w2)))
    return block._speed_fits and rope is not None and rope.shape[-3] == 24 and x.is_cuda and x.dtype == rope.dtype == torch.float16 and not torch.is_grad_enabled()


def forward(self, x, rotary_pos_emb=None):
    if not fits(self, x, rotary_pos_emb):
        return _before(self, x, rotary_pos_emb)
    attn, clips, tokens = self.attn, x.shape[0], x.shape[1]
    stream = x.contiguous().flatten(0, 1)
    gate = lambda scale: scale.to(stream).view(1, -1)

    with CastBiasWeightContext(self.norm1, stream, offloadable=True) as (weight, _):
        q8, s = native.quantize(stream, norm_eps=self.norm1.eps, weight=weight)
    heads = project(attn.to_qkv, q8, s, stream, heads=(64, True, None, None, attn.norm_q.eps, turn_of(rotary_pos_emb), 1.0))
    q, k, v = heads.view(clips, tokens, attn.heads, 3, 64).transpose(1, 2).unbind(3)
    q8, s = native.quantize(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(stream.shape))
    del heads, q, k, v
    project(attn.to_out, q8, s, stream, residual=stream, gate=gate(self.scale1))

    with CastBiasWeightContext(self.norm2, stream, offloadable=True) as (weight, _):
        q8, s = native.quantize(stream, norm_eps=self.norm2.eps, weight=weight)
    q8, s = native.quantize(project(self.ff.w1, q8, s, stream, act="swiglu"))
    project(self.ff.w2, q8, s, stream, residual=stream, gate=gate(self.scale2))
    return stream.view(x.shape)


def install():
    Block.forward = forward
