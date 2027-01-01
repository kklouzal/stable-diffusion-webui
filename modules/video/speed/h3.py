"""MiniMax-H3's transformer block on the fused kernels.

The formulas are those of comfy.ldm.minimax.model.DiTBlock.  Its tokens come in segments (text, start picture, sound, video), each with its own row of the
modulation table; here a token carries its row's number instead, so one pass covers them all.
"""
import copy

import comfy.model_management
import torch
from comfy.ldm.minimax import model
from comfy.ops import CastBiasWeightContext

from . import native
from .ltx import attend
from .sparse import curve, share
from .weights import project, rotated_int8

Block = model.DiTBlock
LONG = 4096  # tokens from which int8 attention is faster
_before = Block.forward
_run_blocks = model.MiniMaxH3Model._run_blocks
_rows = {}


def rows_of(segments, tokens, device):
    """Row of the modulation table for every token.  The list of segments is made once per model call."""
    if _rows.get("of") is not segments:
        row = torch.empty(tokens, dtype=torch.int32, device=device)
        for a, b, index in segments:
            row[a:b] = index
        _rows.update(of=segments, row=row)
    return _rows["row"]


def turn_of(rope):
    """Cosines, then sines, per token from the engine's 2x2 rotations; made once per model call."""
    if not hasattr(rope, "_speed_turn"):
        rope._speed_turn = rope[0, :, 0, :, :, 0].transpose(1, 2).flatten(1).contiguous()
    return rope._speed_turn


def fits(block, x, rope_freqs, attention, options):
    if not hasattr(block, "_speed_fits"):
        attn, mlp = block.attn, block.mlp
        block._speed_fits = attn.head_dim == 128 and attn.heads * attn.head_dim % 256 == 0 and all(rotated_int8(layer) and layer.bias is None for layer in (attn.qkv_proj, attn.out_proj, mlp.fc1, mlp.fc2))
    return (block._speed_fits and type(block) is Block and attention is None and rope_freqs is not None and rope_freqs.dtype == torch.bfloat16 and rope_freqs.shape[-3] == 48 and x.is_cuda and x.dim() == 2 and x.dtype == torch.bfloat16 and not torch.is_grad_enabled()
            and not options.get("torus") and "optimized_attention_override" not in options)


def run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
    """The model's end reads only the sound and the picture, which come last.  Its last block hears where they begin: the tokens before are looked at there, but nobody reads what
    becomes of them.  In a call with sparse attention the video's tokens, the last of all, lie along a curve while they pass through the blocks, and the sound stays exact: its few hundred tokens look at
    everything, and everything looks at them.  Otherwise voices come out some decibels quieter."""
    if transformer_options.get("patches_replace"):
        return _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options)
    close = share(len(h), transformer_options)
    transformer_options["speed_run"] = self.blocks[-1], next(a for a, _, kind in layout.segments if kind in ("audio", "video")), close, next(((a, b) for a, b, kind in layout.segments if kind == "audio"), (0, 0))
    if not close:
        return _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options)
    start = layout.segments[-1][0]
    _, frames, height, width, _ = layout.signature
    layout, order = copy.copy(layout), start + curve(frames, height // 2, width // 2)
    layout.position_ids = torch.cat((layout.position_ids[:start], layout.position_ids[order]))
    mod_segments = [(a, b, index[order - start] if a == start and isinstance(index, torch.Tensor) else index) for a, b, index in mod_segments]
    order = order.to(h.device)
    h[start:] = h[order]
    h = _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options)
    h[order] = h[start:].clone()
    return h


def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):  # noqa: B006  (as in the engine)
    if not fits(self, x, rope_freqs, attention, transformer_options):
        return _before(self, x, t_emb, mod_segments, rope_freqs, transformer_options, attention)
    x = x.contiguous()
    row = rows_of(mod_segments, x.shape[0], x.device)
    shift1, scale1, gate1, shift2, scale2, gate2 = (t.to(x.dtype).contiguous() for t in self.adaln_proj(t_emb))
    attn, inner = self.attn, self.attn.heads * 128

    with CastBiasWeightContext(self.norm1, x, offloadable=True) as (weight, _):
        q8, s = native.quantize(x, norm_eps=self.norm1.eps, weight=weight, scale=scale1, shift=shift1, row=row)
    norms = [comfy.model_management.cast_to(norm.weight, device=x.device, dtype=x.dtype) for norm in (attn.q_norm, attn.k_norm)]
    last, start, close, sound = transformer_options.get("speed_run", (None, 0, None, None))
    read, row = (x[start:], row[start:]) if last is self else (x, row)
    long = len(x) >= LONG
    qkv = project(attn.qkv_proj, q8, s, x, heads=(128, False, *norms, attn.q_norm.eps, turn_of(rope_freqs), native.fold(128)), packed=long)
    del q8, s
    if long:  # the last block looks for single tokens, which the mean of a part does not show
        if close and last is not self:
            out = native.attention8(qkv, plan=native.plan(qkv, close, sound))
            if sound[1]:
                out[slice(*sound)] = native.attention8(qkv, sound[0], last=sound[1])
        else:
            out = native.attention8(qkv, len(x) - len(read))
        out = out.flatten(1)
    else:
        q, k, v = qkv.split(inner, dim=-1)
        out = attend(q[-len(read):], k, v, attn.heads)
        del q, k, v
    del qkv
    q8, s = native.quantize(out)
    del out
    project(attn.out_proj, q8, s, read, residual=read, gate=gate1, row=row)

    with CastBiasWeightContext(self.norm2, read, offloadable=True) as (weight, _):
        q8, s = native.quantize(read, norm_eps=self.norm2.eps, weight=weight, scale=scale2, shift=shift2, row=row)
    q8, s = native.quantize(project(self.mlp.fc1, q8, s, read, act="swiglu"))
    project(self.mlp.fc2, q8, s, read, residual=read, gate=gate2, row=row)
    return x


def install():
    Block.forward = forward
    model.MiniMaxH3Model._run_blocks = run_blocks
