"""LTX-2.5's transformer block with the video stream on the fused kernels; the short audio stream keeps the engine's own layers.

The formulas are those of comfy.ldm.lightricks.av_model.BasicAVTransformerBlock.  What changes is how often the video tokens are read and written: the
norm, the per-frame modulation, the rotation and the int8 rounding happen in one pass whose result serves q, k, v and the head gates, and the
matrix product that ends a sub-block adds its gated result to the stream itself.
"""
import comfy.model_management
import torch
from comfy.model_patcher import ModelPatcher
from comfy.model_prefetch import pause_malloc_graph
from comfy.ldm.common_dit import rms_norm
from comfy.ldm.lightricks import av_model
from comfy.ldm.lightricks.model import apply_rotary_emb
from comfy.ops import CastBiasWeightContext

from . import native
from .weights import project, rotated_int8

Block = av_model.BasicAVTransformerBlock
_before = Block.forward
EPS = 1e-6  # of the modulated norms


def modulation(table, timestep):
    """[values, frames, width] from a block's table and the per-frame timestep embedding."""
    frames = timestep.data[0]
    return (table[:, None].to(frames) + frames.view(frames.shape[0], table.shape[0], -1).transpose(0, 1)).contiguous()


def frame_of(timestep, tokens, device):
    return torch.arange(tokens, device=device, dtype=torch.int32) // timestep.patches_per_frame if timestep.num_frames > 1 else None


class Rotary:
    """Cosine and sine per token pair as one small table per axis.  The engine hands over a 2x2 matrix per token and pair; most rows repeat."""

    def __init__(self, matrix):  # [1, tokens, heads, pairs, 2, 2]
        turn = torch.stack([matrix[0, ..., 0, 0], matrix[0, ..., 1, 0]], -1).float().flatten(1, 2)  # [tokens, width / 2, 2]
        width = turn.shape[1]
        self.head, self.skip = matrix.shape[3] * 2, width % 3
        still = turn.new_tensor([1.0, 0.0])
        for axes, skip in ((3, self.skip), (1, 0)):
            pairs = [torch.arange(skip + a, width, axes, device=turn.device) for a in range(axes)]
            if skip and not (turn[:, :skip] == still).all():
                continue
            self.tables, self.positions, self.skip = [], [], skip
            for own in pairs:
                part = turn[:, own].flatten(1)
                key = part.double() @ torch.rand(part.shape[1], dtype=torch.float64, device=turn.device, generator=torch.Generator(turn.device).manual_seed(0))
                _, index = torch.unique(key, return_inverse=True)
                first = torch.full((int(index.max()) + 1,), turn.shape[0], device=turn.device).scatter_reduce_(0, index, torch.arange(turn.shape[0], device=turn.device), "amin")
                if axes > 1 and not torch.equal(part[first][index], part):
                    break
                table = turn.new_zeros(first.shape[0], width, 2)
                table[:, own] = turn[first][:, own]
                self.tables.append(table)
                self.positions.append(index.int())
            else:
                if axes == 1 and not torch.equal(self.tables[0][index], turn):  # two rows shared a key: keep them all
                    self.tables, self.positions = [turn.contiguous()], [torch.arange(turn.shape[0], device=turn.device, dtype=torch.int32)]
                if len(self.tables) == 1 or all(t.shape[0] < turn.shape[0] for t in self.tables):
                    return

    @classmethod
    def of(cls, pe):
        matrix = pe[0]
        if not hasattr(matrix, "_speed_rotary"):
            matrix._speed_rotary = cls(matrix)
        return matrix._speed_rotary

    def apply(self, x, norm, gain=1.0):
        with CastBiasWeightContext(norm, x, offloadable=True) as (weight, _):
            return native.norm_rope(x, weight, norm.eps, self.head, self.tables, self.positions, self.skip, gain)


def heads(attn):
    with CastBiasWeightContext(attn.to_gate_logits, dtype=torch.bfloat16, device=attn_device(attn), offloadable=True) as (weight, bias):
        return weight, bias


def attn_device(attn):
    return comfy.model_management.get_torch_device()


def attend(q, k, v, count, scale=native.UNIT):
    """[tokens, count * dim] -> the same, through the engine's attention entry.  The queries carry native.fold(dim), or the scale is None."""
    split = lambda t: t.view(1, t.shape[0], count, -1).transpose(1, 2)
    return av_model.comfy.ops.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale)[0].transpose(0, 1).reshape(q.shape[0], -1)


def close(attn, out, gates, stream, gate, row):
    """stream += gate[frame] * to_out(out * head gates)"""
    q, s = native.quantize(out, gates=gates)
    project(attn.to_out[0], q, s, stream, residual=stream, gate=gate, row=row)


def fits(block, x, v_timestep, v_cross_scale_shift_timestep, v_cross_gate_timestep, attention_mask, self_attention_mask, options, v_pe, v_cross_pe):
    vx, ax = x
    if not hasattr(block, "_speed_fits"):
        layers = [block.ff.net[0].proj, block.ff.net[2], block.video_to_audio_attn.to_k, block.video_to_audio_attn.to_v]
        for attn in (block.attn1, block.attn2, block.audio_to_video_attn):
            layers += [attn.to_q, attn.to_out[0]]
        layers += [block.attn1.to_k, block.attn1.to_v]
        block._speed_fits = (block.cross_attention_adaln and all(rotated_int8(layer) for layer in layers)
                             and all(a.to_gate_logits is not None and a.heads == 32 for a in (block.attn1, block.attn2, block.audio_to_video_attn, block.video_to_audio_attn)))
    return (block._speed_fits and vx.is_cuda and vx.dtype == torch.bfloat16 and vx.shape[0] == 1 and ax.numel() > 0 and attention_mask is None and self_attention_mask is None
            and v_pe[1] and v_cross_pe[1] and all(isinstance(t, av_model.CompressedTimestep) for t in (v_timestep, v_cross_scale_shift_timestep, v_cross_gate_timestep))
            and not torch.is_grad_enabled() and not options.get("stg_skip_self_attn") and all(options.get(k, True) for k in ("run_vx", "run_ax", "a2v_cross_attn", "v2a_cross_attn")))


def forward(self, x, v_context=None, a_context=None, attention_mask=None, v_timestep=None, a_timestep=None, v_pe=None, a_pe=None, v_cross_pe=None, a_cross_pe=None,
            v_cross_scale_shift_timestep=None, a_cross_scale_shift_timestep=None, v_cross_gate_timestep=None, a_cross_gate_timestep=None, transformer_options=None,
            self_attention_mask=None, v_prompt_timestep=None, a_prompt_timestep=None):
    options = transformer_options
    if not fits(self, x, v_timestep, v_cross_scale_shift_timestep, v_cross_gate_timestep, attention_mask, self_attention_mask, options, v_pe, v_cross_pe):
        return _before(self, x, v_context, a_context, attention_mask, v_timestep, a_timestep, v_pe, a_pe, v_cross_pe, a_cross_pe, v_cross_scale_shift_timestep, a_cross_scale_shift_timestep,
                       v_cross_gate_timestep, a_cross_gate_timestep, transformer_options, self_attention_mask, v_prompt_timestep, a_prompt_timestep)
    ax = x[1]
    stream = x[0][0].contiguous()  # [tokens, 4096]; the engine's block also updates it in place
    row = frame_of(v_timestep, stream.shape[0], stream.device)
    turn, cross_turn = Rotary.of(v_pe), Rotary.of(v_cross_pe)
    shift1, scale1, gate1, shift3, scale3, gate3, shift2, scale2, gate2 = modulation(self.scale_shift_table, v_timestep)

    # video: self-attention
    attn = self.attn1
    q8, s, gates = native.quantize(stream, norm_eps=EPS, scale=scale1, shift=shift1, row=row, heads=heads(attn))
    q, k, v = (project(layer, q8, s, stream) for layer in (attn.to_q, attn.to_k, attn.to_v))
    del q8, s
    out = attend(turn.apply(q, attn.q_norm, native.fold(attn.dim_head)), turn.apply(k, attn.k_norm), v, attn.heads)
    del q, k, v
    close(attn, out, gates, stream, gate1, row)
    # video: text
    attn = self.attn2
    q8, s, gates = native.quantize(stream, norm_eps=EPS, scale=scale2, shift=shift2, row=row, heads=heads(attn))
    q = project(attn.to_q, q8, s, stream)
    shift, scale = (self.prompt_scale_shift_table[None, None].to(device=stream.device, dtype=stream.dtype) + v_prompt_timestep.reshape(1, v_prompt_timestep.shape[1], 2, -1)).unbind(dim=2)
    words = v_context * (1 + scale) + shift
    with CastBiasWeightContext(attn.q_norm, q, offloadable=True) as (weight, _):
        native.norm_rope(q, weight, attn.q_norm.eps, attn.dim_head, gain=native.fold(attn.dim_head))
    out = attend(q, attn.k_norm(attn.to_k(words))[0], attn.to_v(words)[0], attn.heads)
    del q8, s, q
    close(attn, out, gates, stream, gate2, row)

    # audio: self-attention and text, by the engine's layers
    ashift, ascale = self.get_ada_values(self.audio_scale_shift_table, 1, a_timestep, slice(0, 2))
    out = self.audio_attn1(rms_norm(ax) * (1 + ascale) + ashift, pe=a_pe, transformer_options=options)
    ax.addcmul_(out, self.get_ada_values(self.audio_scale_shift_table, 1, a_timestep, slice(2, 3))[0])
    ax.add_(self._apply_text_cross_attention(ax, a_context, self.audio_attn2, self.audio_scale_shift_table, self.audio_prompt_scale_shift_table, a_timestep, a_prompt_timestep, None, options))

    # audio -> video and video -> audio, both from the streams as they are now
    normed = rms_norm(ax)
    a_scale1, a_shift1, a_scale2, a_shift2 = self.get_ada_values(self.scale_shift_table_a2v_ca_audio[:4, :], 1, a_cross_scale_shift_timestep)[:4]
    v_scale1, v_shift1, v_scale2, v_shift2 = modulation(self.scale_shift_table_a2v_ca_video[:4, :], v_cross_scale_shift_timestep)
    cross_row = frame_of(v_cross_scale_shift_timestep, stream.shape[0], stream.device)
    attn = self.audio_to_video_attn
    q8, s, gates = native.quantize(stream, norm_eps=EPS, scale=v_scale1, shift=v_shift1, row=cross_row, heads=heads(attn))
    q = cross_turn.apply(project(attn.to_q, q8, s, stream), attn.q_norm, native.fold(attn.dim_head))
    sound = normed * (1 + a_scale1) + a_shift1
    out = attend(q, apply_rotary_emb(attn.k_norm(attn.to_k(sound)), a_cross_pe)[0], attn.to_v(sound)[0], attn.heads)
    close(attn, out, gates, stream, modulation(self.scale_shift_table_a2v_ca_video[4:, :], v_cross_gate_timestep)[0], frame_of(v_cross_gate_timestep, stream.shape[0], stream.device))
    attn = self.video_to_audio_attn
    q8, s = native.quantize(stream, norm_eps=EPS, scale=v_scale2, shift=v_shift2, row=cross_row)
    k, v = cross_turn.apply(project(attn.to_k, q8, s, stream), attn.k_norm), project(attn.to_v, q8, s, stream)
    sound = normed * (1 + a_scale2) + a_shift2
    out = attend(apply_rotary_emb(attn.q_norm(attn.to_q(sound)), a_cross_pe)[0], k, v, attn.heads, None).view(1, ax.shape[1], attn.heads, -1)
    out = attn.to_out((out * (2.0 * torch.sigmoid(attn.to_gate_logits(sound))).unsqueeze(-1)).flatten(2))
    ax.addcmul_(out, self.get_ada_values(self.scale_shift_table_a2v_ca_audio[4:, :], 1, a_cross_gate_timestep)[0])
    del q8, s, q, k, v, out, gates

    # feed-forward
    q8, s = native.quantize(stream, norm_eps=EPS, scale=scale3, shift=shift3, row=row)
    q8, s = native.quantize(project(self.ff.net[0].proj, q8, s, stream, act="gelu_tanh"))
    project(self.ff.net[2], q8, s, stream, residual=stream, gate=gate3, row=row)
    ashift, ascale = self.get_ada_values(self.audio_scale_shift_table, 1, a_timestep, slice(3, 5))
    ax.addcmul_(self.audio_ff(rms_norm(ax) * (1 + ascale) + ashift), self.get_ada_values(self.audio_scale_shift_table, 1, a_timestep, slice(5, 6))[0])
    return stream[None], ax


_rotations, _cleanup = av_model.LTXAVModel._prepare_positional_embeddings, ModelPatcher.cleanup


def rotations(self, coords, frame_rate, dtype):
    """The rotation of every token.  It is the same in all steps of a pass, so the first step's serves the others; it lives outside the memory plan of one step."""
    with pause_malloc_graph():
        kept = self.__dict__.get("_speed_rotations")
        if kept is None or kept[1:3] != (frame_rate, dtype) or not all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(kept[0], coords)):
            own = [c.clone() for c in coords]  # the engine scales the given ones in place
            kept = self._speed_rotations = None  # room for the new ones
            made = _rotations(self, coords, frame_rate, dtype)
            for pe in made[0]:
                if pe[1]:  # the layout that this file's block takes
                    Rotary.of(pe)
            self._speed_rotations = kept = (own, frame_rate, dtype, made)
        return kept[3]


def cleanup(self):
    _cleanup(self)
    getattr(self.model, "diffusion_model", self).__dict__.pop("_speed_rotations", None)


def install():
    Block.forward = forward
    av_model.LTXAVModel._prepare_positional_embeddings = rotations
    ModelPatcher.cleanup = cleanup
