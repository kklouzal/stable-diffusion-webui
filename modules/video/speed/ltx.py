"""LTX-2.5's transformer block on the fused kernels.

The formulas are those of comfy.ldm.lightricks.av_model.BasicAVTransformerBlock.  What changes is how often the tokens are read and written: the
norm, the per-frame modulation, the rotation and the int8 rounding happen in one pass whose result serves q, k, v and the head gates, and the
matrix product that ends a sub-block adds its gated result to the stream itself.
"""
import comfy.model_management
import torch
from comfy.model_patcher import ModelPatcher
from comfy.model_prefetch import pause_malloc_graph
from comfy.ldm.lightricks import av_model
from comfy.ops import CastBiasWeightContext

from . import native
from .weights import project, rotated_int8

Block = av_model.BasicAVTransformerBlock
_before = Block.forward
EPS = 1e-6  # of the modulated norms


def modulation(table, timestep):
    """[values, rows, width] from a block's table and the timestep embedding, which has a row per frame, per token or for all"""
    rows = timestep.data[0]
    return (table[:, None].to(rows) + rows.view(rows.shape[0], table.shape[0], -1).transpose(0, 1)).contiguous()


def row_of(timestep, stream):
    """Which of those rows belongs to each token; None: the first one to all"""
    rows, tokens = timestep.data.shape[1], stream.shape[0]
    return torch.arange(tokens, device=stream.device, dtype=torch.int32) // getattr(timestep, "patches_per_frame", 1) if rows > 1 else None


class Rotary:
    """Cosine and sine per token pair as one small table per axis.  The engine hands over a 2x2 matrix per token and pair; most rows repeat."""

    def __init__(self, matrix):  # [1, tokens, heads, pairs, 2, 2]
        turn = torch.stack([matrix[0, ..., 0, 0], matrix[0, ..., 1, 0]], -1).flatten(1, 2)  # [tokens, width / 2, 2]
        width, still = turn.shape[1], turn.new_tensor([1.0, 0.0])
        for axes, skip in ((3, width % 3), (1, 0)):  # three axes take turns, behind the pairs that are left over and do not turn
            if skip and not (turn[:, :skip] == still).all():
                continue
            self.tables, self.positions, self.lead = [], [], -skip % 3
            for axis in range(axes):
                own = torch.arange(skip + axis, width, axes, device=turn.device)
                part = turn[:, own].flatten(1)
                key = part.double() @ torch.rand(part.shape[1], dtype=torch.float64, device=turn.device, generator=torch.Generator(turn.device).manual_seed(0))
                _, index = torch.unique(key, return_inverse=True)
                first = torch.full((int(index.max()) + 1,), turn.shape[0], device=turn.device).scatter_reduce_(0, index, torch.arange(turn.shape[0], device=turn.device), "amin")
                if axes > 1 and not torch.equal(part[first][index], part):
                    break
                table = still.repeat(first.shape[0], width, 1)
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


def heads(attn):
    """A context with the weight and bias behind the head gates.  When it ends, the engine may give their memory away, so what reads them has to be launched inside."""
    return CastBiasWeightContext(attn.to_gate_logits, dtype=torch.bfloat16, device=comfy.model_management.get_torch_device(), offloadable=True)


def turned(x, norm, turn, gain=1.0):
    """gain times the norm over all heads, and the rotation if there is one.  The result points to the norm's weight, which is small enough for the engine to keep it in place."""
    with CastBiasWeightContext(norm, x, offloadable=True) as (weight, _):
        return native.turned(x.shape[1], weight, norm.eps, *(turn.tables, turn.positions, turn.lead) if turn else (), gain=gain)


def attend(q, k, v, count):
    """[tokens, count * dim] -> the same, through the engine's attention entry.  The queries carry native.fold(dim)."""
    split = lambda t: t.view(1, t.shape[0], count, -1).transpose(1, 2)
    return av_model.comfy.ops.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=None, dropout_p=0.0, is_causal=False, scale=native.UNIT)[0].transpose(0, 1).reshape(q.shape[0], -1)


def attend_raw(attn, q, k, v, sums, turn, its_turn):
    """The same for queries and keys as the matrix products made them.  With their sums the attention norms and turns the queries itself."""
    dim = attn.dim_head
    how = turned(q, attn.q_norm, turn, native.fold(dim))
    native.norm_rope(k, dim, turned(k, attn.k_norm, its_turn))
    if sums is None:
        return attend(native.norm_rope(q, dim, how), k, v, attn.heads)
    return native.attention(*(t.view(t.shape[0], -1, dim) for t in (q, k, v)), native.UNIT, sums, how).flatten(1)


def attention(attn, stream, how, gate, row, turn=None, other=None, its=None, its_turn=None):
    """stream += gate[row] * attention from the stream, modulated as how says, to the other tokens, modulated as its says, or to itself"""
    with heads(attn) as weights:
        q8, s, gates = native.quantize(stream, **how, heads=weights)
    sums = torch.empty(stream.shape[0], attn.heads, device=stream.device) if attn.dim_head == 128 else None  # the own attention norms and turns its queries itself
    q = project(attn.to_q, q8, s, stream, sums=sums)
    if other is not None:
        q8, s = native.quantize(other, **its)
    k, v = project(attn.to_k, q8, s, stream), project(attn.to_v, q8, s, stream)
    del q8, s
    out = attend_raw(attn, q, k, v, sums, turn, its_turn if other is not None else turn)
    del q, k, v
    q8, s = native.quantize(out, gates=gates)
    project(attn.to_out[0], q8, s, stream, residual=stream, gate=gate, row=row)


def fits(block, x, contexts, timesteps, pes, masks, options):
    if not hasattr(block, "_speed_fits"):
        attns = [block.attn1, block.attn2, block.audio_attn1, block.audio_attn2, block.audio_to_video_attn, block.video_to_audio_attn]
        layers = [layer for ff in (block.ff, block.audio_ff) for layer in (ff.net[0].proj, ff.net[2])] + [layer for attn in attns for layer in (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0])]
        block._speed_fits = block.cross_attention_adaln and all(rotated_int8(layer) for layer in layers) and all(attn.to_gate_logits is not None and attn.heads == 32 for attn in attns)
    tensors = (*x, *contexts)
    return (block._speed_fits and all(t is not None and t.is_cuda and t.dtype == torch.bfloat16 and t.shape[0] == 1 and t.numel() for t in tensors) and all(mask is None for mask in masks)
            and all(pe[1] and pe[0].dtype == torch.bfloat16 for pe in pes) and all(isinstance(t, av_model.CompressedTimestep) for t in timesteps[:3]) and all(t.shape[1] in (1, x[1].shape[1]) for t in timesteps[3:])
            and not torch.is_grad_enabled() and not options.get("stg_skip_self_attn") and all(options.get(k, True) for k in ("run_vx", "run_ax", "a2v_cross_attn", "v2a_cross_attn")))


def forward(self, x, v_context=None, a_context=None, attention_mask=None, v_timestep=None, a_timestep=None, v_pe=None, a_pe=None, v_cross_pe=None, a_cross_pe=None,
            v_cross_scale_shift_timestep=None, a_cross_scale_shift_timestep=None, v_cross_gate_timestep=None, a_cross_gate_timestep=None, transformer_options=None,
            self_attention_mask=None, v_prompt_timestep=None, a_prompt_timestep=None):
    if not fits(self, x, (v_context, a_context), (v_timestep, v_cross_scale_shift_timestep, v_cross_gate_timestep, a_timestep, a_cross_scale_shift_timestep, a_cross_gate_timestep),
                (v_pe, a_pe, v_cross_pe, a_cross_pe), (attention_mask, self_attention_mask), transformer_options):
        return _before(self, x, v_context, a_context, attention_mask, v_timestep, a_timestep, v_pe, a_pe, v_cross_pe, a_cross_pe, v_cross_scale_shift_timestep, a_cross_scale_shift_timestep,
                       v_cross_gate_timestep, a_cross_gate_timestep, transformer_options, self_attention_mask, v_prompt_timestep, a_prompt_timestep)
    video, audio = streams = [t[0].contiguous() for t in x]  # [tokens, width]; the engine's block also updates them in place
    how = lambda scale, shift, row: {"norm_eps": EPS, "scale": scale, "shift": shift, "row": row}

    # each stream by itself, and with the text
    forwards = []
    for stream, table, timestep, pe, attn1, attn2, ff, words, its_table, its_timestep in (
            (video, self.scale_shift_table, v_timestep, v_pe, self.attn1, self.attn2, self.ff, v_context, self.prompt_scale_shift_table, v_prompt_timestep),
            (audio, self.audio_scale_shift_table, a_timestep, a_pe, self.audio_attn1, self.audio_attn2, self.audio_ff, a_context, self.audio_prompt_scale_shift_table, a_prompt_timestep)):
        row = row_of(timestep, stream)
        shift1, scale1, gate1, shift3, scale3, gate3, shift2, scale2, gate2 = modulation(table, timestep)
        attention(attn1, stream, how(scale1, shift1, row), gate1, row, Rotary.of(pe))
        shift, scale = modulation(its_table, its_timestep)
        attention(attn2, stream, how(scale2, shift2, row), gate2, row, other=words[0], its={"scale": scale, "shift": shift})
        forwards.append((stream, ff, how(scale3, shift3, row), gate3, row))

    # sound to picture, then picture to sound
    v_row, a_row, v_turn, a_turn = row_of(v_cross_scale_shift_timestep, video), row_of(a_cross_scale_shift_timestep, audio), Rotary.of(v_cross_pe), Rotary.of(a_cross_pe)
    v_scale1, v_shift1, v_scale2, v_shift2 = modulation(self.scale_shift_table_a2v_ca_video[:4], v_cross_scale_shift_timestep)
    a_scale1, a_shift1, a_scale2, a_shift2 = modulation(self.scale_shift_table_a2v_ca_audio[:4], a_cross_scale_shift_timestep)
    v_gate, a_gate = modulation(self.scale_shift_table_a2v_ca_video[4:], v_cross_gate_timestep)[0], modulation(self.scale_shift_table_a2v_ca_audio[4:], a_cross_gate_timestep)[0]
    attention(self.audio_to_video_attn, video, how(v_scale1, v_shift1, v_row), v_gate, row_of(v_cross_gate_timestep, video), v_turn, audio, how(a_scale1, a_shift1, a_row), a_turn)
    attention(self.video_to_audio_attn, audio, how(a_scale2, a_shift2, a_row), a_gate, row_of(a_cross_gate_timestep, audio), a_turn, video, how(v_scale2, v_shift2, v_row), v_turn)

    for stream, ff, how3, gate, row in forwards:
        q8, s = native.quantize(stream, **how3)
        q8, s = native.quantize(project(ff.net[0].proj, q8, s, stream, act="gelu_tanh"))
        project(ff.net[2], q8, s, stream, residual=stream, gate=gate, row=row)
    return tuple(stream[None] for stream in streams)


Model = av_model.LTXAVModel
_rotations, _timesteps, _contexts, _cleanup = Model._prepare_positional_embeddings, Model._prepare_timestep, Model._prepare_context, ModelPatcher.cleanup


def rotations(self, coords, frame_rate, dtype):
    """The rotation of every token.  It is the same in all steps of a pass, so the first step's serves the others; it lives outside the memory plan of one step."""
    with pause_malloc_graph():
        kept = self.__dict__.get("_speed_rotations")
        if kept is None or kept[1:3] != (frame_rate, dtype) or not all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(kept[0], coords)):
            own = [c.clone() for c in coords]  # the engine scales the given ones in place
            kept = self._speed_rotations = None  # room for the new ones
            made = _rotations(self, coords, frame_rate, dtype)
            for pe in (*made[0], *made[1]):
                if pe[1] and pe[0].dtype == torch.bfloat16:  # what this file's block takes
                    Rotary.of(pe)
            self._speed_rotations = kept = (own, frame_rate, dtype, made)
        return kept[3]


def timesteps(self, timestep, batch_size, hidden_dtype, **kwargs):
    """The engine works out what the timestep means to the exchange with the sound for every token, and then keeps one per frame.  Here it is given one per frame."""
    shape = kwargs.get("orig_shape")
    each = shape[3] * shape[4] if shape is not None and len(shape) == 5 and not kwargs.get("has_spatial_mask") and kwargs.get("grid_mask") is None else 1
    if each == 1 or timestep.dim() != 2 or timestep.shape[0] != batch_size or timestep.shape[1] % each:
        return _timesteps(self, timestep, batch_size, hidden_dtype, **kwargs)
    made = _timesteps(self, timestep[:, ::each], batch_size, hidden_dtype, **kwargs | {"orig_shape": [*shape[:3], 1, 1]})
    (video, _, between, *_), (embedded, _), _ = made
    for compressed in (video, embedded, *between[1:3]):
        compressed.patches_per_frame = each
    return made


def contexts(self, *args, **kwargs):
    """The texts for picture and sound are two halves of one tensor's rows; each gets its own rows here instead of in every block."""
    texts, mask = _contexts(self, *args, **kwargs)
    return [text.contiguous() for text in texts], mask


def cleanup(self):
    _cleanup(self)
    getattr(self.model, "diffusion_model", self).__dict__.pop("_speed_rotations", None)


def install():
    Block.forward = forward
    Model._prepare_positional_embeddings = rotations
    Model._prepare_timestep = timesteps
    Model._prepare_context = contexts
    ModelPatcher.cleanup = cleanup
