"""The GPU kernels in kernels.so.  They run on the current CUDA stream, take raw pointers and return a CUDA error number, 0 when all is well."""
import ctypes
import pathlib

import torch

_P, _I, _L, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_float
_lib = ctypes.CDLL(str(pathlib.Path(__file__).with_name("kernels.so")))
LOG2_E = 1.4426950408889634
UNIT = 1 / LOG2_E  # the attention's scale for queries that carry fold(dim): the softmax's weights are then plain powers of two of q k


class _Turned(ctypes.Structure):
    _fields_ = [("weight", _P), ("tab", _P * 3), ("pos", _P * 3), ("width", _I), ("lead", _I), ("eps", _F), ("gain", _F)]


class _Attention(ctypes.Structure):
    _fields_ = [(n, _P) for n in "qkvo"] + [(n, _I) for n in ("rows_q", "rows_k", "heads")] + [(n, _L) for n in ("step_q", "step_k", "step_v", "step_o", "step_head")] + [("scale_log2", _F), ("sums", _P), ("turn", _Turned), ("rows", _P), ("tiles", _I), ("step_head_o", _L), ("asks", _P), ("whose", _P)]


class _Packed(ctypes.Structure):
    _fields_ = [(n, _P) for n in ("q", "kv", "scale_q", "scale_kv")]


class _Attention8(ctypes.Structure):
    _fields_ = [("of", _Packed), ("o", _P), ("rows_q", _I), ("rows_k", _I), ("heads", _I), ("step_head", _L), ("mean", _Packed), ("list", _P), ("open", _P), ("near", _I), ("far", _I)]


class _Plan(ctypes.Structure):
    _fields_ = [("of", _Packed)] + [(n, _P) for n in ("keys", "values", "queries")] + [("mean", _Packed)] + [(n, _P) for n in ("worth", "list", "open")] + [(n, _I) for n in ("tokens", "heads", "chunks", "tiles", "near", "far", "all_from", "all_to")]


class _Quant(ctypes.Structure):
    _fields_ = [(n, _P) for n in ("x", "weight", "scale", "shift", "heads", "head_bias", "row", "gates", "q", "s")] + [("n", _L), ("width", _I), ("act", _I), ("head", _I), ("eps", _F), ("half", _I), ("source", _P), ("share", _P), ("places", _I)]


class _Product(ctypes.Structure):
    _fields_ = [(n, _P) for n in ("a", "w", "scale_a", "scale_w", "bias", "gate", "residual", "row", "out")] + [("m", _L), ("n", _I), ("k", _I), ("step_w", _I), ("chunk", _I), ("act", _I), ("half", _I)]
    _fields_ += [("turn", _P), ("norm", _P * 2), ("eps", _F), ("head", _I), ("weave", _I), ("gain", _F), ("sums", _P), ("to", _Packed)]


class _Before(ctypes.Structure):
    _fields_ = [(n, _P) for n in "x context q k v wc bc wq bq modulation q_norm k_norm rope_t rope_h rope_w".split()] + [(n, _I) for n in ("first", "height", "width", "ring")]


class _After(ctypes.Structure):
    _fields_ = [(n, _P) for n in "x out wp bp w_gate w_up w_down modulation".split()] + [("tokens", _L)]


class _Norm(ctypes.Structure):
    _fields_ = [(n, _P) for n in ("x", "weight", "o")] + [("n", _L), ("width", _I), ("kind", _I), ("eps", _F)]


class _Rope(ctypes.Structure):
    _fields_ = [("x", _P), ("o", _P), ("n", _L), ("turn", _Turned), ("head", _I)]


class _Ready(ctypes.Structure):
    _fields_ = [(n, _P) for n in ("x", "by", "q", "s")] + [("n", _I), ("k", _I), ("eps", _F)]


class _Wide(ctypes.Structure):
    _fields_ = [("a", _P), ("scale_a", _P)] + [(n, _P * 2) for n in ("w", "scale", "whole")] + [("out", _P)] + [(n, _I) for n in ("m", "n", "k", "swiglu", "add")]


def call(name, *args):
    error = getattr(_lib, name)(*args, _P(torch.cuda.current_stream().cuda_stream))
    if error:
        raise RuntimeError(f"{name}: CUDA error {error}")


def read(fd, offset, size, to, stream):
    """Queues a piece of a file for the GPU, on a stream given by its handle; work queued on it afterwards finds the data."""
    error = _lib.vb_read(fd, ctypes.c_size_t(offset), ctypes.c_size_t(size), _P(to), _P(stream))
    if error:
        raise RuntimeError(f"vb_read: CUDA error {error}")


def upload(to, source):
    """to.copy_(source) for a contiguous tensor in ordinary memory, without waiting for the GPU."""
    call("vb_upload", _P(to.data_ptr()), _P(source.data_ptr()), ctypes.c_size_t(source.nbytes))


def ptr(t):
    return None if t is None else t.data_ptr()


def fold(dim):
    """What heads of this size multiply q k with, as an exponent of two.  In the queries it costs nothing; a dense attention called with scale=UNIT is 3 % faster."""
    return dim ** -0.5 * LOG2_E


def turned(width, weight, eps, tables=(), positions=(), lead=0, gain=1.0):
    """What the kernels need to know of gain times the RMS norm over a whole row, and the split-half rotary embedding: tables [entries, width / 2, 2]
    of cosines and sines, one or three that take turns pair by pair, starting with table `lead`, and the entry of each row in them."""
    pad = lambda ts: (_P * 3)(*([ptr(t) for t in ts] + [None] * (3 - len(ts))))
    return _Turned(ptr(weight), pad(tables), pad(positions), width, lead, eps, gain)


def attention(q, k, v, scale=None, sums=None, turn=None):
    """Dense attention over [tokens, heads, 128] bf16 tensors (any row stride, one head stride).

    With the sums that product() made for q, and turned(...), the queries are normalised and rotated on the way in."""
    n, heads, dim = q.shape
    out = torch.empty(n, heads, dim, dtype=q.dtype, device=q.device)
    call("vb_att", ctypes.byref(_Attention(ptr(q), ptr(k), ptr(v), ptr(out), n, k.shape[0], heads, q.stride(0), k.stride(0), v.stride(0), out.stride(0), dim,
                                              (dim ** -0.5 if scale is None else scale) * LOG2_E, ptr(sums), turn or _Turned(), None, 0, dim)))
    return out


ASK = 128  # queries at a time


def attention_in_tiles(heads, rows, asks=None, whose=None):
    """Dense attention inside each of several tiles: heads [n, H, 3, 64] fp16 holds the queries, with fold(64), the keys and the values; rows [tiles, tokens] int32 says which of the n rows make up
    a tile, and a row may belong to more than one.  Returns [tiles * tokens, H * 64], or only what is asked for: asks [groups * ASK] are rows, and whose [groups] the tiles that they look at."""
    (tiles, tokens), count, step = rows.shape, heads.shape[1], heads.stride(0)
    out = torch.empty(tiles * tokens if asks is None else len(asks), count * 64, dtype=heads.dtype, device=heads.device)
    at = [heads.data_ptr() + i * 64 * heads.element_size() for i in range(3)]
    call("vb_att", ctypes.byref(_Attention(*at, ptr(out), tokens if asks is None else len(asks), tokens, count, step, step, step, count * 64, heads.stride(1), 1.0, None, _Turned(), ptr(rows), tiles, 64,
                                           ptr(asks), ptr(whose))))
    return out


class Packed:
    """Room for queries, keys and values of [tokens, heads, 128] as int8 with their scales, laid out for attention8()."""

    def __init__(self, tokens, heads, device):
        self.tokens, self.heads, chunks = tokens, heads, -(-tokens // 64)
        self.q, self.kv = (torch.empty(size, dtype=torch.int8, device=device) for size in (tokens * heads * 128, chunks * 32 * heads * 512))
        self.scale_q, self.scale_kv = torch.empty(heads * tokens, device=device), torch.empty(heads * chunks * 4, device=device)

    def at(self, first=0):
        """The pointers, with the queries from the first one on."""
        return _Packed(ptr(self.q) + first * self.heads * 128, ptr(self.kv), ptr(self.scale_q) + first * 4, ptr(self.scale_kv))


def attention8(packed, first=0, plan=None, last=None):
    """Attention on what product() has packed, for the queries from `first` on, up to `last`: [queries, heads, 128] fp16.  The queries carry fold(128).
    plan = (mean, list, open): dense without; with it (for all queries, first = 0) each group of 192 looks at the chunks of 64 keys in its list only, and at the means of the others."""
    rows, heads = (packed.tokens if last is None else last) - first, packed.heads
    out = torch.empty(rows, heads, 128, dtype=torch.float16, device=packed.q.device)
    call("vb_att8", ctypes.byref(_Attention8(packed.at(first), ptr(out), rows, packed.tokens, heads, packed.tokens, *((plan[0].at(), ptr(plan[1]), ptr(plan[2]), plan[1].shape[2], plan[2].shape[2]) if plan else ()))))
    return out


def plan(packed, share, always=(0, 0)):
    """What attention8() looks at closely if every group of 192 queries has time for this share of the chunks: the chunks' means, the groups' lists [heads, groups, near], and which means count for them.
    The chunks with the tokens `always` (from, to) are on every list, in addition to the share."""
    heads, chunks, tiles, device = packed.heads, -(-packed.tokens // 64), -(-packed.tokens // 192), packed.q.device
    begin, end = always[0] // 64, -(-always[1] // 64)
    near, far = min(chunks, max(1, round(share * chunks)) + end - begin), -(-chunks // 64)
    half = lambda *size: torch.empty(size, dtype=torch.float16, device=device)
    keys, values, queries, mean = half(heads, chunks, 256), half(heads, chunks, 128), half(heads, tiles * 8, 256), Packed(far * 64, heads, device)
    lists, still = torch.empty(heads, tiles, near, dtype=torch.int16, device=device), torch.empty(heads, tiles, far, dtype=torch.int64, device=device)
    work = _Plan(packed.at(), ptr(keys), ptr(values), ptr(queries), mean.at(), None, ptr(lists), ptr(still), packed.tokens, heads, chunks, tiles, near, far, begin, end)
    call("vb_means", ctypes.byref(work))
    worth = torch.bmm(queries, keys.transpose(1, 2))
    work.worth = ptr(worth)
    call("vb_choose", ctypes.byref(work))
    return mean, lists, still


def quantize_sum(x, source, share):
    """quantize() for the rows y[n] = sum over p of share[p, n] x[source[p, n]]: x fp16, source int32 and share fp32 [places, n], at most 4 places."""
    (places, n), width = source.shape, x.shape[1]
    q, s = torch.empty(n, width, dtype=torch.int8, device=x.device), torch.empty(n, 1, dtype=torch.float32, device=x.device)
    call("vb_quant", ctypes.byref(_Quant(ptr(x), *[None] * 7, ptr(q), ptr(s), n, width, 4, 0, 0.0, x.dtype == torch.float16, ptr(source), ptr(share), places)))
    return q, s


ACT = {None: 1, "gelu_tanh": 2, "swiglu": 3}


def quantize(x, act=None, norm_eps=None, weight=None, scale=None, shift=None, row=None, heads=None, gates=None):
    """[n, K] bf16 or fp16 -> rotated int8 [n, K] and its scale [n, 1].

    With norm_eps the row is normalised first: y = rms_norm(x) * weight * (1 + scale[row]) + shift[row]; without it, but with a scale, y = x * (1 + scale[row]) + shift[row].  heads = (weight [32, K], bias) then also returns
    the 32 gates 2 sigmoid(y @ weight.T + bias) as [n, 32]; given back as gates, each multiplies its head's part of x.
    """
    (n, width), x = x.shape, x.contiguous()
    width //= 2 if act == "swiglu" else 1
    q, s = torch.empty(n, width, dtype=torch.int8, device=x.device), torch.empty(n, 1, dtype=torch.float32, device=x.device)
    head, head_bias = None, None
    if heads is not None:
        head, head_bias = heads[0].contiguous(), heads[1]
        gates = torch.empty(n, 32, dtype=torch.float32, device=x.device)
    call("vb_quant", ctypes.byref(_Quant(ptr(x), ptr(weight), ptr(scale), ptr(shift), ptr(head), ptr(head_bias), ptr(row), ptr(gates), ptr(q), ptr(s), n, width,
                                         ACT[act] if norm_eps is None and scale is None else 0, 0 if gates is None else width // gates.shape[1], -1.0 if norm_eps is None else norm_eps, x.dtype == torch.float16)))
    return (q, s) if heads is None else (q, s, gates)


KIND = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


def rms_norm(x, weight=None, eps=1e-6):
    """x / sqrt(mean(x^2) + eps) * weight over the last dimension, or None for tensors that the kernel does not take."""
    width = x.shape[-1]
    if not x.is_cuda or x.dtype not in KIND or width % 8:
        return None
    x = x.contiguous()
    if x.data_ptr() % 16 or weight is not None and (not weight.is_cuda or weight.dtype != x.dtype or weight.shape != (width,) or not weight.is_contiguous() or weight.data_ptr() % 16):
        return None
    out = torch.empty_like(x)
    call("vb_rms_norm", ctypes.byref(_Norm(ptr(x), ptr(weight), ptr(out), x.numel() // width, width, KIND[x.dtype], eps)))
    return out


def norm_rope(x, head, turn):
    """turned(...) in place on [n, K] bf16 with heads of that size"""
    call("vb_norm_rope", ctypes.byref(_Rope(ptr(x), ptr(x), x.shape[0], turn, head)))
    return x


def product(q, s, weight, weight_scale, bias=None, gate=None, row=None, residual=None, act=None, heads=None, dtype=torch.bfloat16, sums=None, packed=False, out=None):
    """int8 q @ weight.T with its scales and bias, as bf16 or fp16, optionally through "gelu_tanh" or "swiglu" (which halves the width).

    heads = (size 128 or 64, woven, norm weight of q, of k, eps, cosines and sines [n, 2 P], gain of q) says that the result is q, k and v in heads of that size, one after the
    other or, woven, taking turns head by head, and has q and k normalised per head (weights may be None) and their pairs (i, i + P), P = 3/8 size, rotated.  packed: the result is a Packed, for heads of 128 that are not woven.

    With a residual: residual + gate[row] * product, written over the residual.  out: where the result goes, [n, width], without gaps.  sums [n, width / 128] receives the sums of the squares of 128 columns each.
    """
    width = weight.shape[0] // (2 if act == "swiglu" else 1)
    if out is None:
        out = Packed(q.shape[0], width // 384, q.device) if packed else torch.empty(q.shape[0], width, dtype=dtype, device=q.device) if residual is None else residual
    call("vb_gemm8", ctypes.byref(_Product(ptr(q), ptr(weight), ptr(s), ptr(weight_scale), ptr(bias), ptr(gate), ptr(residual), ptr(row), None if packed else ptr(out), q.shape[0], weight.shape[0], q.shape[1],
                                           int(weight_scale.numel() > 1), 0, 5 if packed else 4 if heads else 0 if act is None else ACT[act], (dtype if packed else out.dtype) == torch.float16,
                                           *((ptr(heads[5]), (_P * 2)(ptr(heads[2]), ptr(heads[3])), heads[4], heads[0], heads[1], heads[6]) if heads else ()), sums=ptr(sums), to=out.at() if packed else _Packed())))
    return out


def neighbours(q, k, v, out, size, heads, frames, window, ring=0, q_ring=0, scale=1.0, wide=0):
    """3D neighbourhood attention with heads of 64 for the queries of some frames; windows shift inwards at the edges.  With a ring, k and v hold only that
    many frames (frame t at t % ring); with q_ring so does q.  wide: elements from one token to the next in q, k and v, where they are not packed."""
    call("vb_na", *(_P(ptr(t)) for t in (q, k, v, out)), *size, heads, *frames, ring or size[0], *window, _F(scale * LOG2_E), q_ring, wide)


def decoder_before(tokens, **fields):
    call("vb_pre", ctypes.byref(_Before(**fields)), _L(tokens))


def decoder_after(tokens, **fields):
    call("vb_post", ctypes.byref(_After(**fields)), _L(tokens))


class _Turn(ctypes.Structure):
    _fields_ = [(n, _P) for n in ("qkv", "q_norm", "k_norm", "rope_t", "rope_h", "rope_w")] + [("first", _L), ("height", _I), ("width", _I), ("heads", _I)]


def turn(qkv, q_norm, k_norm, rope, first, height, width):
    """Rows of queries, keys and values in heads of 64, bf16, from token first of the clip on: norms and turns the queries and keys of each head in place."""
    call("vb_turn", ctypes.byref(_Turn(ptr(qkv), ptr(q_norm), ptr(k_norm), *map(ptr, rope), first, height, width, qkv.shape[1] // 192)), _L(qkv.shape[0]))


def gate(g, u):
    """silu(g) * u in place of g, both packed bf16."""
    call("vb_gate", _P(ptr(g)), _P(ptr(u)), _L(g.numel()))
    return g


class _Snake(ctypes.Structure):
    _fields_ = [(n, _P) for n in "x out alpha beta up down".split()] + [(n, _I) for n in "rows channels length log".split()] + [("eps", _F)]


def snake(x, alpha, beta, up, down, log, eps):
    """[clips, channels, length] fp32, each channel at twice its rate (12-tap filters) through x + sin(alpha x)^2 / (beta + eps); log: alpha and beta are logarithms."""
    out = torch.empty_like(x)
    call("vb_snake", ctypes.byref(_Snake(*map(ptr, (x, out, alpha, beta, up, down)), x.shape[0] * x.shape[1], *x.shape[1:], log, eps)))
    return out


def ready(x, by=None, norm_eps=None):
    """Rows [n, k] of fp32, after an RMS norm or not, times the bf16 vector `by`: as fp16 [n, k] and a factor for each row [n], for product4()."""
    q, s = torch.empty(x.shape, dtype=torch.float16, device=x.device), torch.empty(len(x), device=x.device)
    call("vb_ready", ctypes.byref(_Ready(ptr(x), ptr(by), ptr(q), ptr(s), *x.shape, -1.0 if norm_eps is None else norm_eps)))
    return q, s


def product4(q, s, weights, add_to=None):
    """What ready() made times NVFP4 weights, in fp32; of two weights silu(first) * second.  weights: (values [n, k / 2], their scales, the matrix' scale on the GPU) of each."""
    n, parts = weights[0][0].shape[0], [(_P * 2)(*(ptr(w[i]) for w in weights)) for i in range(3)]
    out = torch.empty(len(q), n, device=q.device) if add_to is None else add_to
    call("vb_wide", ctypes.byref(_Wide(ptr(q), ptr(s), *parts, ptr(out), len(q), n, q.shape[1], len(weights) == 2, add_to is not None)))
    return out
