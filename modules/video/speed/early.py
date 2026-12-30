"""The first four stages of LTX-2.5's video decoder: 16 blocks of neighbourhood attention and SwiGLU, with a pixel shuffle after each stage.

The engine's blocks hold one result after the other in memory: products, their copies into queries, keys and values, a rotation matrix for every token, SiLU,
gate and sum.  Here the products write straight to where their results are used, sums happen inside them, and the rest is two small kernels.
"""
import torch
from comfy.ldm.lightricks.vae import na_diffusion_decoder as engine

from . import native

TOKENS = 1 << 20  # width * tokens of a piece: what the feed-forward layers pass on then mostly stays in the L2 cache
SLAB = 16  # frames that go through an attention layer together


class Clip:
    """Frames in pieces of a gigabyte or so.  New GPU memory takes time, 40 ms per gigabyte; got piece by piece, it comes while the GPU works on what was launched before."""
    PIECE = 32  # frames

    def __init__(self, like, *size):
        self.like, self.size, self.pieces = like, size, []

    def __len__(self):
        return self.size[0]

    def reserve(self, frames):
        while (have := len(self.pieces) * self.PIECE) < min(frames, len(self)):
            self.pieces.append(self.like.new_empty(min(self.PIECE, len(self) - have), *self.size[1:]))

    def slab(self, first, last):
        """Frames of one piece."""
        self.reserve(first + 1)
        return self.pieces[first // self.PIECE][first % self.PIECE:][:last - first]

    def __getitem__(self, frame):
        return self.slab(frame, frame + 1)[0]


def fits(decoder):
    """Blocks as they are shipped, in bf16."""
    return all(b.attn.head_dim == 64 and b.attn.dim % 512 == 0 and max(b.attn.kernel_size) <= 11 and b.mlp.w_up.weight.shape[0] % 8 == 0 for s in decoder.det_stages for b in s) and decoder.conv_in.weight.dtype == torch.bfloat16


def attend(x, block, size, rope, room):
    """x += attention(norm(x)), on [tokens, width], slab by slab; queries, keys and values are kept only for the frames the window still needs."""
    attn, (frames, *plane), width = block.attn, size, x.shape[1]
    tokens, window = plane[0] * plane[1], attn.kernel_size[0]
    ring = min(frames, SLAB + window - 1)
    qkv, out = room[:ring * tokens * 3 * width].view(-1, 3 * width), room[ring * tokens * 3 * width:].view(-1, width)
    q_norm, k_norm = attn.q_norm.weight.float() * (attn.scale * native.LOG2_E), attn.k_norm.weight.float()
    step, ready = max(1, TOKENS // width), 0
    for first in range(0, frames, SLAB):
        last = min(first + SLAB, frames)
        need = min(frames, max(last + window // 2, window)) * tokens
        while ready < need:
            at = ready % len(qkv)
            n = min(step, need - ready, len(qkv) - at)
            part = torch.addmm(attn.qkv.bias, block.norm1(x[ready:ready + n]), attn.qkv.weight.T, out=qkv[at:at + n])
            native.turn(part, q_norm, k_norm, rope, ready, *plane)
            ready += n
        native.neighbours(qkv, qkv[:, width:], qkv[:, 2 * width:], out, size, width // 64, (first, last), attn.kernel_size, ring, ring, native.UNIT, 3 * width)
        done = x[first * tokens:last * tokens]
        for a in range(0, len(done), step):
            part = done[a:a + step]
            part += torch.addmm(attn.proj.bias, out[a:a + len(part)], attn.proj.weight.T)  # the bias goes with the product: added to x alone, it would round x once more


def feed(x, block, g, u):
    """x += SwiGLU(norm(x)); g and u have room for a piece."""
    mlp, step = block.mlp, len(g)
    for a in range(0, len(x), step):
        part = x[a:a + step]
        z, m = block.norm2(part), len(part)
        part.addmm_(native.gate(torch.mm(z, mlp.w_gate.weight.T, out=g[:m]), torch.mm(z, mlp.w_up.weight.T, out=u[:m])), mlp.w_down.weight.T)


def shuffle(x, up, size, into):
    """The stage's upsampling, for as many frames as into has.  Like the engine's, it drops the frame that doubling the first one adds."""
    (frames, height, width), (p1, p2, p3) = size, up.stride
    step = max(1, 65536 // (height * width))
    for a in range(0, frames, step):
        part = up.proj(x[a * height * width:(a + step) * height * width]).view(-1, height, width, up.out_channels, p1, p2, p3)
        for i in range(len(part) * p1):
            to = a * p1 + i - (p1 == 2)
            if 0 <= to < len(into):
                into[to].view(height, p2, width, p3, -1).copy_(part[i // p1, :, :, :, i % p1].permute(0, 3, 1, 4, 2))


def stages(decoder, z):
    """A whole clip's latent -> what the last stage starts from, a Clip of [height, width, 256]."""
    pad = decoder.trailing_pad_latent_frames
    x = decoder.conv_in(torch.cat([z, z[:, :, -1:].expand(-1, -1, pad, -1, -1)], dim=2)[0].permute(1, 2, 3, 0))
    turns = [engine.rope_inv_freqs(n, 10000.0, device=x.device) for n in engine.default_rope_dim_split(64)]
    for blocks, up in zip(decoder.det_stages, decoder.upsamples):
        *size, width = x.shape
        frames, *plane = (n * p for n, p in zip(size, up.stride))
        frames -= up.stride[0] == 2
        if up is decoder.upsamples[-1]:
            into = Clip(decoder.conv_in.weight, frames - pad * decoder.temporal_upscale, *plane, up.out_channels)
        else:
            into = x.new_empty(frames, *plane, up.out_channels)
        x = x.view(-1, width)
        rope = [torch.stack(t, -1).contiguous() for t in engine._rope_tables(size, turns, x.device)]
        g, u = (x.new_empty(max(1, TOKENS // width), blocks[0].mlp.w_up.weight.shape[0]) for _ in range(2))
        room = x.new_empty((3 * min(size[0], SLAB + max(b.attn.kernel_size[0] for b in blocks) - 1) + min(size[0], SLAB)) * size[1] * size[2] * width)
        for i, block in enumerate(blocks):
            attend(x, block, size, rope, room)
            if isinstance(into, Clip):
                into.reserve(len(into) * (2 * i + 1) // (2 * len(blocks)))
            feed(x, block, g, u)
            if isinstance(into, Clip):
                into.reserve(len(into) * (i + 1) // len(blocks))
        shuffle(x, up, size, into)
        x = into
    return x
