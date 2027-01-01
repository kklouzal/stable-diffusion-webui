"""MiniMax-H3's video decoder, on the fused kernels, with one state per token where the engine keeps one per tile.

The engine cuts each group of 7 latents into tiles of 16 x 16 tokens that overlap by 4 and more, sends every tile through all 36 layers and blends the pictures; 1.6 to 2 times the tokens.  But only
the attention needs the tiles: norms, products and feed-forward look at one token at a time.  So here each tile goes through the first OWN layers as before; then the overlapping states are blended, with
the engine's own ramps, and from there on a token has one state, every tile runs its attention over exactly its own tokens, and the tiles' results are blended the same way (TileShare, arXiv 2610.32233).
Results that would count for less than CUT along an axis are left out.

A group also begins with the last two latents of the group before.  The pictures of the first of them come from that group alone.  Here it only serves the others' attention, and from layer LEFT on it does
so with the keys and values that it had in the group before.

Positions: a tile's coordinates differ from the whole clip's by a constant, and a rotary score depends on differences only.  So queries and keys are turned once, by the clip's coordinates, and a tile's
registers, which lie at 0 in their tile, get the tile's offset.
"""
import torch
from comfy.ldm.minimax import vae as engine
from comfy.ops import CastBiasWeightContext, cast_to_input

from . import native
from .weights import project, rotated_int8

OWN, LEFT, CUT = 6, 18, 0.12
Vae = engine.MiniMaxH3VideoVAE
_before, _temporal = Vae._adaptive_decode, Vae.decode_temporal


def fits(decoder):
    """Whether the decoder is the one that the kernels are made for."""
    if not hasattr(decoder, "_speed_fits"):
        block = decoder.transformer_blocks[0] if type(decoder) is engine.ViT3DDecoder else None
        decoder._speed_fits = (block is not None and block.attn.dim_head == 64 and block.attn.heads * 64 % 256 == 0 and decoder.pos_embed.n_dim == 3 and len(decoder.pos_embed.inv_freq) == 8
                               and block.attn.norm_q.weight is None and block.attn.norm_k.weight is None
                               and all(rotated_int8(layer) for block in decoder.transformer_blocks for layer in (block.attn.to_qkv, block.attn.to_out, block.ff.w1, block.ff.w2)))
    return decoder._speed_fits


def ramps(starts, size, length):
    """[tiles, length]: each tile's share of a token along one axis, the engine's blending averaged over the token's 16 pixels."""
    share = torch.zeros(len(starts), length)
    for i, at in enumerate(starts):
        over, own = starts[i - 1] + size - at if i else 0, torch.ones(size)
        own[:over] = (torch.arange(over) + 7.5 / 16) / max(over, 1)
        share[:, at:at + size] *= 1 - own
        share[i, at:at + size] = own
    share[share < CUT] = 0
    return share / share.sum(0)


def places(rows, share, count):
    """For each of `count` rows its places in a list of rows, and their shares: source and share [most places, count].  Places that there are not have share 0."""
    order = torch.argsort(rows, stable=True)
    order = order[share[order] > 0]
    found = torch.bincount(rows[order], minlength=count)
    row = torch.repeat_interleave(torch.arange(count), found)
    place = torch.arange(len(order)) - (found.cumsum(0) - found)[row]
    shape = int(found.max()), count
    return torch.zeros(shape, dtype=torch.int32).index_put((place, row), order.int()), torch.zeros(shape).index_put((place, row), share[order])


class Tiles:
    """The tiles of one group of latents.  Its rows: the group's tokens, then each tile's registers.  Rows of tiles: each tile's tokens and registers, tile after tile."""

    def __init__(self, vae, size, device):
        frames, height, width = size
        (ys, hs, _), (xs, ws, _) = vae.split_tiles(height * 16), vae.split_tiles(width * 16)
        ys, xs, h, w = [y // 16 for y in ys], [x // 16 for x in xs], hs[0] // 16, ws[0] // 16
        tiles, suffix = [(y, x) for y in ys for x in xs], vae.decoder.num_register_tokens + 1
        self.pos_embed = vae.decoder.pos_embed
        self.size, self.latent, self.tokens, self.device = size, height * width, frames * height * width, device
        token = torch.arange(self.tokens).view(size)
        rows = torch.stack([torch.cat([token[:, y:y + h, x:x + w].reshape(-1), self.tokens + i * suffix + torch.arange(suffix)]) for i, (y, x) in enumerate(tiles)])
        down, across = ramps(ys, h, height), ramps(xs, w, width)
        share = torch.stack([torch.cat([(down[i // len(xs), y:y + h, None] * across[i % len(xs), None, x:x + w]).expand(frames, h, w).reshape(-1), torch.ones(suffix)]) for i, (y, x) in enumerate(tiles)])
        self.count = self.tokens + len(tiles) * suffix
        self.flat, self.apart = rows.view(-1).to(device), torch.arange(rows.numel(), dtype=torch.int32, device=device).view(rows.shape)
        self.source, self.share = (t.to(device) for t in places(rows.view(-1), share.view(-1), self.count))
        # The heads of a group lie behind the room for the kept ones: one latent of each layer from LEFT on.
        self.kept = (len(vae.decoder.transformer_blocks) - LEFT) * self.latent
        self.whole, self.later = self.asked(rows, share, 0), self.asked(rows, share, self.latent)
        self.rows = (rows + self.kept).int().to(device)
        self.rows_later = [torch.where(rows < self.latent, rows + at, rows - self.latent + self.kept).int().to(device) for at in range(0, self.kept, self.latent)]
        # Coordinates in units of a tile.
        at = torch.stack(torch.meshgrid(*(2 * (torch.arange(n) + .5) / size - 1 for n, size in zip(size, (frames, h, w))), indexing="ij"), -1).view(-1, 3)
        self.at = torch.cat([at, torch.tensor([[0., 2 * y / h, 2 * x / w] for y, x in tiles]).repeat_interleave(suffix, 0)]).to(device)

    def asked(self, rows, share, first):
        """What the attention is asked for when the rows before `first` need no answer: native.attention_in_tiles' asks and whose, and where each row finds its answers."""
        asks, whose, weight = [], [], []
        for tile, (row, part) in enumerate(zip(rows, share)):
            wanted = (row >= first) & (part > 0)
            row, part = row[wanted] - first, part[wanted]
            more = -len(row) % native.ASK
            asks += [row, row[-1:].expand(more)]
            weight += [part, part.new_zeros(more)]
            whose += [tile] * ((len(row) + more) // native.ASK)
        asks = torch.cat(asks)
        return tuple(t.to(self.device) for t in ((asks + self.kept).int(), torch.tensor(whose, dtype=torch.int32), *places(asks, torch.cat(weight), self.count - first)))

    def turn(self, latents):
        """Cosines, then sines, of each row, for a group that begins so many latents after the clip."""
        turn = self.pos_embed((self.at + self.at.new_tensor([2 * latents / self.size[0], 0, 0]))[None])
        return turn[0, :, 0, :, :, 0].transpose(1, 2).flatten(1).half().contiguous()

    def blended(self, x):
        """Rows of tiles -> rows."""
        out = x[self.source[0]].float().mul_(self.share[0, :, None])
        for source, share in zip(self.source[1:], self.share[1:]):
            out.add_(x[source].float().mul_(share[:, None]))
        return out.to(x.dtype)


def heads_of(block, x, turn, out=None):
    """The layer's queries, keys and values [n, H * 3 * 64], in out if that is given."""
    with CastBiasWeightContext(block.norm1, x, offloadable=True) as (weight, _):
        q8, s = native.quantize(x, norm_eps=block.norm1.eps, weight=weight)
    return project(block.attn.to_qkv, q8, s, x, heads=(64, True, None, None, block.attn.norm_q.eps, turn, native.fold(64)), out=out)


def finish(block, x, seen):
    """The rest of the layer, written over x. seen: what the tokens saw, in int8 with its scales."""
    gate = lambda scale: scale.to(x).view(1, -1)
    project(block.attn.to_out, *seen, x, residual=x, gate=gate(block.scale1))
    with CastBiasWeightContext(block.norm2, x, offloadable=True) as (weight, _):
        q8, s = native.quantize(x, norm_eps=block.norm2.eps, weight=weight)
    q8, s = native.quantize(project(block.ff.w1, q8, s, x, act="swiglu"))
    project(block.ff.w2, q8, s, x, residual=x, gate=gate(block.scale2))


def adaptive_decode(self, z, frames=slice(None)):
    """Latents [1, 24, t, h, w] -> the decoder's pixels [1, 3, 4 t, 16 h, 16 w], of which the caller wants some frames."""
    if z.shape[0] != 1 or z.dtype != torch.float16 or not z.is_cuda or not self.tiling or torch.is_grad_enabled() or not fits(self.decoder):
        return _before(self, z, frames)
    decoder, size, new = self.decoder, tuple(z.shape[2:]), self.tokens_chunk_size
    tiles = getattr(self, "_speed_tiles", None)
    if tiles is None or tiles.size != size:
        tiles = self._speed_tiles = Tiles(self, size, z.device)
    clip = getattr(self, "_speed_clip", None)  # the group's number and the heads' room, in a clip whose groups follow each other
    if clip is None or size[0] != new + 2:
        clip = [0, None]
    group, room = clip
    width = decoder.transformer_blocks[0].attn.heads * 64
    if room is None:
        room = clip[1] = torch.empty(tiles.kept + tiles.count, 3 * width, dtype=z.dtype, device=z.device)
    heads = room.view(len(room), -1, 3, 64)
    turn = tiles.turn(group * new)

    x = decoder.x_embedder(self.post_quant_conv(z).flatten(2).transpose(1, 2))[0]
    registers = torch.cat([cast_to_input(decoder.register_tokens, x)[0], x.new_zeros(1, x.shape[1])])
    x = torch.cat([x, registers.repeat(len(tiles.apart), 1)])[tiles.flat]
    for block in decoder.transformer_blocks[:OWN]:
        finish(block, x, native.quantize(native.attention_in_tiles(heads_of(block, x, turn[tiles.flat]).view(len(x), -1, 3, 64), tiles.apart)))
    x, first = tiles.blended(x), 0  # first: the row of the group that x begins with
    for i, block in enumerate(decoder.transformer_blocks[OWN:], OWN):
        if i == LEFT and group:
            first = tiles.latent
            x, turn = x[first:], turn[first:]
        rows, (asks, whose, source, share) = (tiles.rows_later[i - LEFT], tiles.later) if first else (tiles.rows, tiles.whole)
        heads_of(block, x, turn, room[tiles.kept:tiles.kept + len(x)])
        seen = native.attention_in_tiles(heads, rows, asks, whose)
        if i >= LEFT:  # the next group begins with this latent
            at = tiles.kept + new * tiles.latent - first
            room[(i - LEFT) * tiles.latent:][:tiles.latent] = room[at:at + tiles.latent]
        finish(block, x, native.quantize_sum(seen, source, share))
    clip[0] += 1
    out = decoder.proj_out(decoder.norm_out(x[:tiles.tokens - first]))
    if first:
        out = torch.cat([out.new_zeros(first, out.shape[1]), out])  # the group before has made these pictures
    return engine.unpatchify(out[None], 1, *size, decoder.out_channels, decoder.patch_size_t, decoder.patch_size)[:, :, frames]


def decode_temporal(self, z, output_buffer=None):
    self._speed_clip = [0, None]
    try:
        return _temporal(self, z, output_buffer)
    finally:
        del self._speed_clip


def install():
    Vae._adaptive_decode, Vae.decode_temporal = adaptive_decode, decode_temporal
