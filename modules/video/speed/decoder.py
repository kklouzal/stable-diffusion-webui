"""LTX-2.5's video decoder in one piece.

The engine's way to decode a clip within memory is to cut it into tiles, decode more than half of it twice and blend the seams.  Here the last and by far
largest stage runs on fused kernels over the whole clip: per block, frames pass through in slabs, and only the frames the attention window still
needs are kept.  Without tiles there are no seams, and the decoder sees one noise field for the whole clip, as its authors run it.
"""
import comfy.model_management
import comfy_kitchen
import torch
from comfy.ldm.lightricks.vae import na_diffusion_decoder as engine

from . import early, native
from .early import Clip
from .memory import touched

SLAB = 8  # frames
TURNS = 3  # so many of the last blocks take turns: the first pictures come out early, and the file is written meanwhile
WIDTH = 256 * 2  # bytes per token of the last stage


class Start:
    """What the first block works on: the noise, embedded as far as somebody needs it."""

    def __init__(self, stage, noise):
        self.stage, self.noise, self.done = stage, noise, 0

    def advance(self, to):
        while self.done < to:
            a, self.done = self.done, min(self.done + SLAB, len(self.stage.x))
            self.stage.x.slab(a, self.done).copy_(self.stage.decoder.conv_in_x_t(engine.patchify(self.noise[:, :, a:self.done], 4).permute(0, 2, 3, 4, 1))[0])


class Pass:
    """One block's way through the clip.  It pulls the one before it along where that has not finished the frames it needs."""

    def __init__(self, stage, block, rings, source):
        self.stage, (self.window, before, after), self.rings, self.source = stage, block, rings, source
        self.before, self.after = ({n: t.data_ptr() for n, t in part.items()} for part in (before, after))
        self.ready = self.done = 0  # frames whose queries, keys and values were made, and frames that are finished

    def advance(self, to):
        frames, height, width = self.stage.size
        plane, (q, k, v, out) = height * width, self.rings
        x, context = self.stage.x, self.stage.context
        while self.done < min(to, frames):
            a, b = self.done, min(self.done + SLAB, frames)
            need = min(frames, max(b + self.window[0] // 2, self.window[0]))
            self.source.advance(need)
            while self.ready < need:
                end = min(need, (self.ready // Clip.PIECE + 1) * Clip.PIECE)
                turn = {f"rope_{axis}": t.data_ptr() for axis, t in zip("thw", self.stage.rope)}
                native.decoder_before((end - self.ready) * plane, x=x[self.ready].data_ptr() - self.ready * plane * WIDTH, context=context[self.ready].data_ptr(), q=q.data_ptr(), k=k.data_ptr(),
                                      v=v.data_ptr(), **self.before, **turn, first=self.ready, height=height, width=width, ring=q.shape[0])
                self.ready = end
            native.neighbours(q, k, v, out, (frames, height, width), 4, (a, b), self.window, q.shape[0], q.shape[0], native.UNIT)
            native.decoder_after((b - a) * plane, x=x[a].data_ptr(), out=out.data_ptr(), **self.after)
            self.done = b


class LastStage:
    def __init__(self, decoder):
        cast = lambda t, dtype=torch.bfloat16: t.detach().to("cuda", dtype).contiguous()
        exact = torch.float32
        self.decoder = decoder
        time = decoder.t_embedder(decoder.timestep_scale_multiplier * decoder.default_inference_timesteps[:1].to("cuda"), dtype=decoder.conv_in_x_t.weight.dtype)
        shared = [m.float().reshape(-1) for m in decoder.shared_adaln(time)]
        self.blocks = []
        for block in decoder.diff_blocks:
            table, attn, mlp = cast(block.scale_shift_table, exact), block.attn, block.mlp
            scale1, shift1, _, scale2, shift2, _, _ = [shared[i] + table[i] for i in range(7)]
            self.blocks.append((attn.kernel_size, dict(
                wc=cast(block.context_proj.weight.T), bc=cast(block.context_proj.bias, exact), wq=cast(attn.qkv.weight), bq=cast(attn.qkv.bias, exact),
                modulation=torch.cat([(1 + scale1) * cast(block.norm1.weight, exact), shift1]), q_norm=cast(attn.q_norm.weight, exact) * (attn.scale * native.LOG2_E), k_norm=cast(attn.k_norm.weight, exact),
            ), dict(
                wp=cast(attn.proj.weight.T), bp=cast(attn.proj.bias, exact), w_gate=cast(mlp.w_gate.weight), w_up=cast(mlp.w_up.weight), w_down=cast(mlp.w_down.weight.T),
                modulation=torch.cat([(1 + scale2) * cast(block.norm2.weight, exact), shift2]))))
        self.turns = [engine.rope_inv_freqs(n, 10000.0, device="cuda") for n in engine.default_rope_dim_split(64)]

    @staticmethod
    def fits(decoder):
        """The shipped decoder: one denoising step that predicts the picture, 256 channels, 4 heads, windows up to 11."""
        return (decoder.default_inference_timesteps.shape[0] == 1 and decoder.model_output_type == "x0" and decoder.conv_out.weight.shape[1] == 256 and decoder.patch_size == 4
                and all(b.attn.head_dim == 64 and b.context_proj.weight.shape == (256, 256) and b.mlp.w_up.weight.shape[0] == 1024 and max(b.attn.kernel_size) <= 11 for b in decoder.diff_blocks))

    @staticmethod
    def memory(frames, plane):
        """Bytes for a clip: the stream, the context and the noise, and a set of rings for each block that takes turns."""
        return plane * (frames * (2 * WIDTH + 96) + TURNS * WIDTH * (3 * min(frames, SLAB + 10) + min(frames, SLAB)))

    def pictures(self, context, noise, into, have):
        """noise [1, 3, frames, 4 height, 4 width] -> pictures from 0 to 1 in into [frames, 4 height, 4 width, 3].  Calls have(into, n) when the first n are there."""
        d, self.context = self.decoder, context
        self.size = frames, height, width = context.size[:3]
        self.x = Clip(noise, *context.size)
        self.rope = [torch.stack(t, -1).contiguous() for t in engine._rope_tables(self.size, self.turns, "cuda")]
        rings = lambda: [noise.new_empty(min(frames, n), height, width, 256) for n in (SLAB + 10, SLAB + 10, SLAB + 10, SLAB)]
        own, last = rings(), Start(self, noise)
        for i, block in enumerate(self.blocks):
            if len(self.blocks) - i < TURNS:
                own = rings()
            last = Pass(self, block, own, last)
            if len(self.blocks) - i > TURNS:
                last.advance(frames)
        for i in range(0, frames, SLAB):
            last.advance(i + SLAB)
            part = d.conv_out(d.norm_out(self.x.slab(i, i + SLAB)))
            n = part.shape[0]
            part = part.view(n, height, width, 3, 4, 4).permute(0, 1, 5, 2, 4, 3).reshape(n, height * 4, width * 4, 3)
            into[i:i + n].copy_(part.float().add_(1).div_(2).clamp_(0, 1))
            have(into, i + n)
        return into


def is_ltx(vae):
    return isinstance(getattr(vae.first_stage_model, "decoder", None), engine.NADiffusionDecoder)


def pictures(latent, vae, have):
    """An LTX-2.5 clip decoded whole, or None where that does not fit: another decoder, or a clip too large for the free memory."""
    if not is_ltx(vae) or latent.shape[0] != 1 or not (early.fits(vae.first_stage_model.decoder) and LastStage.fits(vae.first_stage_model.decoder)):
        return None
    decoder, memory = vae.first_stage_model.decoder, comfy.model_management
    frames, height, width = (latent.shape[2] - 1) * 8 + 1, latent.shape[3] * 8, latent.shape[4] * 8
    need = LastStage.memory(frames, height * width) * 11 // 10
    memory.load_models_gpu([vae.patcher], memory_required=need, force_full_load=True)
    if memory.get_free_memory(vae.device) < need:
        return None
    with torch.inference_mode():
        latent = vae.first_stage_model.per_channel_statistics.un_normalize(latent.to(vae.device, vae.vae_dtype))
        context = early.stages(decoder, latent)
        if tuple(context.size[:3]) != (frames, height, width):
            return None
        noise = torch.randn(1, 3, frames, height * 4, width * 4, dtype=vae.vae_dtype, device=vae.device, generator=torch.Generator(vae.device).manual_seed(0))
        return LastStage(decoder).pictures(context, noise, touched(torch.empty(frames, height * 4, width * 4, 3)), have)


_na3d = comfy_kitchen.na3d


def na3d(q, k, v, window, *rest):
    """The earlier stages' attention: the same kernel over all frames at once."""
    if q.dtype != torch.bfloat16 or q.shape[-1] != 64 or max(window) > 11 or rest not in ((None, 1.0), ()) or not all(t.is_contiguous() and t.is_cuda for t in (q, k, v)):
        return _na3d(q, k, v, window, *rest)
    out = torch.empty_like(q)
    for i in range(q.shape[0]):
        native.neighbours(q[i], k[i], v[i], out[i], q.shape[1:4], q.shape[4], (0, q.shape[1]), window)
    return out


class _Kitchen:
    """The kitchen library as the decoder's module sees it, with na3d replaced there and nowhere else."""
    na3d = staticmethod(na3d)

    def __getattr__(self, name):
        return getattr(comfy_kitchen, name)


def install():
    engine.comfy_kitchen = _Kitchen()
