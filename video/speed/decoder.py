"""LTX-2.5's video decoder in one piece.

The engine's way to decode a clip within memory is to cut it into tiles, decode more than half of it twice and blend the seams.  Here the last and by far
largest stage runs on fused kernels over the whole clip: per block, frames pass through in slabs, and only the frames the attention window still
needs are kept.  Without tiles there are no seams, and the decoder sees one noise field for the whole clip, as its authors run it.
"""
import comfy.model_management
import comfy_kitchen
import torch
from comfy.ldm.lightricks.vae import na_diffusion_decoder as engine

from . import native
from .memory import touched

BYTES_PER_TOKEN = 2048  # of the last stage at its peak: the stream, the context and a slab's queries, keys and values
SLAB = 16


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
                modulation=torch.cat([(1 + scale1) * cast(block.norm1.weight, exact), shift1]), q_norm=cast(attn.q_norm.weight, exact) * attn.scale, k_norm=cast(attn.k_norm.weight, exact),
            ), dict(
                wp=cast(attn.proj.weight.T), bp=cast(attn.proj.bias, exact), w_gate=cast(mlp.w_gate.weight), w_up=cast(mlp.w_up.weight), w_down=cast(mlp.w_down.weight.T),
                modulation=torch.cat([(1 + scale2) * cast(block.norm2.weight, exact), shift2]))))
        self.turns = [engine.rope_inv_freqs(n, 10000.0, device="cuda") for n in engine.default_rope_dim_split(64)]

    @staticmethod
    def fits(decoder):
        """The shipped decoder: one denoising step that predicts the picture, 256 channels, 4 heads, windows up to 11."""
        return (decoder.default_inference_timesteps.shape[0] == 1 and decoder.model_output_type == "x0" and decoder.conv_out.weight.shape[1] == 256 and decoder.patch_size == 4
                and all(b.attn.head_dim == 64 and b.context_proj.weight.shape == (256, 256) and b.mlp.w_up.weight.shape[0] == 1024 and max(b.attn.kernel_size) <= 11 for b in decoder.diff_blocks))

    def run(self, context, x):
        """All blocks on x [frames, height, width, 256], in place."""
        frames, height, width, _ = x.shape
        plane = height * width
        ring, step = min(frames, SLAB + 10), plane * 256 * x.element_size()
        rope = [torch.stack(t, -1).contiguous() for t in engine._rope_tables((frames, height, width), self.turns, "cuda")]
        q, k, v = (x.new_empty(ring, height, width, 256) for _ in range(3))
        out = x.new_empty(min(frames, SLAB), height, width, 256)
        for window, before, after in self.blocks:
            before, after = ({n: t.data_ptr() for n, t in part.items()} for part in (before, after))
            ready = 0
            for a in range(0, frames, SLAB):
                b = min(a + SLAB, frames)
                need = min(frames, max(b + window[0] // 2, window[0]))
                if need > ready:
                    native.decoder_before((need - ready) * plane, x=x.data_ptr(), context=context.data_ptr() + ready * step, q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(), **before,
                                          rope_t=rope[0].data_ptr(), rope_h=rope[1].data_ptr(), rope_w=rope[2].data_ptr(), first=ready, height=height, width=width, ring=ring)
                    ready = need
                native.neighbours(q, k, v, out, (frames, height, width), 4, (a, b), window, ring, ring)
                native.decoder_after((b - a) * plane, x=x.data_ptr() + a * step, out=out.data_ptr(), **after)
        return x

    def pictures(self, context, noise, into):
        """noise [1, 3, frames, 4 height, 4 width] -> pictures from 0 to 1 in into [frames, 4 height, 4 width, 3]"""
        d = self.decoder
        parts = range(0, noise.shape[2], SLAB)
        x = torch.cat([d.conv_in_x_t(engine.patchify(noise[:, :, i:i + SLAB], 4).permute(0, 2, 3, 4, 1)) for i in parts], 1)[0]
        self.run(context, x)
        for i in parts:
            part = d.conv_out(d.norm_out(x[i:i + SLAB]))
            n, height, width, _ = part.shape
            part = part.view(n, height, width, 3, 4, 4).permute(0, 1, 5, 2, 4, 3).reshape(n, height * 4, width * 4, 3)
            into[i:i + n].copy_(part.float().add_(1).div_(2).clamp_(0, 1))
        return into


class SpeedVideoDecode:
    """Decodes an LTX-2.5 clip whole.  A clip too large for the free memory, or another decoder, goes through the engine's tiles as before."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES, FUNCTION, CATEGORY = ("IMAGE",), "decode", "gb10"

    def decode(self, samples, vae):
        latent = samples["samples"]
        latent = latent.unbind()[0] if latent.is_nested else latent
        model, memory = vae.first_stage_model, comfy.model_management
        decoder = getattr(model, "decoder", None)
        if isinstance(decoder, engine.NADiffusionDecoder) and latent.shape[0] == 1 and LastStage.fits(decoder):
            frames, height, width = (latent.shape[2] - 1) * 8 + 1, latent.shape[3] * 8, latent.shape[4] * 8
            need = frames * height * width * BYTES_PER_TOKEN
            memory.load_models_gpu([vae.patcher], memory_required=need, force_full_load=True)
            if memory.get_free_memory(vae.device) > need:
                with torch.inference_mode():
                    context = decoder.forward_pre_diffusion(model.per_channel_statistics.un_normalize(latent.to(vae.device, vae.vae_dtype)))[0]
                    if context.shape[0] == frames:
                        noise = torch.randn(1, 3, frames, height * 4, width * 4, dtype=vae.vae_dtype, device=vae.device, generator=torch.Generator(vae.device).manual_seed(0))
                        return (LastStage(decoder).pictures(context, noise, touched(torch.empty(frames, height * 4, width * 4, 3))),)
        import nodes
        return nodes.VAEDecodeTiled().decode(vae, samples, 512, 64, 64, 16)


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
