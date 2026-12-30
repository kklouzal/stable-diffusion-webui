"""The activation of both models' sound decoders, some 200 times in a clip: sampling up, sine and sampling down in one pass over the values instead of about twenty."""
import torch
from comfy.ldm.lightricks.vocoders import vocoder
from comfy.ldm.minimax import audio_vae
from comfy.model_management import cast_to

from . import native


def one_pass(engine):
    def activate(self, x):
        up, act, down = self.upsample, self.act, self.downsample
        filters = up.filter, down.lowpass.filter
        if not (x.is_cuda and x.dtype == torch.float32 and x.dim() == 3 and isinstance(act, (vocoder.Snake, vocoder.SnakeBeta, audio_vae.SnakeBeta)) and up.ratio == down.ratio == 2 and all(f.numel() == 12 for f in filters)):
            return engine(self, x)
        alpha, beta, *filters = (cast_to(t, dtype=x.dtype, device=x.device).contiguous() for t in (act.alpha, getattr(act, "beta", act.alpha), *filters))
        return native.snake(x.contiguous(), alpha, beta, *filters, getattr(act, "alpha_logscale", True), 1e-9)

    return activate


def install():
    for module in (vocoder, audio_vae):
        module.Activation1d.forward = one_pass(module.Activation1d.forward)
