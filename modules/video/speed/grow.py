"""A clip that changes its size between two steps of one run of the sampler: the first steps small, the others at full size.

What the sampler holds after a step is (1 - s) * clip + s * noise: s is the noise level, the noise is still the one it began with, and the clip is a mean of its predictions so far.
Each part goes on at the new size:
- The noise: in orthonormal cosines white noise stays white in any selection of them.  So the small clip begins with those cosines of the full-size noise that fit its size, and the
  others join at the change.  The clip thereby follows the one that the same seed gives at full size.
- The clip: the last prediction, enlarged by the upscaler model; what the mean of the predictions differs from it is enlarged in cosines.
- The sound has no size: it goes on as if nothing had happened, and so does the solver's memory of it.  For the pictures the solver begins anew: it gives its memory more than the
  opposite weight of the new prediction, which would bring out every difference between the upscaler's texture and the model's.
"""
import functools
import math

import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import torch
from comfy.k_diffusion.sampling import sample_res_multistep


def cosines(n):
    """The orthonormal cosines over n places, [n, n], the coarsest first."""
    k, at = torch.arange(n)[:, None], torch.arange(n) + 0.5
    return torch.cos(math.pi / n * k * at) * torch.where(k == 0, math.sqrt(1 / n), math.sqrt(2 / n))


def enlarge(small, large):
    """[large, small]: puts cosines over `small` places in the place of the coarsest over `large` ones; its columns are orthonormal, so the transposed matrix takes them out again."""
    return cosines(large)[:small].T @ cosines(small)


class SmallNoise:
    """The coarse part of the noise that the seed gives at full size."""

    def __init__(self, seed, width, height):
        self.seed, self.size = seed, (height // 16, width // 16)

    def generate_noise(self, latent):
        video, sound = latent["samples"].unbind()
        full, sound = comfy.sample.prepare_noise(comfy.nested_tensor.NestedTensor((video.new_empty(*video.shape[:3], *self.size), sound)), self.seed).unbind()
        down, across = (enlarge(*sides) for sides in zip(video.shape[3:], self.size))
        return comfy.nested_tensor.NestedTensor((down.T @ full @ across, sound))


class _Knowing:
    """The model, except for the noise levels at which its prediction is known already."""

    def __init__(self, model, known):
        self.model, self.inner_model, self.known = model, model.inner_model, known

    def __call__(self, x, sigma, **options):
        known = self.known.get(float(sigma[0]))
        return self.model(x, sigma, **options) if known is None else known


def carry_on(model, x, sigmas, extra_args=None, callback=None, disable=None, *, before, sound):
    """sample_res_multistep that remembers what the step before, at the noise level `before`, predicted for the sound, the last part of x.  That step is made once more, without the model, from where it leads to x."""
    new = model(x, sigmas[0] * x.new_ones([len(x)]), **extra_args or {})
    old = torch.cat([new[..., :-len(sound)], sound.to(x).expand(*x.shape[:-1], -1)], -1)
    kept = sigmas[0] / before
    known = _Knowing(model, {before: old, float(sigmas[0]): new})
    after = callback and (lambda state: callback({**state, "i": state["i"] - 1}) if state["i"] else None)
    return sample_res_multistep(known, (x - (1 - kept) * old) / kept, torch.cat([sigmas.new_tensor([before]), sigmas]), extra_args, after, disable)


class SpeedSmallNoise:
    RETURN_TYPES, FUNCTION, CATEGORY = ("NOISE",), "make", "gb10"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"noise_seed": ("INT",), "width": ("INT",), "height": ("INT",)}}

    def make(self, noise_seed, width, height):
        return (SmallNoise(noise_seed, width, height),)


class SpeedGrow:
    """What the sampler needs to go on at full size, with the noise that the seed gives there. noisy, clean: its two results at the small size; enlarged: clean, from the upscaler; sigmas: its schedule at the small size."""
    RETURN_TYPES, FUNCTION, CATEGORY = ("LATENT", "SAMPLER"), "grow", "gb10"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "noisy": ("LATENT",), "clean": ("LATENT",), "enlarged": ("LATENT",), "sigmas": ("SIGMAS",), "noise_seed": ("INT",)}}

    def grow(self, model, noisy, clean, enlarged, sigmas, noise_seed):
        before, now = sigmas[-2:].tolist()
        full, (video, sound), (said, said_sound) = enlarged["samples"].unbind()[0], noisy["samples"].unbind(), clean["samples"].unbind()
        height, width = full.shape[3:]
        noise, sound_noise = SmallNoise(noise_seed, width * 16, height * 16).generate_noise(noisy).unbind()
        scale = model.get_model_object("model_sampling").audio_scale  # of the sound inside the sampler
        noisiness = now / (1 - now)  # noisy is what the sampler held, divided by 1 - now
        down, across = (enlarge(*sides) for sides in zip(video.shape[3:], (height, width)))
        behind = (video - noisiness * noise - said).float() * math.sqrt(height * width / noise[0, 0, 0].numel())
        clip = full + down @ behind @ across.T
        sound = sound - noisiness / scale * sound_noise
        sampler = comfy.samplers.KSAMPLER(functools.partial(carry_on, before=before, sound=said_sound.flatten() * scale))
        return {"samples": comfy.nested_tensor.NestedTensor((clip, sound))}, sampler
