import os
import types
import unittest
from unittest import mock

import torch

from test.helpers import ROOT, load_source, module, stub_modules


def load_kdiffusion_module():
    sampling_module = module(
        "k_diffusion.sampling",
        sample_euler=lambda *args, **kwargs: None,
    )
    brownian_interval = module("torchsde._brownian.brownian_interval", _randn=None)
    torchsde_brownian = module("torchsde._brownian", brownian_interval=brownian_interval)

    devices = module(
        "modules.devices",
        cpu=torch.device("cpu"),
        device=torch.device("cpu"),
        dtype=torch.float32,
        dtype_vae=torch.float32,
        randn_local=lambda seed, size: torch.randn(size),
        without_autocast=lambda: torch.no_grad(),
        torch_gc=lambda: None,
    )
    opts = types.SimpleNamespace(
        always_discard_next_to_last_sigma=False,
        enable_quantization=False,
        use_old_karras_scheduler_sigmas=False,
        sigma_min=0,
        sigma_max=0,
        rho=0,
        beta_dist_alpha=0.6,
        beta_dist_beta=0.6,
        img2img_fix_steps=False,
        show_progress_type="Full",
        live_preview_fast_interrupt=False,
        live_preview_allow_lowvram_full=False,
        sd_vae_decode_method="Full",
        sd_vae_encode_method="Full",
        live_previews_enable=False,
        show_progress_every_n_steps=0,
        no_dpmpp_sde_batch_determinism=False,
    )
    shared = module(
        "modules.shared",
        opts=opts,
        state=types.SimpleNamespace(interrupted=False, sampling_step=0, assign_current_image=lambda image: None),
        sd_model=types.SimpleNamespace(
            is_sdxl=False,
            is_sd2=False,
            parameterization="eps",
            sd_checkpoint_info=types.SimpleNamespace(filename="sd15.safetensors", shorthash="sd15"),
            model=types.SimpleNamespace(conditioning_key="crossattn"),
        ),
        device=torch.device("cpu"),
        parallel_processing_allowed=True,
        total_tqdm=types.SimpleNamespace(update=lambda *args, **kwargs: None),
    )

    def schedule_function(n, sigma_min, sigma_max, device, inner_model=None):
        value = 2.0 if shared.sd_model.is_sdxl else 1.0
        middle = float(inner_model.sigmas[1]) if inner_model is not None and inner_model.sigmas.numel() > 2 else 0.0
        return torch.tensor([value, middle, float(sigma_min), float(sigma_max), 0.0], device=device)

    scheduler = types.SimpleNamespace(
        label="Align Your Steps",
        function=schedule_function,
        default_rho=-1,
        need_inner_model=True,
    )
    class CFGDenoiser(torch.nn.Module):
        def __init__(self, sampler):
            super().__init__()
            self.reset_model_wrap()

        def reset_model_wrap(self):
            self.model_wrap = None

    stubs = {
        # A package on the real directory: the unstubbed submodules the loaded files import (openclaw_cache_epochs,
        # openclaw_env) come from disk.
        "modules": module("modules", __path__=[str(ROOT / "modules")]),
        "k_diffusion": module("k_diffusion", sampling=sampling_module),
        "k_diffusion.sampling": sampling_module,
        "torchsde": module("torchsde", _brownian=torchsde_brownian),
        "torchsde._brownian": torchsde_brownian,
        "torchsde._brownian.brownian_interval": brownian_interval,
        "modules.devices": devices,
        "modules.images": module("modules.images", image_grid=lambda images: images),
        "modules.sd_vae_approx": module("modules.sd_vae_approx"),
        "modules.sd_vae_taesd": module("modules.sd_vae_taesd"),
        "modules.sd_models": module("modules.sd_models", SkipWritingToConfig=lambda: torch.no_grad(), reload_model_weights=lambda *args, **kwargs: None),
        "modules.sd_samplers": module("modules.sd_samplers", find_sampler_config=lambda name: None),
        "modules.shared": shared,
        "modules.sd_samplers_extra": module("modules.sd_samplers_extra", restart_sampler=lambda *args, **kwargs: None, sample_dpm_fast=lambda: None, sample_dpm_adaptive=lambda: None),
        "modules.sd_samplers_cfg_denoiser": module(
            "modules.sd_samplers_cfg_denoiser",
            CFGDenoiser=CFGDenoiser,
        ),
        "modules.sd_schedulers": module("modules.sd_schedulers", schedulers=[], schedulers_map={"Align Your Steps": scheduler}),
        "modules.script_callbacks": module(
            "modules.script_callbacks",
            ExtraNoiseParams=object,
            extra_noise_callback=lambda *args, **kwargs: None,
        ),
    }
    with mock.patch.dict(os.environ, {"OPENCLAW_GENERATION_PROFILE_CACHE_MAX": "16"}), stub_modules(stubs):
        common = load_source("modules.sd_samplers_common", "modules/sd_samplers_common.py")
        profile = load_source("modules.openclaw_generation_profile", "modules/openclaw_generation_profile.py")
        profile.clear()
        kdiffusion = load_source("test_kdiffusion_module", "modules/sd_samplers_kdiffusion.py", {
            "modules.sd_samplers_common": common,
            "modules.openclaw_generation_profile": profile,
        })
    return kdiffusion, shared, profile


def make_sampler(module, model_sigmas=None, quantize=False):
    shared = module.shared
    shared.opts.enable_quantization = quantize
    shared.sd_model.alphas_cumprod = model_sigmas if model_sigmas is not None else torch.tensor([0.1, 1.0, 10.0])
    shared.sd_model.create_denoiser = lambda: types.SimpleNamespace(
        sigmas=shared.sd_model.alphas_cumprod.clone(),
        quantize=shared.opts.enable_quantization,
    )
    sampler = module.KDiffusionSampler(lambda *args, **kwargs: None, shared.sd_model)
    sampler.config = types.SimpleNamespace(name="DPM++ SDE", options={})
    return sampler


def make_processing():
    return types.SimpleNamespace(
        hr_scheduler=None,
        is_hr_pass=False,
        scheduler="Align Your Steps",
        extra_generation_params={},
        sampler_noise_scheduler_override=None,
    )


class KDiffusionSigmasCacheTests(unittest.TestCase):
    def test_sigmas_cache_hits_return_equal_fresh_tensors(self):
        module, _shared, profile = load_kdiffusion_module()
        sampler = make_sampler(module)

        first = sampler.get_sigmas(make_processing(), 20)
        second = sampler.get_sigmas(make_processing(), 20)

        torch.testing.assert_close(second, first)
        self.assertIsNot(second, first)
        status = profile.status()
        self.assertEqual(status["hits"], 1)
        self.assertEqual(status["misses"], 1)
        self.assertEqual(status["stores"], 1)

    def test_in_place_sigma_mutation_does_not_poison_cached_schedule(self):
        module, _shared, profile = load_kdiffusion_module()
        sampler = make_sampler(module)

        first = sampler.get_sigmas(make_processing(), 20)
        expected = first.clone()
        first.add_(999.0)
        second = sampler.get_sigmas(make_processing(), 20)

        torch.testing.assert_close(second, expected)
        self.assertEqual(profile.status()["hits"], 1)

    def test_model_schedule_in_place_mutation_changes_semantic_cache_key(self):
        module, _shared, profile = load_kdiffusion_module()
        sampler = make_sampler(module)

        first = sampler.get_sigmas(make_processing(), 20)
        sampler.model_wrap.sigmas[1] = 2.0
        second = sampler.get_sigmas(make_processing(), 20)

        self.assertEqual(float(first[1]), 1.0)
        self.assertEqual(float(second[1]), 2.0)
        status = profile.status()
        self.assertEqual(status["misses"], 2)
        self.assertEqual(status["hits"], 0)

    def test_sigmas_cache_is_invalidated_by_option_and_model_schedule_signature(self):
        module, shared, profile = load_kdiffusion_module()
        sampler = make_sampler(module)

        sd15_sigmas = sampler.get_sigmas(make_processing(), 20)
        shared.opts.sigma_min = 0.2
        option_sigmas = sampler.get_sigmas(make_processing(), 20)
        shared.sd_model = types.SimpleNamespace(
            is_sdxl=True,
            is_sd2=False,
            parameterization="eps",
            sd_checkpoint_info=types.SimpleNamespace(filename="sdxl.safetensors", shorthash="sdxl"),
            model=types.SimpleNamespace(conditioning_key="crossattn"),
            alphas_cumprod=shared.sd_model.alphas_cumprod,
            create_denoiser=shared.sd_model.create_denoiser,
        )
        sdxl_sigmas = sampler.get_sigmas(make_processing(), 20)

        self.assertEqual(float(sd15_sigmas[0]), 1.0)
        self.assertAlmostEqual(float(option_sigmas[2]), 0.2, places=6)
        self.assertEqual(float(sdxl_sigmas[0]), 2.0)
        self.assertEqual(profile.status()["misses"], 3)

    def test_sigmas_cache_key_includes_the_wrapper_quantize_flag(self):
        # sigma_to_t snaps to table indices when the wrapper quantizes (opts.enable_quantization), so sgm_uniform,
        # normal and beta schedules differ; toggling the option must not serve the other setting's sigmas.
        module, _shared, profile = load_kdiffusion_module()

        plain_sigmas = make_sampler(module, quantize=False).get_sigmas(make_processing(), 20)
        quantized_sigmas = make_sampler(module, quantize=True).get_sigmas(make_processing(), 20)
        make_sampler(module, quantize=True).get_sigmas(make_processing(), 20)

        torch.testing.assert_close(quantized_sigmas, plain_sigmas)
        status = profile.status()
        self.assertEqual(status["misses"], 2)
        self.assertEqual(status["hits"], 1)

    def test_generation_profile_cache_preserves_dtype_device_values_and_rng_state(self):
        _module, _shared, profile = load_kdiffusion_module()
        key = ("direct", "dtype-device")
        expected = torch.tensor([0.125, 0.5, 2.0], dtype=torch.float64, device=torch.device("cpu"))

        torch.manual_seed(12345)
        rng_before = torch.random.get_rng_state().clone()
        first = profile.cached_tensor("direct", "dtype-device", None, 3, torch.device("cpu"), torch.float64, lambda: expected.clone(), params=key)
        first.mul_(1000.0)
        second = profile.cached_tensor("direct", "dtype-device", None, 3, torch.device("cpu"), torch.float64, lambda: torch.zeros_like(expected), params=key)
        rng_after = torch.random.get_rng_state()

        torch.testing.assert_close(second, expected)
        torch.testing.assert_close(rng_after, rng_before)
        self.assertEqual(second.dtype, torch.float64)
        self.assertEqual(second.device, torch.device("cpu"))

    def test_schedule_override_gets_the_penultimate_sigma_discard(self):
        module, _shared, profile = load_kdiffusion_module()
        sampler = make_sampler(module)
        sampler.config = types.SimpleNamespace(name="DPM2", options={"discard_next_to_last_sigma": True})
        requested = []

        def override(steps):
            requested.append(steps)
            return torch.cat([torch.linspace(float(steps), 1.0, steps), torch.zeros(1)])

        p = make_processing()
        p.sampler_noise_scheduler_override = override

        sigmas = sampler.get_sigmas(p, 4)

        # Asked for 5 steps (4 + the discarded one), returned the 4-step schedule without its penultimate sigma.
        self.assertEqual(requested, [5])
        torch.testing.assert_close(sigmas, torch.tensor([5.0, 4.0, 3.0, 2.0, 0.0]))
        self.assertEqual(profile.status()["stores"], 0)

        sampler.config = types.SimpleNamespace(name="Euler", options={})
        torch.testing.assert_close(sampler.get_sigmas(p, 4), torch.tensor([4.0, 3.0, 2.0, 1.0, 0.0]))

    def test_noised_img2img_latent_applies_extra_noise_after_callback(self):
        module, shared, _profile = load_kdiffusion_module()
        sampler = object.__new__(module.KDiffusionSampler)
        p = types.SimpleNamespace(extra_generation_params={})
        x, noise = torch.ones(2), torch.full((2,), 0.5)

        shared.opts.img2img_extra_noise = 0
        torch.testing.assert_close(sampler.noised_img2img_latent(p, x, noise, 2.0), torch.full((2,), 2.0))
        self.assertEqual(p.extra_generation_params, {})

        seen = []

        def callback(params):
            seen.append(params.xi.clone())
            params.noise = params.noise * 4

        module.ExtraNoiseParams = lambda noise, x, xi: types.SimpleNamespace(noise=noise, x=x, xi=xi)
        module.extra_noise_callback = callback
        shared.opts.img2img_extra_noise = 0.25
        xi = sampler.noised_img2img_latent(p, x, noise, 2.0)
        torch.testing.assert_close(seen[0], torch.full((2,), 2.0))
        torch.testing.assert_close(xi, torch.full((2,), 2.5))  # 2.0 + callback noise (0.5 * 4) * 0.25
        self.assertEqual(p.extra_generation_params, {"Extra noise": 0.25})


if __name__ == "__main__":
    unittest.main()
