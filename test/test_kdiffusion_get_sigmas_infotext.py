"""KDiffusionSampler.get_sigmas on the real modules: the hires schedule type it records reads back as the schedule the
hires pass ran, and the model's sigma table is copied to the host once per wrapper, not on every call."""

from types import SimpleNamespace

import pytest
import torch

from test.helpers import add_repositories_to_sys_path, init_shared

shared = init_shared()
add_repositories_to_sys_path("k-diffusion")

# sd_samplers first: importing sd_samplers_common on its own runs into a circular import
from modules import sd_models, sd_samplers, sd_samplers_common, sd_samplers_kdiffusion  # noqa: E402,F401


class Wrapper:
    """A k-diffusion wrapper stand-in: its device sigma table and its own schedule (the model default)."""

    def __init__(self, alphas):
        self.sigmas = ((1 - alphas) / alphas) ** 0.5
        self.quantize = False

    def get_sigmas(self, n):
        return torch.cat([self.sigmas.flip(0)[torch.linspace(0, 999, n).round().long()], torch.zeros(1)])


@pytest.fixture
def make_sampler(monkeypatch):
    alphas = torch.linspace(0.9991, 0.0047, 1000, dtype=torch.float64).float()
    model = SimpleNamespace(
        model=SimpleNamespace(conditioning_key="crossattn"), sd_checkpoint_info=None,
        alphas_cumprod=alphas, alphas_cumprod_original=alphas,
        parameterization="eps", is_sdxl=True,
    )
    model.create_denoiser = lambda: Wrapper(model.alphas_cumprod)
    model_data = sd_models.SdModelData()
    model_data.sd_model, model_data.was_loaded_at_least_once = model, True
    monkeypatch.setattr(sd_models, "model_data", model_data)
    monkeypatch.setitem(shared.opts.data, "always_discard_next_to_last_sigma", False)

    def make(label):
        config = sd_samplers_kdiffusion.k_diffusion_samplers_map[label]
        sampler = config.constructor(shared.sd_model)
        sampler.config = config
        return sampler

    return make


def processing(**fields):
    defaults = dict(scheduler="Automatic", hr_scheduler="Automatic", is_hr_pass=False, extra_generation_params={}, sampler_noise_scheduler_override=None)
    return SimpleNamespace(**{**defaults, **fields})


def test_hires_on_the_model_schedule_is_recorded_and_reads_back(make_sampler):
    p = processing(scheduler="Karras")
    make_sampler("DPM++ 2M").get_sigmas(p, 10)
    assert p.extra_generation_params["Schedule type"] == "Karras"

    p.is_hr_pass = True
    p.extra_generation_params["Hires schedule type"] = None  # processing's placeholder
    make_sampler("Euler a").get_sigmas(p, 10)  # no default scheduler: the model's own schedule

    assert p.extra_generation_params["Hires schedule type"] == "Automatic"
    infotext = {"Sampler": "DPM++ 2M", "Schedule type": "Karras", "Hires sampler": "Euler a", "Hires schedule type": "Automatic"}
    hr_sampler, hr_scheduler = sd_samplers.get_hr_sampler_and_scheduler(infotext)
    assert (hr_sampler, hr_scheduler) == ("Euler a", "Automatic")
    resolved = sd_samplers_kdiffusion.k_diffusion_samplers_map[hr_sampler].options.get("scheduler")
    assert resolved is None  # "Automatic" with Euler a is the model's schedule again


def test_hires_with_the_same_schedule_records_nothing(make_sampler):
    p = processing(scheduler="Karras", hr_scheduler="Karras")
    make_sampler("DPM++ 2M").get_sigmas(p, 10)
    p.is_hr_pass = True
    p.extra_generation_params["Hires schedule type"] = None
    make_sampler("DPM++ 2M").get_sigmas(p, 10)

    assert p.extra_generation_params["Hires schedule type"] is None


def test_model_schedule_without_a_first_pass_schedule_type_records_nothing(make_sampler):
    p = processing()
    make_sampler("Euler a").get_sigmas(p, 10)
    p.is_hr_pass = True
    p.extra_generation_params["Hires schedule type"] = None
    make_sampler("Euler a").get_sigmas(p, 10)

    assert "Schedule type" not in p.extra_generation_params and p.extra_generation_params["Hires schedule type"] is None


def test_sigma_table_is_copied_to_the_host_once_per_wrapper(make_sampler, monkeypatch):
    sampler = make_sampler("DPM++ 2M")
    table = sampler.model_wrap.sigmas
    first = sd_samplers_common.cpu_sigmas(sampler.model_wrap)

    for steps in (10, 20, 10):
        sampler.get_sigmas(processing(scheduler="Karras"), steps)

    assert sampler.model_wrap.openclaw_cpu_sigmas[0] is table
    assert sampler.model_wrap.openclaw_cpu_sigmas[2] is first
    assert torch.equal(first, table)

    sampler.model_wrap.sigmas = table * 2  # a replaced table is copied again
    assert torch.equal(sd_samplers_common.cpu_sigmas(sampler.model_wrap), table * 2)
    with torch.no_grad():
        sampler.model_wrap.sigmas.add_(1)  # tracked in-place change (outside inference mode)
    assert torch.equal(sd_samplers_common.cpu_sigmas(sampler.model_wrap), table * 2 + 1)



def test_img2img_schedule_reconciles_the_current_override_before_using_cached_sigmas(make_sampler, monkeypatch):
    monkeypatch.setattr(shared, "device", torch.device("cpu"))
    monkeypatch.setitem(shared.opts.data, "use_downcasted_alpha_bar", False)
    monkeypatch.setitem(shared.opts.data, "sd_noise_schedule", "Default")
    model = shared.sd_model
    before_override = make_sampler("Euler a")
    p = processing()
    original = before_override.get_sigmas(p, 12)

    monkeypatch.setitem(shared.opts.data, "sd_noise_schedule", "Zero Terminal SNR")
    sd_models.apply_alpha_schedule_override(model, p)
    overridden = before_override.get_sigmas(p, 12)
    assert torch.equal(overridden, make_sampler("Euler a").get_sigmas(p, 12))
    assert not torch.equal(overridden, original)

    # Img2img builds the next sampler before applying its own options, while the previous
    # request's alpha tensor can still be on the model.
    previous_request_sampler = make_sampler("Euler a")
    monkeypatch.setitem(shared.opts.data, "sd_noise_schedule", "Default")
    sd_models.apply_alpha_schedule_override(model, p)
    restored = previous_request_sampler.get_sigmas(p, 12)
    assert torch.equal(restored, original)
    assert previous_request_sampler.model_wrap is previous_request_sampler.model_wrap_cfg.inner_model


def test_sampling_stage_rebinds_to_base_after_refiner_consumed_the_cfg_wrapper(make_sampler, monkeypatch):
    sampler = make_sampler("Euler a")
    base = shared.sd_model
    p = processing()
    expected = sampler.get_sigmas(p, 12)
    cfg = sampler.model_wrap_cfg
    refiner = SimpleNamespace(model=base.model, alphas_cumprod=base.alphas_cumprod / 2)
    refiner.create_denoiser = lambda: Wrapper(refiner.alphas_cumprod)
    monkeypatch.setattr(sd_models.model_data, "sd_model", refiner)
    cfg.reset_model_wrap()
    refiner_wrapper = cfg.inner_model

    monkeypatch.setattr(sd_models.model_data, "sd_model", base)
    assert torch.equal(sampler.get_sigmas(p, 12), expected)
    assert sampler.model_wrap is cfg.inner_model
    assert sampler.model_wrap is not refiner_wrapper


@pytest.mark.parametrize("label", ["Euler a", "DPM fast", "DDIM"])
@pytest.mark.parametrize("hires_steps,fix_steps", [(None, False), (None, True), (5, False)])
def test_zero_strength_does_not_build_a_schedule_or_add_noise(make_sampler, monkeypatch, label, hires_steps, fix_steps):
    if label == "DDIM":
        sampler = sd_samplers.create_sampler(label, shared.sd_model)
        schedule_method = "get_timesteps"
    else:
        sampler = make_sampler(label)
        schedule_method = "get_sigmas"
    schedule = getattr(sampler, schedule_method)

    def unexpected_schedule(p, steps):
        if steps == 0:
            return schedule(p, steps)  # The real scheduler rejects this invalid request.
        pytest.fail("Zero denoising strength must not build a nonzero-step schedule")

    monkeypatch.setattr(sampler, schedule_method, unexpected_schedule)
    monkeypatch.setitem(shared.opts.data, "img2img_fix_steps", fix_steps)
    monkeypatch.setitem(shared.opts.data, "img2img_extra_noise", 0.25)
    monkeypatch.setattr(shared.state, "sampling_step", 3)
    monkeypatch.setattr(shared.state, "sampling_steps", 20)
    monkeypatch.setattr(shared.state, "current_latent", None)
    p = processing(denoising_strength=0.0, steps=5, scheduler="Align Your Steps",
                   hr_scheduler="Align Your Steps", is_hr_pass=hires_steps is not None)
    latent = torch.ones(1, 4, 8, 8)
    result = sampler.sample_img2img(p, latent, torch.full_like(latent, 5), None, None, steps=hires_steps)

    assert result is latent and sampler.last_latent is latent
    assert shared.state.current_latent is latent
    assert shared.state.sampling_step == shared.state.sampling_steps == 0
    assert not p.extra_generation_params


@pytest.mark.parametrize("label", ["DPM fast", "DPM adaptive"])
@pytest.mark.parametrize("img2img", [False, True])
def test_dpm_range_solver_uses_the_selected_schedule(make_sampler, monkeypatch, label, img2img):
    import k_diffusion.sampling as k_sampling

    sampler = make_sampler(label)
    sigmas = torch.tensor([2., 1., 0.5, 0.25, 0.])
    monkeypatch.setattr(sampler, "get_sigmas", lambda *_: sigmas)
    monkeypatch.setattr(sampler, "initialize", lambda p: {"eta": 0.})
    monkeypatch.setattr(sampler, "add_infotext", lambda p: None)
    monkeypatch.setattr(sampler, "callback_state", lambda d: None)
    monkeypatch.setattr(k_sampling, "torch", torch)
    monkeypatch.setitem(shared.opts.data, "sgm_noise_multiplier", False)
    monkeypatch.setitem(shared.opts.data, "img2img_fix_steps", False)
    monkeypatch.setitem(shared.opts.data, "img2img_extra_noise", 0.)
    calls = []

    class Denoiser:
        def __call__(self, x, sigma, **kwargs):
            calls.append(sigma.clone())
            return x / (1 + sigma[:, None, None, None] ** 2)

    sampler.model_wrap_cfg = Denoiser()
    sampler.s_min_uncond = 0.
    p = processing(steps=4, denoising_strength=0.1, cfg_scale=1.)
    x = torch.ones(1, 4, 3, 3)
    if img2img:
        # The only selected transition is 0.25 -> 0. It must actually denoise at 0.25.
        noise = torch.full_like(x, 2.)
        result = sampler.sample_img2img(p, x, noise, None, None)
        assert len(calls) == 1 and torch.equal(calls[0], sigmas[-2].reshape(1))
        expected = (x + sigmas[-2] * noise) / (1 + sigmas[-2] ** 2)
    else:
        result = sampler.sample(p, x, None, None)
        assert torch.equal(calls[0], sigmas[:1])
        native = k_sampling.sample_dpm_fast if label == "DPM fast" else k_sampling.sample_dpm_adaptive
        kwargs = {"n": p.steps} if label == "DPM fast" else {}
        expected = native(Denoiser(), x * 2., 0.25, 2., disable=True, eta=0., **kwargs)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
