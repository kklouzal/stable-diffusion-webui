"""What a request asks of the samplers is what runs and what the infotext says: hires and replay fields, chained stages,
the refiner switch, and per-cell / per-line state of the X/Y/Z and prompts-from-file scripts.

The samplers, schedules and k-diffusion are the real ones on the CPU. The UNet is replaced by the exact denoiser of
N(0, DATA_STD^2), so the latent's correct standard deviation is known at every sigma."""

from types import SimpleNamespace

import pytest
import torch

from test.helpers import add_repositories_to_sys_path, init_shared, load_source

shared = init_shared()
add_repositories_to_sys_path("k-diffusion")

from modules import devices, headless_setup, infotext_utils, rng, sd_models, sd_samplers, sd_samplers_common, sd_samplers_extra, sd_samplers_kdiffusion, sd_samplers_lcm  # noqa: E402
from modules import processing as processing_module  # noqa: E402
from modules.api import api, models  # noqa: E402
from modules.processing_scripts import sampler as sampler_script  # noqa: E402,F401
import k_diffusion.external  # noqa: E402

DATA_STD = 0.5


@pytest.fixture
def model(monkeypatch):
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
    alphas = torch.cumprod(1 - betas, 0).float()
    sd_model = SimpleNamespace(model=SimpleNamespace(conditioning_key="crossattn"), sd_checkpoint_info="base", sd_model_hash="x", device=torch.device("cpu"),
                               alphas_cumprod=alphas, alphas_cumprod_original=alphas, parameterization="eps", is_sdxl=False, is_sd3=False, apply_model=None)
    data = sd_models.SdModelData()
    data.sd_model, data.was_loaded_at_least_once = sd_model, True
    monkeypatch.setattr(sd_models, "model_data", data)
    monkeypatch.setattr(devices, "device", torch.device("cpu"))
    monkeypatch.setitem(shared.opts.data, "randn_source", "CPU")
    monkeypatch.setattr(shared.cmd_opts, "disable_console_progressbars", True)

    def forward(self, x, sigma, uncond, cond, cond_scale, s_min_uncond, image_cond):
        self.step += 1
        return x * DATA_STD ** 2 / (DATA_STD ** 2 + sigma.view(-1, 1, 1, 1) ** 2)

    monkeypatch.setattr(sd_samplers_kdiffusion.CFGDenoiserKDiffusion, "forward", forward)
    monkeypatch.setattr(k_diffusion.sampling, "torch", torch)  # Sampler.initialize leaves a stand-in bound to its request's RNG here
    return sd_model


def request_state(**fields):
    seeds = [1, 2]
    defaults = {
        "scheduler": "Automatic", "hr_scheduler": "Automatic", "is_hr_pass": False, "extra_generation_params": {}, "sampler_noise_scheduler_override": None,
        "eta": None, "s_min_uncond": 0.0, "s_churn": 0.0, "s_tmin": 0.0, "s_tmax": float("inf"), "s_noise": 1.0, "cfg_scale": 1.0, "steps": 20, "all_seeds": seeds,
        "iteration": 0, "batch_size": 2, "denoising_strength": 0.6, "rng": rng.ImageRNG((4, 32, 32), seeds), "refiner_checkpoint_info": None,
    }
    return SimpleNamespace(**{**defaults, **fields})


def txt2img(**fields):
    return processing_module.StableDiffusionProcessingTxt2Img(prompt="cat", steps=10, seed=1, subseed=1, batch_size=1, n_iter=1, **fields)


# Infotext and API fields


@pytest.fixture
def paste_fields(monkeypatch):
    from modules import scripts
    monkeypatch.setattr(scripts, "scripts_txt2img", SimpleNamespace(infotext_fields=[]))
    fields = headless_setup._txt2img_paste_fields() + [
        infotext_utils.PasteField(None, sd_samplers.get_sampler_from_infotext, api="sampler_name"),
        infotext_utils.PasteField(None, sd_samplers.get_scheduler_from_infotext, api="scheduler"),
    ]
    monkeypatch.setitem(infotext_utils.paste_fields, "txt2img", {"init_img": None, "fields": fields, "override_settings_component": None})


def pass_sigmas(p, *, hires):
    p.is_hr_pass = hires
    name = (p.hr_sampler_name or p.sampler_name) if hires else p.sampler_name
    sigmas = sd_samplers.create_sampler(name, shared.sd_model).get_sigmas(p, 20)
    p.is_hr_pass = False
    return sigmas


@pytest.mark.parametrize("sampler,scheduler,hr_sampler,hr_scheduler", [
    ("Euler a", "Karras", None, None),
    ("Euler a", "Automatic", None, None),
    ("DPM++ 2M", "Automatic", None, None),
    ("DPM++ 2M", "Karras", "Euler a", None),
    ("DPM++ 2M", "Karras", None, "Exponential"),
])
def test_hires_infotext_replays_both_schedules_through_the_api(model, paste_fields, sampler, scheduler, hr_sampler, hr_scheduler):
    p = txt2img(sampler_name=sampler, scheduler=scheduler, enable_hr=True, hr_scale=2.0, hr_sampler_name=hr_sampler, hr_scheduler=hr_scheduler or scheduler,
                hr_upscaler="Latent", denoising_strength=0.4)
    p.all_prompts, p.all_negative_prompts, p.all_seeds, p.all_subseeds = ["cat"], [""], [1], [1]
    p.all_hr_prompts, p.all_hr_negative_prompts = ["cat"], [""]
    p.main_prompt, p.main_negative_prompt, p.eta, p.s_min_uncond = "cat", "", None, 0
    p.extra_generation_params.update({"Denoising strength": 0.4, "Hires upscale": 2.0, "Hires upscaler": "Latent"})
    if hr_sampler:
        p.extra_generation_params["Hires sampler"] = hr_sampler
    wanted = [pass_sigmas(p, hires=hires) for hires in (False, True)]
    infotext = processing_module.create_infotext(p, ["cat"], [1], [1])

    request = models.StableDiffusionTxt2ImgProcessingAPI(infotext=infotext)
    api.Api.apply_infotext(SimpleNamespace(), request, "txt2img")
    replay = txt2img(sampler_name=request.sampler_name, scheduler=request.scheduler, enable_hr=True, hr_sampler_name=request.hr_sampler_name, hr_scheduler=request.hr_scheduler)
    sd_samplers.fix_p_invalid_sampler_and_scheduler(replay)

    for hires, sigmas in enumerate(wanted):
        assert torch.equal(pass_sigmas(replay, hires=bool(hires)), sigmas)


def prepare(**fields):
    request = models.StableDiffusionTxt2ImgProcessingAPI(prompt="cat", **fields)
    endpoint = SimpleNamespace(apply_infotext=lambda *a, **k: {}, get_selectable_script=lambda *a: (None, None), init_script_args=lambda *a, **k: ([], {}))
    return api.Api._prepare_generation_api_request(endpoint, request, "txt2img", None, [])[0]


@pytest.mark.parametrize("fields", [
    {"scheduler": "Karas"},
    {"enable_hr": True, "hr_scheduler": "Karas"},
    {"enable_hr": True, "hr_sampler_name": "Use same sampler"},
])
def test_unknown_names_are_rejected_before_anything_runs(model, fields):
    with pytest.raises(api.HTTPException) as error:
        prepare(sampler_name="Euler", **fields)
    assert error.value.status_code == 400


def test_hires_names_resolve_like_the_first_pass_ones(model):
    args = prepare(sampler_name="euler a", enable_hr=True, hr_sampler_name="k_euler")
    assert (args["sampler_name"], args["hr_sampler_name"], args.get("hr_scheduler")) == ("Euler a", "Euler", None)
    args = prepare(sampler_name="Euler", enable_hr=True, hr_sampler_name="DPM++ 2M Exponential")
    assert (args["hr_sampler_name"], args["hr_scheduler"]) == ("DPM++ 2M", "Exponential")
    # Unused without the hires pass, as before.
    assert prepare(sampler_name="Euler", hr_sampler_name="anything")["hr_sampler_name"] == "anything"


@pytest.mark.parametrize("label", ["Beta scheduler", "Beta schedule"])
def test_beta_schedule_parameters_read_back(model, monkeypatch, label):
    monkeypatch.setitem(shared.opts.data, "beta_dist_alpha", 0.9)
    monkeypatch.setitem(shared.opts.data, "beta_dist_beta", 0.4)
    p = request_state(scheduler="Beta")
    sd_samplers.create_sampler("Euler", shared.sd_model).get_sigmas(p, 10)
    # "Beta schedule ..." is how images made before 2026-12 say it.
    recorded = ", ".join(f"{key.replace('Beta scheduler', label)}: {value}" for key, value in p.extra_generation_params.items())
    monkeypatch.setitem(shared.opts.data, "beta_dist_alpha", 0.6)
    monkeypatch.setitem(shared.opts.data, "beta_dist_beta", 0.6)

    params = infotext_utils.parse_generation_parameters(f"cat\nSteps: 10, Sampler: Euler, {recorded}")

    overrides = {name: value for _, name, value in infotext_utils.get_override_settings(params)}
    assert (overrides["beta_dist_alpha"], overrides["beta_dist_beta"]) == (0.9, 0.4)


def test_a_registered_name_may_end_in_a_schedule_word(model):
    config = sd_samplers_common.SamplerData("Multi: soft Karras", None, [], {})
    registered, by_name = sd_samplers.all_samplers, dict(sd_samplers.all_samplers_map)
    try:
        sd_samplers.all_samplers = [*registered, config]
        sd_samplers.all_samplers_map[config.name] = config
        sd_samplers.set_samplers()
        assert sd_samplers.get_sampler_and_scheduler(config.name, None, strict=True)[0] == config.name
        assert sd_samplers.get_sampler_and_scheduler("Euler Karras", None, strict=True) == ("Euler", "Karras")
    finally:
        sd_samplers.all_samplers = registered
        sd_samplers.all_samplers_map.clear()
        sd_samplers.all_samplers_map.update(by_name)
        sd_samplers.set_samplers()


# Sampling


def test_a_chain_does_not_amplify_noise_at_a_handoff(model):
    """At 10 steps the second stage's own second sigma falls just under the handoff: 0.4469 -> 0.445 -> 0.1692."""
    multi = load_source("openclaw_multi_sampler_real", "extensions/openclaw-multi-sampler/scripts/openclaw_multi_sampler.py")
    config = multi._sampler_data_for(multi._normalize_definition({
        "name": "chain", "samplers": ["Euler", "DPM++ 2M SDE", "Euler a"], "switch_ats": [6, 9], "schedulers": ["Karras", "Align Your Steps", "Karras"],
    }))
    sampler = config.constructor(shared.sd_model)
    sampler.config = config
    p = request_state(steps=10)

    latent = sampler.sample(p, p.rng.next(), None, None)

    assert latent.std().item() == pytest.approx(DATA_STD, rel=0.15)


@pytest.mark.parametrize(("schedule", "steps"), [(40, 20), (40, 24), (40, 40), (80, 20)])
def test_restart_hands_over_at_the_last_sigma_it_was_given(model, schedule, steps):
    """As a chain stage it used to denoise to 0, leaving the next stage no noise to remove."""
    sigmas = k_diffusion.sampling.get_sigmas_karras(schedule, 0.03, 14.6)[:steps + 1]
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(2, 4, 32, 32, generator=generator) * (DATA_STD ** 2 + sigmas[0] ** 2) ** 0.5

    def denoiser(x, sigma, **kwargs):
        return x * DATA_STD ** 2 / (DATA_STD ** 2 + sigma.view(-1, 1, 1, 1) ** 2)

    ran = []
    out = sd_samplers_extra.restart_sampler(denoiser, x, sigmas, callback=ran.append, disable=True)

    assert len(ran) == steps  # also where the handover comes before the restart interval (schedule 80)
    assert out.std().item() == pytest.approx((DATA_STD ** 2 + sigmas[-1].item() ** 2) ** 0.5, rel=0.05)


@pytest.mark.parametrize("wrapper", [sd_samplers_lcm.LCMCompVisDenoiser, k_diffusion.external.CompVisDenoiser], ids=["lcm", "eps"])
def test_refiner_switches_at_the_requested_fraction(model, monkeypatch, wrapper):
    """LCM's sigma table has 50 entries, not 1000: read as timesteps, its first step already looked 95% complete."""
    class Switched(Exception):
        pass

    def reload_model_weights(**kwargs):
        raise Switched

    monkeypatch.setitem(shared.opts.data, "refiner_switch_by_sample_steps", False)
    monkeypatch.setattr(sd_models, "reload_model_weights", reload_model_weights)
    refiner = SimpleNamespace(short_title="refiner")
    p = SimpleNamespace(refiner_checkpoint_info=refiner, refiner_switch_at=0.8, extra_generation_params={}, _active_extra_network_data=None, enable_hr=False, is_hr_pass=False)
    denoiser = wrapper(model)
    switched_at = None
    for step, sigma in enumerate(denoiser.get_sigmas(8)[:-1]):
        try:
            sd_samplers_common.apply_refiner(SimpleNamespace(p=p, step=step, total_steps=8, inner_model=denoiser), sigma[None])
        except Switched:
            switched_at = step
            break
    assert switched_at in (6, 7)


@pytest.mark.parametrize("name,steps,calls", [("Euler", 15, 16), ("Euler", 20, 20), ("DPM fast", 15, 15)])
def test_reported_steps_match_the_steps_that_run(model, name, steps, calls):
    """The DDIM schedule has one more transition than steps at 15. DPM fast runs the count it is given."""
    sampler = sd_samplers.create_sampler(name, shared.sd_model)
    p = request_state(steps=steps, scheduler="DDIM")
    sampler.sample(p, p.rng.next(), None, None)
    assert (sampler.model_wrap_cfg.step, sampler.model_wrap_cfg.total_steps) == (calls, calls)


# Scripts that run several requests


@pytest.fixture
def grid(model, monkeypatch):
    """Runs one X/Y/Z axis; returns each cell's sampler and infotext. process_images is reduced to option overrides, sampler
    resolution and infotext."""
    xyz = load_source("xyz_grid_real", "scripts/xyz_grid.py")
    monkeypatch.setattr(xyz.modules.sd_models, "reload_model_weights", lambda *a, **k: None)
    monkeypatch.setattr(xyz.modules.sd_vae, "reload_vae_weights", lambda *a, **k: None)
    cells = []

    def process_images(p):
        stored = processing_module.store_processing_override_settings(p)
        processing_module.apply_processing_override_settings(p)
        try:
            sd_samplers.fix_p_invalid_sampler_and_scheduler(p)
            p.fill_fields_from_opts()
            p.all_prompts, p.all_negative_prompts, p.all_seeds, p.all_subseeds = [p.prompt], [""], [1], [1]
            p.main_prompt, p.main_negative_prompt, p.iteration, p.rng = p.prompt, "", 0, None
            sampler = sd_samplers.create_sampler(p.sampler_name, shared.sd_model)
            sampler.scale_initial_noise(p, torch.zeros(1), sampler.get_sigmas(p, p.steps)[0])
            sampler.initialize(p)
            cells.append((p.sampler_name, processing_module.create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds)))
        finally:
            if stored is not None:
                processing_module.restore_processing_override_settings(stored)
        return processing_module.Processed(p, [xyz.Image.new("RGB", (8, 8))], 1, "")

    monkeypatch.setattr(xyz, "process_images", process_images)

    def run(axis, values, **fields):
        p = txt2img(**fields)
        p.styles, p.do_not_save_grid, p.outpath_grids = [], True, "/tmp"
        script = xyz.Script()
        script.current_axis_options = [option for option in xyz.axis_options if type(option) is xyz.AxisOption or option.is_img2img is False]
        index = [option.label for option in script.current_axis_options].index
        script.run(p, index(axis), values, "", index("Nothing"), "", "", index("Nothing"), "", "", False, False, False, True, False, False, False, 0, True, False)
        return cells

    return run


@pytest.mark.parametrize("axis,values,key", [
    ("Sampler", "DPM++ 2M, Euler a", "Schedule type: Karras"),
    ("Eta", "0.5, 1.0", "Eta: 0.5"),
    ("SGM noise multiplier", "True, False", "SGM noise multiplier"),
])
def test_a_grid_cell_only_records_its_own_settings(grid, axis, values, key):
    cells = grid(axis, values, sampler_name="Euler a")
    assert key in cells[0][1]
    assert key not in cells[1][1]


def test_the_sampler_axis_renders_the_alias_it_accepted(grid):
    assert [name for name, _ in grid("Sampler", "euler a, k_euler, Heun", sampler_name="DPM2")] == ["Euler a", "Euler", "Heun"]


def test_a_prompt_line_does_not_change_the_lines_after_it(model, monkeypatch):
    script = load_source("prompts_from_file_real", "scripts/prompts_from_file.py")
    monkeypatch.setattr(script.sd_models, "get_closet_checkpoint_match", lambda name: SimpleNamespace(name=name))
    lines = []

    def process_images(p):
        sd_samplers.create_sampler(p.sampler_name, shared.sd_model).get_sigmas(p, p.steps)
        lines.append((dict(p.override_settings), dict(p.extra_generation_params)))
        return SimpleNamespace(images=[], all_prompts=[], infotexts=[])

    monkeypatch.setattr(script, "process_images", process_images)
    script.Script().run(txt2img(sampler_name="Euler a"), False, False, "start", '--prompt "one" --sd_model other.safetensors --sampler_name "DPM++ 2M"\n--prompt "two"')

    assert lines[0][0] == {"sd_model_checkpoint": "other.safetensors"} and "Schedule type" in lines[0][1]
    assert "sd_model_checkpoint" not in lines[1][0] and "Schedule type" not in lines[1][1]
