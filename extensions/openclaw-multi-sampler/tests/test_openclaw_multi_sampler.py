from __future__ import annotations

import ast
import importlib.util
import sys
import types
from collections import namedtuple
from pathlib import Path

import pytest
import torch

# The registry-mutation watcher shared with the core sampler-registry test (test/helpers.py imports only the stdlib).
from test.helpers import WatchingDict, load_source

EXT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXT_ROOT.parents[1]
SCRIPT_PATH = EXT_ROOT / "scripts" / "openclaw_multi_sampler.py"


def _core_source(names, namespace):
    """Top-level definitions `names` of modules/sd_samplers_common.py, compiled alone into `namespace` (the harness
    stubs that module, but the chain must run the core's own code for these)."""
    path = REPO_ROOT / "modules" / "sd_samplers_common.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    body = [
        node for node in tree.body
        if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
        or (isinstance(node, ast.Assign) and any(getattr(target, "id", None) in names for target in node.targets))
    ]
    assert len(body) == len(names)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def _install_a1111_stubs(monkeypatch) -> None:
    """Minimal A1111/k-diffusion surface the script imports; monkeypatch restores sys.modules after each test."""

    def module(name, **attrs):
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    class FakeSamplerConfig:
        def __init__(self, name, options=None):
            self.name = name
            self.options = options or {}

        @staticmethod
        def total_steps(steps):
            return steps

    sampler_configs = {
        "Euler": FakeSamplerConfig("Euler"),
        "DPM++ 2M SDE": FakeSamplerConfig("DPM++ 2M SDE", {"brownian_noise": True}),
        "Heun": FakeSamplerConfig("Heun", {"solver_type": "heun"}),
        "DPM2": FakeSamplerConfig("DPM2", {"discard_next_to_last_sigma": True}),
    }

    class KDiffusionSampler:
        def __init__(self, _funcname, _sd_model):
            self.config = sampler_configs["Euler"]
            self.model_wrap_cfg = types.SimpleNamespace()
            self.eta_option_field = "eta"
            self.eta = 0.0
            self.stop_at = None

        def initialize(self, _p):
            self.model_wrap_cfg.step = 0
            return {}

        def set_sampler_extra_args(self, p, conditioning, unconditional_conditioning, image_conditioning):
            self.sampler_extra_args = {"p": p, "cond": conditioning, "uncond": unconditional_conditioning, "image_cond": image_conditioning}
            return self.sampler_extra_args

        def get_sigmas(self, _p, steps):
            return torch.linspace(float(steps), 0.0, steps + 1)

        def sample_img2img(self, *args, **kwargs):
            return args, kwargs

        def create_noise_sampler(self, *_args, **_kwargs):
            return None

        def add_infotext(self, _p):
            return None

    module("modules")
    module("modules.headless_ui")
    module("modules.script_callbacks", on_app_started=lambda _callback: None)
    module("modules.script_loading", loaded_scripts={})
    module("modules.scripts", Script=object, AlwaysVisible=object())
    opts = types.SimpleNamespace(s_churn=0.0, s_tmin=0.0, s_tmax=0.0, s_noise=1.0, sgm_noise_multiplier=False)
    core = _core_source(
        ("sigma_params_defaults", "sigma_params_infotext", "sigma_params_kwargs", "SamplerDataTuple", "SamplerData"),
        {"opts": opts, "namedtuple": namedtuple},
    )
    module(
        "modules.sd_samplers_common",
        sigma_params_kwargs=core["sigma_params_kwargs"],
        SamplerData=core["SamplerData"],
        InterruptedException=type("InterruptedException", (Exception,), {}),
        setup_img2img_steps=lambda p, steps=None: (steps or p.steps, getattr(p, "t_enc", steps or p.steps)),
        samples_to_images_tensor=lambda latent, approximation=2: latent,
    )
    module("modules.sd_samplers", all_samplers=[], all_samplers_map={}, set_samplers=lambda: None)
    module(
        "modules.sd_schedulers",
        schedulers_map={"Automatic": object(), "Karras": object(), "Exponential": object(), "Normal": object()},
        schedulers=[types.SimpleNamespace(label=label) for label in ("Automatic", "Karras", "Exponential", "Normal")],
    )
    module(
        "modules.shared",
        opts=opts,
        cmd_opts=types.SimpleNamespace(disable_console_progressbars=True),
        state=types.SimpleNamespace(sampling_step=0, sampling_steps=0),
        total_tqdm=types.SimpleNamespace(update=lambda: None),
    )
    module(
        "modules.sd_samplers_kdiffusion",
        KDiffusionSampler=KDiffusionSampler,
        samplers_k_diffusion=[
            ("Euler", "sample_euler"),
            ("DPM++ 2M SDE", "sample_dpmpp_2m_sde"),
            ("Heun", "sample_heun"),
            ("DPM2", "sample_dpm_2"),
        ],
        k_diffusion_samplers_map=sampler_configs,
        sampler_extra_params={
            "sample_euler": ["s_churn", "s_tmin", "s_tmax", "s_noise"],
            "sample_dpmpp_2m_sde": ["s_noise"],
            "sample_heun": [],
            "sample_dpm_2": [],
        },
    )
    sampling = module(
        "k_diffusion.sampling",
        sample_euler=lambda _model, x, **_kwargs: x,
        sample_dpmpp_2m_sde=lambda _model, x, **_kwargs: x,
        sample_heun=lambda _model, x, **_kwargs: x,
        sample_dpm_2=lambda _model, x, **_kwargs: x,
    )
    module("k_diffusion", sampling=sampling)


@pytest.fixture
def multi(monkeypatch):
    """A fresh module per test: registry, caches and the denoise-ramp lookup state never leak between tests."""
    _install_a1111_stubs(monkeypatch)
    spec = importlib.util.spec_from_file_location("openclaw_multi_sampler_under_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chain_boundaries_reject_zero_length_stages(multi):
    with pytest.raises(ValueError, match="stage 1"):
        multi._chain_boundaries({"samplers": ["Euler", "Heun"], "switch_ats": [0]}, 6)

    # The switch point is clamped to the step count, which leaves stage 2 empty.
    with pytest.raises(ValueError, match="stage 2 has no sampling steps"):
        multi._chain_boundaries({"samplers": ["Euler", "Heun"], "switch_ats": [25]}, 20)

    with pytest.raises(ValueError, match="at least one sampling step"):
        multi._chain_boundaries({"samplers": ["Euler", "Heun"], "switch_ats": [0]}, 0)


def test_normalize_definition_preserves_arbitrary_length_scheduler_chain(multi):
    definition = multi._normalize_definition(
        {
            "name": "three stage",
            "samplers": ["Euler", "Heun", "DPM++ 2M SDE"],
            "switch_ats": [4, 8],
            "schedulers": ["Karras", "Exponential", "Normal"],
            "created_at": 123.0,
        }
    )

    assert definition["name"] == "Multi: three stage"
    assert definition["samplers"] == ["Euler", "Heun", "DPM++ 2M SDE"]
    assert definition["switch_ats"] == [4, 8]
    assert definition["schedulers"] == ["Karras", "Exponential", "Normal"]
    assert definition["created_at"] == 123.0
    assert definition["sampler_3"] == "DPM++ 2M SDE"
    assert definition["scheduler_3"] == "Normal"


def test_img2img_zero_strength_skips_every_chain_stage(multi):
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    bound = []
    sampler._bind_request_chain = bound.append
    sampler.skip_img2img_denoising = lambda latent: latent
    sampler._base_sigmas = lambda *_args: pytest.fail("Zero strength must skip the schedule")
    p = types.SimpleNamespace(denoising_strength=0.0, steps=12)
    latent = torch.ones(1, 4, 8, 8)

    assert sampler.sample_img2img(p, latent, torch.zeros_like(latent), None, None, steps=8) is latent
    assert bound == [p]


def test_img2img_sigma_tail_transition_count_keeps_terminal_sigma(multi):
    sigma_sched = [6, 5, 4, 3, 2, 1, 0]
    sampling_steps = multi._sigma_transition_count(sigma_sched)

    sampler = object.__new__(multi.MultiKDiffusionSampler)
    sampler.definition = {"samplers": ["Euler", "Heun"], "switch_ats": [3]}

    stages = sampler._build_stages(None, sigma_sched, sampling_steps)

    assert sampling_steps == 6
    assert stages[0] == ("Euler", None, [6, 5, 4, 3], 0, 3)
    assert stages[1] == ("Heun", None, [3, 2, 1, 0], 3, 6)


def test_stage_sigmas_must_cover_expected_span(multi):
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    sampler.definition = {"samplers": ["Euler", "Heun"], "switch_ats": [2]}

    with pytest.raises(ValueError, match="expected 3 sigma value"):
        sampler._build_stages(None, [4, 3, 2, 1], 4)


def _scheduler_chain_sampler(multi, switch_ats, sources):
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    sampler.definition = {"samplers": ["Euler", "Heun"], "switch_ats": switch_ats, "schedulers": list(sources)}
    sampler._sigmas_for_scheduler = lambda _p, _source_steps, _sampler_name, scheduler_name: sources[scheduler_name]
    return sampler


def test_scheduler_stage_split_preserves_continuous_boundary_sigma(multi):
    sampler = _scheduler_chain_sampler(multi, [2], {
        "Karras": torch.tensor([10.0, 9.0, 8.0, 7.0, 0.0]),
        "Exponential": torch.tensor([100.0, 90.0, 80.0, 70.0, 0.0]),
    })

    stages = sampler._build_stages(types.SimpleNamespace(), torch.tensor([10.0, 9.0, 8.0, 7.0, 0.0]), steps=4)

    torch.testing.assert_close(stages[0][2], torch.tensor([10.0, 9.0, 8.0]))
    # The handoff sigma (8) is below the later stage's last positive sigma (70), so the stage is scaled down whole
    # instead of rising from 8 back up to 70.
    torch.testing.assert_close(stages[1][2], torch.tensor([8.0, 7.0, 0.0]))


def test_scheduler_stage_split_keeps_non_rising_splice_bit_identical(multi):
    sampler = _scheduler_chain_sampler(multi, [2], {
        "Karras": torch.tensor([10.0, 9.0, 8.0, 7.0, 0.0]),
        "Exponential": torch.tensor([12.0, 9.5, 8.5, 3.0, 0.0]),
    })

    stages = sampler._build_stages(types.SimpleNamespace(), torch.tensor([10.0, 9.0, 8.0, 7.0, 0.0]), steps=4)

    assert torch.equal(stages[1][2], torch.tensor([8.0, 3.0, 0.0]))


def test_scheduler_stage_split_rebases_rising_handoff_in_log_sigma(multi):
    # "Multi: oi" img2img: Euler a [Exponential] ends at 0.1011, DPM++ 2M SDE [Align Your Steps] stage starts at 0.234.
    sampler = _scheduler_chain_sampler(multi, [1], {
        "Exponential": torch.tensor([0.2, 0.1011, 0.09, 0.05, 0.02, 0.01, 0.0]),
        "Karras": torch.tensor([0.5, 0.234, 0.1626, 0.113, 0.0572, 0.029, 0.0]),
    })

    stage = sampler._build_stages(types.SimpleNamespace(), torch.tensor([0.2, 0.1011, 0.09, 0.05, 0.02, 0.01, 0.0]), steps=6)[1][2]

    assert float(stage[0]) == float(torch.tensor(0.1011))
    assert float(stage[-2]) == pytest.approx(0.029, abs=5e-7)
    assert float(stage[-1]) == 0.0
    assert bool((stage[1:] < stage[:-1]).all())
    torch.testing.assert_close(stage, torch.tensor([0.1011, 0.0812, 0.0654, 0.0435, 0.029, 0.0]), atol=2e-4, rtol=0)


@pytest.mark.parametrize("second,rebased", [(0.4469, True), (0.445, True), (0.43, False)])
def test_scheduler_stage_split_rebases_a_first_step_that_almost_stands_still(multi, second, rebased):
    """Later multistep SDE steps scale the first one's noise by the inverse of its length ("Multi: oi2" at 10 steps)."""
    own = torch.tensor([1.1, second, 0.1692, 0.029, 0.0])
    stage = multi._splice_handoff_sigma(own, torch.tensor(0.4469))

    assert float(stage[0]) == float(torch.tensor(0.4469))
    assert float(stage[-1]) == 0.0
    if rebased:
        first, following = (stage[:2] / stage[1:3]).log()
        assert float(first / following) > 0.5
        assert float(stage[-2]) == pytest.approx(0.029, abs=5e-7)
    else:
        assert torch.equal(stage[1:], own[1:])


def test_stage_sigma_validation_rejects_rising_or_non_finite_sigmas(multi):
    with pytest.raises(ValueError, match="rise"):
        multi._validate_stage_sigmas(torch.tensor([0.0, 0.5, 0.0]), 0, 2, "Euler", None)
    with pytest.raises(ValueError, match="non-finite"):
        multi._validate_stage_sigmas(torch.tensor([1.0, float("nan"), 0.0]), 0, 2, "Euler", None)


def _brownian_chain(multi, monkeypatch, samplers, switch_ats, sigmas):
    """Run a chain whose stage functions record the noise sampler they get; create_noise_sampler records its sigmas."""
    created, received = [], []
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    sampler.definition = {"name": "Multi: brownian", "samplers": samplers, "switch_ats": switch_ats}
    sampler.last_latent = None
    sampler.model_wrap_cfg = types.SimpleNamespace()
    sampler.stop_at = None
    sampler.eta = 1.0
    sampler.create_noise_sampler = lambda _x, noise_sigmas, _p: created.append(noise_sigmas) or f"tree{len(created)}"

    def stage(name):
        def run(_model, x, sigmas=None, noise_sampler=None, **_kwargs):
            received.append((name, sigmas.tolist(), noise_sampler))
            return x
        return run

    for funcname in ("sample_euler", "sample_dpmpp_2m_sde", "sample_heun"):
        monkeypatch.setattr(multi.k_diffusion.sampling, funcname, stage(funcname))
    p = types.SimpleNamespace(extra_generation_params={})
    sampler._run_chain(p, torch.zeros(1), "cond", "uncond", sigmas=torch.tensor(sigmas), steps=len(sigmas) - 1)
    return created, received


def test_every_call_of_a_chain_maps_to_its_own_step(multi, monkeypatch):
    # Heun calls the model twice per step, Euler once; an average rate over the chain would put the stages' steps wrong.
    sampler_step = load_source("sampler_step_under_test", "modules/sd_sampler_step.py").sampler_step
    monkeypatch.setattr(multi.sd_samplers_kdiffusion.k_diffusion_samplers_map["Heun"], "total_steps", lambda steps: 2 * steps, raising=False)
    sampler = multi.MultiKDiffusionSampler(None, {"name": "Multi: mixed", "samplers": ["Euler", "Heun", "Euler"], "switch_ats": [4, 6]})
    mapped, expected = [], []

    def stage(calls_per_step):
        def run(cfg, x, sigmas=None, callback=None, **_kwargs):
            for i in range(len(sigmas) - 1):
                for _ in range(calls_per_step):
                    mapped.append(sampler_step(cfg))
                    cfg.step += 1
                callback({"i": i})
                expected.extend([multi.state.sampling_step] * calls_per_step)
            return x
        return run

    monkeypatch.setattr(multi.k_diffusion.sampling, "sample_euler", stage(1))
    monkeypatch.setattr(multi.k_diffusion.sampling, "sample_heun", stage(2))
    p = types.SimpleNamespace(extra_generation_params={})
    sampler._run_chain(p, torch.zeros(1), "cond", "uncond", sigmas=torch.linspace(9.0, 0.0, 10), steps=9)
    assert mapped == expected == [0, 1, 2, 3, 4, 4, 5, 5, 6, 7, 8]


def _per_stage_interval(sigmas):
    """The interval Sampler.create_noise_sampler derives from the sigmas it is given."""
    sigmas = torch.as_tensor(sigmas)
    return sigmas[sigmas > 0].min(), sigmas.max()


def test_single_brownian_stage_gets_the_noise_sampler_of_its_own_schedule(multi, monkeypatch):
    # "Multi: oi2"-shaped: one Brownian stage between two non-Brownian ones.
    sigmas = [14.6, 9.1, 5.2, 3.0, 1.7, 0.9, 0.42, 0.2, 0.0]
    created, received = _brownian_chain(multi, monkeypatch, ["Euler", "DPM++ 2M SDE", "Euler"], [3, 6], sigmas)

    assert len(created) == 1
    stage_sigmas = torch.tensor(sigmas[3:7])
    # Bit-identical interval to the old per-stage construction from that stage's own sigmas.
    for union_end, stage_end in zip(_per_stage_interval(created[0]), _per_stage_interval(stage_sigmas)):
        assert union_end.dtype == stage_end.dtype and torch.equal(union_end, stage_end)
    assert [(name, noise) for name, _sigmas, noise in received] == [("sample_euler", None), ("sample_dpmpp_2m_sde", "tree1"), ("sample_euler", None)]


def test_brownian_stages_share_one_noise_sampler_over_their_union(multi, monkeypatch):
    sigmas = [14.6, 9.1, 5.2, 3.0, 1.7, 0.9, 0.42, 0.2, 0.0]
    created, received = _brownian_chain(multi, monkeypatch, ["DPM++ 2M SDE", "Euler", "DPM++ 2M SDE"], [2, 5], sigmas)

    assert len(created) == 1
    low, high = _per_stage_interval(created[0])
    assert (float(low), float(high)) == (float(torch.tensor(0.2)), float(torch.tensor(14.6)))
    brownian = [(stage_sigmas, noise) for name, stage_sigmas, noise in received if name == "sample_dpmpp_2m_sde"]
    assert [noise for _sigmas, noise in brownian] == ["tree1", "tree1"]
    # Every sigma a Brownian stage queries lies in the shared tree's interval (no torchsde out-of-range query).
    queried = [sigma for stage_sigmas, _noise in brownian for sigma in stage_sigmas if sigma > 0]
    assert all(float(low) <= sigma <= float(high) for sigma in queried)


def test_brownian_stages_get_independent_noise_from_the_shared_tree(monkeypatch):
    """With the real k-diffusion BrownianTreeNoiseSampler: per-stage trees with the same seed replay correlated noise
    in the later stage; one tree over the union does not."""
    from test.helpers import add_repositories_to_sys_path
    add_repositories_to_sys_path("k-diffusion")
    sampling = pytest.importorskip("k_diffusion.sampling")
    if not hasattr(sampling, "BrownianTreeNoiseSampler"):  # the harness stub is installed by the `multi` fixture only
        pytest.skip("k-diffusion not available")
    # The tree's entropy source, seeded as webui's replacement (devices.randn_local) seeds it, independent of whichever
    # modules.devices other tests left that replacement bound to.
    brownian_interval = pytest.importorskip("torchsde._brownian.brownian_interval")
    monkeypatch.setattr(brownian_interval, "_randn", lambda size, dtype, device, seed: torch.randn(size, generator=torch.Generator().manual_seed(int(seed))).to(device=device, dtype=dtype))
    x = torch.zeros(1, 4, 32, 32)
    full = sampling.get_sigmas_exponential(15, 0.0292, 14.6146)
    first, second = full[:8], full[7:]

    def tree(sigmas):
        return sampling.BrownianTreeNoiseSampler(x, *_per_stage_interval(sigmas), seed=[12345])

    def noise(sampler, sigmas):
        return [sampler(sigmas[i], sigmas[i + 1]).flatten() for i in range(len(sigmas) - 2)]

    def max_correlation(a, b):
        return max(abs(torch.corrcoef(torch.stack([u, v]))[0, 1].item()) for u in a for v in b)

    per_stage = max_correlation(noise(tree(first), first), noise(tree(second), second))
    shared = tree(torch.cat([first, second]))
    union = max_correlation(noise(shared, first), noise(shared, second))

    assert per_stage > 0.5
    assert union < 0.1


def test_multi_sampler_data_propagates_penultimate_sigma_discard(multi):
    data = multi._sampler_data_for({"name": "Multi: dpm2", "samplers": ["Euler", "DPM2"], "switch_ats": [1]})

    assert data.options["discard_next_to_last_sigma"] is True


def test_terminal_one_step_dpmpp_2m_sde_stage_runs_the_sampler_function(multi, monkeypatch):
    # The sampler function owns the [sigma, 0] fix (modules/sd_samplers_extra.py), so the chain must not special-case it.
    calls = []

    def sample_euler(model, x, extra_args=None, disable=False, callback=None):
        calls.append(("Euler", None, extra_args))
        callback({"x": x, "i": 0, "sigma": 1, "sigma_hat": 1})
        return x

    def sample_dpmpp_2m_sde(model, x, extra_args=None, disable=False, callback=None, sigmas=None, **kwargs):
        calls.append(("DPM++ 2M SDE", sigmas.tolist(), extra_args))
        return "denoised"

    monkeypatch.setattr(multi.k_diffusion.sampling, "sample_euler", sample_euler)
    monkeypatch.setattr(multi.k_diffusion.sampling, "sample_dpmpp_2m_sde", sample_dpmpp_2m_sde)

    class FakeModelWrapCfg:
        def __call__(self, x, sigma, **kwargs):
            return "denoised"

    p = types.SimpleNamespace(cfg_scale=7.0, extra_generation_params={})
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    sampler.definition = {"name": "Multi: test", "samplers": ["Euler", "DPM++ 2M SDE"], "switch_ats": [1]}
    sampler.last_latent = None
    sampler.model_wrap_cfg = FakeModelWrapCfg()
    sampler.stop_at = None

    sampler.create_noise_sampler = lambda _x, _sigmas, _p: None
    result = sampler._run_chain(p, "latent", "cond", "uncond", sigmas=torch.tensor([2.0, 1.0, 0.0]), steps=2, image_conditioning="image_cond")

    assert result == "denoised"
    assert sampler.last_latent == "denoised"
    # Every stage gets the extra args the base sampler builds for this request.
    extra_args = {"p": p, "cond": "cond", "uncond": "uncond", "image_cond": "image_cond"}
    assert calls == [("Euler", None, extra_args), ("DPM++ 2M SDE", [1, 0], extra_args)]
    assert all(call[2] is sampler.sampler_extra_args for call in calls)
    assert p.extra_generation_params["Sampler chain"] == "Euler@0-1 -> DPM++ 2M SDE@1-2"


@pytest.mark.parametrize("interrupted", [False, True])
def test_multi_sampler_exposes_failure_and_preserves_interrupt_results(multi, monkeypatch, interrupted):
    partial = object()
    error = multi.sd_samplers_common.InterruptedException if interrupted else RecursionError

    def stop(_model, _x, **_kwargs):
        raise error("sampling stopped")

    monkeypatch.setattr(multi.k_diffusion.sampling, "sample_euler", stop)
    sampler = multi.MultiKDiffusionSampler(None, {"name": "Multi: test", "samplers": ["Euler", "Heun"], "switch_ats": [1]})
    p = types.SimpleNamespace(cfg_scale=7.0, extra_generation_params={})

    def sample():
        return sampler._run_chain(p, partial, "cond", "uncond", sigmas=torch.tensor([2.0, 1.0, 0.0]), steps=2)

    if interrupted:
        assert sample() is partial
    else:
        with pytest.raises(RecursionError, match="sampling stopped"):
            sample()


def _float_images_to_uint8():
    """modules.sd_samplers_common.float_images_to_uint8, compiled alone (the harness stubs that module)."""
    return _core_source(("float_images_to_uint8",), {"torch": torch})["float_images_to_uint8"]


def test_snapshots_round_to_uint8_like_generated_images(multi, monkeypatch, tmp_path):
    # -1 + 63.6 / 127.5 is code value 63.6: truncation gave 63, rounding gives 64; the ends map to 0 and 255.
    decoded = torch.tensor([-1.0, -1.0 + 63.6 / 127.5, 1.0]).view(1, 3, 1, 1).expand(1, 3, 2, 2).contiguous()
    monkeypatch.setattr(multi.sd_samplers_common, "samples_to_images_tensor", lambda latent, approximation=None: decoded)
    monkeypatch.setattr(multi.sd_samplers_common, "float_images_to_uint8", _float_images_to_uint8(), raising=False)
    saved = []
    image = types.SimpleNamespace(save=lambda path: saved.append(path))
    monkeypatch.setattr(multi, "Image", types.SimpleNamespace(fromarray=lambda array: saved.append(array) or image))
    monkeypatch.setattr(multi, "SNAPSHOT_ROOT", tmp_path)
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    p = types.SimpleNamespace(openclaw_multi_sampler_snapshots={"enabled": True, "dir": str(tmp_path)})

    sampler._save_snapshot(p, torch.zeros(1, 4, 1, 1), step=0, final=True)

    array, path = saved
    assert path == tmp_path / "final.png"
    assert array.shape == (2, 2, 3) and array.dtype.name == "uint8"
    assert array[0, 0].tolist() == [0, 64, 255]


def test_reregistering_never_drops_a_chain_that_stays_registered(multi, monkeypatch):
    # Saving a custom chain re-registers every chain from an API call that does not wait for queue_lock, while
    # generations resolve sampler names: a chain that stays registered must never be absent, not even briefly.
    keep = {"name": "Multi: keep", "samplers": ["Euler", "DPM2"], "switch_ats": [1]}
    gone = {"name": "Multi: gone", "samplers": ["Euler", "DPM2"], "switch_ats": [1]}
    monkeypatch.setattr(multi, "_load_custom_defs", lambda: [keep, gone])
    multi._register_definitions()
    registry = multi.sd_samplers
    watched = WatchingDict(registry.all_samplers_map, watch="Multi: keep")
    monkeypatch.setattr(registry, "all_samplers_map", watched)
    before = watched["Multi: keep"]

    monkeypatch.setattr(multi, "_load_custom_defs", lambda: [{**keep, "switch_ats": [2]}])
    multi._register_definitions()

    assert watched.missing_after == []
    assert watched["Multi: keep"] is not before and "Multi: gone" not in watched
    assert [s.name for s in registry.all_samplers].count("Multi: keep") == 1
    assert "Multi: gone" not in [s.name for s in registry.all_samplers]


def test_denoise_ramp_helper_is_not_imported_as_fallback(multi):
    original_sample_img2img = multi.sd_samplers_kdiffusion.KDiffusionSampler.sample_img2img

    assert multi._load_denoise_ramp_func() is None

    assert multi.sd_samplers_kdiffusion.KDiffusionSampler.sample_img2img is original_sample_img2img
    assert multi._DENOISE_RAMP_FUNC_LOADED


def test_denoise_ramp_helper_uses_loaded_script_module(multi, monkeypatch):
    target = EXT_ROOT.parent / "openclaw-denoise-ramp" / "scripts" / "openclaw_denoise_ramp.py"

    def ramp(*_args, **_kwargs):
        return None

    monkeypatch.setattr(multi.script_loading, "loaded_scripts", {str(target): types.SimpleNamespace(ramp_sigmas_for_img2img=ramp)})

    assert multi._load_denoise_ramp_func() is ramp


def test_custom_sampler_mutating_routes_hold_registration_lock():
    source = SCRIPT_PATH.read_text()
    preview_marker = '    @app.post("/sdapi/v1/openclaw/multi-sampler/preview")'
    delete_block = source[source.index("    @app.delete"):source.index(preview_marker)]
    preview_block = source[source.index(preview_marker):source.index("\n\n_register_definitions()")]

    assert "with _LOCK:" in delete_block
    assert "_save_custom_defs(defs)" in delete_block
    assert delete_block.index("with _LOCK:") < delete_block.index("_save_custom_defs(defs)")
    assert "with _LOCK:" in preview_block
    assert "_TRANSIENT_DEFS[PREVIEW_NAME] = definition" in preview_block
    assert preview_block.index("with _LOCK:") < preview_block.index("_TRANSIENT_DEFS[PREVIEW_NAME] = definition")


def _recording_core_get_sigmas(multi, monkeypatch):
    """The core get_sigmas contract the chain relies on: it reads p.hr_scheduler in the hires pass and p.scheduler
    otherwise, and records the schedule label plus option-derived schedule keys."""
    used = []

    def get_sigmas(self, p, steps):
        scheduler = p.hr_scheduler if p.is_hr_pass else p.scheduler
        used.append(scheduler)
        p.extra_generation_params["Hires schedule type" if p.is_hr_pass else "Schedule type"] = scheduler
        p.extra_generation_params["Schedule rho"] = 5.0
        return torch.linspace(float(steps), 0.0, steps + 1)

    monkeypatch.setattr(multi.sd_samplers_kdiffusion.KDiffusionSampler, "get_sigmas", get_sigmas)
    return used


@pytest.mark.parametrize("is_hr_pass", [False, True])
def test_stage_scheduler_applies_in_both_passes_and_keeps_the_request_schedulers(multi, monkeypatch, is_hr_pass):
    used = _recording_core_get_sigmas(multi, monkeypatch)
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    sampler.config = "base config"
    p = types.SimpleNamespace(is_hr_pass=is_hr_pass, scheduler="Karras", hr_scheduler="Normal", extra_generation_params={})

    sampler._sigmas_for_scheduler(p, 4, "Euler", "Exponential")

    assert used == ["Exponential"]
    assert (p.scheduler, p.hr_scheduler, sampler.config) == ("Karras", "Normal", "base config")


def test_stage_schedule_calls_keep_schedule_keys_but_not_the_stage_label(multi, monkeypatch):
    _recording_core_get_sigmas(multi, monkeypatch)
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    sampler.config = None
    first = types.SimpleNamespace(is_hr_pass=False, scheduler="Automatic", hr_scheduler=None, extra_generation_params={"Seed": 1})
    hires = types.SimpleNamespace(is_hr_pass=True, scheduler="Automatic", hr_scheduler="Automatic",
                                  extra_generation_params={"Schedule type": "Karras", "Hires schedule type": None, "Seed": 1})

    sampler._sigmas_for_scheduler(first, 4, "Euler", "Exponential")
    sampler._sigmas_for_scheduler(hires, 4, "Euler", "Exponential")

    # The option-derived schedule key survives; the stage label neither replaces nor adds the request's.
    assert first.extra_generation_params == {"Seed": 1, "Schedule rho": 5.0}
    assert hires.extra_generation_params == {"Schedule type": "Karras", "Hires schedule type": None, "Seed": 1, "Schedule rho": 5.0}
    assert list(hires.extra_generation_params) == ["Schedule type", "Hires schedule type", "Seed", "Schedule rho"]


def _stage_kwargs(multi, p, funcname, func):
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    sampler.eta = 1.0
    return sampler._build_stage_kwargs(p=p, func=func, funcname=funcname, config=types.SimpleNamespace(options={}),
                                       sigmas=torch.tensor([2.0, 1.0, 0.0]), stage_steps=2)


def test_stage_sigma_params_take_the_request_over_the_settings_and_are_recorded(multi, monkeypatch):
    monkeypatch.setattr(multi.shared.opts, "s_churn", 0.3)
    monkeypatch.setattr(multi.shared.opts, "s_noise", 0.8)
    p = types.SimpleNamespace(s_churn=0.5, s_tmin=0.0, s_tmax=float("inf"), s_noise=0.9, extra_generation_params={})

    euler = _stage_kwargs(multi, p, "sample_euler", lambda model, x, sigmas=None, s_churn=0., s_tmin=0., s_tmax=float("inf"), s_noise=1.: x)
    sde = _stage_kwargs(multi, p, "sample_dpmpp_2m_sde", lambda model, x, sigmas=None, eta=1., s_noise=1., noise_sampler=None: x)

    assert {key: euler[key] for key in ("s_churn", "s_noise")} == {"s_churn": 0.5, "s_noise": 0.9}
    assert "s_tmin" not in euler and "s_tmax" not in euler
    assert sde["s_noise"] == 0.9
    assert p.extra_generation_params == {"Sigma churn": 0.5, "Sigma noise": 0.9}


def test_stage_sigma_params_at_the_defaults_pass_nothing(multi):
    """Production settings (s_noise 1, s_churn/s_tmin/s_tmax 0): the stage functions run on their own defaults."""
    p = types.SimpleNamespace(s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0, extra_generation_params={})

    kwargs = _stage_kwargs(multi, p, "sample_euler", lambda model, x, sigmas=None, s_churn=0., s_tmin=0., s_tmax=float("inf"), s_noise=1.: x)

    assert not {"s_churn", "s_tmin", "s_tmax", "s_noise"} & set(kwargs)
    assert p.extra_generation_params == {}


@pytest.fixture
def snapshot_root(multi, monkeypatch, tmp_path):
    root = tmp_path / "data" / "snapshots"
    root.mkdir(parents=True)
    monkeypatch.setattr(multi, "SNAPSHOT_ROOT", root)
    return root.resolve()


def _process_snapshot_dir(multi, snapshot_dir):
    p = types.SimpleNamespace()
    multi.OpenClawMultiSamplerScript().process(p, enabled=True, snapshot_dir=snapshot_dir)
    return p.openclaw_multi_sampler_snapshots["dir"]


def test_snapshot_dir_inside_the_root_is_accepted(multi, snapshot_root):
    # The preview route hands out SNAPSHOT_ROOT / run_id; relative names are taken under the root.
    assert _process_snapshot_dir(multi, str(snapshot_root / "run-1")) == str(snapshot_root / "run-1")
    assert _process_snapshot_dir(multi, "run-2/sub") == str(snapshot_root / "run-2" / "sub")


@pytest.mark.parametrize("escape", ["../outside", "run/../../outside", "/tmp/elsewhere", "{root}/../outside", "link/inside"])
def test_snapshot_dir_outside_the_root_fails_the_request(multi, snapshot_root, tmp_path, escape):
    outside = tmp_path / "outside"
    outside.mkdir()
    (snapshot_root / "link").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="must be inside"):
        _process_snapshot_dir(multi, escape.format(root=snapshot_root))
    assert list(outside.iterdir()) == []


def test_snapshot_writes_recheck_the_directory(multi, snapshot_root, tmp_path):
    outside = tmp_path / "outside"
    sampler = object.__new__(multi.MultiKDiffusionSampler)
    p = types.SimpleNamespace(openclaw_multi_sampler_snapshots={"enabled": True, "dir": str(outside)})

    with pytest.raises(ValueError, match="must be inside"):
        sampler._save_snapshot(p, torch.zeros(1, 4, 1, 1), step=0, final=True)
    assert not outside.exists()


def test_disabled_snapshots_ignore_the_directory(multi, snapshot_root):
    p = types.SimpleNamespace()
    multi.OpenClawMultiSamplerScript().process(p, enabled=False, snapshot_dir="/tmp/elsewhere")
    assert p.openclaw_multi_sampler_snapshots == {"enabled": False}


def test_a_request_keeps_the_chain_it_first_resolved(multi, monkeypatch):
    # The chain routes re-register chains without waiting for queue_lock; a sampler is created again for every batch,
    # the hires pass and by Dynamic Thresholding. Each must run the chain the request started with.
    first = {"name": "Multi: oi2", "samplers": ["Euler", "DPM2"], "switch_ats": [1]}
    monkeypatch.setattr(multi, "_load_custom_defs", lambda: [first])
    multi._register_definitions()

    def create_sampler(name):  # as sd_samplers.create_sampler does
        config = multi.sd_samplers.all_samplers_map[name]
        sampler = config.constructor(None)
        sampler.config = config
        return sampler

    p = types.SimpleNamespace(extra_generation_params={})
    first_batch = create_sampler("Multi: oi2")
    first_batch._bind_request_chain(p)
    first_config = first_batch.config

    monkeypatch.setattr(multi, "_load_custom_defs", lambda: [{**first, "samplers": ["Heun", "Euler"]}])
    multi._register_definitions()
    later_batch = create_sampler("Multi: oi2")
    assert later_batch.definition["samplers"] == ["Heun", "Euler"]  # the registry's chain changed

    later_batch._bind_request_chain(p)
    assert later_batch.config.options is first_config.options and later_batch.config.name == "Multi: oi2"
    assert later_batch.definition == first_batch.definition and later_batch.definition["samplers"] == ["Euler", "DPM2"]

    next_request = create_sampler("Multi: oi2")
    next_request._bind_request_chain(types.SimpleNamespace(extra_generation_params={}))
    assert next_request.definition["samplers"] == ["Heun", "Euler"]


def test_dynamic_thresholding_batches_keep_the_chain_the_request_resolved(multi, monkeypatch):
    # Incantations Dynamic Thresholding registers a renamed copy of the chain sampler per batch
    # ("<chain>_dynthres<N>", via SamplerData._replace) and creates the sampler from it: every batch has another
    # config.name, so the request's snapshot must be keyed by the chain, not the sampler name.
    first = {"name": "Multi: oi2", "samplers": ["Euler", "DPM2"], "switch_ats": [1]}
    monkeypatch.setattr(multi, "_load_custom_defs", lambda: [first])
    multi._register_definitions()
    last_id = 0

    def dt_create_sampler():  # DT's make_sampler, then sd_samplers.create_sampler on the renamed sampler
        nonlocal last_id
        last_id += 1
        base = multi.sd_samplers.all_samplers_map["Multi: oi2"]
        config = base._replace(name=f"Multi: oi2_dynthres{last_id}", constructor=lambda model: base.constructor(model))
        sampler = config.constructor(None)
        sampler.config = config
        return sampler

    p = types.SimpleNamespace(extra_generation_params={})
    first_batch = dt_create_sampler()
    first_batch._bind_request_chain(p)
    first_options = first_batch.config.options

    monkeypatch.setattr(multi, "_load_custom_defs", lambda: [{**first, "samplers": ["Heun", "Euler"], "switch_ats": [2]}])
    multi._register_definitions()
    second_batch = dt_create_sampler()
    assert second_batch.definition["samplers"] == ["Heun", "Euler"]  # the registry's chain changed
    assert second_batch.config.options != first_options

    second_batch._bind_request_chain(p)
    assert list(p.openclaw_multi_sampler_chains) == ["Multi: oi2"]
    assert second_batch.definition == first_batch.definition and second_batch.definition["samplers"] == ["Euler", "DPM2"]
    assert second_batch.config.options is first_options
    assert second_batch.config.name == "Multi: oi2_dynthres2" and isinstance(second_batch.config, multi.MultiSamplerData)
    assert second_batch.config.total_steps(4) == first_batch.config.total_steps(4)


def test_a_hires_chain_that_differs_is_recorded_under_hires_keys(multi):
    p = types.SimpleNamespace(is_hr_pass=False, extra_generation_params={})
    first_pass = {"Sampler chain": "Euler@0-2 -> DPM2@2-4", "Sampler chain scheduler": "karras"}
    multi._record_chain_infotext(p, first_pass)

    p.is_hr_pass = True
    multi._record_chain_infotext(p, dict(first_pass))  # the same chain: recorded once
    assert p.extra_generation_params == first_pass

    hires = {"Sampler chain": "Heun@0-3 -> Euler@3-6", "Sampler chain schedulers": "Karras -> Exponential"}
    multi._record_chain_infotext(p, hires)
    assert p.extra_generation_params == {
        **first_pass,
        "Hires sampler chain": "Heun@0-3 -> Euler@3-6",
        "Hires sampler chain schedulers": "Karras -> Exponential",
    }


def test_a_hires_chain_after_a_plain_first_pass_is_recorded_under_hires_keys(multi):
    p = types.SimpleNamespace(is_hr_pass=True, extra_generation_params={"Sampler": "Euler"})
    multi._record_chain_infotext(p, {"Sampler chain": "Heun@0-3 -> Euler@3-6"})
    assert p.extra_generation_params == {"Sampler": "Euler", "Hires sampler chain": "Heun@0-3 -> Euler@3-6"}


@pytest.mark.parametrize("last_count", [15, 16, 17])
def test_mixed_scheduler_chain_consumes_final_schedulers_actual_terminal(multi, last_count):
    first = torch.linspace(16., 0., 17)
    last = torch.linspace(12., 0., last_count + 1)
    sampler = _scheduler_chain_sampler(multi, [4], {"Karras": first, "Exponential": last})
    requested = []

    def schedule(_p, steps, sampler_name, scheduler_name):
        requested.append((steps, sampler_name, scheduler_name))
        return last

    sampler._sigmas_for_scheduler = schedule
    stages = sampler._build_stages(None, first, 16)
    assert requested == [(16, "Heun", "Exponential")]
    assert torch.equal(stages[0][2], first[:5])
    assert stages[-1][2][-1] == 0
    assert stages[-1][3:] == (4, last_count)
    assert len(stages[-1][2]) == last_count - 4 + 1


def test_shared_ddim_schedule_counts_its_terminal_transition_and_progress(multi, monkeypatch):
    # DDIM indexes [1, 63, ..., 993] for a 1000-row table and 16 requested steps.
    table = torch.linspace(0.01, 10., 1000)
    sigmas = torch.cat((table[1::1000 // 16].flip(0), torch.zeros(1)))
    assert len(sigmas) == 18
    sampler = multi.MultiKDiffusionSampler(None, {"name": "Multi: test", "samplers": ["Euler", "Heun"], "switch_ats": [3]})
    terminal = []

    def sample(_model, x, sigmas, **kwargs):
        terminal.append(sigmas[-1].item())
        return x

    monkeypatch.setattr(multi.k_diffusion.sampling, "sample_euler", sample)
    monkeypatch.setattr(multi.k_diffusion.sampling, "sample_heun", sample)
    p = types.SimpleNamespace(extra_generation_params={})
    sampler._run_chain(p, torch.zeros(1), None, None, sigmas, 16)
    assert terminal == [sigmas[3].item(), 0.0]
    assert sampler.model_wrap_cfg.steps == multi.state.sampling_steps == 17
    assert p.extra_generation_params["Sampler chain"] == "Euler@0-3 -> Heun@3-17"
