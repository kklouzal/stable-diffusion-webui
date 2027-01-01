"""A clip that grows between two steps (modules/video/speed/grow.py).  Needs the video engine (repositories/ComfyUI) and its packages on PYTHONPATH, which takes a pytest process of its own."""
import importlib.util
import math
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
options = pytest.importorskip("comfy.options")
SPEED = Path(__file__).resolve().parents[1] / "modules" / "video" / "speed"


@pytest.fixture(scope="module")
def grow():
    options.enable_args_parsing(False)
    if not torch.cuda.is_available():
        importlib.import_module("comfy.cli_args").args.cpu = True
    spec = importlib.util.spec_from_file_location("video_speed_grow", SPEED / "grow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_enlarging_keeps_what_there_is_and_can_be_undone(grow):
    up = grow.enlarge(30, 48)
    assert torch.allclose(up.T @ up, torch.eye(30), atol=1e-5)
    flat = up @ torch.ones(30)
    assert torch.allclose(flat, flat[:1].expand(48), atol=1e-5)  # an even surface stays one


def test_the_small_noise_is_the_coarse_part_of_the_large_one(grow):
    from comfy.nested_tensor import NestedTensor
    import comfy.sample
    sound = torch.zeros(1, 8, 20)
    small, small_sound = grow.SmallNoise(7, 768, 512).generate_noise({"samples": NestedTensor((torch.zeros(1, 24, 9, 20, 30), sound))}).unbind()
    large, large_sound = comfy.sample.prepare_noise(NestedTensor((torch.zeros(1, 24, 9, 32, 48), sound)), 7).unbind()
    assert small.shape == (1, 24, 9, 20, 30) and small_sound.equal(large_sound)
    assert abs(small.std().item() - 1) < 0.01 and abs(small.mean().item()) < 0.01
    down, across = grow.enlarge(20, 32), grow.enlarge(30, 48)
    enlarged = down @ small @ across.T
    assert torch.allclose(down.T @ (large - enlarged) @ across, torch.zeros_like(small), atol=1e-4)  # the rest of the large one has nothing of it


def test_the_clip_grows_without_its_noise_and_the_sound_stays(grow):
    from comfy.nested_tensor import NestedTensor
    random = torch.Generator().manual_seed(3)
    said, off, enlarged, sound, said_sound = (torch.randn(size, generator=random) for size in ((1, 24, 3, 20, 30), (1, 24, 3, 20, 30), (1, 24, 3, 32, 48), (1, 8, 2, 20), (1, 8, 2, 20)))
    noise, sound_noise = grow.SmallNoise(7, 768, 512).generate_noise({"samples": NestedTensor((said, sound))}).unbind()
    noisy = NestedTensor((said + off + 0.95 / 0.05 * noise, sound + 0.95 / 0.05 * sound_noise / 2))  # (1 - s) clip + s noise, divided by 1 - s; the sampler holds twice the sound
    model = types.SimpleNamespace(get_model_object=lambda name: types.SimpleNamespace(audio_scale=2.0))
    given = {"samples": noisy}, {"samples": NestedTensor((said, said_sound))}, {"samples": NestedTensor((enlarged, said_sound))}
    latent, sampler = grow.SpeedGrow().grow(model, *given, torch.tensor([1.0, 0.98, 0.95]), 7)
    clip, kept = latent["samples"].unbind()
    larger = math.sqrt(32 * 48 / (20 * 30)) * grow.enlarge(20, 32) @ off @ grow.enlarge(30, 48).T  # cosines over more places are lower by this factor
    assert torch.allclose(clip, enlarged + larger, atol=1e-4) and torch.allclose(kept, sound, atol=1e-4)
    told = sampler.sampler_function.keywords
    assert told["before"] == pytest.approx(0.98) and told["sound"].equal(2 * said_sound.flatten())


def test_the_sound_goes_on_as_if_the_run_had_not_been_split(grow):
    class Model:
        inner_model = types.SimpleNamespace(model_patcher=types.SimpleNamespace(get_model_object=lambda name: None))

        def __call__(self, x, sigma, **_):
            return torch.tanh(x * 0.7 + sigma[0]) * 0.5

    x, sigmas = torch.randn(1, 1, 100, generator=torch.Generator().manual_seed(1)), torch.tensor([1.0, 0.98, 0.95, 0.9, 0.7, 0.3, 0.0])
    whole = grow.sample_res_multistep(Model(), x.clone(), sigmas, disable=True)
    said = {}
    half = grow.sample_res_multistep(Model(), x.clone(), sigmas[:4], disable=True, callback=lambda state: said.update({state["i"]: state["denoised"]}))
    steps = []
    rest = grow.carry_on(Model(), half, sigmas[3:], disable=True, callback=lambda state: steps.append(state["i"]), before=sigmas[2].item(), sound=said[2].flatten()[60:])
    anew = grow.sample_res_multistep(Model(), half, sigmas[3:], disable=True)
    assert torch.allclose(rest[..., 60:], whole[..., 60:], atol=1e-5) and torch.allclose(rest[..., :60], anew[..., :60], atol=1e-5) and steps == [0, 1, 2]
    assert not torch.allclose(anew, whole, atol=1e-3)  # what the solver remembers does count
