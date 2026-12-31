"""modules/video/speed/steps.py: which steps of a video EasyCache leaves out, and what it puts in their place."""
import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
SOURCE = Path(__file__).resolve().parents[1] / "modules" / "video" / "speed" / "steps.py"
SIZES = [600, 40]
LIMIT = 0.2


@pytest.fixture
def engine(monkeypatch):
    """The module with a stand-in for the parts of the engine it uses, whose node takes one step after the other."""
    told = []
    server = types.SimpleNamespace(client_id="page", send_sync=lambda *message: told.append(message))
    for name, parts in {"comfy": {}, "comfy.patcher_extension": {"WrappersMP": types.SimpleNamespace(OUTER_SAMPLE="outer", PREDICT_NOISE="predict")}, "comfy_execution": {},
                        "comfy_execution.utils": {"get_executing_context": lambda: types.SimpleNamespace(prompt_id="job")}, "server": {"PromptServer": types.SimpleNamespace(instance=server)}}.items():
        module = types.ModuleType(name)
        vars(module).update(parts)
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("video_speed_steps", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Model:
        def __init__(self):
            self.wrappers = {}

        def clone(self):
            return Model()

        def add_wrapper_with_key(self, kind, key, wrapper):
            self.wrappers[kind] = wrapper

    def run(predictions, sizes=SIZES, model=None):
        """predictions: what the model would say at each step. Returns the steps it was asked for and what the sampler got at each."""
        model = model or module.SpeedSteps().patch(Model(), LIMIT)[0]
        count, asked, got = len(predictions), [], []
        sigmas = torch.linspace(1, 0, count + 1)

        def sample(noise, latent_image, sampler, sigmas, *_, latent_shapes, **__):
            for i, prediction in enumerate(predictions):
                def ask(x, timestep, i=i, prediction=prediction):
                    asked.append(i + 1)
                    return prediction.clone()
                got.append(model.wrappers["predict"](ask, noise, sigmas[i:i + 1]))
            return got[-1]

        noise = torch.zeros_like(predictions[0])
        model.wrappers["outer"](sample, noise, noise, None, sigmas, None, None, True, 1, latent_shapes=[torch.Size((1, 1, size)) for size in sizes])
        return asked, got

    module.run, module.told, module.Model = run, told, Model
    return module


def clip(moves, sizes=SIZES):
    """Predictions whose streams each turn by the given angles from step to step: they move by about that much, relative to their length."""
    torch.manual_seed(1)
    planes = [torch.linalg.qr(torch.randn(size, 2))[0] for size in sizes]
    angles = [[sum(part) for part in zip((0,) * len(sizes), *moves[:i])] for i in range(len(moves) + 1)]
    return [torch.cat([plane @ torch.tensor([math.cos(angle), math.sin(angle)]) for plane, angle in zip(planes, step)]).view(1, 1, -1) for step in angles]


def test_a_clip_that_keeps_changing_gets_every_step(engine):
    predictions = clip([(0.6, 0.6)] * 7)
    asked, got = engine.run(predictions)
    assert asked == list(range(1, 9)) and engine.told == []
    assert all(torch.equal(a, b) for a, b in zip(got, predictions))


def test_a_clip_that_has_settled_leaves_out_steps_but_never_the_first_two_or_the_last(engine):
    asked, got = engine.run(clip([(0.01, 0.01)] * 19))
    assert asked[:2] == [1, 2] and asked[-1] == 20
    assert len(asked) < 10
    assert engine.told == [("speed_skipped", {"prompt_id": "job"}, "page")] * (20 - len(asked))
    assert len(got) == 20 and all(step.shape == got[0].shape for step in got)


def test_the_expected_change_adds_up_until_a_step_is_made(engine):
    asked, got = engine.run(clip([(LIMIT * 0.45, 0)] * 11))
    assert asked == [1, 2, 5, 8, 11, 12]  # two in a row reach 0.9 of the limit, a third would go past it
    assert all(step.isfinite().all() for step in got)  # also of the sound, which stands still here


def test_the_sound_keeps_late_steps_that_the_pictures_would_not_need(engine):
    quiet, _ = engine.run(clip([(0.03, 0.03)] * 19))
    loud, _ = engine.run(clip([(0.03, 0.25)] * 19))
    assert {17, 18, 19} <= set(loud) and not {17, 18, 19} <= set(quiet)


def test_a_change_that_carries_on_is_carried_on(engine):
    predictions = clip([(0.04, 0.02)] * 15)
    asked, got = engine.run(predictions)
    foretold = [i for i in range(asked[2], 16) if i + 1 not in asked]  # from the third step made, the first that shows whether a change carries on
    assert foretold
    for i in foretold:
        last = max(step for step in asked if step <= i) - 1
        assert (got[i] - predictions[i]).norm() < 0.5 * (predictions[last] - predictions[i]).norm()


def test_a_clip_without_sound_and_a_second_run_of_the_same_node(engine):
    node = engine.SpeedSteps().patch(engine.Model(), LIMIT)[0]
    first = engine.run(clip([(0.02,)] * 7, [600]), [600], node)
    second = engine.run(clip([(0.02,)] * 7, [600]), [600], node)
    assert first[0] == second[0] and len(first[0]) < 8
    assert all(torch.equal(a, b) for a, b in zip(first[1], second[1]))
