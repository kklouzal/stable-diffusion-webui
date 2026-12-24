"""run_modelmerger's result contract with its only caller, /sdapi/v1/openclaw/model-merge (openclaw-clear-cond-cache):
a list whose last element is the status message, "Failed: ..." for a rejected request."""

import json
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch

from test.helpers import init_shared

shared = init_shared()

from modules import extras, sd_models  # noqa: E402


class RecordingState(SimpleNamespace):
    def __init__(self, events):
        super().__init__(events=events, textinfo=None, job_count=0, sampling_step=0, sampling_steps=0)

    def begin(self, job):
        self.events.append(("begin", job))

    def end(self):
        self.events.append(("end",))

    def nextjob(self):
        pass


def merge(*, primary, secondary="", interp_method="Weighted sum", multiplier=0.25, recipe=False):
    return extras.run_modelmerger(None, primary, secondary, "", interp_method, multiplier, False, "", "safetensors", 0, "None", "", recipe, recipe, False, "{}")


@pytest.fixture
def merge_files(monkeypatch, tmp_path):
    """merge_files(a, b, hashes) merges two state dicts and returns the merged tensors and the file's metadata."""
    monkeypatch.setattr(shared, "state", RecordingState([]))
    monkeypatch.setattr(shared.cmd_opts, "ckpt_dir", str(tmp_path / "out"))
    monkeypatch.setattr(sd_models, "list_models", lambda: None)
    (tmp_path / "out").mkdir()

    def run(a, b, hashes=(None, None), **kwargs):
        checkpoints = {}
        for name, tensors, sha256 in (("a", a, hashes[0]), ("b", b, hashes[1])):
            filename = str(tmp_path / f"{name}.safetensors")
            safetensors.torch.save_file(tensors, filename)
            info = SimpleNamespace(name=f"{name}.safetensors", model_name=name, filename=filename, metadata={}, sha256=None, hash=f"legacy-{name}")
            info.calculate_shorthash = lambda info=info, sha256=sha256: setattr(info, "sha256", sha256)
            checkpoints[name] = info
        monkeypatch.setattr(sd_models, "checkpoints_list", checkpoints)
        [message] = merge(primary="a", secondary="b", **kwargs)
        output = message.removeprefix("Checkpoint saved to ")
        with safetensors.safe_open(output, "pt") as file:
            return safetensors.torch.load_file(output), file.metadata()

    return run


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_checkpoints_are_merged_with_one_rounding(merge_files, dtype):
    generator = torch.Generator().manual_seed(0)
    a = (torch.randn(4096, generator=generator) * 0.03).to(dtype)
    b = (torch.randn(4096, generator=generator) * 0.03).to(dtype)

    merged, _ = merge_files({"model.w": a, "model.steps": torch.tensor([4])}, {"model.w": b, "model.steps": torch.tensor([8])}, multiplier=0.3)

    assert torch.equal(merged["model.w"], (0.7 * a.float() + 0.3 * b.float()).to(dtype))
    assert not torch.equal(merged["model.w"], 0.7 * a + 0.3 * b)  # what rounding after each operation gives
    assert merged["model.steps"].item() == pytest.approx(5.2)


@pytest.mark.parametrize("hashes,keys", [(("aa", "bb"), {"aa", "bb"}), ((None, None), {"a.safetensors", "b.safetensors"})])
def test_the_merge_recipe_names_every_model(merge_files, hashes, keys):
    weights = {"model.w": torch.ones(2)}

    _, metadata = merge_files(weights, weights, hashes, recipe=True)

    recipe = json.loads(metadata["sd_merge_recipe"])
    assert (recipe["primary_model_hash"], recipe["secondary_model_hash"]) == hashes
    assert set(json.loads(metadata["sd_merge_models"])) == keys


def test_rejected_merge_returns_the_failed_message(monkeypatch):
    events = []
    monkeypatch.setattr(shared, "state", RecordingState(events))

    assert merge(primary="") == ["Failed: Merging requires a primary model."]
    assert events == [("begin", "model-merge"), ("end",)]


def test_weighted_sum_saves_the_merge_rescans_checkpoints_and_returns_the_saved_message(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(shared, "state", RecordingState(events))
    monkeypatch.setattr(shared.cmd_opts, "ckpt_dir", str(tmp_path / "out"))
    (tmp_path / "out").mkdir()

    a = {"model.diffusion_model.w": torch.tensor([1.0, 2.0]), "alphas": torch.tensor([5.0])}
    b = {"model.diffusion_model.w": torch.tensor([3.0, 6.0]), "alphas": torch.tensor([7.0])}
    checkpoints = {}
    for name, tensors in (("a", a), ("b", b)):
        filename = str(tmp_path / f"{name}.safetensors")
        safetensors.torch.save_file(tensors, filename)
        checkpoints[name] = SimpleNamespace(name=f"{name}.safetensors", model_name=name, filename=filename, metadata={})
    monkeypatch.setattr(sd_models, "checkpoints_list", checkpoints)
    rescans = []
    monkeypatch.setattr(sd_models, "list_models", lambda: rescans.append(True))

    output = str(tmp_path / "out" / "0.75(a) + 0.25(b).safetensors")
    assert merge(primary="a", secondary="b") == ["Checkpoint saved to " + output]

    merged = safetensors.torch.load_file(output)
    assert torch.equal(merged["model.diffusion_model.w"], 0.75 * a["model.diffusion_model.w"] + 0.25 * b["model.diffusion_model.w"])
    assert torch.equal(merged["alphas"], a["alphas"])  # only keys containing "model" are interpolated
    assert rescans == [True]
    assert events == [("begin", "model-merge"), ("end",)]


def test_a_merge_that_raises_still_ends_the_job(monkeypatch, tmp_path):
    # A failure past the request checks (here: an unreadable checkpoint) used to skip state.end(), so /progress kept
    # reporting a running "model-merge" job and the merge's cached device memory was never released.
    events = []
    monkeypatch.setattr(shared, "state", RecordingState(events))
    monkeypatch.setattr(sd_models, "checkpoints_list", {
        name: SimpleNamespace(name=f"{name}.safetensors", model_name=name, filename=str(tmp_path / f"missing-{name}.safetensors"), metadata={})
        for name in ("a", "b")})

    try:
        merge(primary="a", secondary="b")
    except Exception:
        pass
    else:
        raise AssertionError("merging an unreadable checkpoint must raise")
    assert events == [("begin", "model-merge"), ("end",)]
