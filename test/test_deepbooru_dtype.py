import contextlib

import pytest
import torch
from PIL import Image

from test.helpers import init_shared

shared = init_shared()

from modules import deepbooru, devices  # noqa: E402


class FakeDeepDanbooru(torch.nn.Module):
    tags = ["1girl", "rating:safe", "outdoors", "sky"]

    def forward(self, x):
        return torch.tensor([[0.9, 0.99, 0.2, 0.7]], dtype=x.dtype)


def test_tag_multi_accepts_bfloat16_model_output(monkeypatch):
    # With --dtype bfloat16 the model output is bf16, which numpy cannot represent.
    monkeypatch.setattr(devices, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(devices, "dtype", torch.bfloat16, raising=False)
    # The subject is the bf16 -> numpy conversion; CUDA autocast would query the (absent) driver on CPU hosts.
    monkeypatch.setattr(devices, "autocast", contextlib.nullcontext)
    for key, value in {"interrogate_deepbooru_score_threshold": 0.5, "deepbooru_use_spaces": True, "deepbooru_escape": False,
                       "deepbooru_sort_alpha": False, "interrogate_return_ranks": True, "deepbooru_filter_tags": ""}.items():
        monkeypatch.setitem(shared.opts.data, key, value)
    tagger = deepbooru.DeepDanbooru()
    tagger.model = FakeDeepDanbooru()

    assert tagger.tag_multi(Image.new("RGB", (64, 64))) == "(1girl:0.898), (sky:0.699)"



def test_cached_deepbooru_validates_checkpoint_before_publication_and_tracks_source(tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    torch.save({}, path)
    monkeypatch.setattr(deepbooru.modelloader, "load_models", lambda **_kwargs: [str(path)])
    monkeypatch.setattr(deepbooru.deepbooru_model, "DeepDanbooruModel", lambda: torch.nn.Linear(1, 1, bias=False))
    monkeypatch.setattr(devices, "dtype", torch.float32)
    tagger = deepbooru.DeepDanbooru()

    with pytest.raises(RuntimeError, match="Missing key"):
        tagger.load()
    assert tagger.model is None

    torch.save({"weight": torch.tensor([[2.0]])}, path)
    tagger.load()
    first = tagger.model
    tagger.load()
    assert tagger.model is first and tagger.model.weight.item() == 2

    replacement = tmp_path / "replacement.pt"
    torch.save({"weight": torch.tensor([[3.0]])}, replacement)
    replacement.replace(path)
    tagger.load()
    assert tagger.model is not first and tagger.model.weight.item() == 3

    monkeypatch.setattr(devices, "dtype", torch.bfloat16)
    tagger.load()
    assert tagger.model.weight.dtype == torch.bfloat16 and tagger.model.weight.item() == 3
