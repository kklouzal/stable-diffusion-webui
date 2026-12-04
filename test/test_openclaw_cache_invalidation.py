import os
import struct
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from safetensors.torch import save_file

from test.helpers import init_shared

shared = init_shared()

from modules import cache as cache_module, hashes, openclaw_lifecycle_epochs, processing, sd_models, sd_vae  # noqa: E402
from modules.processing import StableDiffusionProcessing, StableDiffusionProcessingImg2Img  # noqa: E402


def _init_cache_key_processing(monkeypatch, checkpoint_hash="abcd", checkpoint_sha256="sha256", vae_hash="vae-hash"):
    checkpoint = SimpleNamespace(filename="model.safetensors", hash=checkpoint_hash, sha256=checkpoint_sha256)
    sd_model = SimpleNamespace(
        sd_checkpoint_info=checkpoint,
        cond_stage_key="concat",
        is_sdxl_inpaint=False,
        first_stage_model=SimpleNamespace(encoder=SimpleNamespace()),
    )
    monkeypatch.setattr(processing.shared, "sd_model", sd_model, raising=False)
    monkeypatch.setattr(processing.sd_vae, "get_loaded_vae_name", lambda: "vae", raising=False)
    monkeypatch.setattr(processing.sd_vae, "get_loaded_vae_hash", lambda: vae_hash, raising=False)
    monkeypatch.setitem(processing.opts.data, "persistent_img2img_init_cache", True)
    monkeypatch.setitem(processing.opts.data, "sd_vae_encode_method", "Full")
    monkeypatch.setitem(processing.opts.data, "inpainting_mask_weight", 1.0)
    monkeypatch.setitem(processing.opts.data, "img2img_background_color", "#ffffff")

    p = StableDiffusionProcessingImg2Img.__new__(StableDiffusionProcessingImg2Img)
    p.init_images = [object()]
    p.sd_model_name = "model"
    p.sd_model_hash = checkpoint_hash
    p.sampler = SimpleNamespace(conditioning_key="concat")
    p.width = 64
    p.height = 64
    p.resize_mode = 1
    p.batch_size = 1
    p._record_img2img_init_cache_bypass = lambda reason: None
    p.image_mask = None
    p.latent_mask = None
    return p


def test_img2img_init_cache_key_uses_effective_request_inpainting_mask_weight(monkeypatch):
    p = _init_cache_key_processing(monkeypatch)
    key_images = [Image.new("RGB", (8, 8))]

    p.inpainting_mask_weight = 0.25
    key_low = p._img2img_init_cache_key(key_images, True, False, False)
    p.inpainting_mask_weight = 0.75
    key_high = p._img2img_init_cache_key(key_images, True, False, False)

    assert key_low != key_high


def test_img2img_init_cache_key_changes_when_checkpoint_or_vae_reloads_under_the_same_name(monkeypatch):
    # --no-hashing: every hash is None, so a checkpoint or VAE file replaced in place and reloaded keeps every name
    # field of the key. The lifecycle epochs the reload commits are what make the next identical request miss.
    p = _init_cache_key_processing(monkeypatch, checkpoint_hash=None, checkpoint_sha256=None, vae_hash=None)
    key_images = [Image.new("RGB", (8, 8))]
    first = p._img2img_init_cache_key(key_images, True, False, False)
    assert p._img2img_init_cache_key(key_images, True, False, False) == first

    openclaw_lifecycle_epochs.publish_checkpoint_commit(changed=True)
    after_checkpoint_reload = p._img2img_init_cache_key(key_images, True, False, False)
    assert after_checkpoint_reload != first

    vae_owner = SimpleNamespace()
    openclaw_lifecycle_epochs.note_vae_commit(vae_owner, bytes_changed=True, object_changed=True, publish=True)
    assert p._img2img_init_cache_key(key_images, True, False, False) != after_checkpoint_reload


def test_img2img_init_cache_bypasses_masked_requests(monkeypatch):
    monkeypatch.setitem(processing.opts.data, "persistent_img2img_init_cache", True)

    p = StableDiffusionProcessingImg2Img.__new__(StableDiffusionProcessingImg2Img)
    p.init_images = [object()]
    p.image_mask = object()
    p.latent_mask = None
    p.inpainting_fill = 0
    bypasses = []
    p._record_img2img_init_cache_bypass = bypasses.append

    key_images = [Image.new("RGB", (8, 8))]

    assert p._img2img_init_cache_key(key_images, True, False, False) is None
    assert bypasses == ["masked_request"]


class _GuardLock:
    def __init__(self):
        self.depth = 0
        self.entries = 0

    def __enter__(self):
        self.depth += 1
        self.entries += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self.depth -= 1


def test_img2img_init_cache_restore_clones_under_cache_lock(monkeypatch):
    guard = _GuardLock()
    monkeypatch.setattr(StableDiffusionProcessing, "cached_img2img_init_lock", guard, raising=False)
    StableDiffusionProcessing.cached_img2img_init = [("key",), {
        "init_latent": np.array([1], dtype=np.float32),
        "image_conditioning": None,
        "mask": None,
        "nmask": None,
        "mask_for_overlay": None,
        "overlay_images": [],
        "color_corrections": [],
        "paste_to": None,
        "is_using_inpainting_conditioning": True,
        "extra_generation_params": {"Cached": "yes"},
    }]
    StableDiffusionProcessing.cached_img2img_init_stats = processing._cache_stats(last_hit=False, cached=True, bypass_reason=None)

    original_clone = processing._clone_cache_value
    def guarded_clone(value):
        assert guard.depth > 0
        return original_clone(value)
    monkeypatch.setattr(processing, "_clone_cache_value", guarded_clone)

    p = StableDiffusionProcessingImg2Img.__new__(StableDiffusionProcessingImg2Img)
    p.extra_generation_params = {}

    assert p._restore_img2img_init_cache(("key",), True) is True
    assert guard.entries >= 1
    assert p.is_using_inpainting_conditioning is True
    assert p.color_corrections == []  # the request computes color corrections (add_color_corrections)
    assert p.extra_generation_params == {"Cached": "yes"}


def test_img2img_init_cache_clear_and_status_use_cache_lock(monkeypatch):
    guard = _GuardLock()
    monkeypatch.setattr(StableDiffusionProcessing, "cached_img2img_init_lock", guard, raising=False)
    StableDiffusionProcessing.cached_img2img_init = [("key",), {"init_latent": object()}]
    StableDiffusionProcessing.cached_img2img_init_stats = processing._cache_stats(last_hit=True, cached=True, bypass_reason=None)

    StableDiffusionProcessingImg2Img.clear_img2img_init_cache()
    status = StableDiffusionProcessingImg2Img.img2img_init_cache_status()

    assert guard.entries == 2
    assert StableDiffusionProcessing.cached_img2img_init == [None, None]
    assert status["cached"] is False
    assert status["hits"] == 0
    assert status["misses"] == 0


def test_resize_latent_mask_uses_area_coverage_when_rounding():
    mask = Image.new("L", (8, 8), 0)
    ImageDraw.Draw(mask).rectangle((0, 0, 3, 3), fill=255)

    assert processing._resize_latent_mask(mask, (2, 2), round=True).tolist() == [[1.0, 0.0], [0.0, 0.0]]


def test_cached_data_for_file_invalidates_when_mtime_moves_backward(tmp_path, monkeypatch):
    cache_module.caches.clear()
    monkeypatch.setattr(cache_module, "cache_dir", str(tmp_path / "cache"))

    source = tmp_path / "metadata.txt"
    source.write_text("first", encoding="utf-8")
    calls = []

    def build_value():
        calls.append(len(calls) + 1)
        return {"value": calls[-1]}

    assert cache_module.cached_data_for_file("test-metadata", "entry", str(source), build_value) == {"value": 1}
    original_mtime = os.stat(source).st_mtime

    source.write_text("second", encoding="utf-8")
    os.utime(source, (original_mtime - 10, original_mtime - 10))

    assert cache_module.cached_data_for_file("test-metadata", "entry", str(source), build_value) == {"value": 2}


def test_cached_data_for_file_invalidates_legacy_entry_without_size(tmp_path, monkeypatch):
    cache_module.caches.clear()
    monkeypatch.setattr(cache_module, "cache_dir", str(tmp_path / "cache"))

    source = tmp_path / "metadata.txt"
    source.write_text("first", encoding="utf-8")
    stat = os.stat(source)

    existing_cache = cache_module.cache("test-metadata")
    existing_cache["entry"] = {"mtime": stat.st_mtime, "value": {"value": "stale"}}

    source.write_text("second content", encoding="utf-8")
    os.utime(source, (stat.st_mtime, stat.st_mtime))

    calls = []

    def build_value():
        calls.append(1)
        return {"value": "fresh"}

    assert cache_module.cached_data_for_file("test-metadata", "entry", str(source), build_value) == {"value": "fresh"}
    assert calls == [1]


def test_sha256_cache_rejects_size_mismatch(tmp_path, monkeypatch):
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"current")
    stat = os.stat(source)
    fake_cache = {
        "model": {
            "mtime": stat.st_mtime,
            "size": stat.st_size + 1,
            "sha256": "stale",
        }
    }
    monkeypatch.setattr(hashes, "cache", lambda _subsection: fake_cache)

    assert hashes.sha256_from_cache(str(source), "model") is None


def test_checkpoint_state_dict_cache_invalidates_when_checkpoint_file_changes(tmp_path, monkeypatch):
    sd_models.checkpoints_loaded.clear()
    checkpoint_file = tmp_path / "model.ckpt"
    checkpoint_file.write_bytes(b"first")
    checkpoint_info = sd_models.CheckpointInfo(str(checkpoint_file))
    timer = SimpleNamespace(record=lambda _label: None)
    calls = []

    def read_state_dict(filename):
        calls.append(Path(filename).read_bytes())
        return {"value": len(calls)}

    monkeypatch.setattr(sd_models, "read_state_dict", read_state_dict)
    monkeypatch.setattr(checkpoint_info, "calculate_shorthash", lambda: "hash")

    first = sd_models.get_checkpoint_state_dict(checkpoint_info, timer)
    assert first == {"value": 1}

    checkpoint_file.write_bytes(b"second-content")

    second = sd_models.get_checkpoint_state_dict(checkpoint_info, timer)
    assert second == {"value": 2}
    assert calls == [b"first", b"second-content"]


@pytest.mark.parametrize("source_edit", [None, "read", "hash"])
def test_vae_checkpoint_cache_invalidates_when_vae_file_changes(tmp_path, monkeypatch, source_edit):
    vae_file = tmp_path / "model.vae.pt"
    vae_file.write_bytes(b"first")
    model = SimpleNamespace(
        sd_checkpoint_info=SimpleNamespace(filename="checkpoint.safetensors"),
        first_stage_model=SimpleNamespace(state_dict=lambda: {"base": "vae"}),
        lowvram=False,
    )
    reads = []
    loaded = []

    monkeypatch.setitem(sd_vae.shared.opts.data, "sd_vae_checkpoint_cache", 1)
    monkeypatch.setattr(sd_vae.shared, "weight_load_location", "cpu", raising=False)
    monkeypatch.setattr(sd_vae, "_load_vae_dict", lambda _model, vae_dict: loaded.append(dict(vae_dict)))
    for name in ("loaded_vae_file", "base_vae", "checkpoint_info"):
        monkeypatch.setattr(sd_vae, name, None)
    monkeypatch.setattr(sd_vae, "checkpoints_loaded", OrderedDict())
    monkeypatch.setattr(sd_vae, "vae_dict", {})
    monkeypatch.setattr(sd_models, "weights_load_in_place_on_device", lambda _model: False)
    monkeypatch.setattr(sd_models, "send_model_to_cpu", lambda _model: None)
    monkeypatch.setattr(sd_models, "send_model_to_device", lambda _model: None)
    monkeypatch.setattr(sd_vae.sd_hijack.model_hijack, "undo_hijack", lambda _model: None)
    monkeypatch.setattr(sd_vae.sd_hijack.model_hijack, "hijack", lambda _model: None)
    monkeypatch.setattr(sd_vae.script_callbacks, "model_loaded_callback", lambda _model: None)

    def load_vae_dict(filename, map_location):
        payload = Path(filename).read_bytes()
        reads.append(payload)
        if source_edit == "read" and payload == b"newer":
            Path(filename).write_bytes(b"changed during read")
        return {"payload": payload}

    monkeypatch.setattr(sd_vae, "load_vae_dict", load_vae_dict)
    if source_edit == "hash":
        source_hash = hashes.sha256

        def hash_then_edit(filename, title):
            digest = source_hash(filename, title)
            if Path(filename).read_bytes() == b"newer":
                Path(filename).write_bytes(b"changed during hashing")
            return digest

        monkeypatch.setattr(hashes, "sha256", hash_then_edit)

    sd_vae.load_vae(model, str(vae_file), "test")
    original_key = model.loaded_vae_file_key
    assert sd_vae.reload_vae_weights(model, vae_file=str(vae_file)) is None
    assert loaded == [{"payload": b"first"}]
    assert reads == [b"first"]

    stat = vae_file.stat()
    replacement = tmp_path / "replacement.pt"
    replacement.write_bytes(b"newer")
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(vae_file)

    if source_edit:
        with pytest.raises(RuntimeError, match="VAE source changed while loading weights"):
            sd_vae.reload_vae_weights(model, vae_file=str(vae_file))
        assert model.loaded_vae_file_key == original_key
        assert loaded == [{"payload": b"first"}]
        assert list(sd_vae.checkpoints_loaded) == []
    else:
        assert sd_vae.reload_vae_weights(model, vae_file=str(vae_file)) is model
        assert model.loaded_vae_file_key != original_key
        assert loaded == [{"payload": b"first"}, {"payload": b"newer"}]
        assert list(sd_vae.checkpoints_loaded) == [model.loaded_vae_file_key]

    assert reads == [b"first", b"newer"]


@pytest.mark.parametrize("no_hashing", [False, True])
def test_mapped_vae_edit_during_install_keeps_applied_and_cached_weights_consistent(tmp_path, monkeypatch, no_hashing):
    vae_file = tmp_path / "model.vae.safetensors"
    save_file({"weight": torch.ones(2, 2)}, vae_file)
    original_hash = sha256(vae_file.read_bytes()).hexdigest()[:10]
    model = SimpleNamespace(
        sd_checkpoint_info=SimpleNamespace(filename="checkpoint.safetensors"),
        first_stage_model=torch.nn.Linear(2, 2, bias=False),
    )

    monkeypatch.setitem(shared.opts.data, "sd_vae_checkpoint_cache", 1)
    monkeypatch.setitem(shared.opts.data, "disable_mmap_load_safetensors", False)
    monkeypatch.setattr(shared, "weight_load_location", "cpu")
    monkeypatch.setattr(shared.cmd_opts, "no_hashing", no_hashing)
    monkeypatch.setattr(sd_models.model_data, "sd_model", model)
    monkeypatch.setattr(sd_vae.devices, "dtype_vae", torch.float32)
    for name in ("loaded_vae_file", "base_vae", "checkpoint_info"):
        monkeypatch.setattr(sd_vae, name, None)
    monkeypatch.setattr(sd_vae, "checkpoints_loaded", OrderedDict())
    monkeypatch.setattr(sd_vae, "vae_dict", {})
    monkeypatch.setattr(sd_vae.openclaw_cuda_graphs, "note_vae_loaded", lambda _model: None)
    monkeypatch.setattr(openclaw_lifecycle_epochs, "note_vae_commit", lambda *args, **kwargs: None)

    apply_weights = sd_vae._load_vae_dict

    def edit_after_validation(model, state_dict):
        with vae_file.open("r+b") as source:
            header_size = int.from_bytes(source.read(8), "little")
            source.seek(8 + header_size)
            source.write(struct.pack("<f", 7.0) * 4)
        apply_weights(model, state_dict)

    with monkeypatch.context() as patch:
        patch.setattr(sd_vae, "_load_vae_dict", edit_after_validation)
        sd_vae.load_vae(model, str(vae_file))

    original_key = model.loaded_vae_file_key
    assert torch.equal(model.first_stage_model.weight, torch.ones(2, 2))
    assert torch.equal(sd_vae.checkpoints_loaded[original_key]["weight"], torch.ones(2, 2))
    assert sd_vae.get_loaded_vae_hash() == (None if no_hashing else original_hash)
    with monkeypatch.context() as patch:
        def unexpected_hash(*_args):
            pytest.fail("reporting the loaded VAE hash must not read the source file again")

        patch.setattr(hashes, "sha256", unexpected_hash)
        assert sd_vae.get_loaded_vae_hash() == (None if no_hashing else original_hash)

    sd_vae.load_vae(model, str(vae_file))
    assert model.loaded_vae_file_key != original_key
    assert original_key not in sd_vae.checkpoints_loaded
    assert torch.equal(model.first_stage_model.weight, torch.full((2, 2), 7.0))
    replacement_hash = sha256(vae_file.read_bytes()).hexdigest()[:10]
    assert sd_vae.get_loaded_vae_hash() == (None if no_hashing else replacement_hash)

    sd_vae.clear_loaded_vae()
    assert sd_vae.get_loaded_vae_hash() is None
