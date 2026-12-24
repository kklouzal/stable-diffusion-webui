"""Checkpoint switch on unified memory: in-place device load versus the CPU round trip.

Both paths drive the real reload_model_weights/reuse_model_from_already_loaded/load_model_weights code on a tiny
SD1-shaped model with mixed-dtype source tensors, a buffer-registered alphas_cumprod, a VAE carve-out and
channels_last. The CPU round trip is the oracle. On a CUDA host the same differential also runs with the model
resident on the GPU, which is the case the in-place path exists for.
"""

import contextlib
import json
import os
import struct
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from test.helpers import init_shared

shared = init_shared()

from modules import devices, openclaw_lifecycle_epochs, sd_models, sd_vae  # noqa: E402


DEVICES = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])


class TinySD(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.diffusion_model = torch.nn.Sequential(torch.nn.Conv2d(4, 8, 3), torch.nn.GroupNorm(2, 8), torch.nn.Conv2d(8, 4, 1))
        self.cond_stage_model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.LayerNorm(32))
        self.first_stage_model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.Conv2d(4, 3, 3))
        self.register_buffer("alphas_cumprod", torch.linspace(0.999, 0.01, 10))
        self.register_buffer("betas", torch.linspace(1e-4, 2e-2, 10))
        self.lowvram = False
        self.used_config = "tiny.yaml"


def _checkpoint(name, seed):
    generator = torch.Generator().manual_seed(seed)
    state_dict = {}
    for key, value in TinySD().state_dict().items():
        tensor = torch.randn(value.shape, generator=generator, dtype=torch.float64) * (1 + 10 * torch.rand(value.shape, generator=generator, dtype=torch.float64))
        # Mixed source dtypes, like real checkpoints: fp32 UNet/VAE, fp16 text encoder, fp64 schedule.
        state_dict[key] = tensor.to(torch.float16 if key.startswith("cond_stage_model.") else torch.float64 if key in ("alphas_cumprod", "betas") else torch.float32)
    state_dict["alphas_cumprod"] = torch.linspace(0.9991, 0.0047, 10, dtype=torch.float64) + seed * 1e-5
    info = SimpleNamespace(filename=f"{name}.safetensors", title=name, sha256=f"{seed:064x}", calculate_shorthash=lambda: f"{seed:010x}")
    return info, state_dict


class Recorder:
    def __init__(self):
        self.events = []

    def __call__(self, name):
        return lambda *args, **kwargs: self.events.append(name)


def _environment(monkeypatch, device, *, unified, limit=1, keep_in_cpu=True):
    recorder = Recorder()
    monkeypatch.setattr(sd_models, "_device_has_unified_memory", lambda _device: unified)
    monkeypatch.setattr(devices, "device", device)
    monkeypatch.setattr(shared, "device", device)
    for name, value in (("dtype", torch.bfloat16), ("dtype_unet", torch.bfloat16), ("dtype_vae", torch.bfloat16), ("unet_needs_upcast", False), ("fp8", False), ("mxfp8", False), ("nvfp4", False)):
        monkeypatch.setattr(devices, name, value, raising=False)
    monkeypatch.setattr(devices, "torch_gc", recorder("torch_gc"))
    monkeypatch.setattr(shared, "parallel_processing_allowed", True)
    monkeypatch.setattr(shared.cmd_opts, "opt_channelslast", True)
    monkeypatch.setattr(shared.cmd_opts, "upcast_sampling", False)
    monkeypatch.setattr(shared.cmd_opts, "no_half_vae", False)
    for flag in ("lowvram", "medvram", "medvram_sdxl"):
        monkeypatch.setattr(shared.cmd_opts, flag, False)
    monkeypatch.setitem(shared.opts.data, "sd_checkpoints_limit", limit)
    monkeypatch.setitem(shared.opts.data, "sd_checkpoints_keep_in_cpu", keep_in_cpu)
    monkeypatch.setitem(shared.opts.data, "sd_checkpoint_cache", 0)
    monkeypatch.setitem(shared.opts.data, "sd_checkpoint_hash", None)
    monkeypatch.setattr(sd_models.SkipWritingToConfig, "skip", True)
    monkeypatch.setattr(sd_models, "model_data", sd_models.SdModelData())
    for name in ("base_vae", "checkpoint_info", "loaded_vae_file"):
        monkeypatch.setattr(sd_vae, name, None)
    monkeypatch.setattr(sd_vae, "resolve_vae", lambda _filename: SimpleNamespace(tuple=lambda: (None, "test")))
    monkeypatch.setattr(sd_vae, "load_vae", recorder("load_vae"))
    monkeypatch.setattr(sd_models.sd_unet, "apply_unet", recorder("apply_unet"))
    monkeypatch.setattr(sd_models.sd_hijack.model_hijack, "undo_hijack", recorder("undo_hijack"))
    monkeypatch.setattr(sd_models.sd_hijack.model_hijack, "hijack", recorder("hijack"))
    monkeypatch.setattr(sd_models.sd_hijack.model_hijack.embedding_db, "load_textual_inversion_embeddings",
                        recorder("load_textual_inversion_embeddings"))
    monkeypatch.setattr(sd_models.script_callbacks, "model_loaded_callback", recorder("model_loaded_callback"))
    monkeypatch.setattr(sd_models.openclaw_cuda_graphs, "note_model_loaded", recorder("note_model_loaded"))
    monkeypatch.setattr(sd_models.sd_models_config, "find_checkpoint_config", lambda _state_dict, _info: "tiny.yaml")

    def get_empty_cond(model):
        recorder.events.append("get_empty_cond")
        assert not torch.is_grad_enabled()
        assert sd_models.model_data.sd_model is model  # extra_networks.activate in the real one reads shared.sd_model
        return empty_prompt_of(model)

    monkeypatch.setattr(sd_models, "get_empty_cond", get_empty_cond)
    monkeypatch.setattr(devices, "autocast", contextlib.nullcontext)  # CUDA autocast; the CPU stand-in needs none
    monkeypatch.setattr(openclaw_lifecycle_epochs, "publish_checkpoint_commit", recorder("publish_checkpoint_commit"))

    original_send_model_to_cpu = sd_models.send_model_to_cpu

    def send_model_to_cpu(model):
        recorder.events.append("send_model_to_cpu")
        original_send_model_to_cpu(model)

    monkeypatch.setattr(sd_models, "send_model_to_cpu", send_model_to_cpu)

    original_boundary = sd_models._model_acceleration_boundary

    def boundary(reason, model):
        recorder.events.append(f"boundary:{reason}")
        return original_boundary(reason, model)

    monkeypatch.setattr(sd_models, "_model_acceleration_boundary", boundary)
    return recorder


def empty_prompt_of(model):
    """A stand-in for the text encoder's empty-prompt encoding: a function of its current weights."""
    return model.cond_stage_model[0].weight.detach().float().sum().reshape(1, 1, 1)


def _loaded_model(directory=None):
    """A model as a previous load leaves it: base checkpoint weights converted, on the device, registered."""
    torch.manual_seed(0)
    model = TinySD()
    base_info, base_state_dict = _checkpoint("base", 1)
    if directory is not None:
        path = directory / base_info.filename
        save_file(base_state_dict, path)
        base_info.filename = str(path)
        base_state_dict = sd_models.get_checkpoint_state_dict(base_info, sd_models.Timer())
    sd_models.load_model_weights(model, base_info, base_state_dict, sd_models.Timer())
    sd_models.send_model_to_device(model)
    sd_models.model_data.set_sd_model(model)
    return model, base_info


def _switch(monkeypatch, device, *, unified, **options):
    recorder = _environment(monkeypatch, device, unified=unified, **options)
    model, _ = _loaded_model()
    alternate_info, alternate_state_dict = _checkpoint("alternate", 2)
    monkeypatch.setattr(sd_models, "get_checkpoint_state_dict", lambda info, _timer: {key: value.clone() for key, value in alternate_state_dict.items()})
    pointers = {name: tensor.data_ptr() for name, tensor in model.state_dict().items()}
    recorder.events.clear()
    result = sd_models.reload_model_weights(model, alternate_info)
    assert result is model
    assert result.sd_checkpoint_info is alternate_info
    return model, recorder.events, pointers


def _assert_same_model_state(actual, expected):
    actual_state, expected_state = actual.state_dict(), expected.state_dict()
    assert list(actual_state) == list(expected_state)
    for key, expected_tensor in expected_state.items():
        tensor = actual_state[key]
        assert tensor.dtype == expected_tensor.dtype, key
        assert tensor.device == expected_tensor.device, key
        assert tensor.stride() == expected_tensor.stride(), key
        assert torch.equal(tensor.cpu(), expected_tensor.cpu()), key
    for attribute in ("alphas_cumprod", "alphas_cumprod_original"):
        assert getattr(actual, attribute).dtype == getattr(expected, attribute).dtype
        assert torch.equal(getattr(actual, attribute).cpu(), getattr(expected, attribute).cpu())


@pytest.mark.parametrize("device", DEVICES, ids=str)
def test_in_place_switch_matches_cpu_round_trip_bitwise(monkeypatch, device):
    with monkeypatch.context() as patch:
        oracle, oracle_events, _ = _switch(patch, device, unified=False)
    with monkeypatch.context() as patch:
        model, events, pointers = _switch(patch, device, unified=True)

    assert oracle_events.count("send_model_to_cpu") == 2  # keep_in_cpu in reuse_model_from_already_loaded + reload
    assert "send_model_to_cpu" not in events
    _assert_same_model_state(model, oracle)
    # Weights were overwritten in their existing (device-resident) storage, not reallocated by a move.
    assert {name: tensor.data_ptr() for name, tensor in model.state_dict().items()} == pointers
    first_stage = model.first_stage_model[0].weight
    unet = model.model.diffusion_model[0].weight
    assert unet.dtype == torch.bfloat16 and unet.is_contiguous(memory_format=torch.channels_last)
    assert first_stage.dtype == torch.bfloat16 and first_stage.device.type == device.type
    assert model.alphas_cumprod.dtype == torch.float32  # schedule buffer is excluded from the bf16 cast


def test_in_place_switch_keeps_lifecycle_order(monkeypatch):
    _, events, _ = _switch(monkeypatch, torch.device("cpu"), unified=True)

    assert events[:5] == ["apply_unet", "boundary:model_reload_in_place", "torch_gc", "undo_hijack", "load_vae"]
    assert events[5:] == ["hijack", "boundary:model_to_device", "model_loaded_callback", "apply_unet", "note_model_loaded", "publish_checkpoint_commit", "get_empty_cond"]


def test_a_failed_empty_prompt_recompute_leaves_the_switch_committed_and_padding_unusable(monkeypatch):
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=True)
    model, _ = _loaded_model()
    model.cond_stage_model_empty_prompt = empty_prompt_of(model)
    alternate_info, alternate_state_dict = _checkpoint("alternate", 2)
    monkeypatch.setattr(sd_models, "get_checkpoint_state_dict", lambda info, _timer: {key: value.clone() for key, value in alternate_state_dict.items()})

    def get_empty_cond(_model):
        recorder.events.append("get_empty_cond")
        raise RuntimeError("text encoder failed")

    monkeypatch.setattr(sd_models, "get_empty_cond", get_empty_cond)
    recorder.events.clear()

    with pytest.raises(RuntimeError, match="text encoder failed"):
        sd_models.reload_model_weights(model, alternate_info)

    # Every commit step ran before the recompute: the new checkpoint is fully in place, not half-committed.
    assert recorder.events[-4:] == ["apply_unet", "note_model_loaded", "publish_checkpoint_commit", "get_empty_cond"]
    assert model.sd_checkpoint_info is alternate_info and sd_models.model_data.sd_model is model
    # The previous checkpoint's padding is gone; padding fails instead of using it.
    assert model.cond_stage_model_empty_prompt is None
    from modules import sd_samplers_cfg_denoiser
    denoiser = SimpleNamespace(padded_cond_uncond=False)
    with pytest.raises(RuntimeError, match="no empty-prompt padding"):
        sd_samplers_cfg_denoiser.CFGDenoiser.pad_cond_uncond(denoiser, torch.zeros(1, 154, 1), torch.zeros(1, 77, 1))


@pytest.mark.parametrize("unified", [False, True], ids=["cpu-round-trip", "in-place"])
def test_switch_recomputes_the_empty_prompt_padding(monkeypatch, unified):
    """pad_cond_uncond pads with cond_stage_model_empty_prompt: after a same-config switch it must be the new text
    encoder's, not the previous checkpoint's."""
    _environment(monkeypatch, torch.device("cpu"), unified=unified)
    model, _ = _loaded_model()
    model.cond_stage_model_empty_prompt = empty_prompt_of(model)
    before = model.cond_stage_model_empty_prompt
    alternate_info, alternate_state_dict = _checkpoint("alternate", 2)
    monkeypatch.setattr(sd_models, "get_checkpoint_state_dict", lambda info, _timer: {key: value.clone() for key, value in alternate_state_dict.items()})

    sd_models.reload_model_weights(model, alternate_info)

    assert torch.equal(model.cond_stage_model_empty_prompt, empty_prompt_of(model))
    assert not torch.equal(model.cond_stage_model_empty_prompt, before)


@pytest.mark.parametrize(("unified", "limit", "lowvram", "torchao"), [
    (False, 1, False, False),
    (True, 2, False, False),
    (True, 1, True, False),
    (True, 1, False, True),
])
def test_cpu_round_trip_is_kept_outside_the_in_place_contract(monkeypatch, unified, limit, lowvram, torchao):
    _environment(monkeypatch, torch.device("cpu"), unified=unified, limit=limit)
    model = TinySD()
    model.lowvram = lowvram
    monkeypatch.setattr(sd_models, "model_has_torchao_quantization", lambda _model: torchao)

    assert sd_models.checkpoint_switch_in_place_on_device(model) is False
    assert sd_models.checkpoint_switch_in_place_on_device(None) is False


def test_in_place_contract_holds_for_plain_unified_single_checkpoint(monkeypatch):
    _environment(monkeypatch, torch.device("cpu"), unified=True)

    assert sd_models.checkpoint_switch_in_place_on_device(TinySD()) is True


def test_unified_memory_probe_never_touches_cuda_for_other_devices():
    assert sd_models._device_has_unified_memory(torch.device("cpu")) is False
    assert sd_models._device_has_unified_memory(torch.device("meta")) is False


def test_limit_two_keeps_outgoing_model_cached_on_cpu(monkeypatch, tmp_path):
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=True, limit=2)
    model, _ = _loaded_model()
    alternate_info, alternate_state_dict = _checkpoint("alternate", 2)
    path = tmp_path / alternate_info.filename
    save_file(alternate_state_dict, path)
    alternate_info.filename = str(path)
    fresh_model = TinySD()
    fresh_model.sd_checkpoint_info = alternate_info
    fresh_model.checkpoint_file_key = sd_models.cache.file_cache_key(path)

    def load_model(checkpoint_info):
        assert checkpoint_info is alternate_info
        sd_models.model_data.set_sd_model(fresh_model)

    monkeypatch.setattr(sd_models, "load_model", load_model)
    recorder.events.clear()

    assert sd_models.reload_model_weights(model, alternate_info) is fresh_model
    assert recorder.events[:3] == ["send_model_to_cpu", "boundary:model_to_cpu", "torch_gc"]
    assert "boundary:model_reload_in_place" not in recorder.events
    assert sd_models.model_data.loaded_sd_models == [fresh_model, model]


def test_resident_checkpoint_switch_restores_each_vae_precision(monkeypatch, tmp_path):
    _environment(monkeypatch, torch.device("cpu"), unified=True, limit=2)
    primary, primary_info = _loaded_model(tmp_path)
    alternate_info, alternate_weights = _checkpoint("alternate", 2)
    alternate_path = tmp_path / alternate_info.filename
    save_file(alternate_weights, alternate_path)
    alternate_info.filename = str(alternate_path)

    def load_model(info):
        assert info is alternate_info
        model = TinySD()
        sd_models.load_model_weights(model, info, None, sd_models.Timer())
        sd_models.model_data.set_sd_model(model)

    monkeypatch.setattr(sd_models, "load_model", load_model)
    alternate = sd_models.reload_model_weights(info=alternate_info)
    assert alternate is not primary
    assert sd_models.reload_model_weights(info=primary_info) is primary

    def assert_active_vae_precision(model, expected_dtype):
        assert sd_models.model_data.sd_model is model
        assert devices.dtype_vae == expected_dtype
        assert {param.dtype for param in model.first_stage_model.parameters()} == {expected_dtype}

    sd_vae.retry_vae_precision(primary, torch.float32, lambda: None)
    assert_active_vae_precision(primary, torch.float32)

    assert sd_models.reload_model_weights(info=alternate_info) is alternate
    assert_active_vae_precision(alternate, torch.bfloat16)
    assert sd_models.reload_model_weights(info=primary_info) is primary
    assert_active_vae_precision(primary, torch.float32)


def test_in_place_failure_rolls_back_and_finalizes_like_the_cpu_path(monkeypatch):
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=True)
    model, base_info = _loaded_model()
    alternate_info, _ = _checkpoint("alternate", 2)
    monkeypatch.setattr(sd_models, "get_checkpoint_state_dict", lambda _info, _timer: {"alternate": True})
    loads = []

    def load_model_weights(_model, checkpoint_info, state_dict, _timer):
        loads.append((checkpoint_info, state_dict))
        if checkpoint_info is alternate_info:
            raise RuntimeError("alternate checkpoint is corrupt")

    monkeypatch.setattr(sd_models, "load_model_weights", load_model_weights)
    recorder.events.clear()

    with pytest.raises(RuntimeError, match="alternate checkpoint is corrupt"):
        sd_models.reload_model_weights(model, alternate_info)

    assert loads == [(alternate_info, {"alternate": True}), (base_info, None)]
    assert recorder.events == [
        "apply_unet", "boundary:model_reload_in_place", "torch_gc", "undo_hijack",
        "hijack", "boundary:model_to_device", "model_loaded_callback",
    ]  # no CPU move; checkpoint commits stay success-only, as on the CPU path


def test_reload_waits_for_a_model_load_in_progress(monkeypatch, tmp_path):
    import threading

    _environment(monkeypatch, torch.device("cpu"), unified=False)
    model, base_info = _loaded_model(tmp_path)
    loading, finish_loading = threading.Event(), threading.Event()

    def load_in_progress():  # holds model_data.lock as SdModelData.get_sd_model does for the startup load
        with sd_models.model_data.lock:
            loading.set()
            finish_loading.wait(10)

    loader = threading.Thread(target=load_in_progress)
    loader.start()
    assert loading.wait(10)
    results = []
    reload = threading.Thread(target=lambda: results.append(sd_models.reload_model_weights(model, base_info)))
    reload.start()
    reload.join(0.5)
    still_waiting = reload.is_alive()
    finish_loading.set()
    reload.join(10)
    loader.join(10)

    # Before, the reload ran next to the load in progress and could replace model_data.sd_model under it.
    assert still_waiting
    assert results == [model]


def test_reload_inside_a_model_load_on_the_same_thread_does_not_deadlock(monkeypatch, tmp_path):
    _environment(monkeypatch, torch.device("cpu"), unified=False)
    model, base_info = _loaded_model(tmp_path)

    with sd_models.model_data.lock:  # e.g. a model_loaded callback of a load reloading the checkpoint
        assert sd_models.reload_model_weights(model, base_info) is model


_REAL_LOAD_VAE = sd_vae.load_vae


def _vae_file(tmp_path, seed):
    generator = torch.Generator().manual_seed(seed)
    state_dict = {key: torch.randn(value.shape, generator=generator, dtype=torch.float32) * 3 for key, value in TinySD().first_stage_model.state_dict().items()}
    path = tmp_path / f"vae{seed}.safetensors"
    path.write_bytes(b"")  # load_vae checks the file exists; the stubbed reader serves state_dict
    return str(path), state_dict


def test_checkpoint_without_vae_fails_before_load_when_no_external_vae_resolves(monkeypatch):
    _environment(monkeypatch, torch.device("cpu"), unified=False)
    model = TinySD()
    original = {key: value.clone() for key, value in model.state_dict().items()}
    info, checkpoint = _checkpoint("without-vae", 7)
    checkpoint = {key: value for key, value in checkpoint.items() if not key.startswith("first_stage_model.")}

    with pytest.raises(RuntimeError, match="without-vae.*no embedded VAE weights"):
        sd_models.load_model_weights(model, info, checkpoint, sd_models.Timer())

    assert model.state_dict().keys() == original.keys()
    assert all(torch.equal(value, original[key]) for key, value in model.state_dict().items())
    assert not hasattr(model, "sd_checkpoint_info")


def test_automatic_external_vae_has_no_embedded_restore_target(monkeypatch, tmp_path):
    resolve = sd_vae.resolve_vae
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=False)
    monkeypatch.setattr(sd_vae, "resolve_vae", resolve)
    monkeypatch.setattr(sd_vae, "load_vae", _REAL_LOAD_VAE)
    monkeypatch.setitem(shared.opts.data, "sd_vae", "Automatic")
    monkeypatch.setitem(shared.opts.data, "sd_vae_checkpoint_cache", 0)
    monkeypatch.setattr(shared.cmd_opts, "vae_path", None)

    sidecar, sidecar_weights = _vae_file(tmp_path, 7)
    replacement, replacement_weights = _vae_file(tmp_path, 8)
    monkeypatch.setattr(sd_vae, "vae_dict", {"vae7.safetensors": sidecar})
    weights_by_path = {sidecar: sidecar_weights, replacement: replacement_weights}
    monkeypatch.setattr(sd_vae, "load_vae_dict", lambda filename, map_location: weights_by_path[filename])
    info, checkpoint = _checkpoint("vae7", 1)
    checkpoint = {key: value for key, value in checkpoint.items() if not key.startswith("first_stage_model.")}
    model = TinySD()

    sd_models.load_model_weights(model, info, checkpoint, sd_models.Timer())
    assert model.loaded_vae_file == sidecar
    assert model.base_vae is None
    assert all(torch.equal(value, sidecar_weights[key].to(value.dtype)) for key, value in model.first_stage_model.state_dict().items())

    assert sd_vae.reload_vae_weights(model, vae_file=replacement) is model
    recorder.events.clear()
    with pytest.raises(RuntimeError, match="vae7.*no embedded VAE weights"):
        sd_vae.reload_vae_weights(model, vae_file=None)

    assert recorder.events == []
    assert sd_vae.loaded_vae_file == model.loaded_vae_file == replacement
    assert model.base_vae is None
    assert all(torch.equal(value, replacement_weights[key].to(value.dtype)) for key, value in model.first_stage_model.state_dict().items())


def test_parameterless_first_stage_does_not_require_external_weights(monkeypatch):
    _environment(monkeypatch, torch.device("cpu"), unified=False)
    info, checkpoint = _checkpoint("identity", 4)
    checkpoint = {key: value for key, value in checkpoint.items() if not key.startswith("first_stage_model.")}
    model = TinySD()
    model.first_stage_model = torch.nn.Identity()

    sd_models.load_model_weights(model, info, checkpoint, sd_models.Timer())
    assert model.sd_checkpoint_info is info
    assert not model.requires_external_vae


def _switch_vae(monkeypatch, tmp_path, device, *, unified):
    """reload_vae_weights to a VAE file and back to the checkpoint's own VAE, through the real load_vae."""
    recorder = _environment(monkeypatch, device, unified=unified)
    monkeypatch.setattr(sd_vae, "load_vae", _REAL_LOAD_VAE)
    monkeypatch.setitem(shared.opts.data, "sd_vae_checkpoint_cache", 0)
    monkeypatch.setattr(sd_vae, "vae_dict", {})
    vae_file, vae_state_dict = _vae_file(tmp_path, 7)
    monkeypatch.setattr(sd_vae, "load_vae_dict", lambda filename, map_location: {key: value.clone() for key, value in vae_state_dict.items()})
    model, _ = _loaded_model()
    pointers = {name: tensor.data_ptr() for name, tensor in model.state_dict().items()}
    recorder.events.clear()
    assert sd_vae.reload_vae_weights(model, vae_file=vae_file) is model
    switched = {key: value.clone() for key, value in model.state_dict().items()}
    sd_vae.reload_vae_weights(model, vae_file=None)  # restore the base VAE
    return model, switched, recorder.events, pointers


@pytest.mark.parametrize("device", DEVICES, ids=str)
def test_in_place_vae_switch_matches_cpu_round_trip_bitwise(monkeypatch, tmp_path, device):
    with monkeypatch.context() as patch:
        oracle, oracle_switched, oracle_events, _ = _switch_vae(patch, tmp_path, device, unified=False)
    with monkeypatch.context() as patch:
        model, switched, events, pointers = _switch_vae(patch, tmp_path, device, unified=True)

    assert oracle_events.count("send_model_to_cpu") == 2  # one CPU round trip per VAE switch
    assert "send_model_to_cpu" not in events
    # Captured graphs are dropped before each in-place load, as on the move.
    assert events.count("boundary:model_reload_in_place") == 2
    for key, expected in oracle_switched.items():
        assert switched[key].dtype == expected.dtype and switched[key].device == expected.device, key
        assert switched[key].stride() == expected.stride(), key
        assert torch.equal(switched[key].cpu(), expected.cpu()), key
    assert not torch.equal(switched["first_stage_model.0.weight"].cpu(), model.state_dict()["first_stage_model.0.weight"].cpu())
    _assert_same_model_state(model, oracle)  # the base VAE is restored bit for bit
    assert {name: tensor.data_ptr() for name, tensor in model.state_dict().items()} == pointers


def test_vae_switch_keeps_cpu_round_trip_outside_unified_memory(monkeypatch, tmp_path):
    _, _, events, _ = _switch_vae(monkeypatch, tmp_path, torch.device("cpu"), unified=False)

    assert events[:3] == ["send_model_to_cpu", "boundary:model_to_cpu", "torch_gc"]
    assert "boundary:model_reload_in_place" not in events


@pytest.mark.parametrize(("lowvram", "torchao"), [(True, False), (False, True)])
def test_in_place_weight_load_excludes_lowvram_and_torchao(monkeypatch, lowvram, torchao):
    _environment(monkeypatch, torch.device("cpu"), unified=True, limit=2)
    model = TinySD()
    model.lowvram = lowvram
    monkeypatch.setattr(sd_models, "model_has_torchao_quantization", lambda _model: torchao)

    assert sd_models.weights_load_in_place_on_device(model) is False
    assert sd_models.weights_load_in_place_on_device(None) is False


def test_in_place_weight_load_does_not_depend_on_the_checkpoint_limit(monkeypatch):
    # The checkpoint limit decides whether the outgoing checkpoint is cached; a VAE switch keeps the model either way.
    _environment(monkeypatch, torch.device("cpu"), unified=True, limit=2)

    assert sd_models.weights_load_in_place_on_device(TinySD()) is True
    assert sd_models.checkpoint_switch_in_place_on_device(TinySD()) is False


def _source_tensor(state_dict, key):
    return state_dict[key].to(torch.float32)


def test_text_encoder_keeps_the_checkpoint_weights_in_float32(monkeypatch):
    _environment(monkeypatch, torch.device("cpu"), unified=True)
    model, _ = _loaded_model()
    _, base_state_dict = _checkpoint("base", 1)

    for name, tensor in model.cond_stage_model.state_dict().items():
        assert tensor.dtype == torch.float32, name
        assert torch.equal(tensor, _source_tensor(base_state_dict, f"cond_stage_model.{name}")), name
    assert model.model.diffusion_model[0].weight.dtype == torch.bfloat16


@pytest.mark.parametrize("device", DEVICES, ids=str)
def test_in_place_switch_restores_a_lower_precision_text_encoder_to_exact_float32(monkeypatch, device):
    # A model loaded under another policy (fp8 storage or TorchAO conditioner coverage turned off since) holds a
    # lower-precision text encoder; loading into it before the float32 cast would round the new checkpoint.
    recorder = _environment(monkeypatch, device, unified=True)
    model, _ = _loaded_model()
    model.cond_stage_model.to(torch.bfloat16)
    alternate_info, alternate_state_dict = _checkpoint("alternate", 2)
    monkeypatch.setattr(sd_models, "get_checkpoint_state_dict", lambda info, _timer: {key: value.clone() for key, value in alternate_state_dict.items()})
    recorder.events.clear()

    sd_models.reload_model_weights(model, alternate_info)

    assert "send_model_to_cpu" not in recorder.events
    for name, tensor in model.cond_stage_model.state_dict().items():
        assert tensor.dtype == torch.float32, name
        assert torch.equal(tensor.cpu(), _source_tensor(alternate_state_dict, f"cond_stage_model.{name}")), name


def test_fp8_storage_keeps_the_text_encoder_on_the_low_precision_path(monkeypatch):
    _environment(monkeypatch, torch.device("cpu"), unified=True)
    monkeypatch.setitem(shared.opts.data, "fp8_storage", "Enable")
    monkeypatch.setitem(shared.opts.data, "cache_fp16_weight", False)

    model, _ = _loaded_model()

    assert sd_models.float32_text_encoder_names(model) == ()
    assert model.cond_stage_model[0].weight.dtype == torch.float8_e4m3fn
    assert model.cond_stage_model[1].weight.dtype == torch.bfloat16  # LayerNorm: model.to(devices.dtype), as before


@pytest.mark.parametrize(("coverage", "expected"), [(["unet_other"], ("cond_stage_model",)), (["unet_other", "conditioner"], ())])
def test_torchao_conditioner_coverage_keeps_the_text_encoder_quantizable(monkeypatch, coverage, expected):
    # TorchAO quantizes bfloat16 Linear weights only; a requested conditioner coverage keeps the text encoder there.
    _environment(monkeypatch, torch.device("cpu"), unified=True)
    monkeypatch.setattr(sd_models, "weight_quant_storage_enabled", lambda backend, _model: backend.name == "mxfp8")
    monkeypatch.setattr(sd_models, "selected_linear_coverage", lambda _backend: set(coverage))

    assert sd_models.float32_text_encoder_names(TinySD()) == expected


class SD3Like(torch.nn.Module):
    """SD3's model: cond_stage_model is a property over the text_encoders submodule."""

    def __init__(self):
        super().__init__()
        self.text_encoders = torch.nn.Linear(1, 1)

    @property
    def cond_stage_model(self):
        return self.text_encoders


def test_sd3_text_encoders_are_not_float32_text_encoders():
    assert sd_models.float32_text_encoder_names(SD3Like()) == ()


def test_stable_checkpoint_cache_read_isolated_from_meta_loader_mutation(monkeypatch, tmp_path):
    _environment(monkeypatch, torch.device("cpu"), unified=False)
    monkeypatch.setitem(shared.opts.data, "sd_checkpoint_cache", 1)
    monkeypatch.setattr(sd_models, "checkpoints_loaded", sd_models.collections.OrderedDict())
    model, info = _loaded_model(tmp_path)
    first = sd_models.get_checkpoint_state_dict(info, sd_models.Timer())
    popped = first.pop("model.diffusion_model.0.weight")
    second = sd_models.get_checkpoint_state_dict(info, sd_models.Timer())
    assert torch.equal(second["model.diffusion_model.0.weight"], popped)
    assert second.source_file_key == model.checkpoint_file_key


def test_same_name_replacement_reloads_weights_and_invalidates_the_old_dictionary(monkeypatch, tmp_path):
    _environment(monkeypatch, torch.device("cpu"), unified=False)
    monkeypatch.setitem(shared.opts.data, "sd_checkpoint_cache", 1)
    monkeypatch.setattr(sd_models, "checkpoints_loaded", sd_models.collections.OrderedDict())
    model, info = _loaded_model(tmp_path)
    first_file_key, first_load = model.checkpoint_file_key, model.checkpoint_load_token
    old_weight = model.model.diffusion_model[0].weight.detach().clone()
    _, replacement_weights = _checkpoint("replacement", 3)
    replacement = tmp_path / "replacement.safetensors"
    save_file(replacement_weights, replacement)
    before = os.stat(info.filename)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(replacement, info.filename)

    assert sd_models.reload_model_weights(model, info) is model
    assert model.checkpoint_file_key != first_file_key
    assert model.checkpoint_load_token is not first_load
    expected = replacement_weights["model.diffusion_model.0.weight"].to(model.model.diffusion_model[0].weight.dtype)
    assert not torch.equal(old_weight, expected)
    assert torch.equal(model.model.diffusion_model[0].weight, expected)
    assert list(sd_models.checkpoints_loaded)[0][:2] == model.checkpoint_file_key


def test_checkpoint_replacement_during_read_does_not_certify_old_weights(monkeypatch, tmp_path):
    _environment(monkeypatch, torch.device("cpu"), unified=False)
    model, info = _loaded_model(tmp_path)
    first_key = model.checkpoint_file_key
    read_state_dict = sd_models.read_state_dict

    def replace_while_reading(filename, **kwargs):
        data = read_state_dict(filename, **kwargs)
        replacement = tmp_path / "replacement.safetensors"
        save_file(_checkpoint("replacement", 3)[1], replacement)
        os.replace(replacement, filename)
        return data

    monkeypatch.setattr(sd_models, "read_state_dict", replace_while_reading)
    with pytest.raises(RuntimeError, match="Checkpoint source changed while reading weights"):
        sd_models.get_checkpoint_state_dict(info, sd_models.Timer())
    assert model.checkpoint_file_key == first_key


def test_tensors_that_need_no_conversion_leave_the_mapping_before_cuda_copies_them(tmp_path):
    path = tmp_path / "mapped.safetensors"
    save_file({name: torch.full((4,), value, dtype=dtype) for value, (name, dtype) in enumerate(
        (("same", torch.float32), ("converted", torch.float16), ("on_cpu", torch.float32), ("unused", torch.float32)))}, path)
    mapped = sd_models._CheckpointStateDict(sd_models.safetensors.torch.load_file(path), None, True)
    state_dict = mapped.copy()
    parameters = {"same": (True, torch.float32), "converted": (True, torch.bfloat16), "on_cpu": (False, torch.float32), "missing": (True, torch.float32)}
    model = SimpleNamespace(named_parameters=lambda: ((name, SimpleNamespace(is_cuda=cuda, dtype=dtype)) for name, (cuda, dtype) in parameters.items()))

    sd_models.own_unconverted_weights(model, state_dict)

    assert state_dict.keys() == mapped.keys()
    assert {name for name in mapped if state_dict[name] is not mapped[name]} == {"same"}
    assert state_dict["same"].data_ptr() != mapped["same"].data_ptr() and torch.equal(state_dict["same"], mapped["same"])
    # The fresh load does the same for each tensor while it installs it.
    loaders = (sd_models.sd_disable_initialization.LoadStateDictOnMeta(tensors, device) for tensors, device in (
        (mapped, torch.device("cuda")), (mapped, torch.device("cpu")), (dict(mapped), torch.device("cuda"))))
    assert [loader.own_weights for loader in loaders] == [True, False, False]


def test_unet_layers_remember_only_a_mapped_checkpoints_tensors(monkeypatch, tmp_path):
    _environment(monkeypatch, torch.device("cpu"), unified=False)
    monkeypatch.setattr(sd_models, "checkpoints_loaded", sd_models.collections.OrderedDict())
    monkeypatch.setattr(shared, "weight_load_location", "cpu")
    info, weights = _checkpoint("checkpoint", 2)
    path = tmp_path / info.filename
    save_file(weights, path)
    info.filename = str(path)
    model = TinySD()
    layer = model.model.diffusion_model[0]

    for disable_mmap in (False, True):
        monkeypatch.setitem(shared.opts.data, "disable_mmap_load_safetensors", disable_mmap)
        parsed = sd_models.get_checkpoint_state_dict(info, sd_models.Timer())
        assert parsed.mapped is not disable_mmap
        sd_models.load_model_weights(model, info, parsed, sd_models.Timer())
        remembered = getattr(layer, "checkpoint_weights", None)
        if disable_mmap:
            assert remembered is None
        else:
            assert (remembered.filename, remembered.file_key) == (str(path), parsed.source_file_key)
            assert torch.equal(remembered.tensors["weight"], weights["model.diffusion_model.0.weight"])
        sd_models.checkpoints_loaded.clear()


def test_read_ahead_requests_every_byte_of_the_file_once(monkeypatch, tmp_path):
    path = tmp_path / "file"
    path.write_bytes(bytes(3 * 128 * 1024 + 5))
    requests, done = [], threading.Event()
    monkeypatch.setattr(os, "posix_fadvise", lambda _fd, offset, length, advice: requests.append((offset, length, advice)) or offset + length < path.stat().st_size or done.set())
    sd_models.read_ahead(str(path))
    assert done.wait(10)
    assert requests == [(offset, 128 * 1024, os.POSIX_FADV_WILLNEED) for offset in range(0, path.stat().st_size, 128 * 1024)]


def _edit_mapped_fp32_tensor(path, name, value):
    """Write into the existing inode so already mapped tensors see the edit."""
    with path.open("r+b") as source:
        header_size = int.from_bytes(source.read(8), "little")
        entry = json.loads(source.read(header_size))[name]
        assert entry["dtype"] == "F32"
        start, end = entry["data_offsets"]
        source.seek(8 + header_size + start)
        source.write(struct.pack("<f", value) * ((end - start) // 4))


def test_meta_load_rejects_a_checkpoint_edited_between_parameter_copies(monkeypatch, tmp_path):
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=False)
    monkeypatch.setattr(sd_models, "checkpoints_loaded", sd_models.collections.OrderedDict())
    monkeypatch.setattr(shared, "weight_load_location", "cpu")
    monkeypatch.setitem(shared.opts.data, "sd_checkpoint_cache", 1)
    monkeypatch.setitem(shared.opts.data, "disable_mmap_load_safetensors", False)
    info, weights = _checkpoint("checkpoint", 2)
    path = tmp_path / info.filename
    save_file(weights, path)
    info.filename = str(path)
    parsed = sd_models.get_checkpoint_state_dict(info, sd_models.Timer())
    with sd_models.sd_disable_initialization.InitializeOnMeta():
        model = TinySD()

    def change_after_first_copy(_module, _incompatible_keys):
        _edit_mapped_fp32_tensor(path, "model.diffusion_model.2.weight", 7.0)

    model.model.diffusion_model[0].register_load_state_dict_post_hook(change_after_first_copy)
    with sd_models.sd_disable_initialization.LoadStateDictOnMeta(parsed, device=torch.device("cpu")):
        with pytest.raises(RuntimeError, match="Checkpoint source changed while applying weights"):
            sd_models.load_model_weights(model, info, parsed, sd_models.Timer())

    assert torch.equal(model.model.diffusion_model[0].weight, weights["model.diffusion_model.0.weight"])
    second = model.model.diffusion_model[2].weight
    assert torch.equal(second, torch.full_like(second, 7.0))
    assert model.checkpoint_file_key is None
    assert not hasattr(model, "checkpoint_load_token")
    assert not sd_models.checkpoints_loaded
    assert shared.opts.sd_checkpoint_hash is None
    assert "load_vae" not in recorder.events
    assert "publish_checkpoint_commit" not in recorder.events


def test_cached_checkpoint_edit_in_after_load_hook_rolls_back_reload(monkeypatch, tmp_path):
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=True)
    monkeypatch.setattr(sd_models, "checkpoints_loaded", sd_models.collections.OrderedDict())
    monkeypatch.setattr(shared, "weight_load_location", "cpu")
    monkeypatch.setitem(shared.opts.data, "sd_checkpoint_cache", 2)
    monkeypatch.setitem(shared.opts.data, "disable_mmap_load_safetensors", False)
    alternate_info, alternate_weights = _checkpoint("alternate", 2)
    path = tmp_path / alternate_info.filename
    save_file(alternate_weights, path)
    alternate_info.filename = str(path)
    alternate = sd_models.get_checkpoint_state_dict(alternate_info, sd_models.Timer())
    sd_models.load_model_weights(TinySD(), alternate_info, alternate, sd_models.Timer())
    alternate_cache_key = (*alternate.source_file_key, alternate_info.sha256)
    assert alternate_cache_key in sd_models.checkpoints_loaded
    model, base_info = _loaded_model(tmp_path)
    base_key = model.checkpoint_file_key
    base = {key: tensor.clone() for key, tensor in model.state_dict().items()}

    def change_after_load(state_dict):
        if state_dict.source_file_key == alternate.source_file_key:
            _edit_mapped_fp32_tensor(path, "model.diffusion_model.2.weight", 7.0)

    model.after_load_weights = change_after_load
    recorder.events.clear()
    with pytest.raises(RuntimeError, match="Checkpoint source changed while applying weights"):
        sd_models.reload_model_weights(model, alternate_info)

    assert sd_models.model_data.sd_model is model
    assert model.sd_checkpoint_info is base_info
    assert model.checkpoint_file_key == base_key
    assert shared.opts.sd_checkpoint_hash == base_info.sha256
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, base[key]), key
    assert alternate_cache_key not in sd_models.checkpoints_loaded
    assert list(sd_models.checkpoints_loaded) == [(*base_key, base_info.sha256)]
    assert "publish_checkpoint_commit" not in recorder.events



def test_failed_reload_and_restore_retire_only_the_poisoned_model(monkeypatch, tmp_path):
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=True, limit=2)
    monkeypatch.setattr(shared, "weight_load_location", "cpu")
    model, previous = _loaded_model(tmp_path)
    model.cond_stage_model_empty_prompt = empty_prompt_of(model)
    other_info, other_weights = _checkpoint("other", 3)
    other_path = tmp_path / other_info.filename
    save_file(other_weights, other_path)
    other_info.filename = str(other_path)
    other = TinySD()
    sd_models.load_model_weights(other, other_info, None, sd_models.Timer())
    sd_models.model_data.set_sd_model(other)
    next_info, next_weights = _checkpoint("alternate", 2)
    next_path = tmp_path / next_info.filename
    save_file(next_weights, next_path)
    next_info.filename = str(next_path)

    def invalidate_during_load(_state_dict):
        os.unlink(previous.filename)
        _edit_mapped_fp32_tensor(next_path, "model.diffusion_model.2.weight", 7.0)
        openclaw_lifecycle_epochs.note_vae_commit(model, bytes_changed=True, object_changed=True, publish=False)

    model.after_load_weights = invalidate_during_load
    recorder.events.clear()
    with pytest.raises(RuntimeError, match="Checkpoint source changed while applying weights") as failure:
        sd_models.reload_model_weights(info=next_info)

    assert next_info.filename in str(failure.value)
    assert isinstance(failure.value.__cause__, RuntimeError)
    assert str(failure.value.__cause__) == f"Previous checkpoint source changed before restoring weights: {previous.filename}"
    assert sd_models.model_data.sd_model is None
    assert sd_models.model_data.loaded_sd_models == [other]
    assert model.checkpoint_file_key is None and model.cond_stage_model_empty_prompt is None
    assert openclaw_lifecycle_epochs.take_pending_vae_commit(model) == (False, False)
    assert sd_vae.base_vae is None and sd_vae.loaded_vae_file is None
    assert shared.opts.sd_checkpoint_hash == ""
    assert not {"hijack", "model_loaded_callback", "publish_checkpoint_commit"}.intersection(recorder.events)

    assert sd_models.reload_model_weights(info=other_info) is other
    assert sd_models.model_data.get_sd_model() is other
    expected = other_weights["model.diffusion_model.0.weight"].to(other.model.diffusion_model[0].weight.dtype)
    assert torch.equal(other.model.diffusion_model[0].weight, expected)


@pytest.mark.parametrize("replace_during_restore", [False, True], ids=["before-restore", "during-restore-read"])
def test_same_path_restore_cannot_publish_a_successor_revision(monkeypatch, tmp_path, replace_during_restore):
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=True)
    monkeypatch.setattr(shared, "weight_load_location", "cpu")
    model, info = _loaded_model(tmp_path)
    original = model.checkpoint_file_key
    model.cond_stage_model_empty_prompt = empty_prompt_of(model)
    replacement = tmp_path / "replacement.safetensors"
    save_file(_checkpoint("replacement", 42)[1], replacement)

    def edit_after_load(state_dict):
        if state_dict.source_file_key == original:
            if replace_during_restore:
                raise RuntimeError("Injected checkpoint apply failure")
            replacement.replace(info.filename)

    model.after_load_weights = edit_after_load
    if replace_during_restore:
        get_state_dict = sd_models.get_checkpoint_state_dict
        reads = []

        def replace_before_restore_read(info, timer):
            if reads:
                replacement.replace(info.filename)
            reads.append(info.filename)
            return get_state_dict(info, timer)

        monkeypatch.setattr(sd_models, "get_checkpoint_state_dict", replace_before_restore_read)

    recorder.events.clear()
    message = "Injected checkpoint apply failure" if replace_during_restore else "Checkpoint source changed while applying weights"
    with pytest.raises(RuntimeError, match=message) as failure:
        sd_models.reload_model_weights(model, info, forced_reload=True)

    assert isinstance(failure.value.__cause__, RuntimeError)
    expected = "Previous checkpoint revision could not be restored" if replace_during_restore else "Previous checkpoint source changed before restoring weights"
    assert expected in str(failure.value.__cause__)
    assert sd_models.model_data.sd_model is None
    assert model not in sd_models.model_data.loaded_sd_models
    assert model.checkpoint_file_key is None and model.cond_stage_model_empty_prompt is None
    assert not {"hijack", "model_loaded_callback", "publish_checkpoint_commit"}.intersection(recorder.events)


def test_rollback_rejects_a_different_external_vae_revision(monkeypatch, tmp_path):
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=True)
    model, previous = _loaded_model(tmp_path)
    model.loaded_vae_file_key = ("vae.safetensors", (1,))
    alternate, alternate_weights = _checkpoint("alternate", 2)
    path = tmp_path / alternate.filename
    save_file(alternate_weights, path)
    alternate.filename = str(path)

    def fail_alternate(state_dict):
        if state_dict.source_file_key[0] == str(path):
            raise RuntimeError("Injected checkpoint apply failure")

    def load_new_vae(model, *_args):
        model.loaded_vae_file_key = ("vae.safetensors", (2,))

    model.after_load_weights = fail_alternate
    monkeypatch.setattr(sd_vae, "load_vae", load_new_vae)
    recorder.events.clear()
    with pytest.raises(RuntimeError, match="Injected checkpoint apply failure") as failure:
        sd_models.reload_model_weights(model, alternate)

    assert isinstance(failure.value.__cause__, RuntimeError)
    assert str(failure.value.__cause__) == f"Previous VAE revision could not be restored for checkpoint: {previous.filename}"
    assert sd_models.model_data.sd_model is None
    assert model not in sd_models.model_data.loaded_sd_models
    assert "model_loaded_callback" not in recorder.events


@pytest.mark.parametrize("promoted", [False, True], ids=["configured-precision", "promoted-precision"])
def test_failed_checkpoint_switch_certifies_external_vae_precision(monkeypatch, tmp_path, promoted):
    recorder = _environment(monkeypatch, torch.device("cpu"), unified=True)
    model, previous = _loaded_model(tmp_path)
    if promoted:
        sd_vae.retry_vae_precision(model, torch.float32, lambda: None)

    vae_path, weights = _vae_file(tmp_path, 7)
    save_file(weights, vae_path)
    monkeypatch.setattr(sd_vae, "load_vae", _REAL_LOAD_VAE)
    monkeypatch.setattr(sd_vae, "resolve_vae", lambda _filename: sd_vae.VaeResolution(vae_path))
    monkeypatch.setattr(sd_vae, "vae_dict", {})
    monkeypatch.setitem(shared.opts.data, "sd_vae_checkpoint_cache", 0)
    monkeypatch.setattr(shared, "weight_load_location", "cpu")
    sd_vae.reload_vae_weights(model, vae_file=vae_path)
    expected = {key: value.clone() for key, value in model.first_stage_model.state_dict().items()}
    if promoted:
        assert any(not torch.equal(value, value.bfloat16().float()) for value in expected.values())

    alternate, alternate_weights = _checkpoint("alternate", 2)
    path = tmp_path / alternate.filename
    save_file(alternate_weights, path)
    alternate.filename = str(path)
    primary_error = RuntimeError("Injected checkpoint apply failure")

    def fail_alternate(state_dict):
        if state_dict.source_file_key[0] == str(path):
            raise primary_error

    model.after_load_weights = fail_alternate
    recorder.events.clear()
    with pytest.raises(RuntimeError) as failure:
        sd_models.reload_model_weights(model, alternate)
    assert failure.value is primary_error
    if promoted:
        assert isinstance(failure.value.__cause__, RuntimeError)
        assert "Previous VAE precision" in str(failure.value.__cause__)
        assert sd_models.model_data.sd_model is None and model not in sd_models.model_data.loaded_sd_models
        assert model.checkpoint_file_key is None and "model_loaded_callback" not in recorder.events
    else:
        assert failure.value.__cause__ is None
        assert sd_models.model_data.sd_model is model and model.sd_checkpoint_info is previous
        for key, tensor in model.first_stage_model.state_dict().items():
            assert tensor.dtype == expected[key].dtype and torch.equal(tensor, expected[key])


@pytest.mark.parametrize("was_loaded", [False, True], ids=["initial-load", "after-prior-load"])
def test_fresh_checkpoint_with_a_changed_embedding_retires_before_commit(monkeypatch, tmp_path, was_loaded):
    from modules import hashes
    from modules.textual_inversion import textual_inversion as ti

    recorder = _environment(monkeypatch, torch.device("cpu"), unified=True)
    monkeypatch.setattr(shared, "weight_load_location", "cpu")
    sd_models.model_data.was_loaded_at_least_once = was_loaded
    info, weights = _checkpoint("checkpoint", 2)
    path = tmp_path / info.filename
    save_file(weights, path)
    info.filename = str(path)

    created = []

    def instantiate(_config, _state_dict):
        model = TinySD()
        created.append(model)
        return model

    monkeypatch.setattr(sd_models, "load_model_config", lambda *_args: {})
    monkeypatch.setattr(sd_models, "instantiate_from_config", instantiate)
    monkeypatch.setattr(ti.EmbeddingDatabase, "get_expected_shape", lambda _db: 2048)
    database = ti.EmbeddingDatabase()
    embeddings = tmp_path / "embeddings"
    embeddings.mkdir()
    database.add_embedding_dir(str(embeddings))
    embedding_path = embeddings / "style.safetensors"
    replacement = tmp_path / "replacement.safetensors"
    save_file({"emb_params": torch.ones(1, 768)}, embedding_path)
    save_file({"emb_params": torch.full((1, 768), 7.0)}, replacement)
    monkeypatch.setattr(sd_models.sd_hijack.model_hijack, "embedding_db", database)
    hash_file = hashes.sha256

    def replace_during_hash(filename, *args, **kwargs):
        if os.fspath(filename) == str(embedding_path) and replacement.exists():
            assert sd_models.model_data.sd_model is created[0]
            openclaw_lifecycle_epochs.note_vae_commit(created[0], bytes_changed=True, object_changed=True, publish=False)
            replacement.replace(embedding_path)
        return hash_file(filename, *args, **kwargs)

    monkeypatch.setattr(hashes, "sha256", replace_during_hash)
    with pytest.raises(ti.EmbeddingSourceChanged, match="Embedding source changed"):
        sd_models.reload_model_weights(info=info)

    assert len(created) == 1
    assert sd_models.model_data.sd_model is None
    assert not sd_models.model_data.loaded_sd_models
    assert sd_models.model_data.was_loaded_at_least_once is was_loaded
    assert created[0].checkpoint_file_key is None and created[0].cond_stage_model_empty_prompt is None
    assert openclaw_lifecycle_epochs.take_pending_vae_commit(created[0]) == (False, False)
    assert shared.opts.sd_checkpoint_hash == ""
    assert not {"model_loaded_callback", "get_empty_cond", "publish_checkpoint_commit"}.intersection(recorder.events)

    model = sd_models.reload_model_weights(info=info)
    assert model is created[1] and sd_models.model_data.sd_model is model
    assert sd_models.model_data.loaded_sd_models == [model]
    assert sd_models.model_data.was_loaded_at_least_once
    assert torch.equal(database.skipped_embeddings["style"].vec, torch.full((1, 768), 7.0))
    assert torch.equal(model.cond_stage_model_empty_prompt, empty_prompt_of(model))
    assert recorder.events.count("publish_checkpoint_commit") == 1


def _cached_checkpoints_with_embeddings(monkeypatch, tmp_path, alternate_width):
    from modules.textual_inversion import textual_inversion as ti

    _environment(monkeypatch, torch.device("cpu"), unified=True, limit=2)
    primary, primary_info = _loaded_model(tmp_path)
    alternate_info, weights = _checkpoint("alternate", 2)
    alternate_path = tmp_path / alternate_info.filename
    save_file(weights, alternate_path)
    alternate_info.filename = str(alternate_path)
    alternate = TinySD()
    sd_models.load_model_weights(alternate, alternate_info, None, sd_models.Timer())
    sd_models.model_data.loaded_sd_models.append(alternate)
    for model, width, token in ((primary, 16, 6), (alternate, alternate_width, 7)):
        monkeypatch.setattr(model.cond_stage_model, "encode_embedding_init_text",
                            lambda _prompt, count, width=width: torch.zeros(count, width), raising=False)
        monkeypatch.setattr(model.cond_stage_model, "tokenize", lambda _texts, token=token: [[token]], raising=False)

    directory = tmp_path / "embeddings"
    directory.mkdir()
    save_file({"emb_params": torch.ones(1, 16)}, directory / "first.safetensors")
    save_file({"emb_params": torch.ones(1, 32)}, directory / "second.safetensors")
    database = ti.EmbeddingDatabase()
    database.add_embedding_dir(str(directory))
    monkeypatch.setattr(sd_models.sd_hijack.model_hijack, "embedding_db", database)
    assert database.load_textual_inversion_embeddings(force_reload=True)
    return primary, primary_info, alternate, alternate_info, database


@pytest.mark.parametrize("width, name", [(16, "first"), (32, "second")], ids=["changed-tokenizer", "changed-width"])
def test_cached_checkpoint_switch_rebinds_unchanged_embedding_files(monkeypatch, tmp_path, width, name):
    primary, primary_info, alternate, alternate_info, database = _cached_checkpoints_with_embeddings(monkeypatch, tmp_path, width)
    assert list(database.word_embeddings) == ["first"]
    assert database.find_embedding_at_position([6], 0)[0].name == "first"
    assert sd_models.reload_model_weights(info=alternate_info) is alternate
    assert database.expected_shape == width and list(database.word_embeddings) == [name]
    assert database.find_embedding_at_position([7], 0)[0].name == name
    assert database.find_embedding_at_position([6], 0) == (None, None)

    assert sd_models.reload_model_weights(info=primary_info) is primary
    assert database.expected_shape == 16 and list(database.word_embeddings) == ["first"]
    assert database.find_embedding_at_position([6], 0)[0].name == "first"


def test_failed_cached_checkpoint_embedding_refresh_retires_that_checkpoint(monkeypatch, tmp_path):
    primary, _primary_info, alternate, alternate_info, database = _cached_checkpoints_with_embeddings(monkeypatch, tmp_path, 32)

    def fail(*_args):
        raise RuntimeError("cannot determine cached checkpoint embedding width")

    monkeypatch.setattr(alternate.cond_stage_model, "encode_embedding_init_text", fail)
    with pytest.raises(RuntimeError, match="cannot determine cached checkpoint embedding width"):
        sd_models.reload_model_weights(info=alternate_info)

    assert sd_models.model_data.sd_model is None
    assert sd_models.model_data.loaded_sd_models == [primary]
    assert alternate.checkpoint_file_key is None
    assert database.expected_shape == 16 and list(database.word_embeddings) == ["first"]
