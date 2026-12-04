from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from test.helpers import init_shared

shared = init_shared()

from modules import devices, openclaw_cache_epochs, processing, sd_models, sd_vae  # noqa: E402


@pytest.fixture
def vae_request(monkeypatch, tmp_path):
    good = tmp_path / "good.safetensors"
    bad = tmp_path / "bad.safetensors"
    save_file({"0.weight": torch.ones(2, 2), "1.weight": torch.ones(2, 2)}, good)
    save_file({"0.weight": torch.full((2, 2), 7.0), "1.weight": torch.ones(1, 1)}, bad)

    def new_checkpoint(first_stage=None, *, requires_external=False):
        first_stage = first_stage if first_stage is not None else torch.nn.Sequential(
            torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 2, bias=False),
        )
        with torch.no_grad():
            for parameter in first_stage.parameters():
                parameter.fill_(1)
        model = SimpleNamespace(
            first_stage_model=first_stage, lowvram=False, requires_external_vae=requires_external,
            sd_checkpoint_info=SimpleNamespace(filename="checkpoint.safetensors"), checkpoint_file_key=("checkpoint", 1),
        )
        sd_models.model_data.set_sd_model(model)
        return model

    monkeypatch.setattr(sd_models, "model_data", sd_models.SdModelData())
    sd_models.model_data.was_loaded_at_least_once = True
    monkeypatch.setattr(devices, "dtype_vae", torch.float32)
    monkeypatch.setattr(shared, "weight_load_location", "cpu")
    monkeypatch.setitem(shared.opts.data, "sd_vae_overrides_per_model_preferences", True)
    monkeypatch.setitem(shared.opts.data, "sd_vae_checkpoint_cache", 1)
    for name in ("loaded_vae_file", "base_vae", "checkpoint_info"):
        monkeypatch.setattr(sd_vae, name, None)
    monkeypatch.setattr(sd_vae, "vae_dict", {path.name: str(path) for path in (good, bad)})
    monkeypatch.setattr(sd_vae, "checkpoints_loaded", sd_vae.collections.OrderedDict())
    monkeypatch.setattr(sd_models, "reload_model_weights", lambda: sd_models.model_data.sd_model)
    monkeypatch.setattr(sd_models, "weights_load_in_place_on_device", lambda model: True)
    releases = []
    monkeypatch.setattr(sd_models, "release_model_for_in_place_reload", releases.append)
    monkeypatch.setattr(sd_models, "send_model_to_device", lambda model: None)
    original_undo_hijack = sd_vae.sd_hijack.model_hijack.undo_hijack
    monkeypatch.setattr(sd_vae.sd_hijack.model_hijack, "undo_hijack", lambda model: None)
    monkeypatch.setattr(sd_vae.sd_hijack.model_hijack, "hijack", lambda model: None)
    monkeypatch.setattr(sd_vae.script_callbacks, "model_loaded_callback", lambda model: None)
    monkeypatch.setattr(sd_vae.openclaw_cuda_graphs, "note_vae_loaded", lambda model: None)

    return SimpleNamespace(good=good, bad=bad, new_checkpoint=new_checkpoint, releases=releases, undo_hijack=original_undo_hijack)


def _vae_epochs():
    return openclaw_cache_epochs.epoch_subset(("vae_bytes_epoch", "vae_object_epoch"))


@pytest.mark.parametrize("starting_vae", ["embedded", "external", "required"])
def test_rejected_vae_override_preserves_live_values_and_epoch(vae_request, monkeypatch, starting_vae):
    previous_option = "None" if starting_vae == "embedded" else vae_request.good.name
    monkeypatch.setitem(shared.opts.data, "sd_vae", previous_option)
    model = vae_request.new_checkpoint(requires_external=starting_vae == "required")
    if starting_vae != "embedded":
        sd_vae.reload_vae_weights(model)
    sample = torch.ones(1, 2)
    expected = model.first_stage_model(sample).detach().clone()
    identity = (getattr(model, "loaded_vae_file_key", None), sd_vae.get_loaded_vae_hash(), _vae_epochs())

    with pytest.raises(RuntimeError, match="size mismatch"):
        processing.apply_processing_override_settings(SimpleNamespace(override_settings={"sd_vae": vae_request.bad.name}))

    assert shared.opts.sd_vae == previous_option
    assert sd_models.model_data.sd_model is model
    assert (getattr(model, "loaded_vae_file_key", None), sd_vae.get_loaded_vae_hash(), _vae_epochs()) == identity
    assert torch.equal(model.first_stage_model(sample), expected)


def test_unexpected_partial_apply_retires_model_before_override_restore(vae_request, monkeypatch):
    monkeypatch.setitem(shared.opts.data, "sd_vae", vae_request.good.name)
    model = vae_request.new_checkpoint(requires_external=True)
    sd_vae.reload_vae_weights(model)
    vae_request.releases.clear()
    previous_epochs = _vae_epochs()

    def partial_write(_weights):
        assert vae_request.releases == [model]  # graph invalidation precedes any live weight copy
        with torch.no_grad():
            model.first_stage_model[0].weight.fill_(7)
        raise RuntimeError("injected error after VAE write")

    monkeypatch.setattr(model.first_stage_model, "load_state_dict", partial_write)
    with pytest.raises(RuntimeError, match="injected error after VAE write"):
        processing.apply_processing_override_settings(SimpleNamespace(override_settings={"sd_vae": vae_request.bad.name}))

    assert sd_models.model_data.sd_model is None
    assert not sd_models.model_data.loaded_sd_models
    assert model.checkpoint_file_key is None
    assert model.loaded_vae_hash is None
    assert sd_vae.get_loaded_vae_name() is None
    assert sd_vae.get_loaded_vae_hash() is None
    assert shared.opts.sd_vae == vae_request.good.name
    assert _vae_epochs() == previous_epochs

    replacement = vae_request.new_checkpoint(requires_external=True)
    sd_vae.reload_vae_weights(replacement)
    assert sd_vae.get_loaded_vae_name() == vae_request.good.name
    assert torch.equal(replacement.first_stage_model(torch.ones(1, 2)), torch.full((1, 2), 4.0))
    assert _vae_epochs() != previous_epochs


@pytest.mark.parametrize("stage", ["movement", "unhijack"])
def test_partial_vae_preparation_retires_model_before_override_restore(vae_request, monkeypatch, stage):
    monkeypatch.setitem(shared.opts.data, "sd_vae", vae_request.good.name)
    model = vae_request.new_checkpoint(requires_external=True)
    sd_vae.reload_vae_weights(model)
    previous_epochs = _vae_epochs()

    def preparation_failure(*_args, **_kwargs):
        raise RuntimeError(f"injected {stage} failure")

    if stage == "movement":
        # Exercise PyTorch's real recursive move with a second device available on this CPU fixture.
        monkeypatch.setattr(devices, "cpu", torch.device("meta"))
        monkeypatch.setattr(sd_models, "weights_load_in_place_on_device", lambda model: False)
        monkeypatch.setattr(sd_models, "model_has_torchao_quantization", lambda model: False)
        monkeypatch.setattr(model, "to", model.first_stage_model.to, raising=False)
        monkeypatch.setattr(model.first_stage_model[1], "_apply", preparation_failure)
    else:
        # The actual unhijack removes this alias before undoing the process-wide optimizations.
        model.conditioner = SimpleNamespace(embedders=[])
        model.cond_stage_model = torch.nn.Identity()
        monkeypatch.setattr(sd_vae.sd_hijack.model_hijack, "undo_hijack", vae_request.undo_hijack)
        monkeypatch.setattr(sd_vae.sd_hijack, "undo_optimizations", preparation_failure)

    with pytest.raises(RuntimeError, match=f"injected {stage} failure"):
        processing.apply_processing_override_settings(SimpleNamespace(override_settings={"sd_vae": vae_request.bad.name}))

    if stage == "movement":
        assert model.first_stage_model[0].weight.is_meta
        assert not model.first_stage_model[1].weight.is_meta
    else:
        assert not hasattr(model, "cond_stage_model")
    assert sd_models.model_data.sd_model is None
    assert not sd_models.model_data.loaded_sd_models
    assert model.checkpoint_file_key is None
    assert model.loaded_vae_hash is None
    assert sd_vae.get_loaded_vae_name() is None
    assert shared.opts.sd_vae == vae_request.good.name
    assert _vae_epochs() == previous_epochs


@pytest.mark.parametrize("stage", ["weights_load_in_place_on_device", "release_model_for_in_place_reload"])
def test_preparation_failure_before_model_changes_preserves_loaded_vae(vae_request, monkeypatch, stage):
    monkeypatch.setitem(shared.opts.data, "sd_vae", vae_request.good.name)
    model = vae_request.new_checkpoint(requires_external=True)
    sd_vae.reload_vae_weights(model)
    identity = (model.checkpoint_file_key, model.loaded_vae_file_key, sd_vae.get_loaded_vae_hash(), _vae_epochs())

    def preparation_failure(_model):
        raise RuntimeError("injected pre-mutation error")

    monkeypatch.setattr(sd_models, stage, preparation_failure)
    with pytest.raises(RuntimeError, match="injected pre-mutation error"):
        processing.apply_processing_override_settings(SimpleNamespace(override_settings={"sd_vae": vae_request.bad.name}))

    assert sd_models.model_data.sd_model is model
    assert sd_models.model_data.loaded_sd_models == [model]
    assert (model.checkpoint_file_key, model.loaded_vae_file_key, sd_vae.get_loaded_vae_hash(), _vae_epochs()) == identity
    assert shared.opts.sd_vae == vae_request.good.name


def test_custom_loader_can_still_transform_checkpoint_shapes(vae_request, monkeypatch):
    class ShapeConvertingVae(torch.nn.Sequential):
        def load_state_dict(self, state):
            converted = dict(state)
            converted["1.weight"] = state["1.weight"].expand(2, 2)
            return super().load_state_dict(converted)

    monkeypatch.setitem(shared.opts.data, "sd_vae", vae_request.bad.name)
    model = vae_request.new_checkpoint(ShapeConvertingVae(torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 2, bias=False)))
    sd_vae.reload_vae_weights(model)
    assert sd_vae.get_loaded_vae_name() == vae_request.bad.name
    assert torch.equal(model.first_stage_model[0].weight, torch.full((2, 2), 7.0))
    assert torch.equal(model.first_stage_model[1].weight, torch.ones(2, 2))
