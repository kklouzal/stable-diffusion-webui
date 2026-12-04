from types import SimpleNamespace

import open_clip.model
import pytest
import safetensors.torch
import torch


@pytest.fixture
def clip_g_projection(lora_networks, monkeypatch):
    from modules.sd_hijack_open_clip import FrozenOpenCLIPEmbedder2WithCustomWords
    from sgm.modules.encoders.modules import FrozenOpenCLIPEmbedder2

    networks = lora_networks
    clip = open_clip.model.CLIP.__new__(open_clip.model.CLIP)
    torch.nn.Module.__init__(clip)
    clip.text_projection = torch.nn.Parameter(torch.tensor([[1.0, 2.0, -4.0], [3.0, 7.0, 11.0]]))
    embedder = FrozenOpenCLIPEmbedder2.__new__(FrozenOpenCLIPEmbedder2)
    torch.nn.Module.__init__(embedder)
    embedder.model = clip
    embedder.legacy = False

    wrapped = FrozenOpenCLIPEmbedder2WithCustomWords.__new__(FrozenOpenCLIPEmbedder2WithCustomWords)
    torch.nn.Module.__init__(wrapped)
    wrapped.wrapped = embedder
    model = SimpleNamespace(
        is_sdxl=True,
        conditioner=SimpleNamespace(embedders=[torch.nn.Identity(), wrapped]),
        model=torch.nn.Module(),
    )
    monkeypatch.setattr(networks.sd_models.model_data, "sd_model", model)
    networks.assign_network_names_to_compvis_modules(model)
    return networks, model, embedder


def _write_adapter(path, up, down, **extra):
    tensors = {"lora_up.weight": up, "lora_down.weight": down, "alpha": torch.tensor(1.0), **extra}
    safetensors.torch.save_file({f"lora_te2_text_projection.{name}": value for name, value in tensors.items()}, str(path))
    return SimpleNamespace(filename=str(path), shorthash="", read_hash=lambda: None)


@pytest.mark.parametrize("functional", [False, True])
def test_pooled_lora_uses_text_multiplier_and_linear_orientation(clip_g_projection, monkeypatch, tmp_path, functional):
    networks, model, embedder = clip_g_projection
    clip = embedder.model
    parameter = clip.text_projection
    base = parameter.detach().clone()
    target = networks.network.SDXL_CLIP_G_TEXT_PROJECTION
    up = torch.tensor([[1.0, -3.0], [2.0, 7.0], [-1.0, 4.0]])
    down = torch.tensor([[4.0, 5.0], [2.0, 1.0]])
    source = _write_adapter(tmp_path / "projection.safetensors", up, down)
    monkeypatch.setattr(networks, "available_networks", {"adapter": source})
    monkeypatch.setattr(networks, "available_network_aliases", {"adapter": source})
    monkeypatch.setitem(networks.shared.opts.data, "lora_functional", functional)

    assert networks.load_networks(["adapter"], [0.25], [7.0])
    parsed = networks.loaded_networks[0]
    assert set(parsed.modules) == {target}
    assert not parsed.unmatched_keys
    assert networks.current_text_encoder_state_identity()[0][0][1] == float(0.25).hex()

    delta = (up.double() @ down.double()) * (0.25 / 2)
    expected = (base.double() + delta.T).float()
    assert torch.equal(parameter, expected)
    assert clip.text_projection is parameter
    assert set(clip.state_dict()) == {"text_projection"}
    features = torch.tensor([[[5.0, 1.0], [-2.0, 3.0]], [[1.0, 4.0], [10.0, 7.0]]])
    tokens = torch.tensor([[1, 100], [100, 2]])
    assert torch.equal(embedder.pool(features, tokens), torch.stack((features[0, 1], features[1, 0])) @ expected)

    proxy = model.network_lora_clip_g_projection
    networks.assign_network_names_to_compvis_modules(model)
    assert model.network_lora_clip_g_projection is proxy
    assert target not in model.network_layer_mapping
    assert not networks.load_networks(["adapter"], [0.25], [7.0])
    assert networks.load_networks([])
    assert torch.equal(clip.text_projection, base)
    assert networks.current_text_encoder_state_identity()[0] == ()


@pytest.mark.parametrize("functional", [False, True])
def test_projection_publication_failure_restores_previous_state(clip_g_projection, monkeypatch, tmp_path, functional):
    networks, _, embedder = clip_g_projection
    target = networks.network.SDXL_CLIP_G_TEXT_PROJECTION
    down = torch.tensor([[1.0, 3.0]])
    good = networks.load_network("good", _write_adapter(tmp_path / "good.safetensors", torch.ones(3, 1), down))
    bad = networks.load_network("bad", _write_adapter(tmp_path / "bad.safetensors", torch.full((3, 1), 2.0), down))
    monkeypatch.setitem(networks.shared.opts.data, "lora_functional", functional)

    assert networks._publish_applied_state([good])
    applied = embedder.model.text_projection.detach().clone()
    previous = networks.current_text_encoder_state_identity()

    def fail(_weight):
        raise RuntimeError("cannot compute projection")

    monkeypatch.setattr(bad.modules[target], "calc_updown", fail)
    with pytest.raises(RuntimeError, match="cannot compute projection"):
        networks._publish_applied_state([bad])

    assert torch.equal(embedder.model.text_projection, applied)
    assert networks.loaded_networks == [good]
    assert networks.current_text_encoder_state_identity() == previous


@pytest.mark.parametrize("missing", [False, True])
def test_projection_checkpoint_reload_retires_restored_backup(clip_g_projection, tmp_path, missing):
    networks, model, embedder = clip_g_projection
    clip = embedder.model
    parameter = clip.text_projection
    base = parameter.detach().clone()
    source = _write_adapter(tmp_path / "projection.safetensors", torch.ones(3, 1), torch.ones(1, 2))
    parsed = networks.load_network("adapter", source)
    assert networks._publish_applied_state([parsed])
    assert not torch.equal(parameter, base)

    next_base = base if missing else base * 2
    clip.load_state_dict({} if missing else {"text_projection": next_base}, strict=False)
    assert clip.text_projection is parameter
    assert torch.equal(parameter, next_base)

    networks.assign_network_names_to_compvis_modules(model)
    assert not networks.loaded_networks
    assert networks._publish_applied_state([parsed])
    assert torch.equal(parameter, next_base + 1.0)
    assert networks._publish_applied_state([])
    assert torch.equal(parameter, next_base)


def test_projection_refuses_bias_that_raw_pooling_cannot_use(clip_g_projection, tmp_path):
    networks, _, _ = clip_g_projection
    with pytest.raises(ValueError, match="SDXL CLIP-G text projection requires standard up/down factors without bias"):
        networks.load_network("biased", _write_adapter(
            tmp_path / "biased.safetensors", torch.ones(3, 1), torch.ones(1, 2), bias=torch.zeros(3),
        ))


def test_projection_backup_follows_registered_module_teardown(clip_g_projection, tmp_path):
    networks, model, embedder = clip_g_projection
    target = model.network_lora_clip_g_projection
    source = _write_adapter(tmp_path / "projection.safetensors", torch.ones(3, 1), torch.ones(1, 2))
    assert networks._publish_applied_state([networks.load_network("adapter", source)])
    assert embedder.model.network_weights_backup is target.network_weights_backup

    networks.sd_models.send_model_to_trash(embedder.model)
    assert target.network_weights_backup is None
    assert embedder.model.text_projection.device.type == "meta"


def test_alias_only_matches_the_proved_raw_projection(lora_networks, monkeypatch, tmp_path):
    networks = lora_networks
    key = "1_model_text_projection"
    linear = torch.nn.Linear(2, 3, bias=False)
    monkeypatch.setattr(networks.shared.sd_model, "network_layer_mapping", {key: linear})
    assert not networks.network.is_text_encoder_key(key)
    source = _write_adapter(tmp_path / "generic.safetensors", torch.ones(3, 1), torch.ones(1, 2))
    with pytest.raises(ValueError, match="no weights or bundled embeddings apply"):
        networks.load_network("adapter", source)
