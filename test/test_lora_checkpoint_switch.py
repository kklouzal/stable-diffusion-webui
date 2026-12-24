"""Loading a checkpoint into the live model (load_state_dict(strict=False)) while LoRAs are merged into it."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def merged(lora_networks, monkeypatch):
    """merged(tensors): a bias-less layer with that adapter merged, its base weight, and a function that removes it."""
    networks = lora_networks
    # The one hook of lora_patches.LoraPatches this needs.
    monkeypatch.setattr(networks, "originals", SimpleNamespace(Linear_load_state_dict=torch.nn.Linear._load_from_state_dict))
    monkeypatch.setattr(torch.nn.Linear, "_load_from_state_dict", networks.network_Linear_load_state_dict)

    def merge(tensors):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False)).requires_grad_(False)
        layer = model[0]
        layer.network_layer_name = "diffusion_model_layer"
        base = layer.weight.clone()
        net = networks.network.Network("adapter", SimpleNamespace(filename="adapter.safetensors", shorthash="x"))
        net.source_key = ("adapter", 1)
        weights = networks.network.NetworkWeights("adapter.layer", "layer", tensors, layer)
        net.modules[layer.network_layer_name] = networks.network_full.NetworkModuleFull(net, weights)
        networks._set_loaded_networks([net])
        networks.network_apply_weights(layer)

        def remove():
            networks._set_loaded_networks([])
            networks.network_apply_weights(layer)

        return model, layer, base, remove

    yield merge
    networks._set_loaded_networks([])


def test_a_layer_the_checkpoint_lacks_gets_its_base_back(merged):
    model, layer, base, remove = merged({"diff": torch.ones(4, 4)})
    assert not torch.equal(layer.weight, base)

    model.load_state_dict({}, strict=False)
    remove()

    assert torch.equal(layer.weight, base)


def test_a_bias_that_a_lora_created_does_not_outlive_the_switch(merged):
    model, layer, _base, remove = merged({"diff": torch.zeros(4, 4), "diff_b": torch.ones(4)})
    assert layer.bias is not None
    replacement = torch.randn(4, 4)

    model.load_state_dict({"0.weight": replacement}, strict=False)
    remove()

    assert torch.equal(layer.weight, replacement) and layer.bias is None
