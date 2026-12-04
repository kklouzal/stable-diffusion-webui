import json
import struct
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file


LAYER = "diffusion_model_adapter"


@pytest.fixture
def mapped_weights(lora_networks, monkeypatch):
    networks = lora_networks
    monkeypatch.setattr(networks.shared, "weight_load_location", "cpu")
    monkeypatch.setattr(networks.devices, "device", torch.device("cpu"))
    monkeypatch.setitem(networks.shared.opts.data, "disable_mmap_load_safetensors", False)
    layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
    layer.network_layer_name = LAYER
    networks.shared.sd_model.network_layer_mapping = {LAYER: layer}
    return networks, layer


def _adapter(path, tensors):
    save_file(tensors, str(path))
    return SimpleNamespace(filename=str(path), shorthash="", read_hash=lambda: None)


def _replace_tensor_data(path, value):
    # Preserve the valid header and overwrite only the synthetic payload in the same inode.
    with path.open("r+b") as source:
        header_bytes = int.from_bytes(source.read(8), "little")
        entries = json.loads(source.read(header_bytes))
        for entry in entries.values():
            start, end = entry["data_offsets"]
            encoded = struct.pack("<q", int(value)) if entry["dtype"] == "I64" else struct.pack("<f", value)
            source.seek(8 + header_bytes + start)
            source.write(encoded * ((end - start) // len(encoded)))


@pytest.mark.parametrize(("fields", "retained"), [
    ({"diff": (2, 2), "diff_b": (2,)}, ("weight", "ex_bias")),
    ({"w_norm": (2, 2), "b_norm": (2,)}, ("w_norm", "b_norm")),
    ({"weight": (2,), "on_input": ()}, ("w",)),
    ({"a1.weight": (2, 2), "a2.weight": (2, 2), "b1.weight": (2, 2), "b2.weight": (2, 2), "alpha": ()},
     ("w1a", "w2a", "w1b", "w2b")),
    ({**{f"hada_w{i}_{side}": (2, 2) for i in (1, 2) for side in ("a", "b")}, "hada_t1": (2, 2, 1, 1), "hada_t2": (2, 2, 1, 1)},
     ("w1a", "w1b", "w2a", "w2b", "t1", "t2")),
    ({"lokr_w1": (1, 1), "lokr_w2": (2, 2)}, ("w1", "w2")),
    ({**{f"lokr_w{i}_{side}": (2, 2) for i in (1, 2) for side in ("a", "b")}, "lokr_t2": (2, 2, 1, 1)},
     ("w1a", "w1b", "w2a", "w2b", "t2")),
    ({"oft_blocks": (1, 2, 2), "rescale": (2,), "alpha": ()}, ("oft_blocks", "rescale", "alpha")),
    ({"oft_diag": (1, 2, 2), "rescale": (2,)}, ("oft_blocks", "rescale")),
    ({"lora_up.weight": (2, 1), "lora_down.weight": (1, 2), "bias": (2, 2), "dora_scale": (2, 1)},
     ("bias", "dora_scale")),
], ids=["full", "norm", "ia3", "glora", "hada", "lokr", "lokr-decomposed", "oft", "oft-diagonal", "lora-extras"])
def test_retained_adapter_tensors_survive_mapped_file_edit(mapped_weights, tmp_path, fields, retained):
    networks, _ = mapped_weights
    path = tmp_path / "adapter.safetensors"
    tensors = {f"{LAYER}.{name}": torch.ones(shape, dtype=torch.float32) for name, shape in fields.items()}
    parsed = networks.load_network("adapter", _adapter(path, tensors))

    _replace_tensor_data(path, 7.0)

    module = parsed.modules[LAYER]
    for name in retained:
        value = getattr(module, name)
        assert torch.equal(value, torch.ones_like(value)), name


def test_bundled_embedding_survives_mapped_file_edit(mapped_weights, tmp_path):
    networks, _ = mapped_weights
    path = tmp_path / "bundle.safetensors"
    entry = _adapter(path, {
        "bundle_emb.word.string_to_param.*": torch.ones(1, 2, dtype=torch.float32),
        "bundle_emb.word.step": torch.tensor(1, dtype=torch.int64),
    })
    embedding = networks.load_network("bundle", entry).bundle_embeddings["word"]

    _replace_tensor_data(path, 7.0)

    assert torch.equal(embedding.vec, torch.ones(1, 2))
    assert embedding.step.item() == 1


def test_source_revision_is_checked_after_adapter_tensors_are_copied(mapped_weights, tmp_path, monkeypatch):
    networks, _ = mapped_weights
    path = tmp_path / "adapter.safetensors"
    entry = _adapter(path, {f"{LAYER}.diff": torch.ones(2, 2, dtype=torch.float32)})
    module_type = networks.network_full.ModuleTypeFull
    create = module_type.create_module

    def edit_after_copy(self, net, weights):
        module = create(self, net, weights)
        _replace_tensor_data(path, 7.0)
        return module

    monkeypatch.setattr(module_type, "create_module", edit_after_copy)
    with pytest.raises(RuntimeError, match="source changed while reading adapter tensors"):
        networks.load_network("adapter", entry)


def test_failed_replacement_rolls_back_to_original_file_bytes(mapped_weights, tmp_path, monkeypatch):
    networks, layer = mapped_weights
    path = tmp_path / "adapter.safetensors"
    entry = _adapter(path, {f"{LAYER}.diff": torch.ones(2, 2, dtype=torch.float32)})
    bad = _adapter(tmp_path / "malformed.safetensors", {f"{LAYER}.diff": torch.ones(1, 1, dtype=torch.float32)})
    catalog = {"adapter": entry, "malformed": bad}
    monkeypatch.setattr(networks, "available_networks", catalog)
    monkeypatch.setattr(networks, "available_network_aliases", catalog)
    networks.load_networks(["adapter"])
    previous = networks.loaded_networks[0]

    _replace_tensor_data(path, 7.0)
    with pytest.raises(RuntimeError, match="delta shape"):
        networks.load_networks(["adapter", "malformed"])

    assert networks.loaded_networks == [previous]
    assert torch.equal(layer.weight, torch.ones_like(layer.weight))
