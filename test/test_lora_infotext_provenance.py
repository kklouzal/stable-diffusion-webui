import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from modules import extra_networks


LAYER = "diffusion_model_provenance"
LORA_SCRIPT = Path("extensions-builtin/Lora/scripts/lora_script.py")


@pytest.fixture
def adapter_request(lora_networks, monkeypatch):
    networks = lora_networks
    from extra_networks_lora import ExtraNetworkLora

    monkeypatch.setattr(networks.shared, "weight_load_location", "cpu")
    monkeypatch.setattr(networks.shared.cmd_opts, "no_hashing", False)
    monkeypatch.setitem(networks.shared.opts.data, "lora_preferred_name", "Alias from file")
    monkeypatch.setitem(networks.shared.opts.data, "lora_add_hashes_to_infotext", True)
    for attr in ("available_networks", "available_network_aliases", "available_network_hash_lookup"):
        monkeypatch.setattr(networks, attr, {})
    layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
    layer.network_layer_name = LAYER
    networks.shared.sd_model.network_layer_mapping = {LAYER: layer}
    activate = ExtraNetworkLora()

    def request(*names):
        p = SimpleNamespace(extra_generation_params={})
        activate.activate(p, [extra_networks.ExtraNetworkParams(items=[name, "1.0"]) for name in names])
        return p.extra_generation_params.get("Lora hashes")

    return networks, layer, request


def test_a_batch_without_loras_does_not_list_the_previous_batchs(adapter_request, tmp_path):
    networks, _layer, _request = adapter_request
    _save(tmp_path / "one.safetensors", 1.0)
    networks.available_networks.update(_catalog(networks, tmp_path / "one.safetensors"))
    from extra_networks_lora import ExtraNetworkLora
    activate, p = ExtraNetworkLora().activate, SimpleNamespace(extra_generation_params={"First": 1})

    activate(p, [extra_networks.ExtraNetworkParams(items=["one", "1.0"])])
    p.extra_generation_params["Last"] = 2
    p.extra_generation_params["Lora errors"] = "one: 1 unmatched keys"
    activate(p, [extra_networks.ExtraNetworkParams(items=["one", "0.5"])])
    assert list(p.extra_generation_params) == ["First", "Lora hashes", "Last"]

    activate(p, [])
    assert p.extra_generation_params == {"First": 1, "Last": 2}


def _save(path, weight, *, metadata=None, shape=(2, 2)):
    save_file({f"{LAYER}.diff": torch.full(shape, weight, dtype=torch.float32)}, str(path), metadata=metadata)


def _catalog(networks, *paths):
    available = {path.stem: networks.network.NetworkOnDisk(path.stem, str(path)) for path in paths}
    aliases = {**available, **{item.alias: item for item in available.values()}}
    networks._publish_available_networks(available, aliases, {})
    return available


def _legacy_hash(path, networks, metadata):
    if metadata:
        return metadata["sshs_model_hash"][:12]
    with path.open("rb") as source:
        return networks.network.hashes.addnet_hash_safetensors(source)[:12]


def _paste(networks, old_hash):
    source = ast.parse(LORA_SCRIPT.read_text())
    declarations = [
        node for node in source.body
        if (isinstance(node, ast.FunctionDef) and node.name == "infotext_pasted")
        or (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "re_lora" for target in node.targets))
    ]
    namespace = {"networks": networks, "re": re}
    exec(compile(ast.Module(body=declarations, type_ignores=[]), str(LORA_SCRIPT), "exec"), namespace)
    p = {"Prompt": "<lora:recorded_name:1>", "Lora hashes": f"recorded_name: {old_hash}"}
    namespace["infotext_pasted"]("", p)
    return p["Prompt"]


@pytest.mark.parametrize("claimed_hash", [True, False], ids=["metadata", "addnet"])
def test_replacement_uses_hash_of_applied_revision(adapter_request, tmp_path, monkeypatch, claimed_hash):
    networks, layer, request = adapter_request
    path, new_file = tmp_path / "adapter.safetensors", tmp_path / "replacement.safetensors"
    old_metadata = {"sshs_model_hash": "a" * 64, "ss_output_name": "old_alias"} if claimed_hash else None
    _save(path, 1., metadata=old_metadata)
    old_hash = _legacy_hash(path, networks, old_metadata)
    disk = _catalog(networks, path)[path.stem]
    assert request("adapter") == f"adapter: {old_hash}"
    old_network = networks.loaded_networks[0]
    assert _paste(networks, old_hash) == f"<lora:{disk.alias}:1>"

    new_metadata = {"sshs_model_hash": "b" * 64, "ss_output_name": "new_alias"} if claimed_hash else None
    _save(new_file, 2., metadata=new_metadata)
    new_hash = _legacy_hash(new_file, networks, new_metadata)
    new_file.replace(path)
    assert _paste(networks, old_hash) == "<lora:recorded_name:1>"

    assert request("adapter") == f"adapter: {new_hash}"
    assert torch.equal(layer.weight, torch.full_like(layer.weight, 2.))
    assert old_network.infotext_hash[:12] == old_hash
    assert old_hash not in networks.available_network_hash_lookup
    assert networks.available_network_hash_lookup[new_hash] is disk
    assert _paste(networks, new_hash) == f"<lora:{disk.alias}:1>"
    if claimed_hash:
        assert disk.alias == "old_alias"  # catalog names change only on registry refresh
        _catalog(networks, path)
        assert _paste(networks, new_hash) == "<lora:new_alias:1>"

    def unexpected_hash_io(*_args):
        pytest.fail("a warm generation must not resolve the infotext hash again")

    monkeypatch.setattr(networks.network.NetworkOnDisk, "hash_for_source", unexpected_hash_io)
    assert request("adapter") == f"adapter: {new_hash}"


def test_hash_is_ready_before_publishing_weights(adapter_request, tmp_path, monkeypatch):
    networks, layer, request = adapter_request
    path = tmp_path / "adapter.safetensors"
    _save(path, 3.)
    digest = _legacy_hash(path, networks, None)
    _catalog(networks, path)
    publish = networks._publish_applied_state

    def remove_after_publication(*args, **kwargs):
        result = publish(*args, **kwargs)
        path.unlink()
        return result

    monkeypatch.setattr(networks, "_publish_applied_state", remove_after_publication)
    assert request("adapter") == f"adapter: {digest}"
    assert torch.equal(layer.weight, torch.full_like(layer.weight, 3.))
    assert _paste(networks, digest) == "<lora:recorded_name:1>"


def test_failed_replacement_leaves_existing_catalog_hash_owner(adapter_request, tmp_path):
    networks, layer, request = adapter_request
    from extra_networks_lora import FatalLoraPreparationError

    path, duplicate, bad = (tmp_path / f"{name}.safetensors" for name in ("adapter", "same_prefix", "malformed"))
    old_metadata, new_metadata = ({"sshs_model_hash": char * 64} for char in "ab")
    _save(path, 1., metadata=old_metadata)
    _save(duplicate, 1., metadata=old_metadata)
    _save(bad, 3., shape=(1, 1))
    entries = _catalog(networks, duplicate, path, bad)
    old_hash, new_hash = "a" * 12, "b" * 12
    assert request("adapter") == f"adapter: {old_hash}"
    replacement = tmp_path / "replacement.safetensors"
    _save(replacement, 2., metadata=new_metadata)
    replacement.replace(path)

    with pytest.raises(FatalLoraPreparationError, match="delta shape"):
        request("adapter", "malformed")

    assert torch.equal(layer.weight, torch.ones_like(layer.weight))
    assert networks.available_network_hash_lookup[old_hash] is entries["adapter"]
    assert new_hash not in networks.available_network_hash_lookup
    assert request("adapter") == f"adapter: {new_hash}"
    assert networks.available_network_hash_lookup[old_hash] is entries["same_prefix"]
    assert networks.available_network_hash_lookup[new_hash] is entries["adapter"]


def test_no_hashing_preserves_metadata_but_skips_new_legacy_digest(adapter_request, tmp_path, monkeypatch):
    networks, _, request = adapter_request
    plain, claimed = (tmp_path / f"{name}.safetensors" for name in ("unique_plain", "unique_claimed"))
    _save(plain, 1.)
    _save(claimed, 1., metadata={"sshs_model_hash": "a" * 64})
    monkeypatch.setattr(networks.shared.cmd_opts, "no_hashing", True)
    _catalog(networks, plain, claimed)

    assert request("unique_plain") is None
    assert request("unique_claimed") == "unique_claimed: aaaaaaaaaaaa"
