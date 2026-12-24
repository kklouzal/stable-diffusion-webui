from types import SimpleNamespace

import pytest
import torch

from modules import extra_networks


class RecordingNetwork(extra_networks.ExtraNetwork):
    def __init__(self, name, events, error=None, reset_error=None, deactivation_error=None):
        super().__init__(name)
        self.events = events
        self.error = error
        self.reset_error = reset_error
        self.deactivation_error = deactivation_error

    def activate(self, p, params_list):
        self.events.append((self.name, [params.items for params in params_list]))
        if params_list and self.error is not None:
            raise self.error
        if not params_list and self.reset_error is not None:
            raise self.reset_error

    def deactivate(self, p):
        self.events.append((self.name, "deactivate"))
        if self.deactivation_error is not None:
            raise self.deactivation_error


class FatalLoraPreparationError(RuntimeError):
    pass


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(extra_networks, "extra_network_registry", {})
    monkeypatch.setattr(extra_networks, "extra_network_aliases", {})
    return extra_networks.extra_network_registry


def test_failing_requested_network_fails_the_request_instead_of_generating_without_it(registry):
    events = []
    extra_networks.register_extra_network(RecordingNetwork("hypernet", events, error=ValueError("could not convert string to float: 'x'")))
    extra_networks.register_extra_network(RecordingNetwork("lora", events))
    _, data = extra_networks.parse_prompt("a cat <hypernet:style:x>")

    processing = SimpleNamespace(scripts=None)
    with pytest.raises(ValueError, match="could not convert"):
        extra_networks.activate(processing, data)

    assert processing._active_extra_network_data == data
    # Before the fix the error was only displayed and the reset pass re-activated hypernet with no networks.
    assert ("hypernet", []) not in events


def test_fatal_lora_preparation_error_still_propagates(registry):
    events = []
    extra_networks.register_extra_network(RecordingNetwork("lora", events, error=FatalLoraPreparationError("stale quantized state")))
    _, data = extra_networks.parse_prompt("a cat <lora:detail:0.5>")

    with pytest.raises(FatalLoraPreparationError):
        extra_networks.activate(SimpleNamespace(scripts=None), data)


def test_successful_activation_resets_unmentioned_networks(registry):
    events = []
    extra_networks.register_extra_network(RecordingNetwork("hypernet", events))
    extra_networks.register_extra_network(RecordingNetwork("lora", events))
    _, data = extra_networks.parse_prompt("a cat <lora:detail:0.5>")

    extra_networks.activate(SimpleNamespace(scripts=None), data)

    assert events == [("lora", [["detail", "0.5"]]), ("hypernet", [])]


def test_failing_reset_of_an_unmentioned_network_fails_the_request(registry):
    # Any network, not only LoRA: a hypernet reset can append opts.sd_hypernetwork to the prompts and then fail, which
    # would name a hypernetwork in infotext that was never applied.
    events = []
    extra_networks.register_extra_network(RecordingNetwork("hypernet", events, reset_error=OSError("missing hypernetwork")))
    extra_networks.register_extra_network(RecordingNetwork("lora", events))
    _, data = extra_networks.parse_prompt("a cat <lora:detail:0.5>")

    with pytest.raises(OSError, match="missing hypernetwork"):
        extra_networks.activate(SimpleNamespace(scripts=None), data)

    assert events == [("lora", [["detail", "0.5"]]), ("hypernet", [])]


@pytest.mark.parametrize("another_failure", [False, True])
def test_deactivation_errors_fail_the_request_after_all_callbacks(registry, another_failure):
    events = []
    active_error = ValueError("failed to remove activation")
    inactive_error = RuntimeError("failed to clear retained state")
    extra_networks.register_extra_network(RecordingNetwork("hypernet", events, deactivation_error=inactive_error if another_failure else None))
    extra_networks.register_extra_network(RecordingNetwork("lora", events, deactivation_error=active_error))
    extra_networks.register_extra_network(extra_networks.ExtraNetwork("no_cleanup"))
    _, data = extra_networks.parse_prompt("a cat <lora:detail:0.5>")

    with pytest.raises(ExceptionGroup if another_failure else ValueError) as captured:
        extra_networks.deactivate(SimpleNamespace(), data)

    assert events == [("lora", "deactivate"), ("hypernet", "deactivate")]
    assert active_error.__notes__ == ["deactivating extra network lora"]
    if another_failure:
        assert captured.value.exceptions == (active_error, inactive_error)
        assert inactive_error.__notes__ == ["deactivating unmentioned extra network hypernet"]
    else:
        assert captured.value is active_error


def test_default_networks_stay_separate_by_pass_and_batch(registry, lora_networks, monkeypatch):
    import extra_networks_lora
    from modules import shared
    from modules.extra_networks_hypernet import ExtraNetworkHypernet, hypernetwork

    lora_calls = []
    hypernet_calls = []
    monkeypatch.setitem(shared.opts.data, "sd_lora", "alpha")
    monkeypatch.setitem(shared.opts.data, "sd_hypernetwork", "style")
    monkeypatch.setitem(shared.opts.data, "lora_add_hashes_to_infotext", False)
    monkeypatch.setitem(shared.opts.data, "extra_networks_default_multiplier", 0.5)
    monkeypatch.setattr(shared, "hypernetworks", {"style": "style.pt"})
    monkeypatch.setattr(lora_networks, "load_networks", lambda names, te, *_: lora_calls.append((names, te)))
    monkeypatch.setattr(lora_networks, "prepare_quant_active_config", lambda _backend: True)
    monkeypatch.setattr(hypernetwork, "load_hypernetworks", lambda names, weights: hypernet_calls.append((names, weights)))
    extra_networks.register_extra_network(ExtraNetworkHypernet())
    extra_networks.register_extra_network(extra_networks_lora.ExtraNetworkLora())

    explicit = "second<lora:alpha-alias:0.2><lora:alpha-alias:0.1><hypernet:style:0.3>"
    processing = SimpleNamespace(
        all_prompts=["first", explicit],
        all_hr_prompts=["enlarge", "enlarge second"],
        batch_size=1, iteration=0, scripts=None, extra_generation_params={},
    )
    _, first = extra_networks.parse_prompt(processing.all_prompts[0])
    _, hires = extra_networks.parse_prompt(processing.all_hr_prompts[0])
    extra_networks.activate(processing, first)
    # Hires conditioning can be prepared before sampling has set is_hr_pass.
    extra_networks.activate(processing, hires, for_hires=True)
    extra_networks.activate(processing, first)
    extra_networks.activate(processing, hires, for_hires=True)
    processing.iteration = 1
    _, second = extra_networks.parse_prompt(processing.all_prompts[1])
    extra_networks.activate(processing, second)

    assert processing.all_prompts == ["first<hypernet:style:0.5><lora:alpha:0.5>", explicit]
    assert processing.all_hr_prompts == ["enlarge<hypernet:style:0.5><lora:alpha:0.5>", "enlarge second"]
    assert lora_calls == [(["alpha"], [0.5])] * 4 + [(["alpha-alias", "alpha-alias"], [0.2, 0.1])]
    assert hypernet_calls == [(["style"], [0.5])] * 4 + [(["style"], [0.3])]


def test_disabled_networks_clear_prior_and_configured_state_except_training_hypernetwork(registry, lora_networks, monkeypatch):
    import extra_networks_lora
    from modules import shared
    from modules.extra_networks_hypernet import ExtraNetworkHypernet

    lora_calls = []
    lora_default = "alpha"
    monkeypatch.setitem(shared.opts.data, "sd_lora", lora_default)
    monkeypatch.setitem(shared.opts.data, "sd_hypernetwork", "style")
    monkeypatch.setitem(shared.opts.data, "lora_add_hashes_to_infotext", False)
    monkeypatch.setattr(shared, "hypernetworks", {"style": "style.pt"})
    monkeypatch.setattr(shared, "loaded_hypernetworks", [object()])
    monkeypatch.setattr(lora_networks, "load_networks", lambda names, *_: lora_calls.append(names))
    monkeypatch.setattr(lora_networks, "prepare_quant_active_config", lambda _backend: True)
    extra_networks.register_extra_network(ExtraNetworkHypernet())
    extra_networks.register_extra_network(extra_networks_lora.ExtraNetworkLora())

    original = "sample<lora:alpha:0.7><hypernet:style:0.5>"
    _, data = extra_networks.parse_prompt(original)
    # A disabled request reconciles empty state even when the incoming prompt contains tags.
    # The absent after-activate method guards the contract that it is never called here.
    processing = SimpleNamespace(
        all_prompts=[original], disable_extra_networks=True, scripts=object(), extra_generation_params={},
    )
    extra_networks.activate(processing, data)
    assert shared.loaded_hypernetworks == []
    assert processing.all_prompts == [original]
    assert processing._active_extra_network_data == {}

    current_training = object()
    processing._training_preview_hypernetwork = current_training
    extra_networks.activate(processing, data, for_hires=True)
    assert shared.loaded_hypernetworks == [current_training]
    assert lora_calls == [[], []]



def test_interleaved_lora_aliases_keep_the_lexical_ia3_weight_and_duplicates(registry, lora_networks):
    networks = lora_networks
    key = "diffusion_model_test"
    layer = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(2)

    def adapter(name, module, tensors):
        net = networks.network.Network(name, SimpleNamespace(filename=f"{name}.safetensors"))
        weights = networks.network.NetworkWeights(name, key, tensors, layer)
        net.modules[key] = module(net, weights)
        return net

    full = networks.network_full.NetworkModuleFull
    adapters = {
        "a": adapter("a", full, {"diff": torch.tensor([[1.0]])}),
        "b": adapter("b", networks.network_ia3.NetworkModuleIa3, {"weight": torch.tensor([0.5]), "on_input": torch.tensor(False)}),
        "c": adapter("c", full, {"diff": torch.tensor([[2.0]])}),
    }

    class OrderedLoRA(extra_networks.ExtraNetwork):
        def activate(self, _processing, params):
            networks.loaded_networks[:] = [adapters[item.items[0]] for item in params]

    lora = OrderedLoRA("lora")
    extra_networks.register_extra_network(lora)
    extra_networks.register_extra_network_alias(lora, "lyco")

    mixed = "first<lora:a><lyco:b><lora:c><lora:a>"
    stripped, data = extra_networks.parse_prompt(mixed)
    assert stripped == "first"
    extra_networks.activate(SimpleNamespace(scripts=None), data)

    # IA3 acts on W after the first additive adapter. All operations here
    # are exactly representable, so reordering cannot hide behind rounding.
    with torch.no_grad():
        merged, bias = networks.network_merge_loaded_deltas(layer, key, {})
    assert torch.equal(merged, torch.tensor([[(2 + 1) * 1.5 + 2 + 1]]))
    assert bias is None

    # Batch prompts with identical effective adapters may use different alias spellings.
    same = "second<lora:a><lora:b><lyco:c><lyco:a>"
    assert extra_networks.parse_prompts([mixed, same])[0] == ["first", "second"]
    with pytest.raises(ValueError, match="Different extra networks"):
        extra_networks.parse_prompts([mixed, "second<lora:a><lora:c><lyco:b><lora:a>"])


def test_alias_canonicalization_preserves_unknown_and_unregistered_alias_handling(registry):
    events = []
    lora = RecordingNetwork("lora", events)
    primary = RecordingNetwork("lyco", events)
    alias_only = RecordingNetwork("alias_only", events)
    extra_networks.register_extra_network(lora)
    extra_networks.register_extra_network(primary)
    extra_networks.register_extra_network_alias(lora, "lyco")
    extra_networks.register_extra_network_alias(alias_only, "alias")

    stripped, data = extra_networks.parse_prompt("prompt<unknown:plain><lyco:primary><alias:alias only>")
    assert stripped == "prompt"
    assert [params.items for params in data["unknown"]] == [["plain"]]
    extra_networks.activate(SimpleNamespace(scripts=None), data)
    assert events == [("lyco", [["primary"]]), ("alias_only", [["alias only"]]), ("lora", [])]
