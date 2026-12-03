import ast
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

import pytest
from fastapi.exceptions import HTTPException

from modules import openclaw_env


def load_api_control_class():
    source = Path("modules/api/api.py").read_text(encoding="utf8")
    module = ast.parse(source)
    api_class = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "Api")
    wanted = {
        "__init__",
        "_call_with_queue_lock",
        "add_api_route",
        "apply_openclaw_runtime_defaults",
        "get_cuda_graphs",
        "set_cuda_graphs",
        "get_vae_decode_graphs",
        "set_vae_decode_graphs",
        "get_nhwc_groupnorm",
        "set_nhwc_groupnorm",
        "get_openclaw_generation_diagnostics",
        "get_openclaw_cache_telemetry",
        "get_precision_map",
        "get_last_generation",
        "get_memory",
        "_memory_counter_pair",
        "refresh_embeddings",
        "refresh_checkpoints",
        "refresh_vae",
        "unloadapi",
        "reloadapi",
        "set_config",
        "kill_webui",
        "restart_webui",
        "stop_webui",
    }
    methods = [node for node in api_class.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    helpers = [node for node in module.body if isinstance(node, ast.FunctionDef)
               and (node.name in {"_request_bool", "_build_precision_map"} or node.name.startswith("_precision_"))]
    subset = ast.Module(body=helpers + [ast.ClassDef(name="Api", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[])
    ast.fix_missing_locations(subset)

    namespace = {"Any": object, "FastAPI": object, "Lock": object, "BackgroundTasks": object, "os": os, "time": time,
                 "ref": ref, "openclaw_env": openclaw_env, "HTTPException": HTTPException}
    exec(compile(subset, "api-server-control", "exec"), namespace)
    return namespace["Api"]


class DummyLock:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        self.events.append("lock-enter")

    def __exit__(self, exc_type, exc, tb):
        self.events.append("lock-exit")


class DummyApp:
    def __init__(self):
        self.routes = []

    def add_api_route(self, path, endpoint, **kwargs):
        self.routes.append((path, endpoint.__name__, kwargs))


@pytest.mark.parametrize("backend_name", ["mxfp8", "nvfp4"])
def test_precision_map_warns_only_for_missing_requested_weights(monkeypatch, backend_name):
    class Model:
        weight = SimpleNamespace(quantization=backend_name, dtype="bfloat16", shape=(2, 2))

        def named_modules(self):
            return [("model.linear", SimpleNamespace(weight=self.weight))]

    def backend(name):
        return SimpleNamespace(name=name, label=name.upper(), is_quant_tensor=lambda tensor: tensor.quantization == name)

    mxfp8, nvfp4 = backend("mxfp8"), backend("nvfp4")
    api_class = load_api_control_class()
    model = Model()
    epochs = {"model_movement_epoch": 0}
    bindings = {
        "shared": SimpleNamespace(sd_model=model, opts=SimpleNamespace(**{f"{backend_name}_storage": "Enable"})),
        "devices": SimpleNamespace(),
        "sd_models": SimpleNamespace(selected_linear_coverage=lambda _backend: {"unet"},
                                     weight_quant_storage_enabled=lambda backend, _model: backend.name == backend_name,
                                     linear_skip_reason=lambda *_: None),
        "torchao_weight_quant": SimpleNamespace(MXFP8=mxfp8, NVFP4=nvfp4, BACKENDS={"mxfp8": mxfp8, "nvfp4": nvfp4}),
        "openclaw_cache_epochs": SimpleNamespace(epoch_subset=lambda dimensions: tuple(epochs.get(key, 0) for key in dimensions)),
    }
    for name, value in bindings.items():
        monkeypatch.setitem(api_class.get_precision_map.__globals__, name, value)
    monkeypatch.setitem(sys.modules, "networks", SimpleNamespace(loaded_networks=[]))
    api = api_class.__new__(api_class)
    api.queue_lock = DummyLock([])
    api._precision_map_cache = None

    first = api.get_precision_map()
    assert first["summary"]["precision"] == {backend_name: 1}
    assert first["warnings"] == []
    assert first["cache"] == {"hit": False}
    assert api.get_precision_map()["cache"] == {"hit": True, "cached_at": first["generated_at"]}

    model.weight.quantization = None
    epochs["model_movement_epoch"] += 1
    moved = api.get_precision_map()
    assert moved["summary"]["precision"] == {"bfloat16": 1}
    assert moved["cache"] == {"hit": False}
    (warning,) = moved["warnings"]
    assert warning["kind"] == backend_name and warning["quantized_layers"] == 0


def _patch_minimal_init_globals(monkeypatch, api_class, *, api_server_stop=False):
    cmd_opts = SimpleNamespace(
        api_auth=None,
        api_server_stop=api_server_stop,
        timeout_keep_alive=30,
        tls_keyfile=None,
        tls_certfile=None,
    )
    shared_stub = SimpleNamespace(cmd_opts=cmd_opts)
    scripts_stub = SimpleNamespace(
        scripts_txt2img=SimpleNamespace(scripts=[object()]),
        scripts_img2img=SimpleNamespace(scripts=[object()]),
    )
    models_stub = SimpleNamespace(
        TextToImageResponse=object,
        ImageToImageResponse=object,
        ExtrasSingleImageResponse=object,
        ExtrasBatchImagesResponse=object,
        PNGInfoResponse=object,
        ProgressResponse=object,
        FlagsModel=object,
        SamplerItem=object,
        SchedulerItem=object,
        UpscalerItem=object,
        LatentUpscalerModeItem=object,
        SDModelItem=object,
        SDVaeItem=object,
        HypernetworkItem=object,
        FaceRestorerItem=object,
        RealesrganItem=object,
        PromptStyleItem=object,
        EmbeddingsResponse=object,
        CreateResponse=object,
        TrainResponse=object,
        MemoryResponse=object,
        ScriptsList=object,
        ScriptInfo=object,
        ExtensionItem=object,
    )

    monkeypatch.setitem(api_class.__init__.__globals__, "api_middleware", lambda app: None)
    monkeypatch.setitem(api_class.__init__.__globals__, "shared", shared_stub)
    monkeypatch.setitem(api_class.__init__.__globals__, "scripts", scripts_stub)
    monkeypatch.setitem(api_class.__init__.__globals__, "models", models_stub)
    monkeypatch.setitem(api_class.__init__.__globals__, "headless_setup", SimpleNamespace(initialize_script_ui_state=lambda: None))
    monkeypatch.setattr(api_class, "init_default_script_args", lambda self, runner: [], raising=False)
    monkeypatch.setattr(api_class, "apply_openclaw_runtime_defaults", lambda self: None, raising=False)

    for method_name in [
        "text2imgapi",
        "img2imgapi",
        "extras_single_image_api",
        "extras_batch_images_api",
        "pnginfoapi",
        "progressapi",
        "interrogateapi",
        "interruptapi",
        "skip",
        "get_config",
        "set_config",
        "get_sdpa_backend",
        "set_sdpa_backend",
        "get_openclaw_cache_telemetry",
        "get_last_generation",
        "get_precision_map",
        "get_cmd_flags",
        "get_samplers",
        "get_schedulers",
        "get_upscalers",
        "get_latent_upscale_modes",
        "get_sd_models",
        "get_sd_vaes",
        "get_hypernetworks",
        "get_face_restorers",
        "get_realesrgan_models",
        "get_prompt_styles",
        "get_embeddings",
        "create_embedding",
        "create_hypernetwork",
        "train_embedding",
        "train_hypernetwork",
        "get_memory",
        "get_scripts_list",
        "get_script_info",
        "get_extensions_list",
    ]:
        monkeypatch.setattr(api_class, method_name, lambda self: None, raising=False)
    return shared_stub


def test_refresh_endpoints_keep_queue_lock_and_side_effect_targets(monkeypatch):
    api_class = load_api_control_class()
    events = []
    api = api_class.__new__(api_class)
    api.queue_lock = DummyLock(events)

    embedding_db = SimpleNamespace(load_textual_inversion_embeddings=lambda **kwargs: events.append(("embeddings", kwargs)))
    sd_hijack_stub = SimpleNamespace(model_hijack=SimpleNamespace(embedding_db=embedding_db))
    shared_stub = SimpleNamespace(refresh_checkpoints=lambda: events.append("checkpoints"))
    shared_items_stub = SimpleNamespace(refresh_vae_list=lambda: events.append("vae"))

    monkeypatch.setitem(api_class.refresh_embeddings.__globals__, "sd_hijack", sd_hijack_stub)
    monkeypatch.setitem(api_class.refresh_checkpoints.__globals__, "shared", shared_stub)
    monkeypatch.setitem(api_class.refresh_vae.__globals__, "shared_items", shared_items_stub)

    api.refresh_embeddings()
    api.refresh_checkpoints()
    api.refresh_vae()

    assert events == [
        "lock-enter",
        ("embeddings", {"force_reload": True}),
        "lock-exit",
        "lock-enter",
        "checkpoints",
        "lock-exit",
        "lock-enter",
        "vae",
        "lock-exit",
    ]


def test_checkpoint_reload_endpoints_preserve_public_empty_response(monkeypatch):
    api_class = load_api_control_class()
    calls = []
    sd_model = object()
    sd_models_stub = SimpleNamespace(
        unload_model_weights=lambda: calls.append("unload"),
        send_model_to_device=lambda model: calls.append(("send", model)),
    )
    monkeypatch.setitem(api_class.unloadapi.__globals__, "sd_models", sd_models_stub)
    monkeypatch.setitem(api_class.reloadapi.__globals__, "sd_models", sd_models_stub)
    monkeypatch.setitem(api_class.reloadapi.__globals__, "shared", SimpleNamespace(sd_model=sd_model))

    api = api_class.__new__(api_class)
    api.queue_lock = DummyLock(calls)
    assert api.unloadapi() == {}
    assert api.reloadapi() == {}
    # Never under a running generation: both wait for queue_lock.
    assert calls == ["lock-enter", "unload", "lock-exit", "lock-enter", ("send", sd_model), "lock-exit"]


def test_server_control_routes_are_gated_by_api_server_stop(monkeypatch):
    api_class = load_api_control_class()

    disabled_app = DummyApp()
    _patch_minimal_init_globals(monkeypatch, api_class, api_server_stop=False)
    api_class(disabled_app, DummyLock([]))
    disabled_paths = {path for path, _, _ in disabled_app.routes}
    assert "/sdapi/v1/generation/last" in disabled_paths
    assert "/sdapi/v1/server-kill" not in disabled_paths
    assert "/sdapi/v1/server-restart" not in disabled_paths
    assert "/sdapi/v1/server-stop" not in disabled_paths

    enabled_app = DummyApp()
    _patch_minimal_init_globals(monkeypatch, api_class, api_server_stop=True)
    api_class(enabled_app, DummyLock([]))
    enabled_paths = {path for path, _, _ in enabled_app.routes}
    assert {"/sdapi/v1/server-kill", "/sdapi/v1/server-restart", "/sdapi/v1/server-stop"} <= enabled_paths


def test_server_control_side_effects_and_response_status(monkeypatch):
    api_class = load_api_control_class()
    calls = []

    class Response:
        def __init__(self, content=None, status_code=200):
            self.content = content
            self.status_code = status_code

    restart_stub = SimpleNamespace(
        stop_program=lambda: calls.append("stop-program"),
        is_restartable=lambda: False,
        restart_program=lambda: calls.append("restart-program"),
    )
    monkeypatch.setitem(api_class.kill_webui.__globals__, "restart", restart_stub)
    monkeypatch.setitem(api_class.restart_webui.__globals__, "restart", restart_stub)
    monkeypatch.setitem(api_class.restart_webui.__globals__, "Response", Response)
    monkeypatch.setitem(api_class.stop_webui.__globals__, "Response", Response)

    api = api_class.__new__(api_class)
    assert api.kill_webui() is None
    assert calls == ["stop-program"]

    restart_response = api.restart_webui()
    assert restart_response.status_code == 501
    assert calls == ["stop-program"]

    restart_stub.is_restartable = lambda: True
    assert api.restart_webui().status_code == 501
    assert calls == ["stop-program", "restart-program"]

    class BackgroundTasks:
        def __init__(self):
            self.tasks = []

        def add_task(self, func, *args, **kwargs):
            self.tasks.append(func)

    monkeypatch.setitem(api_class.stop_webui.__globals__, "restart", restart_stub)
    background = BackgroundTasks()
    stop_response = api.stop_webui(background)
    assert stop_response.content == "Stopping."
    assert stop_response.status_code == 200
    assert calls == ["stop-program", "restart-program"]  # nothing exits before the response is sent
    assert background.tasks == [restart_stub.stop_program]


def test_runtime_metadata_endpoints_preserve_delegation_and_public_fallbacks(monkeypatch):
    api_class = load_api_control_class()
    calls = []

    class CudaGraphs:
        @staticmethod
        def status():
            calls.append("status")
            return {"enabled": True, "cache_size": 2}

        @staticmethod
        def set_enabled(enabled, clear=False):
            calls.append(("set", enabled, clear))
            return {"enabled": enabled, "cleared": clear}

    class Diagnostics:
        current = None

        @classmethod
        def last_generation_diagnostics(cls):
            calls.append("diagnostics")
            return cls.current

    monkeypatch.setitem(api_class.get_cuda_graphs.__globals__, "openclaw_cuda_graphs", CudaGraphs)
    monkeypatch.setitem(api_class.get_cuda_graphs.__globals__, "openclaw_generation_diagnostics", Diagnostics)

    api = api_class.__new__(api_class)
    lock_events = []
    api.queue_lock = DummyLock(lock_events)
    assert api.get_cuda_graphs() == {"enabled": True, "cache_size": 2}
    assert api.set_cuda_graphs({"enabled": 1, "clear": "yes"}) == {"enabled": True, "cleared": True}
    assert api.set_cuda_graphs(None) == {"enabled": False, "cleared": False}
    assert lock_events == ["lock-enter", "lock-exit"] * 2
    assert api.get_openclaw_generation_diagnostics() == {}

    Diagnostics.current = {"cuda_graphs_delta": {"captures": 1}}
    assert api.get_openclaw_generation_diagnostics() == {"cuda_graphs_delta": {"captures": 1}}
    assert calls == [
        "status",
        ("set", True, True),
        ("set", False, False),
        "diagnostics",
        "diagnostics",
    ]


def test_openclaw_runtime_defaults_apply_the_sdpa_env_value_without_raising(monkeypatch):
    api_class = load_api_control_class()
    calls = []

    sdpa_stub = SimpleNamespace(set_sdpa_backend=lambda value: calls.append(("sdpa", value)))
    errors_stub = SimpleNamespace(report=lambda *args, **kwargs: calls.append(("error", args[0])))
    monkeypatch.setitem(api_class.apply_openclaw_runtime_defaults.__globals__, "sd_hijack_optimizations", sdpa_stub)
    monkeypatch.setitem(api_class.apply_openclaw_runtime_defaults.__globals__, "errors", errors_stub)

    api = api_class.__new__(api_class)
    monkeypatch.setenv("OPENCLAW_SDPA_BACKEND", "math")
    api.apply_openclaw_runtime_defaults()
    assert calls == [("sdpa", "math")]

    calls.clear()
    monkeypatch.delenv("OPENCLAW_SDPA_BACKEND")
    api.apply_openclaw_runtime_defaults()
    assert calls == []  # unset leaves the attention backend untouched

    def failing(value):
        raise ValueError(value)

    sdpa_stub.set_sdpa_backend = failing
    monkeypatch.setenv("OPENCLAW_SDPA_BACKEND", "bogus")
    api.apply_openclaw_runtime_defaults()
    assert calls == [("error", "Failed to apply OpenClaw SDPA backend default from environment")]


def test_get_memory_preserves_ram_and_cuda_response_shape(monkeypatch):
    api_class = load_api_control_class()

    class MemoryResponse:
        def __init__(self, ram, cuda):
            self.ram = ram
            self.cuda = cuda

    class Process:
        def __init__(self, pid):
            self.pid = pid

        @staticmethod
        def memory_info():
            return SimpleNamespace(rss=25)

        @staticmethod
        def memory_percent():
            return 25

    cuda_stats = {
        "allocated_bytes.all.current": 1,
        "allocated_bytes.all.peak": 2,
        "reserved_bytes.all.current": 3,
        "reserved_bytes.all.peak": 4,
        "active_bytes.all.current": 5,
        "active_bytes.all.peak": 6,
        "inactive_split_bytes.all.current": 7,
        "inactive_split_bytes.all.peak": 8,
        "num_alloc_retries": 9,
        "num_ooms": 10,
    }

    psutil_stub = SimpleNamespace(Process=Process)
    torch_stub = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (40, 100),
            memory_stats=lambda device: cuda_stats,
        )
    )
    shared_stub = SimpleNamespace(device="cuda:0")
    models_stub = SimpleNamespace(MemoryResponse=MemoryResponse)
    real_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "psutil":
            return psutil_stub
        if name == "torch":
            return torch_stub
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setitem(api_class.get_memory.__globals__, "shared", shared_stub)
    monkeypatch.setitem(api_class.get_memory.__globals__, "models", models_stub)
    monkeypatch.setitem(api_class.get_memory.__globals__["__builtins__"], "__import__", fake_import)

    response = api_class.__new__(api_class).get_memory()

    assert response.ram == {"free": 75, "used": 25, "total": 100}
    assert response.cuda == {
        "system": {"free": 40, "used": 60, "total": 100},
        "active": {"current": 5, "peak": 6},
        "allocated": {"current": 1, "peak": 2},
        "reserved": {"current": 3, "peak": 4},
        "inactive": {"current": 7, "peak": 8},
        "events": {"retries": 9, "oom": 10},
    }


def test_runtime_switch_booleans_follow_the_env_grammar(monkeypatch):
    # bool("false") is True: {"enabled": "false"} used to enable CUDA graphs.
    api_class = load_api_control_class()
    calls = []

    class CudaGraphs:
        @staticmethod
        def set_enabled(enabled, clear=False):
            calls.append((enabled, clear))
            return {}

    class VaeGraphs:
        @staticmethod
        def set_enabled(enabled, clear_cache=False):
            calls.append(("vae", enabled, clear_cache))
            return {}

    monkeypatch.setitem(api_class.set_cuda_graphs.__globals__, "openclaw_cuda_graphs", CudaGraphs)
    monkeypatch.setitem(api_class.set_cuda_graphs.__globals__, "openclaw_vae_decode_graphs", VaeGraphs)
    api = api_class.__new__(api_class)
    api.queue_lock = DummyLock([])
    api.set_vae_decode_graphs({"clear": True})  # no "enabled": reset the cache, keep the current state
    api.set_vae_decode_graphs({"enabled": "no"})
    assert calls == [("vae", None, True), ("vae", False, False)]
    calls.clear()
    api.set_cuda_graphs({"enabled": "false", "clear": "Off"})
    api.set_cuda_graphs({"enabled": True, "clear": 0})
    assert calls == [(False, False), (True, False)]
    for bad in ({"enabled": "maybe"}, {"enabled": 2}, {"clear": [1]}):
        with pytest.raises(HTTPException) as raised:
            api.set_cuda_graphs(bad)
        assert raised.value.status_code == 422
    assert len(calls) == 2


def test_nhwc_groupnorm_switch_validates_and_applies_between_generations(monkeypatch):
    api_class = load_api_control_class()
    events = []

    class Switch:
        @staticmethod
        def set_scopes(value):
            if value == "bogus":
                raise ValueError("unknown OPENCLAW_NHWC_GROUPNORM scope(s) ['bogus']")
            if value == "no-kernels":
                raise RuntimeError("NHWC GroupNorm kernels unavailable")
            events.append(("scopes", value))

        @staticmethod
        def reset_counters():
            events.append("reset")

        @staticmethod
        def status():
            return {"scopes": ["unet"]}

    monkeypatch.setitem(api_class.set_nhwc_groupnorm.__globals__, "openclaw_nhwc_groupnorm", Switch)
    api = api_class.__new__(api_class)
    api.queue_lock = DummyLock(events)
    assert api.get_nhwc_groupnorm() == {"scopes": ["unet"]}
    assert api.set_nhwc_groupnorm({"scopes": "unet,silu", "reset_counters": "on"}) == {"scopes": ["unet"]}
    assert events == ["lock-enter", ("scopes", "unet,silu"), "reset", "lock-exit"]
    events.clear()
    api.set_nhwc_groupnorm({})  # nothing to change: still answers the status, between generations
    assert events == ["lock-enter", "lock-exit"]
    events.clear()
    for bad, status_code in (({"scopes": "bogus"}, 422), ({"scopes": "no-kernels"}, 400), ({"reset_counters": "maybe"}, 422), ([], 422)):
        with pytest.raises(HTTPException) as raised:
            api.set_nhwc_groupnorm(bad)
        assert raised.value.status_code == status_code
    assert ("scopes", "bogus") not in events and "reset" not in events


class _OptionsStub:
    """Options.set's contract: True if changed, False if unchanged or refused; raises on a failed onchange."""

    def __init__(self, events, failing=(), refused=(), wrong_type=()):
        self.data_labels = {"a": None, "b": None, "c": None, "api_useragent": None}
        self.data = {"a": 1, "b": 2, "c": 3, "api_useragent": ""}
        self.events, self.failing, self.refused, self.wrong_type = events, failing, refused, wrong_type

    def set(self, key, value, is_api=False):
        self.events.append(("set", key, value))
        if key in self.wrong_type:
            raise ValueError(f"{value!r} is not a {type(self.data[key]).__name__}")
        if key in self.refused or self.data[key] == value:
            return False
        if key in self.failing:
            raise _OptionChangeFailed(f"changing setting {key} to {value!r} failed and was reverted")
        self.data[key] = value
        return True

    def save(self, filename):
        self.events.append(("save", dict(self.data)))


class _OptionChangeFailed(RuntimeError):
    pass


def _config_api(monkeypatch, events, **stub_kwargs):
    api_class = load_api_control_class()
    opts = _OptionsStub(events, **stub_kwargs)
    globals_ = api_class.set_config.__globals__
    monkeypatch.setitem(globals_, "shared", SimpleNamespace(opts=opts, config_filename="config.json"))
    monkeypatch.setitem(globals_, "sd_models", SimpleNamespace(checkpoint_aliases={"model.safetensors": object()}))
    monkeypatch.setitem(globals_, "options", SimpleNamespace(OptionChangeFailed=_OptionChangeFailed))
    monkeypatch.setitem(globals_, "errors", SimpleNamespace(report=lambda *args, **kwargs: events.append("report")))
    api = api_class.__new__(api_class)
    api.queue_lock = DummyLock(events)
    return api, opts


def test_set_config_applies_between_generations_and_saves(monkeypatch):
    events = []
    api, opts = _config_api(monkeypatch, events)
    assert api.set_config({"a": 10, "b": 2}) is None
    assert events == ["lock-enter", ("set", "a", 10), ("set", "b", 2), ("save", opts.data), "lock-exit"]


def test_set_config_reports_a_failed_onchange_instead_of_answering_ok(monkeypatch):
    # The controller had to re-read options because A1111 answered 200 after a requantize/reload raised.
    events = []
    api, opts = _config_api(monkeypatch, events, failing=("b",))
    with pytest.raises(HTTPException) as raised:
        api.set_config({"a": 10, "b": 20, "c": 30})
    assert raised.value.status_code == 500
    assert "b" in raised.value.detail and "['a']" in raised.value.detail
    assert ("set", "c", 30) not in events
    assert opts.data == {"a": 10, "b": 2, "c": 3, "api_useragent": ""}
    assert events[-2:] == [("save", opts.data), "lock-exit"]  # the applied key is persisted


def test_set_config_rejects_unknown_keys_before_applying_anything(monkeypatch):
    events = []
    api, _ = _config_api(monkeypatch, events)
    with pytest.raises(HTTPException) as raised:
        api.set_config({"a": 10, "nope": 1})
    assert raised.value.status_code == 422
    assert events == []


def test_set_config_reports_refused_and_mistyped_options(monkeypatch):
    events = []
    api, opts = _config_api(monkeypatch, events, refused=("api_useragent",))
    with pytest.raises(HTTPException) as raised:
        api.set_config({"api_useragent": "x", "a": 5})
    assert raised.value.status_code == 422 and "api_useragent" in raised.value.detail
    assert opts.data["a"] == 5

    events = []
    api, opts = _config_api(monkeypatch, events, wrong_type=("a",))
    with pytest.raises(HTTPException) as raised:
        api.set_config({"a": "five"})
    assert raised.value.status_code == 422
    assert not any(event[0] == "save" for event in events if isinstance(event, tuple))
