"""Tiling (sd_hijack.model_hijack.apply_circular) is part of both CUDA graph keys.

apply_circular(p.tiling) switches every hijacked Conv2d of the UNet, VAE and text encoders to circular padding
without touching a tensor. A graph captured with one padding must never replay for a request with the other.
"""

import contextlib
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from test.helpers import EveryKeyWarm, init_shared

shared = init_shared()

from modules import sd_models  # noqa: E402  (imports sd_hijack in the order webui startup does)
from modules import devices, openclaw_cuda_graphs, openclaw_vae_decode_graphs, sd_hijack, sd_hijack_unet  # noqa: E402


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.diffusion_model = torch.nn.Sequential(torch.nn.Conv2d(4, 4, 3, padding=1))
        self.first_stage_model = torch.nn.Sequential(torch.nn.Conv2d(4, 3, 3, padding=1)).eval()
        self.first_stage_model.dtype = torch.float32  # the sgm/ldm autoencoders expose their dtype

    def decode_first_stage(self, x):
        return self.first_stage_model(x)


@pytest.fixture
def hijacked(monkeypatch):
    model = TinyModel()
    model_hijack = sd_hijack.StableDiffusionModelHijack()
    model_hijack.layers = list(model.modules())  # what hijack() collects with flatten(m)
    monkeypatch.setattr(sd_hijack, "model_hijack", model_hijack)
    yield model, model_hijack
    model_hijack.apply_circular(False)


def test_unet_runtime_branch_key_follows_apply_circular(hijacked):
    model, model_hijack = hijacked
    zeros = openclaw_cuda_graphs._runtime_branch_key()

    model_hijack.apply_circular(True)
    assert model.model.diffusion_model[0].padding_mode == "circular"
    assert openclaw_cuda_graphs._runtime_branch_key() != zeros

    model_hijack.apply_circular(False)
    assert openclaw_cuda_graphs._runtime_branch_key() == zeros


def test_vae_key_follows_apply_circular(hijacked):
    model, model_hijack = hijacked
    x = torch.zeros(1, 4, 8, 8)
    zeros = openclaw_vae_decode_graphs._key(model, x)

    model_hijack.apply_circular(True)
    assert model.first_stage_model[0].padding_mode == "circular"
    assert openclaw_vae_decode_graphs._key(model, x) != zeros

    model_hijack.apply_circular(False)
    assert openclaw_vae_decode_graphs._key(model, x) == zeros


def test_model_acceleration_boundary_serializes_vae_graph_access():
    acquired = []
    lock = openclaw_vae_decode_graphs._EXECUTION_LOCK

    def attempt_replay_lock():
        locked = lock.acquire(blocking=False)
        acquired.append(locked)
        if locked:
            lock.release()

    with sd_models._model_acceleration_boundary("test_device_mutation", TinyModel()):
        worker = threading.Thread(target=attempt_replay_lock)
        worker.start()
        worker.join(5)
        assert acquired == [False]
    worker = threading.Thread(target=attempt_replay_lock)
    worker.start()
    worker.join(5)
    assert acquired == [False, True]


@contextlib.contextmanager
def _fake_cuda_capture(graphs):
    """CPU stand-ins for the CUDA capture API: the "graph" freezes the output its capture computed, as a CUDA graph
    replays the kernels (and padding) it recorded."""

    class Context:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    cuda = graphs.torch.cuda
    with mock.patch.object(graphs, "_bypass_reason", return_value=None), \
         mock.patch.object(graphs, "_WARM_KEYS", EveryKeyWarm()), \
         mock.patch.object(cuda, "CUDAGraph", side_effect=lambda: SimpleNamespace(replay=lambda: None)), \
         mock.patch.object(cuda, "graph", side_effect=lambda graph, pool=None: Context()), \
         mock.patch.object(cuda, "graph_pool_handle", side_effect=object), \
         mock.patch.object(cuda, "synchronize"):
        graphs.set_enabled(True, clear_cache=True)
        try:
            yield
        finally:
            graphs.set_enabled(False, clear_cache=True)


def test_vae_graph_replay_never_crosses_tiling_states(hijacked):
    model, model_hijack = hijacked
    x = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(0))
    graphs = openclaw_vae_decode_graphs
    with torch.no_grad(), _fake_cuda_capture(graphs):
        before = graphs.status()  # the counters are cumulative across cache resets
        for circular in (False, True, False, True):
            model_hijack.apply_circular(circular)
            decoded = graphs.run(model, x)
            assert decoded is not None, graphs.status()
            assert torch.equal(decoded, model.decode_first_stage(x)), f"circular={circular}"
        after = graphs.status()
    assert after["captures"] - before["captures"] == 2
    assert after["replays"] - before["replays"] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="VAE graph capture requires CUDA")
def test_vae_graph_preserves_eager_decode_layout(monkeypatch):
    class LayoutModel(TinyModel):
        lowvram = False

        def decode_first_stage(self, x):
            return torch.nn.functional.group_norm(x, 2)

    model = LayoutModel().cuda()
    x = torch.randn(2, 4, 16, 32, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    layouts = (x, x.contiguous(memory_format=torch.channels_last))
    graphs = openclaw_vae_decode_graphs
    enabled = graphs.status()["enabled"]
    monkeypatch.setattr(graphs, "_CACHE_MAX", 2)
    monkeypatch.setattr(graphs, "_WARM_KEYS", EveryKeyWarm())
    monkeypatch.setitem(shared.opts.data, "sd_vae_decode_method", "Full")
    monkeypatch.setitem(shared.opts.data, "hypertile_enable_vae", False)
    graphs.set_enabled(True, clear_cache=True)
    try:
        before = graphs.status()
        with torch.no_grad():
            for input_tensor in (*layouts, *[item * 2 for item in layouts]):
                expected = model.decode_first_stage(input_tensor)
                actual = graphs.run(model, input_tensor)
                assert actual is not None, graphs.status()
                assert actual.stride() == expected.stride()
                assert torch.equal(actual, expected)
            assert graphs.run(model, x[..., ::2]) is None  # its strided view would clone as contiguous
        after = graphs.status()
        assert after["captures"] - before["captures"] == 2
        assert after["replays"] - before["replays"] == 2
        assert after["bypass_reasons"].get("unsupported_input_layout", 0) - before["bypass_reasons"].get("unsupported_input_layout", 0) == 1
    finally:
        graphs.set_enabled(enabled, clear_cache=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UNet graph capture requires CUDA")
def test_unet_replay_uses_captured_model_and_autocast_dtype(monkeypatch):
    class Wrapper(torch.nn.Module):
        def __init__(self, gain):
            super().__init__()
            self.inner_model = torch.nn.Linear(8, 8, bias=False, device="cuda")
            self.inner_model.sd_checkpoint_info = SimpleNamespace(filename="same-checkpoint.safetensors")
            with torch.no_grad():
                self.inner_model.weight.fill_(gain)

        def forward(self, x, sigma, cond):
            return self.inner_model(x) + cond["c"]

    graphs = openclaw_cuda_graphs
    enabled = graphs.status()["enabled"]
    monkeypatch.setattr(graphs, "_MAX_CACHE_SIZE", 4)
    monkeypatch.setattr(graphs, "_WARM_KEYS", EveryKeyWarm())
    graphs.set_enabled(True, clear=True)
    try:
        a, b = Wrapper(0.25), Wrapper(0.75)
        cases = [(a, torch.bfloat16), (a, torch.float16), (b, torch.bfloat16)]
        x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(2, 8) / 8
        cond = {"c": torch.arange(8, device="cuda", dtype=torch.float32)}
        with torch.no_grad():
            for shift in (0, 2):
                for fn, dtype in cases:
                    with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
                        expected = fn(x + shift, x, cond)
                        assert torch.equal(graphs.run(fn, x + shift, x, cond), expected)
            view = torch.arange(32, device="cuda", dtype=torch.float32).reshape(2, 16)[:, ::2]
            assert torch.equal(graphs.run(a, view, x, cond), a(view, x, cond))
        status = graphs.status()
        assert (status["captures"], status["replays"]) == (3, 3)
        assert status["bypass_reasons"].get("unsupported_input_layout") == 1
    finally:
        graphs.set_enabled(enabled, clear=True)


class CastingWrapper(torch.nn.Module):
    """A denoiser whose apply_model is the one of the application: it replaces the entries of the cond dict."""

    def forward(self, x, sigma, cond):
        def unet(_self, x, t, cond):
            return x + cond["crossattn"].mean(dim=1) + cond["c_concat"][0]

        return sd_hijack_unet.apply_model(unet, None, x, sigma, cond)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UNet graph capture requires CUDA")
def test_a_unet_graph_keeps_the_inputs_apply_model_casts(monkeypatch):
    """A replay reads the conditioning it is given, not what is left in the memory of a dropped input."""
    monkeypatch.setattr(devices, "dtype_unet", torch.bfloat16)
    monkeypatch.setattr(devices, "autocast", contextlib.nullcontext)
    graphs = openclaw_cuda_graphs
    enabled = graphs.status()["enabled"]
    graphs.set_enabled(True, clear=True)
    fn = CastingWrapper()
    x, sigma = torch.zeros(2, 8, device="cuda"), torch.ones(2, device="cuda")

    def cond(value):
        return {"crossattn": torch.full((2, 4, 8), value, device="cuda"), "c_concat": [torch.full((2, 8), value / 2, device="cuda")]}

    try:
        with torch.inference_mode():
            for value in (1.0, 2.0, 3.0, 4.0):  # eager, capture, replays
                assert torch.equal(graphs.run(fn, x, sigma, cond(value)), fn(x, sigma, cond(value)))
        entry, = graphs._CACHE.values()
        assert entry["cond"]["crossattn"].dtype == entry["cond"]["c_concat"][0].dtype == torch.float32
        status = graphs.status()
        assert (status["warmups"], status["captures"], status["replays"], status["failures"]) == (1, 1, 2, 0)
    finally:
        graphs.set_enabled(enabled, clear=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="graph capture requires CUDA")
@pytest.mark.parametrize("cache", ["unet", "vae"])
def test_a_failed_first_replay_does_not_stop_later_captures(monkeypatch, cache):
    """PyTorch refuses to capture into a pool whose graphs are all gone while memory of it is in use (a cuBLAS
    workspace, for example), and it leaves the thread on the capture stream then."""
    replay, fails = torch.cuda.CUDAGraph.replay, [True]

    def fail_once(graph):
        if fails:
            fails.pop()
            raise RuntimeError("replay failed")
        return replay(graph)

    class KeepingModel(TinyModel):
        lowvram = False
        kept = ()

        def decode_first_stage(self, x):
            self.kept = (*self.kept, x + 1)
            return self.kept[-1] * 2

        def forward(self, x, sigma, cond):
            return self.decode_first_stage(x)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", fail_once)
    graphs = openclaw_cuda_graphs if cache == "unet" else openclaw_vae_decode_graphs
    enabled = graphs.status()["enabled"]
    monkeypatch.setattr(graphs, "_WARM_KEYS", EveryKeyWarm())
    model = KeepingModel().cuda()
    monkeypatch.setitem(shared.opts.data, "sd_vae_decode_method", "Full")
    monkeypatch.setitem(shared.opts.data, "hypertile_enable_vae", False)

    def run(x):
        if cache == "unet":
            return graphs.run(model, x, torch.ones(1, device="cuda"), {})
        return graphs.run(model, x)

    clear = {"clear" if cache == "unet" else "clear_cache": True}
    graphs.set_enabled(True, **clear)
    before = graphs.status()
    try:
        with torch.no_grad():
            for size in (8, 16):
                run(torch.ones(1, 4, size, size, device="cuda"))
                assert torch.cuda.current_stream() == torch.cuda.default_stream()
        after = graphs.status()
        assert (after["failures"] - before["failures"], after["cache_size"]) == (1, 1), after
    finally:
        graphs.set_enabled(enabled, **clear)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="graph capture requires CUDA")
@pytest.mark.parametrize("cache", ["unet", "vae"])
def test_a_thread_captures_only_what_it_ran_before(monkeypatch, cache):
    """API requests run on changing threads, and a capture cannot create the thread's cuBLAS and cuDNN handles."""
    class LibraryModel(TinyModel):
        lowvram = False

        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)

        def decode_first_stage(self, x):
            return self.first_stage_model(self.linear(x.movedim(1, 3)).movedim(3, 1).contiguous())

        def forward(self, x, sigma, cond):
            return self.decode_first_stage(x)

    monkeypatch.setitem(shared.opts.data, "sd_vae_decode_method", "Full")
    monkeypatch.setitem(shared.opts.data, "hypertile_enable_vae", False)
    graphs = openclaw_cuda_graphs if cache == "unet" else openclaw_vae_decode_graphs
    enabled = graphs.status()["enabled"]
    clear = {"clear" if cache == "unet" else "clear_cache": True}
    model = LibraryModel().to("cuda", torch.bfloat16)
    model.first_stage_model.dtype = torch.bfloat16
    x = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16)
    results, finished = [], threading.Event()

    def request(runs, ready):
        with torch.no_grad():
            for _ in range(runs):
                results.append(graphs.run(model, x, torch.ones(1, device="cuda"), {}) if cache == "unet" else graphs.run(model, x))
        ready.set()
        finished.wait(60)  # an idle worker thread keeps its handles

    graphs.set_enabled(True, **clear)
    before = graphs.status()
    try:
        for runs in (1, 2, 1):  # warm-up; warm-up and capture; replay
            ready = threading.Event()
            threading.Thread(target=request, args=(runs, ready), daemon=True).start()
            assert ready.wait(60)
        after = graphs.status()
        assert [after[key] - before[key] for key in ("warmups", "captures", "replays", "failures")] == [2, 1, 1, 0], after["last_error"]
        assert len(results) == 4 and all(torch.equal(result, results[0]) for result in results)
    finally:
        finished.set()
        graphs.set_enabled(enabled, **clear)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="VAE graph capture requires CUDA")
def test_vae_replay_respects_decoder_autocast_and_scale(monkeypatch):
    class AutoCastModel(TinyModel):
        lowvram = False
        scale_factor = 0.5
        disable_first_stage_autocast = False

        def decode_first_stage(self, x):
            with torch.autocast("cuda", enabled=not self.disable_first_stage_autocast, cache_enabled=False):
                return self.first_stage_model(x * self.scale_factor)

    model = AutoCastModel().cuda()
    x = torch.randn(1, 4, 16, 16, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))
    graphs = openclaw_vae_decode_graphs
    enabled = graphs.status()["enabled"]
    monkeypatch.setattr(graphs, "_CACHE_MAX", 4)
    monkeypatch.setattr(graphs, "_WARM_KEYS", EveryKeyWarm())
    monkeypatch.setitem(shared.opts.data, "sd_vae_decode_method", "Full")
    monkeypatch.setitem(shared.opts.data, "hypertile_enable_vae", False)
    graphs.set_enabled(True, clear_cache=True)
    try:
        before = graphs.status()
        with torch.no_grad():
            for dtype, scale in ((torch.bfloat16, 0.5), (torch.float16, 0.5), (torch.bfloat16, 1.0), (torch.bfloat16, 0.5)):
                model.scale_factor = scale
                # The outer eager helper disables active autocast without changing the inherited dtype.
                with torch.autocast("cuda", dtype=dtype, enabled=False):
                    expected = model.decode_first_stage(x)
                    actual = graphs.run(model, x)
                    assert actual is not None, graphs.status()
                    assert actual.dtype == expected.dtype
                    assert torch.equal(actual, expected)
            after = graphs.status()
        assert after["captures"] - before["captures"] == 3
        assert after["replays"] - before["replays"] == 1
    finally:
        graphs.set_enabled(enabled, clear_cache=True)
