import os
from types import SimpleNamespace

from PIL import Image
import pytest


@pytest.fixture
def extras(initialize, monkeypatch):
    import torch
    from modules import devices, esrgan_model, shared, upscaler_utils
    from modules.upscaler import UpscalerData
    from test.helpers import load_source

    post = load_source("extras_pixel_cache_under_test", "scripts/postprocessing_upscale.py")
    post.upscale_cache.clear()
    for option, value in {"upscaling_max_images_in_cache": 5, "ESRGAN_tile": 0, "ESRGAN_tile_overlap": 2, "enable_upscale_progressbar": False}.items():
        monkeypatch.setitem(shared.opts.data, option, value)
    monkeypatch.setattr(devices, "device_esrgan", torch.device("cpu"))
    for flag in ("skipped", "stopping_generation", "interrupted"):
        monkeypatch.setattr(shared.state, flag, False)
    scaler = esrgan_model.UpscalerESRGAN.__new__(esrgan_model.UpscalerESRGAN)
    calls = []
    original = upscaler_utils.upscale_pil_patch

    def patch(model, img):
        calls.append(img.size)
        return original(model, img)

    monkeypatch.setattr(upscaler_utils, "upscale_pil_patch", patch)
    script = post.ScriptPostprocessingUpscale()

    def run(img, source):
        return script.upscale(img, {}, UpscalerData("fixture", str(source), scaler), 0, 2, 0, 0, 0, False)

    return SimpleNamespace(post=post, run=run, scaler=scaler, calls=calls, shared=shared)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_model_result_follows_weight_revision_and_tile_options(extras, tmp_path, monkeypatch, device):
    import numpy as np
    import torch
    from modules import devices
    from test.test_upscaler_model_cache import _write_tiny_esrgan

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr(devices, "device_esrgan", torch.device(device))

    path = tmp_path / "esrgan.safetensors"
    _write_tiny_esrgan(path, 1)
    img = Image.fromarray(np.random.default_rng(3).integers(0, 256, (16, 16, 3), dtype=np.uint8))
    first = extras.run(img, path)
    assert len(extras.calls) == 1
    assert extras.run(img.copy(), path).tobytes() == first.tobytes()
    assert len(extras.calls) == 1
    stat = path.stat()
    replacement = tmp_path / "replacement.safetensors"
    _write_tiny_esrgan(replacement, 2)
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(replacement, path)
    second = extras.run(img, path)
    assert second.tobytes() != first.tobytes()
    assert len(extras.calls) == 2
    monkeypatch.setitem(extras.shared.opts.data, "ESRGAN_tile", 8)
    tiled = extras.run(img, path)
    after_tile = len(extras.calls)
    assert after_tile > 2 and tiled.tobytes() != second.tobytes()
    monkeypatch.setitem(extras.shared.opts.data, "ESRGAN_tile_overlap", 4)
    retiled = extras.run(img, path)
    assert len(extras.calls) > after_tile
    monkeypatch.setitem(extras.shared.opts.data, "upscaling_max_images_in_cache", 0)
    assert retiled.tobytes() == extras.run(img, path).tobytes()


def test_downloaded_url_cache_cannot_hide_missing_or_replaced_source(extras, tmp_path, monkeypatch):
    from modules import modelloader
    from test.test_upscaler_model_cache import _write_tiny_esrgan

    path = tmp_path / "download.safetensors"
    extras.scaler.model_download_path = str(tmp_path)
    def resolve(url, **kwargs):
        if not path.exists():
            _write_tiny_esrgan(path, 19)
        return str(path)

    monkeypatch.setattr(modelloader, "load_file_from_url", resolve)
    img = Image.new("RGB", (16, 16), "white")
    url = "https://example.invalid/esrgan"
    first = extras.run(img, url)
    assert path.exists() and extras.run(img, url).tobytes() == first.tobytes() and len(extras.calls) == 1
    _write_tiny_esrgan(path, 37)
    assert extras.run(img, url).tobytes() != first.tobytes()
    path.unlink()
    monkeypatch.setattr(modelloader, "load_file_from_url", lambda *a, **k: (_ for _ in ()).throw(OSError("unavailable")))
    with pytest.raises(RuntimeError, match="unavailable"):
        extras.run(img, url)


def test_interrupted_image_cannot_poison_next_upscale(extras, tmp_path, monkeypatch):
    from test.test_upscaler_model_cache import _write_tiny_esrgan

    path = tmp_path / "weights.safetensors"
    _write_tiny_esrgan(path, 3)
    img = Image.new("RGB", (16, 16), "red")
    monkeypatch.setattr(extras.shared.state, "interrupted", True)
    extras.run(img, path)
    assert not extras.calls
    monkeypatch.setattr(extras.shared.state, "interrupted", False)
    assert extras.run(img, path).getpixel((0, 0)) != (255, 0, 0)
    assert len(extras.calls) == 1


def test_unknown_scaler_runs_even_with_repeated_inputs(extras):
    img = Image.new("RGB", (8, 8))
    calls = []
    def run():
        calls.append(1)
        return Image.new("RGB", (16, 16), (len(calls), 0, 0))

    opaque = SimpleNamespace(name="external", data_path=None, scaler=object())
    cached = extras.post.ScriptPostprocessingUpscale.cached_upscale
    assert cached(img, opaque, (2,), run).getpixel((0, 0)) == (1, 0, 0)
    assert cached(img, opaque, (2,), run).getpixel((0, 0)) == (2, 0, 0)


@pytest.mark.parametrize("mode", ["global-pre-hook", "global-hook", "function", "dispatch", "autocast", "matmul"])
def test_active_inference_context_runs_the_model(extras, tmp_path, mode):
    from contextlib import ExitStack
    import torch
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode
    from test.test_upscaler_model_cache import _write_tiny_esrgan

    class FunctionMode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    class DispatchMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    path = tmp_path / "tiny.safetensors"
    _write_tiny_esrgan(path, 19)
    img = Image.new("RGB", (16, 16), "green")
    extras.run(img, path)
    called = []
    with ExitStack() as stack:
        if mode in {"global-pre-hook", "global-hook"}:
            register = (torch.nn.modules.module.register_module_forward_pre_hook if mode == "global-pre-hook"
                        else torch.nn.modules.module.register_module_forward_hook)
            stack.callback(register(lambda *args: called.append(1)).remove)
        elif mode == "function":
            stack.enter_context(FunctionMode())
        elif mode == "dispatch":
            stack.enter_context(DispatchMode())
        elif mode == "autocast":
            stack.enter_context(torch.autocast("cpu", dtype=torch.bfloat16))
        else:
            initial = torch.backends.mkldnn.matmul.fp32_precision
            stack.callback(setattr, torch.backends.mkldnn.matmul, "fp32_precision", initial)
            torch.backends.mkldnn.matmul.fp32_precision = "ieee" if initial != "ieee" else "bf16"
        extras.run(img, path)
        assert len(extras.calls) == 2
        if "hook" in mode:
            assert called
    extras.run(img, path)
    assert len(extras.calls) == 2


def test_equal_pillow_pixels_keep_each_inputs_metadata(extras):
    from modules.upscaler import UpscalerNearest

    old, new = (Image.new("RGB", (8, 8), "blue") for _ in range(2))
    old.info["comment"], new.info["comment"] = "first image", "next image"
    scaler = UpscalerNearest().scalers[0]
    script = extras.post.ScriptPostprocessingUpscale()
    for source in (old, new):
        result = script.upscale(source, {}, scaler, 0, 2, 0, 0, 0, False)
        assert result.info == source.info


def test_interrupt_after_first_patch_is_not_published(extras, tmp_path, monkeypatch):
    from modules import upscaler_utils
    from test.test_upscaler_model_cache import _write_tiny_esrgan

    path = tmp_path / "tiny.safetensors"
    _write_tiny_esrgan(path, 11)
    monkeypatch.setitem(extras.shared.opts.data, "ESRGAN_tile", 8)
    original = upscaler_utils.upscale_pil_patch
    def interrupt(model, img):
        result = original(model, img)
        extras.shared.state.interrupted = True
        return result

    monkeypatch.setattr(upscaler_utils, "upscale_pil_patch", interrupt)
    img = Image.new("RGB", (16, 16), "red")
    extras.run(img, path)
    assert extras.calls == [(8, 8)] and not extras.post.upscale_cache
    monkeypatch.setattr(upscaler_utils, "upscale_pil_patch", original)
    extras.shared.state.interrupted = False
    complete = extras.run(img, path)
    assert complete.getpixel((0, 0)) != (255, 0, 0)
    calls = len(extras.calls)
    assert calls > 1
    assert extras.run(img, path).tobytes() == complete.tobytes() and len(extras.calls) == calls
