import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import functools
import io
import os
import threading
import types

import pytest
from pathlib import Path

from PIL import Image, PngImagePlugin

API_PATH = Path(__file__).resolve().parents[1] / "modules" / "api" / "api.py"


def load_image_encoders(samples_format="png"):
    tree = ast.parse(API_PATH.read_text(encoding="utf8"))
    functions = {"encode_pil_to_base64", "_ordinary_batch_png", "_has_png_worker_capacity", "_encode_generation_images"}
    constants = {"_batch_png_slot", "_native_image_encoder", "_pillow_save", "_pillow_load"}
    nodes = [node for node in tree.body if (isinstance(node, ast.FunctionDef) and node.name in functions)
             or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants)]
    module = ast.Module(body=nodes, type_ignores=[])
    namespace = {
        "io": io,
        "Image": Image,
        "Lock": threading.Lock,
        "ThreadPoolExecutor": ThreadPoolExecutor,
        "functools": functools,
        "png_writer": types.SimpleNamespace(available_threads=lambda: 2),
        "base64": base64,
        "PngImagePlugin": PngImagePlugin,
        "opts": types.SimpleNamespace(samples_format=samples_format, jpeg_quality=80, webp_lossless=False),
        "images": types.SimpleNamespace(geninfo_to_exif_bytes=lambda parameters: b""),
        "generation_last": types.SimpleNamespace(API_PNG_COMPRESS_LEVEL=1),
        "HTTPException": RuntimeError,
    }
    exec(compile(module, str(API_PATH), "exec"), namespace)
    namespace["generation_lock"] = threading.Lock()
    namespace["encode_generation"] = functools.partial(namespace["_encode_generation_images"], generation_lock=namespace["generation_lock"])
    return namespace


def test_png_response_is_lossless_level_one_with_metadata():
    encode = load_image_encoders()["encode_pil_to_base64"]
    for mode in ("RGB", "RGBA"):
        image = Image.frombytes(mode, (96, 64), os.urandom(96 * 64 * len(mode)))
        image.info["parameters"] = "steps: 20"
        encoded = encode(image)

        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("parameters", "steps: 20")
        expected = io.BytesIO()
        image.save(expected, format="PNG", pnginfo=metadata, compress_level=1)
        assert base64.b64decode(encoded) == expected.getvalue()

        with Image.open(io.BytesIO(base64.b64decode(encoded))) as decoded:
            assert decoded.mode == mode
            assert decoded.tobytes() == image.tobytes()
            assert decoded.text == {"parameters": "steps: 20"}


def test_strings_pass_through_unchanged():
    assert load_image_encoders()["encode_pil_to_base64"]("already-encoded") == "already-encoded"


def test_batch_png_keeps_complete_ordered_bytes_and_bounds_worker_submissions():
    api = load_image_encoders()
    jobs = []

    class CountingPool(ThreadPoolExecutor):
        def submit(self, fn, *args):
            assert not jobs or jobs[-1].done()
            work = super().submit(fn, *args)
            if args:
                jobs.append(work)
            return work

    api["ThreadPoolExecutor"] = CountingPool
    images = [Image.new(mode, (1024, 1024), color) for mode, color in
              (("RGB", "red"), ("RGB", "blue"), ("RGB", "green"), ("RGB", "black"))]
    for index, image in enumerate(images):
        image.info["parameters"] = f"Fixture image {index}"
    stock = list(map(api["encode_pil_to_base64"], images))
    assert api["encode_generation"](images) == stock
    assert len(jobs) == 2 and all(job.done() for job in jobs)


def test_batch_png_keeps_aliases_interceptors_and_contending_requests_serial(monkeypatch):
    api = load_image_encoders()
    owner = threading.current_thread()
    seen = []

    class TrackedText(str):
        def encode(self, *args, **kwargs):
            seen.append(threading.current_thread())
            return super().encode(*args, **kwargs)

    def unexpected_pool(**kwargs):
        pytest.fail("unexpected parallel PNG encoding")

    api["ThreadPoolExecutor"] = unexpected_pool
    a, b, c, d = (Image.new("RGB", (1024, 1024)) for _ in range(4))
    encode = api["encode_pil_to_base64"]
    batch = api["encode_generation"]
    images = [a, b, c, d]
    for candidates in ([a], [a, b], [a, b, c], [a, b.convert("RGBA"), c, d], [a, b, c, a]):
        assert batch(candidates) == list(map(encode, candidates))
    assert batch(iter(images)) == list(map(encode, images))
    outside_size = Image.new("RGB", (1280, 1280))
    assert batch([a, b, c, outside_size]) == list(map(encode, [a, b, c, outside_size]))
    for occupied in (api["_batch_png_slot"], api["generation_lock"]):
        with occupied:
            assert batch(images) == list(map(encode, images))
    a.info["parameters"] = TrackedText("custom text")
    assert batch(images) == list(map(encode, images))
    assert seen and all(thread is owner for thread in seen)
    a.info.clear()
    a.load = a.load
    assert batch(images) == list(map(encode, images))
    del a.load
    with monkeypatch.context() as patch:
        patch.setitem(Image.SAVE, "PNG", lambda *args, **kwargs: PngImagePlugin._save(*args, **kwargs))
        assert batch(images) == list(map(encode, images))
    with monkeypatch.context() as patch:
        patch.setattr(api["png_writer"], "available_threads", lambda: 1)
        assert batch(images) == list(map(encode, images))
    api["encode_pil_to_base64"] = lambda image: id(image)
    assert batch(images) == list(map(id, images))


def test_batch_png_uses_serial_codec_when_a_worker_cannot_start():
    api = load_image_encoders()

    class UnavailablePool(ThreadPoolExecutor):
        def submit(self, fn, *args):
            assert not args  # thread admission happens before any image is submitted
            raise RuntimeError("cannot start thread")

    api["ThreadPoolExecutor"] = UnavailablePool
    images = [Image.new("RGB", (1024, 1024), color) for color in ("red", "blue", "green", "black")]
    assert api["encode_generation"](images) == list(map(api["encode_pil_to_base64"], images))
    assert not api["_batch_png_slot"].locked()


@pytest.mark.parametrize("fail_first,fail_second", [(True, True), (True, False), (False, True)])
def test_batch_png_joins_errors_in_image_order_and_releases_slot(fail_first, fail_second):
    api = load_image_encoders()
    images = [Image.new("RGB", (1024, 1024)) for _ in range(4)]
    first, second = images[:2]
    finished = threading.Event()

    def encode(image, *, samples_format=None):
        if image is second:
            finished.set()
            if fail_second:
                raise RuntimeError("second")
        elif fail_first:
            raise RuntimeError("first")
        return b"ok"

    api["encode_pil_to_base64"] = api["_native_image_encoder"] = encode
    with pytest.raises(RuntimeError, match="first" if fail_first else "second") as failure:
        api["encode_generation"](images)
    if fail_first and fail_second:
        assert str(failure.value.__cause__) == "second"
    assert finished.is_set() and not api["_batch_png_slot"].locked()
