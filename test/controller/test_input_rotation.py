import os
from io import BytesIO
from types import SimpleNamespace

from PIL import Image
import pytest

import app


def _png(img, **save_args):
    out = BytesIO()
    img.save(out, "PNG", **save_args)
    return out.getvalue()


def _image(data):
    with Image.open(BytesIO(data)) as img:
        assert img.format == "PNG"
        return img.copy()


def _source():
    image = Image.new("RGB", (3, 2))
    image.putdata([(n, 30, 60) for n in range(1, 7)])
    return image


@pytest.mark.parametrize(("angle", "size", "pixels"), [
    ("0", (3, 2), [1, 2, 3, 4, 5, 6]),
    ("90", (2, 3), [4, 1, 5, 2, 6, 3]),
    ("180", (3, 2), [6, 5, 4, 3, 2, 1]),
    ("270", (2, 3), [3, 6, 2, 5, 1, 4]),
    ("-90", (2, 3), [3, 6, 2, 5, 1, 4]),
    ("360", (3, 2), [1, 2, 3, 4, 5, 6]),
])
def test_preview_exact_clockwise_quarter_turns(angle, size, pixels):
    client = app.app.test_client()
    out = client.post("/api/rotate-input", data={"input_rotation": angle, "image": (BytesIO(_png(_source())), "src.png")})
    assert out.status_code == 200
    img = _image(out.data)
    assert img.size == size
    assert [p[0] for p in img.getdata()] == pixels
    assert not list(app.STATE_DIR.iterdir())


def test_preview_orients_exif_before_rotating_and_does_not_reorient_output():
    exif = Image.Exif()
    exif[274] = 6
    raw = _png(_source(), exif=exif)
    img = _image(app.edited_input_bytes(raw, app.InputEdit(270.)))
    assert img.size == (3, 2)
    assert img.tobytes() == _source().tobytes()
    assert img.getexif().get(274, 1) == 1


def test_arbitrary_rotation_has_white_corners_and_flattens_original_alpha(monkeypatch):
    monkeypatch.setattr(app, "img2img_background_color", lambda: "#aaccee")
    src = Image.new("RGBA", (9, 5), (255, 0, 0, 255))
    src.paste((0, 0, 0, 0), (3, 1, 6, 4))
    img = _image(app.edited_input_bytes(_png(src), app.InputEdit(45.)))
    assert img.size == (11, 11)
    assert img.mode == "RGB"
    assert all(img.getpixel(xy) == (255, 255, 255) for xy in ((0, 0), (10, 0), (10, 10), (0, 10)))
    r, g, b = img.getpixel((5, 5))
    assert abs(r - 170) <= 1 and abs(g - 204) <= 1 and abs(b - 238) <= 1


@pytest.mark.parametrize("angle", ["NaN", "inf", "no angle"])
def test_bad_angle_rejected_before_any_input_or_backend_access(angle):
    for path in ("/api/rotate-input", "/api/preprocess-input", "/api/generate", "/api/upscale", "/api/tiled", "/api/generate-multi-sampler"):
        resp = app.app.test_client().post(path, data={"input_rotation": angle})
        assert resp.status_code == 400
        assert "Input rotation" in resp.get_json()["error"]


def test_oversize_expanded_canvas_is_rejected_before_rotation(monkeypatch):
    raw = _png(Image.new("RGB", (500, 1)))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    monkeypatch.setattr(Image.Image, "rotate", lambda *a, **k: pytest.fail("attempted oversized rotation"))
    out = app.app.test_client().post("/api/rotate-input", data={"input_rotation": "45", "image": (BytesIO(raw), "long.png")})
    assert out.status_code == 400
    assert "canvas" in out.get_json()["error"]


def test_rotated_preprocess_and_inpaint_share_preview_and_preserve_original(monkeypatch):
    monkeypatch.setattr(app, "img2img_background_color", lambda: "#ffffff")
    app.PREPROCESS_CACHE_DIR.mkdir()
    raw = _png(_source())
    params = {"Size-1": "2", "Size-2": "3", "Resize mode": "Crop and resize"}
    expected = _image(app.edited_input_bytes(raw, app.InputEdit(90.)))
    p = app.stage_generation_input(raw, "src.png", params, edit=app.InputEdit(90.))
    original_url = app.input_original_url()
    assert app.latest_state_file("last_input_original").read_bytes() == raw
    assert _image(p.payload_bytes).tobytes() == expected.tobytes()
    assert not p.cache_hit
    assert app.stage_generation_input(raw, "src.png", params, edit=app.InputEdit(90.)).cache_hit
    q = app.stage_generation_input(raw, "src.png", params, edit=app.InputEdit(270.))
    assert not q.cache_hit and q.cache_key != p.cache_key
    assert app.input_original_url() == original_url
    masked = app.stage_generation_input(raw, "src.png", params, preprocess=False, edit=app.InputEdit(90.))
    assert masked.payload_bytes == app.edited_input_bytes(raw, app.InputEdit(90.))
    mask = _image(app.make_inpaint_mask_bytes(masked.payload_bytes, {"rect": {"x": 0., "y": 0., "w": .5, "h": 1.}}))
    assert mask.size == expected.size
    assert list(mask.getdata()) == [255, 0] * 3
    # No input rotation in the next request must recover the exact uploaded source (not the last rendering).
    with app.app.test_request_context(method="POST"):
        cached, _ = app.request_image_bytes()
    unrotated = app.stage_generation_input(cached, "src.png", params, preprocess=False)
    assert unrotated.payload_bytes == raw
    assert "_input_edit" not in params


def test_pin_cached_original_checks_version_without_replacing_default_get():
    raw = _png(_source())
    first = app.stage_generation_input(raw, "first.png", {}, preprocess=False)
    url = first.original_url
    original = app.latest_state_file("last_input_original")
    stamp = original.stat().st_mtime_ns
    client = app.app.test_client()
    assert client.get(url + "&require_revision=1").data == raw
    replacement = _png(_source().transpose(Image.Transpose.ROTATE_180))
    app.stage_generation_input(replacement, "second.png", {}, preprocess=False)
    os.utime(original, ns=(stamp, stamp))
    assert client.get(url + "&require_revision=1").status_code == 409
    assert client.get(url).data == replacement


def _quarter_turn_expectation(src, padded):
    turned = src.transpose(Image.Transpose.ROTATE_270)
    fields = {"input_rotation": "90"}
    if not padded:
        return fields, turned
    # The source is 96 × 64 before rotation: left adds 48, top adds 16, independent of the turn.
    fields.update(canvas_left="150", canvas_top="125")
    canvas = Image.new("RGB", (112, 112), "white")
    canvas.paste(turned, (48, 16))
    return fields, canvas


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize(("path", "mode"), [("/api/upscale", "upscale"), ("/api/tiled", "tiled")])
def test_upscale_and_tiled_use_edited_source(path, mode, padded, monkeypatch):
    src = _source().resize((96, 64), Image.Resampling.NEAREST)
    raw = _png(src)
    edit_fields, expected = _quarter_turn_expectation(src, padded)
    captured = {}
    params = {"Size-1": "64", "Size-2": "96", "Resize mode": "Just resize"}
    prepared = SimpleNamespace(effective=params.copy(), payload_parameters=params.copy(), extras=None)
    monkeypatch.setattr(app, "prepare_generation", lambda *args: prepared)
    monkeypatch.setattr(app, "installed_upscaler_index", lambda *args: 0)
    monkeypatch.setattr(app, "save_last_settings", lambda *args: None)
    monkeypatch.setattr(app, "preferred_settings_summary", lambda *args: {})
    monkeypatch.setattr(app, "img2img_background_color", lambda: "#fff")
    settings = {"target_width": expected.width, "target_height": expected.height, "denoising_strength": .2, "scale_factor": 1, "upscaler": "None"}
    monkeypatch.setattr(app, "normalize_ultimate_upscale_settings", lambda *a: dict(settings))
    monkeypatch.setattr(app, "normalize_tiled_settings", lambda *a: dict(settings))
    monkeypatch.setattr(app, "_run_single_img2img_pass", lambda kind, params, image, *rest: captured.update({kind:image}) or {})
    app.PREPROCESS_CACHE_DIR.mkdir()
    resp = app.app.test_client().post(path, data={**edit_fields, "image": (BytesIO(raw), "original.png")})
    assert resp.status_code == 200, resp.get_json()
    actual = _image(captured[mode])
    assert (actual.size, actual.tobytes()) == (expected.size, expected.tobytes())
    assert "_input_edit" not in prepared.effective and "_input_edit" not in prepared.payload_parameters


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("route", ["/api/generate", "/api/generate-multi-sampler"])
def test_cached_preprocess_then_generation_edits_original_once(route, padded, monkeypatch, tmp_path):
    import base64

    src = _source().resize((96, 64), Image.Resampling.NEAREST)
    raw = _png(src)
    edit_fields, expected = _quarter_turn_expectation(src, padded)
    source = app.stage_generation_input(raw, "source.png", {}, preprocess=False)
    params = {"Size-1": str(expected.width), "Size-2": str(expected.height), "Resize mode": "Crop and resize", "Seed": "123"}
    prepared = app.PreparedGeneration(params, dict(params), [], [], app.GenerationExtras.defaults())
    monkeypatch.setattr(app.requests.sessions.Session, "request", lambda *a, **kw: pytest.fail("Unexpected backend request"))
    monkeypatch.setattr(app, "prepare_generation", lambda *a: prepared)
    monkeypatch.setattr(app, "load_state", lambda: {"parameters": params})
    monkeypatch.setattr(app, "performance_from_options", lambda: prepared.extras.performance)
    monkeypatch.setattr(app, "fetch_known_embedding_names", lambda: set())
    monkeypatch.setattr(app, "img2img_background_color", lambda: "#fff")
    monkeypatch.setattr(app, "apply_generation_runtime", lambda *a: ({}, False))
    monkeypatch.setattr(app, "saved_result_format", lambda: None)
    monkeypatch.setattr(app, "prepare_multi_sampler_preview", lambda **kw: {"snapshot_dir": str(tmp_path / "snapshots")})
    monkeypatch.setattr(app, "save_last_settings", lambda *a, **kw: None)
    monkeypatch.setattr(app, "persist_last_result", lambda *a: None)

    sent = {}
    def submit(kind, payload, *args, **kwargs):
        sent.update(payload)
        return {"images": payload["init_images"], "info": "{}"}, {}
    monkeypatch.setattr(app, "submit_generation", submit)
    app.PREPROCESS_CACHE_DIR.mkdir()
    client = app.app.test_client()
    warm = client.post("/api/preprocess-input", data=edit_fields)
    assert warm.status_code == 200, warm.get_json()
    assert app.input_original_url() == source.original_url
    response = client.post(route, data={**edit_fields, "sampler_1": "Euler", "sampler_2": "DPM++ 2M", "switch_at": 4})
    assert response.status_code == 200, response.get_json()
    actual = _image(base64.b64decode(sent["init_images"][0]))
    assert actual.size == expected.size and actual.tobytes() == expected.tobytes()
    assert client.get(source.original_url + "&require_revision=1").data == raw
    assert not {"_input_edit", "input_rotation", *edit_fields}.intersection(params)


def test_independent_canvas_margins_preserve_source_pixels_and_color_profile():
    from PIL import ImageCms
    src = _source().resize((500, 750), Image.Resampling.NEAREST)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    raw = _png(src, icc_profile=profile)
    client = app.app.test_client()
    response = client.post("/api/rotate-input", data={
        "image": (BytesIO(raw), "source.png"), "canvas_left": "150", "canvas_right": "112.5",
        "canvas_top": "100.4", "canvas_bottom": "100.1",
    })
    assert response.status_code == 200
    canvas = _image(response.data)
    # 250 + 63 extra columns, 3 + 1 extra rows. Percentages always use the unpadded source.
    expected = Image.new("RGB", (813, 754), "white")
    expected.paste(src, (250, 3))
    assert canvas.size == expected.size
    assert canvas.tobytes() == expected.tobytes()
    assert canvas.info["icc_profile"] == profile
    assert not list(app.STATE_DIR.iterdir())


def test_subpercent_half_pixel_rounds_up_and_missing_sides_leave_input_anchored():
    src = Image.new("RGB", (500, 8), "black")
    client = app.app.test_client()
    out = client.post("/api/rotate-input", data={"image": (BytesIO(_png(src)), "original.png"), "canvas_right": "100.1"})
    assert out.status_code == 200
    im = _image(out.data)
    assert im.size == (501, 8)
    assert im.crop((0, 0, 500, 8)).tobytes() == src.tobytes()
    assert im.getpixel((500, 3)) == (255, 255, 255)


def test_exif_dimensions_supply_border_extent_before_rotation():
    # EXIF 6 displays the native 3 × 2 image as 2 × 3. After a further quarter turn it is 3 × 2.
    exif = Image.Exif()
    exif[274] = 6
    src = _source()
    raw = _png(src, exif=exif)
    resp = app.app.test_client().post("/api/rotate-input", data={
        "image": (BytesIO(raw), "oriented.png"), "input_rotation": 90, "canvas_left": 150, "canvas_top": 150,
    })
    assert resp.status_code == 200
    canvas = _image(resp.data)
    expected = Image.new("RGB", (4, 4), "white")
    expected.paste(src.transpose(Image.Transpose.ROTATE_180), (1, 2))
    assert canvas.size == expected.size and canvas.tobytes() == expected.tobytes()


def test_oblique_padding_uses_unrotated_size():
    src = _source().resize((20, 8), Image.Resampling.NEAREST)
    raw = _png(src)
    rotated = _image(app.edited_input_bytes(raw, app.InputEdit(37.)))
    edited = _image(app.edited_input_bytes(raw, app.InputEdit(37., (150., 100., 100., 150.))))
    expected = Image.new("RGB", (rotated.width + 10, rotated.height + 4), "white")
    expected.paste(rotated, (10, 0))
    assert edited.size == expected.size and edited.tobytes() == expected.tobytes()


@pytest.mark.parametrize(("side", "bad"), [("left", "99.9"), ("right", "150.1"), ("top", "NaN"),
                                            ("bottom", "bad"), ("left", "inf"), ("top", "")])
def test_invalid_canvas_values_rejected_before_source_selection(side, bad):
    for route in ("/api/rotate-input", "/api/preprocess-input", "/api/generate", "/api/generate-multi-sampler", "/api/tiled", "/api/upscale"):
        response = app.app.test_client().post(route, data={f"canvas_{side}": bad})
        assert response.status_code == 400
        assert f"Canvas {side}" in response.get_json()["error"]


def test_padded_canvas_size_limit_precedes_allocation(monkeypatch):
    from PIL import ImageOps
    raw = _png(Image.new("RGB", (10, 10)))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 120)
    monkeypatch.setattr(ImageOps, "expand", lambda *a, **kw: pytest.fail("allocated oversized canvas"))
    resp = app.app.test_client().post("/api/rotate-input", data={
        "image": (BytesIO(raw), "source.png"), "canvas_left": 150, "canvas_right": 150, "canvas_top": 150,
    })
    assert resp.status_code == 400 and "canvas" in resp.get_json()["error"]


def test_cache_distinguishes_side_placements_and_inpaint_uses_expanded_canvas(monkeypatch):
    raw = _png(_source().resize((12, 6), Image.Resampling.NEAREST))
    monkeypatch.setattr(app, "img2img_background_color", lambda: "#fff")
    app.PREPROCESS_CACHE_DIR.mkdir()
    left = app.InputEdit(0., (125., 100., 100., 100.))
    right = app.InputEdit(0., (100., 100., 125., 100.))
    a = app.stage_generation_input(raw, "src.png", {}, edit=left)
    b = app.stage_generation_input(raw, "src.png", {}, edit=right)
    assert not a.cache_hit and not b.cache_hit and a.cache_key != b.cache_key
    assert app.stage_generation_input(raw, "src.png", {}, edit=left).cache_hit
    assert a.payload_bytes != b.payload_bytes and _image(a.payload_bytes).size == _image(b.payload_bytes).size == (15, 6)
    inpaint = app.stage_generation_input(raw, "src.png", {}, preprocess=False, edit=left)
    assert inpaint.payload_bytes == a.payload_bytes
    mask = _image(app.make_inpaint_mask_bytes(inpaint.payload_bytes, {"rect": {"x": 0., "y": 0., "w": .2, "h": 1.}}))
    assert mask.size == (15, 6)
    assert mask.getbbox() == (0, 0, 3, 6)
    assert app.latest_state_file("last_input_original").read_bytes() == raw
    assert app.stage_generation_input(raw, "src.png", {}, preprocess=False).payload_bytes == raw


def test_stale_cached_request_cannot_consume_or_republish_a_replacement():
    raw = _png(_source())
    replacement = _png(Image.new("RGB", (3, 2), "#abcdef"))
    first = app.stage_generation_input(raw, "first.png", {}, preprocess=False)
    revision = first.original_url.partition("?t=")[2]
    second = app.stage_generation_input(replacement, "second.png", {}, preprocess=False)

    with app.app.test_request_context(method="POST", data={"input_revision": revision}):
        with pytest.raises(app.ApiError) as stale:
            app.request_image_bytes()
        assert stale.value.status == 409
    # A request that read the old source before replacement must recheck it at publication.
    with pytest.raises(app.ApiError) as stale:
        app.stage_generation_input(raw, "first.png", {}, preprocess=False, cached_revision=revision)
    assert stale.value.status == 409
    assert app.input_original_url() == second.original_url
    assert app.latest_state_file("last_input_original").read_bytes() == replacement


def test_uploaded_input_takes_precedence_over_a_stale_cached_revision():
    raw = _png(_source())
    with app.app.test_request_context(method="POST", data={"image": (BytesIO(raw), "upload.png"), "input_revision": "stale"}):
        assert app.request_image_bytes() == (raw, "upload.png")
        assert app.requested_cached_input_revision() is None
