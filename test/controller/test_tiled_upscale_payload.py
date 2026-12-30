import re
from werkzeug.datastructures import MultiDict

import app


def test_tiled_defaults_match_installed_script_contract():
    settings = app.normalize_tiled_settings(MultiDict())
    args = app.tiled_diffusion_script_args(settings)
    vae = app.tiled_vae_script_args(settings)
    assert len(args) == 101
    assert args[:21] == [True, 'Mixture of Diffusers', False, False, 2048, 2048, 96, 96, 32, 4, 'None', 2.0, False, 10, 1.0, 1.0, 64, False, False, False, False]
    assert len(vae) == 7 and vae == [True, 3072, 192, True, True, True, False]

def test_tiled_invalid_and_partial_values_are_normalized():
    settings = app.normalize_tiled_settings(MultiDict({'tiled_method':'invalid','tiled_latent_tile_overlap':'999','tiled_tile_batch_size':'0','tiled_vae':'off'}))
    assert settings['method'] == 'Mixture of Diffusers'
    assert settings['latent_tile_overlap'] == 256
    assert settings['tile_batch_size'] == 1
    assert settings['tiled_vae'] is False

def test_tiled_payload_uses_installed_alwayson_script_names():
    payload = {}
    settings = app.normalize_tiled_settings(MultiDict())
    app.apply_tiled_payload(payload, settings)
    assert list(payload['alwayson_scripts']) == ['tiled diffusion', 'tiled vae']

def test_ultimate_defaults_and_payload_match_installed_selectable_contract(monkeypatch):
    monkeypatch.setattr(app, 'fetch_upscaler_choices', lambda: ['None','Lanczos'])
    settings = app.normalize_ultimate_upscale_settings(MultiDict())
    settings['upscaler_index'] = app.installed_upscaler_index(settings['upscaler'])
    payload = {}
    app.apply_ultimate_upscale_payload(payload, settings)
    assert payload['script_name'] == 'Ultimate SD upscale'
    assert len(payload['script_args']) == 18
    assert payload['script_args'] == [None,512,0,8,32,64,0.35,16,1,True,0,False,4,0,1,4096,4096,2.0]

def test_ultimate_invalid_modes_fall_back_disabled_seams():
    settings = app.normalize_ultimate_upscale_settings(MultiDict({'upscale_redraw_mode':'bad','upscale_seams_fix_type':'bad'}))
    assert settings['redraw_mode'] == 0 and settings['redraw_mode_name'] == 'linear'
    assert settings['seams_fix_type'] == 0 and settings['seams_fix_type_name'] == 'none'


def test_uninstalled_upscaler_is_rejected_not_replaced(monkeypatch):
    monkeypatch.setattr(app, 'fetch_upscaler_choices', lambda: ['None', 'Lanczos', 'R-ESRGAN 4x+'])
    assert app.installed_upscaler_index('None') == 0
    try:
        app.installed_upscaler_index('4x-UltraSharp')
    except app.ApiError as exc:
        assert exc.status == 400
    else:
        raise AssertionError('an uninstalled upscaler must not fall back to Lanczos')


def test_saved_result_is_copied_instead_of_reencoded(monkeypatch, tmp_path):
    import json
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    saved = outputs / "00001-123.png"
    saved.write_bytes(b"png-bytes")
    monkeypatch.setattr(app, "OUTPUT_ROOT", outputs)
    target = tmp_path / "last_upscale.png"
    assert app.publish_result({"info": json.dumps({"image_paths": [str(saved)]})}, target, "png") == target
    assert target.read_bytes() == b"png-bytes"
    outside = tmp_path / "elsewhere.png"
    outside.write_bytes(b"x")
    for info in ({"image_paths": [str(outside)]}, {"image_paths": [None]}):
        try:
            app.publish_result({"info": json.dumps(info)}, target, "png")
        except app.ApiError as exc:
            assert exc.status == 502
        else:
            raise AssertionError("only files A1111 saved under the output roots may be published")


def test_exported_jpg_resolves_to_the_saved_image_and_last_pass(monkeypatch, tmp_path):
    import json
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    redraw, seams, export = outputs / "00001-1.png", outputs / "00002-1.png", outputs / "00002-1.jpg"
    for path in (redraw, seams, export):
        path.write_bytes(path.name.encode())
    monkeypatch.setattr(app, "OUTPUT_ROOT", outputs)
    data = {"info": json.dumps({"image_paths": [str(redraw), None, str(export)]})}
    assert app.saved_result_file(data, "png") == redraw
    assert app.saved_result_file(data, "png", last=True) == seams
    # A returned grid comes first: the result is at index_of_first_image.
    grid = {"info": json.dumps({"index_of_first_image": 1, "image_paths": [str(seams), str(redraw), None]})}
    assert app.saved_result_file(grid, "png") == redraw


def test_saved_files_are_used_only_when_they_are_exactly_the_results():
    base = {"samples_format": "png", "export_for_4chan": True, "save_images_replace_action": "Replace", "save_images_add_number": True}
    assert app.saved_result_format(base) == "png"
    assert app.saved_result_format({**base, "samples_format": "jpeg"}) == "jpeg"
    assert app.saved_result_format({**base, "export_for_4chan": False, "samples_format": "jpg"}) == "jpg"
    assert app.saved_result_format({**base, "samples_format": "jpg"}) is None  # the export would take its name
    assert app.saved_result_format({**base, "save_images_replace_action": "Add number suffix", "save_images_add_number": False}) is None
    assert app.saved_result_format({}) == "png"  # A1111's defaults: saving on, png, no export


def test_response_image_is_used_when_saved_files_are_ambiguous(tmp_path):
    import base64
    target = tmp_path / "out.png"
    data = {"images": [base64.b64encode(b"first").decode(), base64.b64encode(b"final").decode()], "info": "{}"}
    app.publish_result(data, target, None, last=True)
    assert target.read_bytes() == b"final"
    app.publish_result(data, target, None)  # e.g. tiled: a ControlNet map follows the result
    assert target.read_bytes() == b"first"


def test_ultimate_upscale_always_saves_its_final_pass(monkeypatch):
    settings = app.normalize_ultimate_upscale_settings(MultiDict({'upscale_save_upscaled': 'false'}))
    settings['upscaler_index'] = 1
    payload = {}
    app.apply_ultimate_upscale_payload(payload, settings)
    assert payload['script_args'][9] is True and payload['script_args'][11] is False  # no seams fix: the redraw is final
    settings = app.normalize_ultimate_upscale_settings(MultiDict({'upscale_save_upscaled': 'false', 'upscale_seams_fix_type': 'band-pass'}))
    settings['upscaler_index'] = 1
    app.apply_ultimate_upscale_payload(payload, settings)
    assert payload['script_args'][9] is False and payload['script_args'][11] is True


RESULT_ROUTES = (
    ("LAST_RESULT_FILE", "result", "/files/last-result"),
    ("LAST_UPSCALE_FILE", "upscale", "/files/last-upscale"),
    ("LAST_TILED_FILE", "tiled", "/files/last-tiled"),
)


def test_cached_result_routes_serve_jpeg_bytes_with_matching_headers(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(app, "load_state", lambda: {})
    client = app.app.test_client()
    for attribute, kind, route in RESULT_ROUTES:
        path = tmp_path / f"last_{kind}.png"
        monkeypatch.setattr(app, attribute, path)
        assert client.get(route).status_code == 404
        Image.new("RGB", (3, 2), "red").save(path, format="JPEG")
        payload = path.read_bytes()
        with client.get(route) as full:
            assert full.status_code == 200
            assert full.mimetype == "image/jpeg"
            assert re.fullmatch(rf"inline; filename={kind}-\d{{8}}-\d{{6}}\.jpg", full.headers["Content-Disposition"])
            assert full.content_length == len(payload)
            assert full.data == payload
            tag = full.headers["ETag"]
        with client.get(route, headers={"If-None-Match": tag}) as cached:
            assert cached.status_code == 304
        with client.get(route, headers={"Range": "bytes=2-9"}) as part:
            assert part.status_code == 206
            assert part.headers["Content-Range"] == f"bytes 2-9/{len(payload)}"
            assert part.data == payload[2:10]


def test_result_routes_serve_a_pinned_revision_or_refuse(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "load_state", lambda: {})
    client = app.app.test_client()
    for attribute, kind, route in RESULT_ROUTES:
        path = tmp_path / f"last_{kind}.png"
        monkeypatch.setattr(app, attribute, path)
        assert client.get(f"{route}?t=1&require_revision=1").status_code == 409  # nothing there yet
        path.write_bytes(b"\x89PNG\r\n\x1a\nfirst")
        first = app.file_timestamp_url(route, path)
        with client.get(f"{first}&require_revision=1") as pinned:
            assert pinned.status_code == 200 and pinned.data.endswith(b"first")
            assert pinned.headers["Content-Disposition"].startswith(f"inline; filename={kind}-")
        with app._atomic_replace(path) as tmp:
            tmp.write_bytes(b"\x89PNG\r\n\x1a\nother")
        stale = client.get(f"{first}&require_revision=1")
        assert stale.status_code == 409 and "result" in stale.get_json()["error"]
        with client.get(first) as unpinned:
            assert unpinned.status_code == 200 and unpinned.data.endswith(b"other")


def test_a_result_saved_by_a1111_keeps_its_file_name(tmp_path, monkeypatch):
    saved = tmp_path / "00042-123456.png"
    saved.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    monkeypatch.setattr(app, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(app, "load_state", lambda: {"last_result_path": str(saved)})
    with app.app.test_client().get("/files/last-result") as response:
        assert response.headers["Content-Disposition"] == "inline; filename=00042-123456.png"


def test_txt2img_and_img2img_results_do_not_replace_each_other(monkeypatch):
    # With saving off in A1111 the response carries the image and the controller keeps the only file.
    import base64
    from io import BytesIO

    from PIL import Image

    def png(color):
        data = BytesIO()
        Image.new("RGB", (64, 64), color).save(data, format="PNG")
        return data.getvalue()

    monkeypatch.setattr(app, "_RESULT_FILES", {})
    monkeypatch.setattr(app, "fetch_known_embedding_names", lambda: set())
    monkeypatch.setattr(app, "apply_generation_runtime", lambda *args: ({}, False))
    monkeypatch.setattr(app, "saved_result_format", lambda options=None: None)
    monkeypatch.setattr(app, "img2img_background_color", lambda: "#fff")
    results = {"txt2img": png("green"), "img2img": png("blue")}
    monkeypatch.setattr(app, "submit_generation", lambda kind, *args, **kwargs: ({"images": [base64.b64encode(results[kind]).decode()], "info": "{}"}, {}))
    app.save_state({"parameters": {"Prompt": "x", "Size-1": "64", "Size-2": "64"}})
    client = app.app.test_client()

    def run(kind):
        data = {"image": (BytesIO(png("red")), "a.png")} if kind == "img2img" else {}
        return client.post({"img2img": "/api/generate", "txt2img": "/api/txt2img"}[kind], data=data).get_json()["last_result_url"]

    def shown(url):
        with client.get(f"{url}&require_revision=1") as response:
            return response.data if response.status_code == 200 else response.status_code

    urls = {kind: run(kind) for kind in ("img2img", "txt2img")}
    assert {kind: shown(url) for kind, url in urls.items()} == results
    assert app.result_url(app.load_state()) == urls["txt2img"]
    app._RESULT_FILES.clear()  # as after a controller restart, with the page still open
    assert {kind: shown(url) for kind, url in urls.items()} == results
    replaced, urls["img2img"] = urls["img2img"], run("img2img")
    assert {kind: shown(url) for kind, url in urls.items()} == results
    assert shown(replaced) == 409


def test_an_older_result_stays_available_under_its_own_url(tmp_path, monkeypatch):
    # Files A1111 saved: a run in the txt2img pane must not disown the image in the img2img pane.
    monkeypatch.setattr(app, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(app, "_RESULT_FILES", {})
    client = app.app.test_client()
    urls = []
    for name in ("00001.png", "00002.png"):
        (tmp_path / name).write_bytes(b"\x89PNG\r\n\x1a\n" + name.encode())
        app.persist_last_result(tmp_path / name, {})
        urls.append(app.result_url(app.load_state()))
    for url, name in zip(urls, ("00001.png", "00002.png")):
        for pin in ("", "&require_revision=1"):
            with client.get(url + pin) as response:
                assert response.status_code == 200 and response.data.endswith(name.encode())
    (tmp_path / "00001.png").write_bytes(b"\x89PNG\r\n\x1a\nanother image")
    assert client.get(f"{urls[0]}&require_revision=1").status_code == 409
    (tmp_path / "00001.png").unlink()
    assert client.get(f"{urls[0]}&require_revision=1").status_code == 409


def test_invalid_backend_image_keeps_previous_result(tmp_path):
    import pytest

    path = tmp_path / "last_tiled.png"
    path.write_bytes(b"previous result")
    for images in (["!!!"], {"invalid": "result"}):
        with pytest.raises(app.ApiError) as caught:
            app.write_result_image({"images": images}, path)
        assert caught.value.status == 502
        assert path.read_bytes() == b"previous result"
