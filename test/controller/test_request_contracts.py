"""What the page and the routes agree on: request limits, error bodies, ordering and what a run persists."""
import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pytest
import requests
from PIL import Image

import app


class _Answer:
    def __init__(self, payload, status=200):
        self.status_code, self._payload = status, payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error", response=self)

    def json(self):
        return self._payload


def _png(color):
    data = BytesIO()
    Image.new("RGB", (8, 8), color).save(data, format="PNG")
    return data.getvalue()


def test_a_large_text_field_is_accepted():
    # An inpaint mask is a base64 text field; Werkzeug alone would refuse one over 500 kB.
    response = app.app.test_client().post("/api/rotate-input", data={"inpaint_mask_image": "A" * 700_000, "image": (BytesIO(_png("red")), "a.png")})
    assert response.status_code == 200


def test_failed_settings_change_reports_the_reason_and_what_was_applied(monkeypatch):
    live = {"sd_model_checkpoint": "old", "CLIP_stop_at_last_layers": 1, "sd_vae": "None"}

    def refuse(url, *, json, timeout):
        live["sd_model_checkpoint"] = json["sd_model_checkpoint"]  # applied before the bad option was reached
        return _Answer({"detail": "Setting CLIP_stop_at_last_layers failed; already applied: sd_model_checkpoint"}, 500)

    monkeypatch.setattr(app, "fetch_a1111_options", lambda **kwargs: dict(live))
    monkeypatch.setattr(app, "merged_settings_schema", lambda options: ([{"key": "sd_model_checkpoint"}], {}))
    monkeypatch.setattr(app.requests, "post", refuse)
    app.save_state({"parameters": {"Model": "old"}, "last_settings": {"model": "old"}})

    response = app.app.test_client().post("/api/a1111-settings", json={"changes": {"sd_model_checkpoint": "new", "CLIP_stop_at_last_layers": "x"}})
    body = response.get_json()
    assert response.status_code == 502 and body["ok"] is False
    assert "already applied: sd_model_checkpoint" in body["error"]
    assert body["changed"] == ["sd_model_checkpoint"] and body["failed"] == ["CLIP_stop_at_last_layers"]
    assert body["options"]["sd_model_checkpoint"] == "new" and body["schema"] and body["errors"] == {}
    # The checkpoint really changed in A1111, so the next run must not switch it back.
    state = app.load_state()
    assert state["parameters"]["Model"] == "new" and state["last_settings"]["model"] == "new"


def test_checkpoint_merge_is_a_long_job_other_runtime_requests_do_not_wait_for(monkeypatch):
    seen = {}

    def merge(payload):
        seen["activity"] = app.controller_activity_payload()
        with ThreadPoolExecutor(max_workers=1) as executor:
            seen["other"] = executor.submit(lambda: app.app.test_client().post("/api/lora-merge", json={})).result(timeout=10)
        return "merged"

    monkeypatch.setattr(app, "run_a1111_model_merge", merge)
    monkeypatch.setattr(app, "_parallel_fetch", lambda jobs: ({name: default for name, (_fetch, default) in jobs.items()}, {}))
    response = app.app.test_client().post("/api/model-merge", json={"primary_model_name": "A", "secondary_model_name": "B"})
    assert response.status_code == 200 and response.get_json()["ok"] is True
    assert "Checkpoint merge" in json.dumps(seen["activity"])
    assert seen["other"].status_code == 409 and "Checkpoint merge" in seen["other"].get_json()["error"]
    assert app._LONG_RUNTIME_JOB["label"] is None


def test_saving_a_chain_returns_only_the_result_and_lost_chains_are_recovered(monkeypatch):
    monkeypatch.setattr(app, "save_multi_sampler_custom", lambda **kwargs: {"name": kwargs["name"], "custom_samplers": []})
    response = app.app.test_client().post("/api/multi-sampler-save", json={"name": "Mine", "sampler_1": "Euler a", "sampler_2": "Restart", "switch_at": 8})
    assert response.status_code == 200 and "options" not in response.get_json()

    chain = "Euler a[Karras]@0-8 -> Restart[Automatic]@8-20"
    app.save_state({
        "parameters": {"Sampler": "Multi: Lost", "Sampler chain": chain},
        "last_generation": {"response_info_summary": {"infotext": f"x\nSteps: 20, Sampler: Multi: Known, Sampler chain: {chain}"}},
    })
    known = {"name": "Multi: Known", "samplers": ["the extension's own"]}
    merged = {item["name"]: item for item in app.multi_sampler_options({"ok": True, "custom_samplers": [known]})["custom_samplers"]}
    assert set(merged) == {"Multi: Known", "Multi: Lost"} and merged["Multi: Known"] is known
    lost = merged["Multi: Lost"]
    assert (lost["samplers"], lost["switch_ats"], lost["schedulers"]) == (["Euler a", "Restart"], [8], ["Karras", "Automatic"])


def test_an_older_upload_of_the_same_page_never_replaces_a_newer_one(monkeypatch):
    monkeypatch.setattr(app, "_INPUT_SELECTIONS", {})
    monkeypatch.setattr(app, "fetch_known_embedding_names", lambda: set())
    app.save_state({"parameters": {"Prompt": "x"}})
    client = app.app.test_client()

    def upload(color, selection):
        data = {"image": (BytesIO(_png(color)), "a.png"), **({"input_selection": selection} if selection else {})}
        return client.post("/api/preprocess-input", data=data)

    def staged():
        return app.latest_state_file("last_input_original").read_bytes()

    assert upload("red", "page-a:2").status_code == 200
    late = upload("blue", "page-a:1")
    assert late.status_code == 409 and late.get_json()["ok"] is False
    assert staged() == _png("red")
    assert upload("red", "page-a:2").status_code == 200  # the same selection again, with other settings
    assert upload("blue", "page-b:1").status_code == 200  # another page counts for itself
    assert upload("red", "page-a:1").status_code == 409  # and does not reset the first one
    assert upload("green", None).status_code == 200
    assert staged() == _png("green")
    assert upload("red", "page-a").status_code == 400


def test_a_run_keeps_the_newest_selected_input_staged_and_uses_its_own(monkeypatch):
    monkeypatch.setattr(app, "_INPUT_SELECTIONS", {})
    monkeypatch.setattr(app, "fetch_known_embedding_names", lambda: set())
    monkeypatch.setattr(app, "apply_generation_runtime", lambda *args: ({}, False))
    monkeypatch.setattr(app, "saved_result_format", lambda options=None: None)
    monkeypatch.setattr(app, "img2img_background_color", lambda: "#fff")
    used = []
    monkeypatch.setattr(app, "submit_generation", lambda kind, payload, *args, **kwargs: (used.append(payload["init_images"][0]) or {"images": payload["init_images"], "info": "{}"}, {}))
    app.save_state({"parameters": {"Prompt": "x", "Size-1": "8", "Size-2": "8"}})
    client = app.app.test_client()

    def send(path, color, number):
        return client.post(path, data={"image": (BytesIO(_png(color)), "a.png"), "input_selection": f"page:{number}"})

    def staged():
        return app.latest_state_file("last_input_original").read_bytes()

    assert send("/api/generate", "red", 2).status_code == 200
    assert send("/api/preprocess-input", "blue", 1).status_code == 409  # a warm-up that arrives after the run
    assert staged() == _png("red")
    # A run that waited for the runtime while the page chose another image.
    assert send("/api/preprocess-input", "green", 4).status_code == 200
    late = send("/api/generate", "blue", 3)
    assert late.status_code == 200 and late.get_json()["last_input_original_url"] is None
    assert staged() == _png("green")
    with Image.open(BytesIO(base64.b64decode(used[-1]))) as image:
        assert image.convert("RGB").getpixel((0, 0)) == (0, 0, 255)


def test_every_run_stores_the_other_workflows_settings(monkeypatch):
    monkeypatch.setattr(app, "fetch_known_embedding_names", lambda: set())
    app.save_state({"parameters": {"Prompt": "x"}, "last_settings": {"tiled": {"overlap": 48}, "upscale": {"tile": 512}, "seed": 1}})

    def run(settings=None, **own):
        form = {} if settings is None else {"workflow_settings_json": json.dumps(settings)}
        saved = app.save_last_settings(app.prepare_generation(form), **own)
        assert app.load_state()["last_settings"] == saved
        return {key: saved.get(key) for key in app.WORKFLOW_SETTINGS_KEYS}

    assert run() == {"multi_sampler": None, "upscale": {"tile": 512}, "tiled": {"overlap": 48}}
    assert run({"upscale": {"tile": 768}, "multi_sampler": {"samplers": ["A"]}}) == {"multi_sampler": {"samplers": ["A"]}, "upscale": {"tile": 768}, "tiled": {"overlap": 48}}
    assert run({"multi_sampler": {"samplers": ["A"]}}, multi_sampler={"samplers": ["B"]})["multi_sampler"] == {"samplers": ["B"]}


def test_loading_a_preset_or_png_keeps_what_it_does_not_mention(monkeypatch):
    stored = {"steps": 20, "controlnet_enabled": False, "upscale": {"tile": 512}, "tiled": {"overlap": 48}, "multi_sampler": {"samplers": ["A", "B"]}}
    infotext = {"Prompt": "cat", "Steps": "30", "Sampler": "Euler a", "Seed": "5"}
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: _Answer({"info": "cat", "parameters": dict(infotext)}))
    app.save_presets({
        "Plain": {"name": "Plain", "settings": {"prompt": "dog", "steps": 25, "sampler": "Euler a", "tiled": {"overlap": 64}}},
        "Chain": {"name": "Chain", "settings": {"prompt": "dog", "steps": 25, "sampler": "Multi: Mine"}},
    })
    client = app.app.test_client()

    def load(path, **request):
        app.save_state({"parameters": {"Prompt": "x"}, "last_settings": dict(stored)})
        response = client.post(path, **request)
        assert response.status_code == 200, response.get_json()
        saved = app.load_state()["last_settings"]
        return response.get_json()["settings_summary"], {key: saved.get(key) for key in app.WORKFLOW_SETTINGS_KEYS}

    others = {key: stored[key] for key in app.WORKFLOW_SETTINGS_KEYS}
    shown, saved = load("/api/load-settings-from-png", data={"image": (BytesIO(_png("red")), "a.png")})
    assert shown["steps"] == 30 and shown["controlnet_enabled"] is False
    assert saved == others and not set(app.WORKFLOW_SETTINGS_KEYS) & set(shown)  # the page keeps its own, maybe newer, fields
    shown, saved = load("/api/load-preset", json={"name": "Plain"})
    assert shown["tiled"] == {"overlap": 64} and "upscale" not in shown and shown["controlnet_enabled"] is True
    assert saved == {**others, "tiled": {"overlap": 64}}
    _shown, saved = load("/api/load-preset", json={"name": "Chain"})
    assert saved == {**others, "multi_sampler": None}  # the page loads that sampler's own chain


@pytest.mark.parametrize("raw", ["{", "[]", '{"seed": {}}', '{"tiled": [1]}', '{"tiled": {"overlap": NaN}}', '{"tiled": {"overlap": 1e999}}', "[" * 60_000, '{"tiled": {"x": "' + "a" * 70_000 + '"}}'])
def test_invalid_workflow_settings_are_refused_before_anything_changes(raw):
    before = {"parameters": {"Prompt": "x"}, "last_settings": {"tiled": {"overlap": 48}}}
    app.save_state(before)
    response = app.app.test_client().post("/api/txt2img", data={"workflow_settings_json": raw})
    assert response.status_code == 400 and response.get_json()["ok"] is False
    assert app.load_state() == before


def test_pollers_share_one_failed_progress_request(monkeypatch):
    monkeypatch.setattr(app, "_PROGRESS_CACHE", {"updated_at": 0.0, "data": None, "error": None})
    started, release, calls = threading.Event(), threading.Event(), []

    def down():
        calls.append(1)
        started.set()
        assert release.wait(5)
        raise requests.ConnectionError("A1111 is down")

    monkeypatch.setattr(app, "fetch_a1111_progress", down)

    def poll():
        response = app.app.test_client().get("/api/progress")
        return response.status_code, response.get_json()["error"]

    with ThreadPoolExecutor(max_workers=4) as executor:
        first = executor.submit(poll)
        assert started.wait(5)
        others = [executor.submit(poll) for _ in range(3)]
        while not all(other.running() for other in others):
            pass
        threading.Timer(0.2, release.set).start()
        results = [job.result(timeout=5) for job in (first, *others)]
    assert results == [(502, "A1111 is down")] * 4 and len(calls) == 1
    # The failure expires like a result does.
    app._PROGRESS_CACHE["updated_at"] -= app._PROGRESS_CACHE_TTL_SECONDS + 1
    monkeypatch.setattr(app, "fetch_a1111_progress", lambda: {"active": False, "progress": 0.0})
    assert app.app.test_client().get("/api/progress").get_json()["ok"] is True
