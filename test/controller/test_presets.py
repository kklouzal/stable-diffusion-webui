import json

import pytest

import app


def test_listing_corrupt_presets_holds_off_writers_until_quarantine_finishes(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    app.PRESETS_FILE.write_text("broken", encoding="utf-8")
    quarantining, resume = Event(), Event()
    quarantine = app._quarantine_corrupt_file

    def pause_before_move(path, exc):
        quarantining.set()
        assert resume.wait(5)
        quarantine(path, exc)

    monkeypatch.setattr(app, "_quarantine_corrupt_file", pause_before_move)
    with ThreadPoolExecutor(max_workers=1) as executor:
        reader = executor.submit(app.preset_choices)
        try:
            assert quarantining.wait(5)
            acquired = app._PRESETS_LOCK.acquire(blocking=False)
            if acquired:
                app._PRESETS_LOCK.release()
            assert not acquired, "a new presets file could be replaced by the stale quarantine operation"
        finally:
            resume.set()
        assert reader.result(timeout=5) == []
    app.save_presets({"new": {"settings": {}}})
    assert app.preset_choices()[0]["name"] == "new"


def test_delete_preset_removes_only_named_preset(monkeypatch, tmp_path):
    presets_file = tmp_path / "presets.json"
    monkeypatch.setattr(app, "PRESETS_FILE", presets_file)
    client = app.app.test_client()
    for name in ("alpha", "beta"):
        response = client.post("/api/save-preset", json={"name": name, "settings": {"steps": 20}})
        assert response.get_json()["ok"] is True

    response = client.post("/api/delete-preset", json={"name": " alpha "})

    data = response.get_json()
    assert response.status_code == 200
    assert data["ok"] is True
    assert data["name"] == "alpha"
    assert [item["name"] for item in data["presets"]] == ["beta"]
    assert set(json.loads(presets_file.read_text())) == {"beta"}


@pytest.mark.parametrize("body", ['["preset"]', "false", "null", "{invalid"])
def test_non_object_json_is_a_client_error(body):
    response = app.app.test_client().post("/api/delete-preset", data=body, content_type="application/json")
    assert response.status_code == 400
    assert response.get_json() == {"ok": False, "error": "Expected a JSON object"}


def test_omitted_json_body_still_uses_route_defaults():
    response = app.app.test_client().post("/api/delete-preset")
    assert response.status_code == 400
    assert response.get_json()["error"] == "Preset name is required"


def test_delete_preset_rejects_missing_and_unknown_names(monkeypatch, tmp_path):
    presets_file = tmp_path / "presets.json"
    monkeypatch.setattr(app, "PRESETS_FILE", presets_file)
    client = app.app.test_client()
    client.post("/api/save-preset", json={"name": "keep", "settings": {"steps": 20}})
    before = presets_file.read_bytes()

    missing = client.post("/api/delete-preset", json={"name": "  "})
    unknown = client.post("/api/delete-preset", json={"name": "nope"})

    assert missing.status_code == 400
    assert missing.get_json() == {"ok": False, "error": "Preset name is required"}
    assert unknown.status_code == 404
    assert unknown.get_json() == {"ok": False, "error": "Preset not found"}
    assert presets_file.read_bytes() == before


def test_every_route_rule_is_registered_once_on_a_route_handler():
    rules = [(rule.rule, tuple(sorted(rule.methods - {"HEAD", "OPTIONS"}))) for rule in app.app.url_map.iter_rules()]
    assert len(rules) == len(set(rules))
    for rule in app.app.url_map.iter_rules():
        if rule.endpoint != "static":
            assert rule.endpoint.startswith(("api_", "get_", "index")), rule.endpoint


def test_token_count_composes_selected_embeddings(monkeypatch):
    sent = []
    monkeypatch.setattr(app, "fetch_known_embedding_names", lambda: ["emb"])
    monkeypatch.setattr(app, "_openclaw_token_count", lambda text, steps: sent.append(text) or {"token_count": len(text), "max_length": 75})

    response = app.app.test_client().post("/api/token-count", json={"positive": "cat", "negative": "blurry", "steps": 20, "embeddings": [{"name": "emb", "side": "negative"}]})

    data = response.get_json()
    assert response.status_code == 200 and data["ok"] is True
    assert sorted(sent) == ["cat", "emb,blurry"]
    assert set(data) >= {"positive", "negative"}


def test_invalid_preset_values_are_rejected_before_state_changes(monkeypatch, tmp_path):
    presets_file = tmp_path / "presets.json"
    state_file = tmp_path / "state.json"
    monkeypatch.setattr(app, "PRESETS_FILE", presets_file)
    monkeypatch.setattr(app, "STATE_FILE", state_file)
    client = app.app.test_client()

    assert client.post("/api/save-preset", json={"name": "bad", "settings": {"seed": "abc"}}).status_code == 400
    presets_file.write_text(json.dumps({"old": {"name": "old", "settings": {"steps": "wide"}}}))
    assert client.post("/api/load-preset", json={"name": "old"}).status_code == 400
    assert not state_file.exists()

    saved = client.post("/api/save-preset", json={"name": "ok", "settings": {"steps": "30", "crop_center_x": None, "crop_center_y": 0, "cfg_scale": 1e9}})
    assert saved.status_code == 200
    stored = json.loads(presets_file.read_text())["ok"]["settings"]
    assert stored == {"steps": 30, "crop_center_y": 0.0, "cfg_scale": 100.0}


def test_preset_text_fields_and_retired_keys(monkeypatch, tmp_path):
    presets_file = tmp_path / "presets.json"
    monkeypatch.setattr(app, "PRESETS_FILE", presets_file)
    client = app.app.test_client()
    assert client.post("/api/save-preset", json={"name": "bad", "settings": {"prompt": ["a", "b"]}}).status_code == 400
    assert client.post("/api/save-preset", json={"name": "ok", "settings": {"prompt": "cat", "denoise_step_delta": "5", "agent_attention": {"enabled": True}}}).status_code == 200
    assert json.loads(presets_file.read_text())["ok"]["settings"] == {"prompt": "cat", "denoise_step_delta": 0.1}


def test_png_metadata_is_validated_before_use(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "PRESETS_FILE", tmp_path / "presets.json")
    monkeypatch.setattr(app, "fetch_known_embedding_names", lambda: [])
    monkeypatch.setattr(app, "current_performance_settings", lambda: app.normalize_performance_settings({}))
    infotext = {"Prompt": "cat", "Steps": "20", "CFG scale": "7"}

    class _Png:
        def raise_for_status(self):
            return None

        def json(self):
            return {"info": "cat", "parameters": dict(infotext)}

    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: _Png())
    monkeypatch.setattr(app, "verify_image_bytes", lambda raw: None)
    client = app.app.test_client()
    image = {"image": (app.BytesIO(b"png"), "x.png")}
    assert client.post("/api/png-info", data=dict(image), content_type="multipart/form-data").status_code == 200

    for bad in ({"Steps": "abc"}, {"CFG scale": "abc"}, {"Steps": "1e400"}):
        infotext.update(bad)
        for route, extra in (("/api/png-info", {}), ("/api/create-preset-from-png", {"name": "p"})):
            response = client.post(route, data={"image": (app.BytesIO(b"png"), "x.png"), **extra}, content_type="multipart/form-data")
            assert response.status_code == 400, (route, bad, response.get_json())
        infotext.update({"Steps": "20", "CFG scale": "7"})
    assert not (tmp_path / "presets.json").exists()


def test_checkpoint_applied_in_settings_tab_becomes_the_controller_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "STATE_FILE", tmp_path / "state.json")
    options = {"sd_model_checkpoint": "old.safetensors [1]", "sd_vae": "Automatic"}
    monkeypatch.setattr(app, "fetch_a1111_options", lambda: dict(options))
    monkeypatch.setattr(app, "set_a1111_options", lambda changes: options.update(changes))
    monkeypatch.setattr(app, "merged_settings_schema", lambda after: ({}, {}))
    response = app.app.test_client().post("/api/a1111-settings", json={"changes": {"sd_model_checkpoint": "new.safetensors [2]"}})
    assert response.get_json()["changed"] == ["sd_model_checkpoint"]
    state = app.load_state()
    assert state["parameters"]["Model"] == "new.safetensors [2]" and state["last_settings"]["model"] == "new.safetensors [2]"


def test_preset_without_clip_skip_uses_the_a1111_setting_not_the_previous_value():
    def override(summary):
        parameters = app.parameters_from_settings_summary(summary, {"Prompt": "x", "Clip skip": "2", "Sampler": "Euler"})
        payload = app.build_txt2img_payload(parameters, save_images=False, send_images=False)
        return app.summarize_parameters(parameters)["clip_skip"], payload["override_settings"].get("CLIP_stop_at_last_layers")

    assert override({"steps": 20}) == (None, None)
    assert override({"clip_skip": 3}) == (3, 3)


def test_older_single_daemon_infotext_means_an_active_daemon():
    old = {"mode": "both", "amount": "0.25", "st": "0.1", "ed": "0.9"}
    assert app.detail_daemon_from_parameters({"Detail Daemon": old})["enabled"] is True
    assert app.detail_daemon_from_parameters({"Detail Daemon": {**old, "active": False}})["enabled"] is False
    assert app.detail_daemon_from_parameters({})["enabled"] is False
