from pathlib import Path

import app


TEMPLATE = Path(__file__).resolve().parents[2] / "controller" / "templates" / "index.html"


def test_page_presets_persist_multi_sampler_chain():
    source = TEMPLATE.read_text(encoding="utf-8")

    assert "multi_sampler: currentMultiSamplerChain()" in source
    assert "applyMultiSamplerChain(summary.multi_sampler, { quiet: true });" in source
    assert "loadMultiSamplerPresetForEditing(summary.sampler, { quiet: true })" in source


def test_multi_sampler_preset_loading_uses_shared_chain_apply_helper():
    source = TEMPLATE.read_text(encoding="utf-8")

    assert "function applyMultiSamplerChain(chain = {}, { quiet = false } = {})" in source
    assert "function loadMultiSamplerPresetForEditing(name, { quiet = false } = {})" in source
    assert "applyMultiSamplerChain(preset, { quiet });" in source


def test_multi_sampler_preset_loading_accepts_stage_three_extension_keys():
    source = TEMPLATE.read_text(encoding="utf-8")

    assert "function arrayValue(value)" in source
    assert "chain.sampler_3" in source
    assert "chain.scheduler_3" in source
    assert "chain.switch_at_2" in source


def test_multi_sampler_backend_parses_three_stage_compat_payload():
    samplers, switch_ats, schedulers = app.normalize_multi_sampler_chain({
        "sampler_1": "Euler a",
        "sampler_2": "DPM++ 2M SDE",
        "sampler_3": "Restart",
        "switch_at": "8",
        "switch_at_2": "14",
        "scheduler_1": "Karras",
        "scheduler_2": "Exponential",
        "scheduler_3": "Align Your Steps",
    })

    assert samplers == ["Euler a", "DPM++ 2M SDE", "Restart"]
    assert switch_ats == [8, 14]
    assert schedulers == ["Karras", "Exponential", "Align Your Steps"]


def test_multi_sampler_save_payload_emits_stage_three_compat_fields():
    payload = app.multi_sampler_compat_payload(
        ["Euler a", "DPM++ 2M SDE", "Restart"],
        [8, 14],
        ["Karras", "Exponential", "Align Your Steps"],
    )

    assert payload["sampler_3"] == "Restart"
    assert payload["scheduler_3"] == "Align Your Steps"
    assert payload["switch_at_2"] == 14


def test_multi_sampler_fixed_lora_mode_uses_effective_payload_loras(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(app, "STATE_DIR", tmp_path)
    monkeypatch.setattr(app, "LAST_RESULT_FILE", tmp_path / "last_result.png")
    monkeypatch.setattr(app, "load_state", lambda: {
        "parameters": {
            "Prompt": "base",
            "Negative prompt": "",
            "Steps": "12",
            "Sampler": "Euler a",
            "Schedule type": "Automatic",
            "CFG scale": "7",
            "Denoising strength": "0.6",
            "Size-1": "64",
            "Size-2": "64",
            "Seed": "123",
        },
        "last_settings": {},
    })
    monkeypatch.setattr(app, "save_state", lambda state: captured.setdefault("state", state))
    monkeypatch.setattr(app, "save_last_settings", lambda prepared, **kwargs: captured.setdefault("saved", prepared.effective))
    monkeypatch.setattr(app, "fetch_known_embedding_names", lambda: set())
    monkeypatch.setattr(app, "request_image_bytes", lambda *args, **kwargs: (b"input", "input.png"))
    monkeypatch.setattr(app, "preprocess_upload_image_cached", lambda raw, params: (raw, ".png", False, "test"))
    monkeypatch.setattr(app, "prepare_multi_sampler_preview", lambda **kwargs: {"snapshot_dir": str(tmp_path / "snapshots")})
    monkeypatch.setattr(app, "apply_runtime_performance_settings", lambda performance: {"ok": True})
    monkeypatch.setattr(app, "should_send_model_override", lambda parameters, options=None: False)
    monkeypatch.setattr(app, "set_sdpa_backend", lambda backend: {"ok": True})
    monkeypatch.setattr(app, "parse_a1111_info", lambda info: {"seed": 123})
    monkeypatch.setattr(app, "trusted_output_path", lambda path: None)
    monkeypatch.setattr(app, "ensure_loras_have_valid_fixes", lambda loras: (
        [{"name": "alpha_FIX", "te": loras[0]["te"], "unet": loras[0]["unet"]}],
        [{"name": "alpha", "fixed_name": "alpha_FIX", "status": "reused"}],
    ))

    def fake_run_a1111_generation(kind, payload, **kwargs):
        captured["payload"] = payload
        return {"images": ["dGVzdA=="], "info": "{}"}

    monkeypatch.setattr(app, "run_a1111_generation", fake_run_a1111_generation)

    response = app.app.test_client().post("/api/generate-multi-sampler", data={
        "prompt": "base",
        "loras_json": '[{"name":"alpha","te":0.4,"unet":0.9}]',
        "lora_fix_mode": "fixed",
        "sampler_1": "Euler a",
        "sampler_2": "DPM++ 2M SDE",
        "switch_at": "6",
        "scheduler_1": "Automatic",
        "scheduler_2": "Automatic",
    })

    assert response.status_code == 200
    assert response.get_json()["ok"] is True
    payload_loras = app.parse_lora_tags(captured["payload"]["prompt"])[1]
    assert payload_loras == [{"name": "alpha_FIX", "te": 0.4, "unet": 0.9}]
    assert captured["state"]["last_generation"]["request_payload_summary"]["lora_count"] == 1
    # The persisted baseline keeps the user's LoRA; only the payload uses the _FIX copy.
    assert app.parse_lora_tags(captured["saved"]["Prompt"])[1] == [{"name": "alpha", "te": 0.4, "unet": 0.9}]
