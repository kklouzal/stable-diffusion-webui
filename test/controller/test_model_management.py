import pytest

import app


def test_managed_model_delete_is_constrained(monkeypatch, tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    target = root / "keep" / "alpha.safetensors"
    target.parent.mkdir()
    target.write_bytes(b"model")
    outsider = tmp_path / "outside.safetensors"
    outsider.write_bytes(b"outside")
    monkeypatch.setattr(app, "MODEL_MANAGEMENT_DIRS", {"checkpoint": root})

    listed = app.list_managed_model_files()
    assert len(listed) == 1
    assert listed[0]["kind"] == "checkpoint"
    assert listed[0]["relative_path"] == "keep/alpha.safetensors"
    assert listed[0]["name"] == "alpha.safetensors"
    assert listed[0]["size_bytes"] == 5

    deleted = app.delete_managed_model_file("checkpoint", "keep/alpha.safetensors")
    assert deleted["relative_path"] == "keep/alpha.safetensors"
    assert not target.exists()
    assert outsider.exists()

    with pytest.raises(ValueError):
        app.safe_model_management_file("checkpoint", "../outside.safetensors")
    with pytest.raises(ValueError):
        app.safe_model_management_file("checkpoint", str(outsider))
    with pytest.raises(ValueError):
        app.safe_model_management_file("checkpoint", "not-a-model.txt")
    with pytest.raises(ValueError):
        app.safe_model_management_file("unknown", "alpha.safetensors")


def test_managed_model_delete_rejects_symlinks(monkeypatch, tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    target = root / "real.safetensors"
    target.write_bytes(b"model")
    link = root / "link.safetensors"
    link.symlink_to(target)
    monkeypatch.setattr(app, "MODEL_MANAGEMENT_DIRS", {"checkpoint": root})

    listed = app.list_managed_model_files()
    assert [item["relative_path"] for item in listed] == ["real.safetensors"]

    with pytest.raises(ValueError):
        app.delete_managed_model_file("checkpoint", "link.safetensors")
    assert link.is_symlink()
    assert target.exists()

def test_model_converter_payload_coerces_string_booleans_and_validates_enums():
    payload = app.normalize_model_converter_payload({
        "mode": "checkpoint",
        "model": "Alpha.safetensors",
        "formats": ["safetensors"],
        "precision": "fp16",
        "lora_precision": "bf16",
        "pruning": "disabled",
        "fix_clip": "false",
        "force_position_id": "false",
        "delete_known_junk_data": "true",
    })

    assert payload["fix_clip"] is False
    assert payload["force_position_id"] is False
    assert payload["delete_known_junk_data"] is True
    for invalid in (
        {"mode": "bad", "model": "Alpha.safetensors", "formats": ["safetensors"]},
        {"mode": "checkpoint", "formats": ["safetensors"]},
        {"mode": "checkpoint", "model": "Alpha.safetensors", "unet": "shred"},
    ):
        with pytest.raises(ValueError):
            app.normalize_model_converter_payload(invalid)


def test_model_merge_payload_coerces_string_booleans(monkeypatch):
    captured = {}
    monkeypatch.setattr(app, "fetch_model_choices", lambda: ["A", "B"])
    monkeypatch.setattr(app, "fetch_vae_choices", lambda: ["None"])

    class Response:
        def raise_for_status(self):
            return None
        def json(self):
            return {"ok": True, "message": "merged"}

    def fake_post(url, *, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(app.requests, "post", fake_post)
    result = app.run_a1111_model_merge({
        "primary_model_name": "A",
        "secondary_model_name": "B",
        "interp_method": "Weighted sum",
        "save_as_half": "false",
        "save_metadata": "false",
        "add_merge_recipe": "false",
        "copy_metadata_fields": "true",
    })

    assert result == "merged"
    assert captured["json"]["save_as_half"] is False
    assert captured["json"]["save_metadata"] is False
    assert captured["json"]["add_merge_recipe"] is False
    assert captured["json"]["copy_metadata_fields"] is True

