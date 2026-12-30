from pathlib import Path

import numpy as np
import pytest

import app


class _OkResponse:
    def raise_for_status(self):
        return None


def _write_tensor_file(path, values, *, key="lora_unet_x.lora_down.weight"):
    """A minimal valid safetensors file whose bytes depend on ``values``."""
    array = np.asarray(values, dtype=np.float32)
    app.write_safetensors(path, {key: ({"dtype": "F32", "shape": list(array.shape)}, app._encode_tensor(array, "F32"))}, {"modelspec.title": path.stem})


def test_lora_normalization_converter_payload_policy():
    payload = app.converter_payload_for_lora("alpha", "alpha_FIX.__openclaw_tmp-123")

    # Exactly the fields the converter's LoRA mode reads.
    assert payload == {
        "mode": "lora",
        "lora_precision": "bf16",
        "delete_known_junk_data": True,
        "lora": "alpha",
        "custom_name": "alpha_FIX.__openclaw_tmp-123",
    }


def test_lora_index_entry_invalidates_previous_options_version(monkeypatch, tmp_path):
    source = tmp_path / "alpha.safetensors"
    fixed = tmp_path / "alpha_FIX.safetensors"
    source.write_bytes(b"source")
    fixed.write_bytes(b"fixed")
    fixed_hash = app.lora_file_digest(fixed)
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": fixed_hash, "tensor_count": 2, **app.lora_stat(path)})

    valid, reason = app.lora_index_entry_valid({
        "status": "valid",
        "options_version": "2026-06-22.1",
        "source_path": str(source),
        "output_path": str(fixed),
        "source_sha256": app.lora_file_digest(source),
        "output_sha256": fixed_hash,
        "source_size": source.stat().st_size,
        "source_mtime": source.stat().st_mtime,
    }, source)

    assert valid is False
    assert reason == "converter options changed"


def test_lora_fix_name_preserves_order_and_strengths_in_tags():
    loras = [{"name": "style/foo", "te": 0.7, "unet": 0.35}, {"name": "bar", "te": 1.2, "unet": 1.1}]
    fixed = [{"name": app.lora_fix_name(item["name"]), "te": item["te"], "unet": item["unet"]} for item in loras]

    assert [item["name"] for item in fixed] == ["style/foo_FIX", "bar_FIX"]
    assert app.lora_tags(fixed) == "<lora:style/foo_FIX:0.7:0.35> <lora:bar_FIX:1.2:1.1>"


def test_normalization_plan_marks_reuse_and_stale(monkeypatch, tmp_path):
    source = tmp_path / "alpha.safetensors"
    fixed = tmp_path / "alpha_FIX.safetensors"
    source.write_bytes(b"source")
    fixed.write_bytes(b"fixed")
    fixed_hash = app.lora_file_digest(fixed)
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": fixed_hash, "tensor_count": 2, **app.lora_stat(path)})
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {"alpha": {
        "status": "valid",
        "options_version": app.LORA_NORMALIZATION_OPTIONS_VERSION,
        "source_path": str(source),
        "output_path": str(fixed),
        "source_sha256": app.lora_file_digest(source),
        "output_sha256": fixed_hash,
        "source_size": source.stat().st_size,
        "source_mtime": source.stat().st_mtime,
    }}})

    monkeypatch.setattr(app, "fetch_lora_index", lambda: [{"name": "alpha", "path": str(source)}, {"name": "alpha_FIX", "path": str(fixed)}])
    plan = app.lora_normalization_plan([{"name": "alpha", "te": 1, "unet": 1}])

    assert plan["loras"][0]["status"] == "reuse"
    assert plan["loras"][0]["fixed_name"] == "alpha_FIX"


def test_apply_lora_fix_mode_updates_prompt_payload(monkeypatch, tmp_path):
    calls = []

    def fake_ensure(loras):
        calls.append(loras)
        return [{"name": "alpha_FIX", "te": 0.4, "unet": 0.9}], [{"name": "alpha", "status": "converted"}]

    monkeypatch.setattr(app, "ensure_loras_have_valid_fixes", fake_ensure)
    params = {"Prompt": "<lora:alpha:0.4:0.9> subject"}

    effective, warnings = app.apply_lora_fix_mode_to_parameters(params, [{"name": "alpha", "te": 0.4, "unet": 0.9}], {"lora_fix_mode": "fixed"})

    assert effective == [{"name": "alpha_FIX", "te": 0.4, "unet": 0.9}]
    assert warnings == [{"name": "alpha", "status": "converted"}]
    assert calls == [[{"name": "alpha", "te": 0.4, "unet": 0.9}]]
    assert params["Prompt"].startswith("<lora:alpha_FIX:0.4:0.9>")
    assert app.parse_lora_tags(params["Prompt"])[1] == effective


def test_apply_lora_fix_mode_originals_does_not_convert(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "ensure_loras_have_valid_fixes", lambda loras: calls.append(loras))
    params = {"Prompt": "<lora:alpha:0.4:0.9> subject"}

    effective, warnings = app.apply_lora_fix_mode_to_parameters(params, [{"name": "alpha", "te": 0.4, "unet": 0.9}], {"lora_fix_mode": "originals"})

    assert effective == [{"name": "alpha", "te": 0.4, "unet": 0.9}]
    assert warnings == []
    assert calls == []
    assert params["Prompt"].startswith("<lora:alpha:0.4:0.9>")


def test_ensure_loras_have_valid_fixes_converts_missing_and_preserves_order(monkeypatch):
    calls = []
    refreshed = []

    def fake_normalize(item, available, index, dry_run=False, **kwargs):
        calls.append((item["name"], dry_run))
        return {"name": item["name"], "fixed_name": f"{item['name']}_FIX", "status": "converted"}

    def choices(_choices=None):
        names = ["alpha", "beta", *(["alpha_FIX", "beta_FIX"] if refreshed else [])]
        return {name: {"name": name, "path": f"/loras/{name}.safetensors"} for name in names}

    monkeypatch.setattr(app, "lora_choice_map", choices)
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})
    monkeypatch.setattr(app, "normalize_one_lora_artifact", fake_normalize)
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: refreshed.append(args) or _OkResponse())

    swapped, results = app.ensure_loras_have_valid_fixes([
        {"name": "alpha", "te": 0.8, "unet": 0.6},
        {"name": "beta", "te": -0.2, "unet": 1.1},
    ])

    assert calls == [("alpha", False), ("beta", False)]
    assert swapped == [{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}, {"name": "beta_FIX", "te": -0.2, "unet": 1.1}]
    assert [row["status"] for row in results] == ["converted", "converted"]
    assert len(refreshed) == 1


def test_ensure_loras_have_valid_fixes_reuses_valid_without_refresh(monkeypatch):
    refresh_calls = []

    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {"alpha": {"name": "alpha"}, "alpha_FIX": {"name": "alpha_FIX"}})
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})
    monkeypatch.setattr(app, "normalize_one_lora_artifact", lambda item, available, index, **kwargs: {"name": item["name"], "fixed_name": "alpha_FIX", "status": "reused"})
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: refresh_calls.append(args) or _OkResponse())

    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "alpha", "te": 0.8, "unet": 0.6}])

    assert swapped == [{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}]
    assert results == [{"name": "alpha", "fixed_name": "alpha_FIX", "status": "reused"}]
    assert refresh_calls == []


def test_reused_fix_missing_from_a1111_list_refreshes_once(monkeypatch):
    refresh_calls = []
    listed = {"alpha": {"name": "alpha", "path": "/loras/alpha.safetensors"}}

    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: dict(listed))
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})
    monkeypatch.setattr(app, "normalize_one_lora_artifact", lambda item, available, index, **kwargs: {"name": item["name"], "fixed_name": "alpha_FIX", "status": "reused"})

    def refresh(*args, **kwargs):
        refresh_calls.append(args)
        listed["alpha_FIX"] = {"name": "alpha_FIX", "path": "/loras/alpha_FIX.safetensors"}
        return _OkResponse()

    monkeypatch.setattr(app.requests, "post", refresh)
    swapped, _ = app.ensure_loras_have_valid_fixes([{"name": "alpha", "te": 1, "unet": 1}])
    assert swapped == [{"name": "alpha_FIX", "te": 1.0, "unet": 1.0}]
    assert len(refresh_calls) == 1

    listed.pop("alpha_FIX")
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: _OkResponse())
    try:
        app.ensure_loras_have_valid_fixes([{"name": "alpha", "te": 1, "unet": 1}])
    except RuntimeError as exc:
        assert "alpha_FIX" in str(exc)
    else:
        raise AssertionError("a _FIX A1111 still doesn't list must block generation")


def test_alias_of_standalone_fix_is_reused_not_reconverted(monkeypatch, tmp_path):
    # The converter keeps ss_output_name, so once alpha.safetensors is gone A1111 aliases alpha_FIX as "alpha".
    fixed = tmp_path / "alpha_FIX.safetensors"
    fixed.write_bytes(b"fixed")
    available = app.lora_choice_map([{"name": "alpha_FIX", "alias": "alpha", "path": str(fixed)}])
    resolved = app.resolve_lora_normalization_source({"name": "alpha", "te": 1, "unet": 1}, available)
    assert (resolved["source_name"], resolved["fixed_name"], resolved["already_fixed"], resolved["standalone_fix"]) == ("alpha_FIX", "alpha_FIX", False, True)

    conversion_calls = []
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: available)
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})
    monkeypatch.setattr(app, "convert_lora_via_a1111", lambda *args: conversion_calls.append(args))
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": "x", "tensor_count": 2, **app.lora_stat(path)})
    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "alpha", "te": 0.5, "unet": 0.5}])
    assert swapped == [{"name": "alpha_FIX", "te": 0.5, "unet": 0.5}]
    assert results[0]["status"] == "reused" and conversion_calls == []


def test_generation_fix_mode_converts_once_then_reuses_index(monkeypatch, tmp_path):
    source = tmp_path / "alpha.safetensors"
    source.write_bytes(b"source-v1")
    index_file = tmp_path / "index.json"
    conversion_calls = []
    refresh_calls = []

    def choices(_choices=None):
        out = {"alpha": {"name": "alpha", "path": str(source)}}
        fixed = tmp_path / "alpha_FIX.safetensors"
        if fixed.exists():
            out["alpha_FIX"] = {"name": "alpha_FIX", "path": str(fixed)}
        return out

    def fake_convert(source_name, temp_name):
        conversion_calls.append((source_name, temp_name))
        temp = tmp_path / f"{Path(temp_name).name}.safetensors"
        temp.write_bytes(b"fixed-v1")
        return str(temp)

    monkeypatch.setattr(app, "LORA_NORMALIZATION_INDEX_FILE", index_file)
    monkeypatch.setattr(app, "lora_choice_map", choices)
    monkeypatch.setattr(app, "convert_lora_via_a1111", fake_convert)
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": app.lora_file_digest(path), "tensor_count": 2, **app.lora_stat(path)})
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: refresh_calls.append(args) or _OkResponse())

    first_swapped, first_results = app.ensure_loras_have_valid_fixes([{"name": "alpha", "te": 0.8, "unet": 0.6}])
    second_swapped, second_results = app.ensure_loras_have_valid_fixes([{"name": "alpha", "te": 0.8, "unet": 0.6}])

    assert first_swapped == [{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}]
    assert [row["status"] for row in first_results] == ["converted"]
    assert second_swapped == [{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}]
    assert [row["status"] for row in second_results] == ["reused"]
    assert len(conversion_calls) == 1
    assert len(refresh_calls) == 1


def test_generation_fix_mode_reuses_active_fixed_lora_without_fix_fix(monkeypatch, tmp_path):
    fixed = tmp_path / "alpha_FIX.safetensors"
    fixed.write_bytes(b"fixed")
    conversion_calls = []

    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {"alpha_FIX": {"name": "alpha_FIX", "path": str(fixed)}})
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})
    monkeypatch.setattr(app, "convert_lora_via_a1111", lambda source_name, temp_name: conversion_calls.append((source_name, temp_name)) or str(fixed))
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": app.lora_file_digest(path), "tensor_count": 2, **app.lora_stat(path)})

    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}])

    assert swapped == [{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}]
    assert results[0]["status"] == "reused"
    assert results[0]["reason"] == "already-fixed"
    assert conversion_calls == []


def test_generation_fix_mode_reconverts_stale_source(monkeypatch, tmp_path):
    source = tmp_path / "alpha.safetensors"
    source.write_bytes(b"source-v1")
    index_file = tmp_path / "index.json"
    conversion_calls = []

    def choices(_choices=None):
        out = {"alpha": {"name": "alpha", "path": str(source)}}
        fixed = tmp_path / "alpha_FIX.safetensors"
        if fixed.exists():
            out["alpha_FIX"] = {"name": "alpha_FIX", "path": str(fixed)}
        return out

    def fake_convert(source_name, temp_name):
        conversion_calls.append((source_name, temp_name))
        temp = tmp_path / f"{Path(temp_name).name}.safetensors"
        temp.write_bytes(f"fixed-{len(conversion_calls)}".encode())
        return str(temp)

    monkeypatch.setattr(app, "LORA_NORMALIZATION_INDEX_FILE", index_file)
    monkeypatch.setattr(app, "lora_choice_map", choices)
    monkeypatch.setattr(app, "convert_lora_via_a1111", fake_convert)
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": app.lora_file_digest(path), "tensor_count": 2, **app.lora_stat(path)})
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: _OkResponse())

    app.ensure_loras_have_valid_fixes([{"name": "alpha", "te": 1, "unet": 1}])
    source.write_bytes(b"source-v2-longer")
    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "alpha", "te": 1, "unet": 1}])

    assert swapped == [{"name": "alpha_FIX", "te": 1.0, "unet": 1.0}]
    assert results[0]["status"] == "converted"
    assert len(conversion_calls) == 2



def test_generation_fix_mode_reconverts_active_fixed_lora_from_original(monkeypatch, tmp_path):
    source = tmp_path / "alpha.safetensors"
    fixed = tmp_path / "alpha_FIX.safetensors"
    source.write_bytes(b"source-v1")
    fixed.write_bytes(b"old-policy-fixed")
    index_file = tmp_path / "index.json"
    conversion_calls = []

    def fake_convert(source_name, temp_name):
        conversion_calls.append((source_name, temp_name))
        temp = tmp_path / f"{Path(temp_name).name}.safetensors"
        temp.write_bytes(b"new-policy-fixed")
        return str(temp)

    monkeypatch.setattr(app, "LORA_NORMALIZATION_INDEX_FILE", index_file)
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {
        "alpha": {"name": "alpha", "path": str(source)},
        "alpha_FIX": {"name": "alpha_FIX", "path": str(fixed)},
    })
    monkeypatch.setattr(app, "convert_lora_via_a1111", fake_convert)
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": app.lora_file_digest(path), "tensor_count": 2, **app.lora_stat(path)})
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: _OkResponse())

    index_file.write_text(app.json.dumps({"entries": {"alpha": {
        "status": "valid",
        "options_version": "2026-06-22.1",
        "source_path": str(source),
        "output_path": str(fixed),
        "source_sha256": app.lora_file_digest(source),
        "output_sha256": app.lora_file_digest(fixed),
        "source_size": source.stat().st_size,
        "source_mtime": source.stat().st_mtime,
    }}}))

    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}])

    assert swapped == [{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}]
    assert results[0]["status"] == "converted"
    assert results[0]["entry"]["source_name"] == "alpha"
    assert results[0]["entry"]["output_name"] == "alpha_FIX"
    assert conversion_calls == [(str(source), conversion_calls[0][1])]  # the converter gets A1111's path
    assert "_FIX_FIX" not in conversion_calls[0][1]
    assert fixed.read_bytes() == b"new-policy-fixed"


def test_generation_fix_mode_reuses_current_active_fixed_lora_via_original_index(monkeypatch, tmp_path):
    source = tmp_path / "alpha.safetensors"
    fixed = tmp_path / "alpha_FIX.safetensors"
    source.write_bytes(b"source-v1")
    fixed.write_bytes(b"fixed-current")
    index_file = tmp_path / "index.json"
    conversion_calls = []
    fixed_hash = app.lora_file_digest(fixed)

    monkeypatch.setattr(app, "LORA_NORMALIZATION_INDEX_FILE", index_file)
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {
        "alpha": {"name": "alpha", "path": str(source)},
        "alpha_FIX": {"name": "alpha_FIX", "path": str(fixed)},
    })
    monkeypatch.setattr(app, "convert_lora_via_a1111", lambda source_name, temp_name: conversion_calls.append((source_name, temp_name)) or str(fixed))
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": app.lora_file_digest(path), "tensor_count": 2, **app.lora_stat(path)})
    index_file.write_text(app.json.dumps({"entries": {"alpha": {
        "status": "valid",
        "options_version": app.LORA_NORMALIZATION_OPTIONS_VERSION,
        "source_path": str(source),
        "output_path": str(fixed),
        "source_sha256": app.lora_file_digest(source),
        "output_sha256": fixed_hash,
        "source_size": source.stat().st_size,
        "source_mtime": source.stat().st_mtime,
        "output_size": fixed.stat().st_size,
        "output_mtime": fixed.stat().st_mtime,
    }}}))

    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}])

    assert swapped == [{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}]
    assert results[0]["status"] == "reused"
    assert results[0]["source_name"] == "alpha"
    assert conversion_calls == []


def test_generation_fix_mode_fast_reuse_avoids_hot_path_file_hashes(monkeypatch, tmp_path):
    source = tmp_path / "alpha.safetensors"
    fixed = tmp_path / "alpha_FIX.safetensors"
    _write_tensor_file(source, [1.0, 2.0])
    _write_tensor_file(fixed, [3.0, 4.0])
    index_file = tmp_path / "index.json"
    source_hash = app.lora_file_digest(source)
    fixed_hash = app.lora_file_digest(fixed)
    digest_calls = []

    monkeypatch.setattr(app, "LORA_NORMALIZATION_INDEX_FILE", index_file)
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {
        "alpha": {"name": "alpha", "path": str(source)},
        "alpha_FIX": {"name": "alpha_FIX", "path": str(fixed)},
    })
    monkeypatch.setattr(app, "lora_file_digest", lambda path: digest_calls.append(str(path)) or "unexpected")
    index_file.write_text(app.json.dumps({"entries": {"alpha": {
        "status": "valid",
        "options_version": app.LORA_NORMALIZATION_OPTIONS_VERSION,
        "source_name": "alpha",
        "source_path": str(source),
        "output_path": str(fixed),
        "source_sha256": source_hash,
        "output_sha256": fixed_hash,
        "source_size": source.stat().st_size,
        "source_mtime": source.stat().st_mtime,
        "output_size": fixed.stat().st_size,
        "output_mtime": fixed.stat().st_mtime,
    }}}))

    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}])

    assert swapped == [{"name": "alpha_FIX", "te": 0.8, "unet": 0.6}]
    assert results[0]["status"] == "reused"
    assert digest_calls == []


def test_normalization_plan_for_active_fixed_lora_never_outputs_fix_fix(monkeypatch, tmp_path):
    source = tmp_path / "alpha.safetensors"
    fixed = tmp_path / "alpha_FIX.safetensors"
    source.write_bytes(b"source-v1")
    fixed.write_bytes(b"fixed-current")
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": app.lora_file_digest(path), "tensor_count": 2, **app.lora_stat(path)})
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})

    monkeypatch.setattr(app, "fetch_lora_index", lambda: [{"name": "alpha", "path": str(source)}, {"name": "alpha_FIX", "path": str(fixed)}])
    plan = app.lora_normalization_plan([{"name": "alpha_FIX", "te": 1, "unet": 1}])

    row = plan["loras"][0]
    assert row["fixed_name"] == "alpha_FIX"
    assert row["source_name"] == "alpha"
    assert row["output_path"].endswith("alpha_FIX.safetensors")
    assert "_FIX_FIX" not in row["output_path"]

def test_ensure_loras_have_valid_fixes_failure_blocks_generation(monkeypatch):
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {"alpha": {"name": "alpha", "path": "/loras/alpha.safetensors"}})
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})
    monkeypatch.setattr(app, "normalize_one_lora_artifact", lambda item, available, index, **kwargs: {"name": item["name"], "status": "failed", "error": "converter exploded"})

    try:
        app.ensure_loras_have_valid_fixes([{"name": "alpha", "te": 0.8, "unet": 0.6}])
    except RuntimeError as exc:
        assert "converter exploded" in str(exc)
    else:
        raise AssertionError("expected conversion failure to block generation")


def test_controller_lora_fix_mode_defaults_fixed_and_persists(monkeypatch, tmp_path):
    state_file = tmp_path / "state.json"
    monkeypatch.setattr(app, "STATE_FILE", state_file)

    assert app.controller_settings()["lora_fix_mode"] == "fixed"
    assert app.persist_lora_fix_mode("originals") == {"lora_fix_mode": "originals"}
    assert app.controller_settings()["lora_fix_mode"] == "originals"
    assert app.persist_lora_fix_mode("fixed") == {"lora_fix_mode": "fixed"}
    assert app.controller_settings()["lora_fix_mode"] == "fixed"


def test_lora_fix_mode_from_form_preserves_checked_unchecked_semantics():
    assert app.lora_fix_mode_from_form({"lora_fix_mode": "fixed"}) == "fixed"
    assert app.lora_fix_mode_from_form({"lora_fix_mode": "originals"}) == "originals"


def test_fetch_model_info_matches_primary_model(monkeypatch):
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return [{"title": "Alpha.safetensors [abc123]", "model_name": "Alpha", "hash": "abc123", "sha256": "sha", "filename": "/models/Alpha.safetensors", "config": "cfg"}]

    monkeypatch.setattr(app.requests, "get", lambda *args, **kwargs: Response())

    info = app.fetch_model_info("Alpha.safetensors [abc123]")

    assert info["model_name"] == "Alpha"
    assert info["sha256"] == "sha"


def _write_lora(path, modules, *, dtype="F32", metadata=None):
    """modules: {prefix: (up, down, alpha_or_None)} as float arrays."""
    tensors = {}
    for prefix, (up, down, alpha) in modules.items():
        tensors[f"{prefix}.lora_up.weight"] = ({"dtype": dtype, "shape": list(up.shape)}, app._encode_tensor(up, dtype))
        tensors[f"{prefix}.lora_down.weight"] = ({"dtype": dtype, "shape": list(down.shape)}, app._encode_tensor(down, dtype))
        if alpha is not None:
            tensors[f"{prefix}.alpha"] = ({"dtype": "F32", "shape": []}, app._encode_tensor(np.float32(alpha), "F32"))
    app.write_safetensors(path, tensors, metadata or {"modelspec.title": path.stem})


def _delta_weights(path):
    """What A1111 adds to each module's weight at multiplier 1: up @ down * alpha / rank."""
    header, header_bytes = app.read_safetensors_header(path)
    data_start = 8 + len(header_bytes)
    specs = app.safetensors_tensor_entries(header)
    deltas = {}
    with path.open("rb") as fh:
        for key in specs:
            if not key.endswith(".lora_up.weight"):
                continue
            prefix = key[: -len(".lora_up.weight")]
            up = app._load_tensor_f32(fh, data_start, specs[key])
            down = app._load_tensor_f32(fh, data_start, specs[f"{prefix}.lora_down.weight"])
            alpha_spec = specs.get(f"{prefix}.alpha")
            alpha = float(app._load_tensor_f32(fh, data_start, alpha_spec).reshape(-1)[0]) if alpha_spec else float(down.shape[0])
            deltas[prefix] = up.reshape(up.shape[0], -1) @ down.reshape(down.shape[0], -1) * (alpha / down.shape[0])
    return deltas


def _merge_fixture(monkeypatch, tmp_path, modules_a, modules_b, *, dtypes=("F32", "F32"), **payload):
    source_a = tmp_path / "alpha.safetensors"
    source_b = tmp_path / "beta.safetensors"
    _write_lora(source_a, modules_a, dtype=dtypes[0], metadata={"ss_output_name": "alpha", "sshs_model_hash": "aaa", "modelspec.title": "alpha", "ss_network_dim": "2"})
    _write_lora(source_b, modules_b, dtype=dtypes[1])
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {
        "alpha": {"name": "alpha", "path": str(source_a)},
        "alpha-alias": {"name": "alpha", "path": str(source_a)},
        "beta": {"name": "beta", "path": str(source_b)},
    })
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: _OkResponse())
    return source_a, source_b, app.merge_lora_safetensors({"source_a": "alpha", "source_b": "beta", "custom_name": "alpha_beta", **payload})


def test_lora_merge_is_an_exact_weighted_sum_of_weight_deltas(monkeypatch, tmp_path):
    rng = np.random.default_rng(7)
    modules_a = {
        "lora_unet_attn": (rng.normal(size=(5, 2)), rng.normal(size=(2, 3)), 1.0),
        "lora_unet_conv": (rng.normal(size=(4, 2, 1, 1)), rng.normal(size=(2, 3, 3, 3)), 2.0),
        "lora_te_only_a": (rng.normal(size=(3, 2)), rng.normal(size=(2, 3)), None),
    }
    modules_b = {
        "lora_unet_attn": (rng.normal(size=(5, 4)), rng.normal(size=(4, 3)), 8.0),
        "lora_unet_conv": (rng.normal(size=(4, 4, 1, 1)), rng.normal(size=(4, 3, 3, 3)), 4.0),
    }
    source_a, source_b, result = _merge_fixture(monkeypatch, tmp_path, modules_a, modules_b, ratio=0.3)
    output = tmp_path / "alpha_beta.safetensors"
    merged = _delta_weights(output)
    delta_a, delta_b = _delta_weights(source_a), _delta_weights(source_b)

    for prefix in ("lora_unet_attn", "lora_unet_conv"):
        np.testing.assert_allclose(merged[prefix], 0.7 * delta_a[prefix] + 0.3 * delta_b[prefix], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(merged["lora_te_only_a"], 0.7 * delta_a["lora_te_only_a"], rtol=1e-5, atol=1e-6)
    assert result["output_name"] == "alpha_beta"
    assert result["ranks"] == [2, 6]

    metadata = app.read_safetensors_header(output)[0]["__metadata__"]
    assert metadata["openclaw.merge.type"] == "lora-weighted-sum"
    assert metadata["ss_output_name"] == "alpha_beta"
    assert metadata["modelspec.title"] == "alpha_beta"
    assert "sshs_model_hash" not in metadata
    assert "ss_network_dim" not in metadata  # ranks differ between modules


@pytest.mark.parametrize(("dtypes", "expected"), [(("F16", "F16"), "F16"), (("F16", "BF16"), "F32"), (("BF16", "F16"), "F32"), (("F16", "F32"), "F32")])
def test_lora_merge_precision_does_not_depend_on_the_order_of_the_sources(monkeypatch, tmp_path, dtypes, expected):
    module = {"lora_unet_x": (np.ones((3, 1)), np.ones((1, 2)), 1.0)}
    _merge_fixture(monkeypatch, tmp_path, module, module, dtypes=dtypes)
    specs = app.safetensors_tensor_entries(app.read_safetensors_header(tmp_path / "alpha_beta.safetensors")[0])
    assert {specs[f"lora_unet_x.lora_{role}.weight"]["dtype"] for role in ("up", "down")} == {expected}


def test_lora_merge_rejects_nonstandard_tensors_and_unsafe_targets(monkeypatch, tmp_path):
    source_a = tmp_path / "alpha.safetensors"
    source_b = tmp_path / "beta.safetensors"
    _write_lora(source_a, {"lora_unet_x": (np.ones((2, 1)), np.ones((1, 2)), 1.0)})
    _write_tensor_file(source_b, [2.0, 3.0], key="lora_unet_x.hada_w1_a")
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {
        "alpha": {"name": "alpha", "path": str(source_a)},
        "alpha-alias": {"name": "alpha", "path": str(source_a)},
        "beta": {"name": "beta", "path": str(source_b)},
    })
    for payload, message in (
        ({"source_a": "alpha", "source_b": "beta", "custom_name": "merged"}, "not a standard"),
        ({"source_a": "alpha", "source_b": "alpha-alias", "custom_name": "merged"}, "two different"),
        ({"source_a": "alpha", "source_b": "beta", "custom_name": "beta", "overwrite": True}, "overwrite a source"),
    ):
        try:
            app.merge_lora_safetensors(payload)
        except ValueError as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"expected rejection: {payload}")


def test_bf16_encoding_rounds_to_nearest_even():
    values = np.array([1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-8, 1.00390625 + 2**-12, -2.5, float("nan")], dtype=np.float32)
    encoded = np.frombuffer(app._encode_tensor(values, "BF16"), dtype="<u2")
    # 1+2^-8 is a tie -> even (0x3F80); 1+3*2^-8 is a tie -> even (0x3F82); just above a tie rounds up.
    assert encoded.tolist()[:5] == [0x3F80, 0x3F80, 0x3F82, 0x3F81, 0xC020]
    assert encoded[5] == 0x7FC0


def test_write_safetensors_pads_header_and_aligns_tensors(tmp_path):
    path = tmp_path / "aligned.safetensors"
    app.write_safetensors(path, {
        "a.alpha": ({"dtype": "F16", "shape": [1]}, app._encode_tensor(np.array([1.0]), "F16")),
        "b.weight": ({"dtype": "F32", "shape": [3]}, app._encode_tensor(np.array([1.0, 2.0, 3.0]), "F32")),
    }, {})
    header, header_bytes = app.read_safetensors_header(path)
    assert len(header_bytes) % 8 == 0
    assert header["b.weight"]["data_offsets"][0] % 4 == 0
    app.check_safetensors_extents(header, path.stat().st_size - 8 - len(header_bytes))


def test_subfolder_lora_is_converted_by_path(monkeypatch, tmp_path):
    # The converter resolves a bare stem only at the top of models/Lora; A1111's reported path always resolves.
    source = tmp_path / "characters" / "Alice.safetensors"
    source.parent.mkdir()
    source.write_bytes(b"source")
    sent = []

    def fake_convert(lora, temp_name):
        sent.append(lora)
        temp = source.with_name(f"{temp_name}.safetensors")
        temp.write_bytes(b"fixed")
        return str(temp)

    monkeypatch.setattr(app, "LORA_NORMALIZATION_INDEX_FILE", tmp_path / "index.json")
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {"Alice": {"name": "Alice", "path": str(source)}, **({"Alice_FIX": {"name": "Alice_FIX", "path": str(source.with_name("Alice_FIX.safetensors"))}} if sent else {})})
    monkeypatch.setattr(app, "convert_lora_via_a1111", fake_convert)
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": app.lora_file_digest(path), "tensor_count": 1, **app.lora_stat(path)})
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: _OkResponse())
    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "Alice", "te": 1, "unet": 1}])
    assert sent == [str(source)] and results[0]["status"] == "converted"
    assert swapped == [{"name": "Alice_FIX", "te": 1.0, "unet": 1.0}]
    assert source.with_name("Alice_FIX.safetensors").read_bytes() == b"fixed"


def test_index_entries_match_mtimes_at_the_nas_one_second_granularity(tmp_path):
    """The NFS NAS stores whole seconds: a sub-second mtime recorded at write time must still match once the server's
    truncated value is read back, while a change of a second or more is still detected."""
    source = tmp_path / "alpha.safetensors"
    fixed = tmp_path / "alpha_FIX.safetensors"
    _write_tensor_file(source, [1.0, 2.0])
    _write_tensor_file(fixed, [3.0, 4.0])
    app.os.utime(source, (1782178293, 1782178293))
    app.os.utime(fixed, (1782178281, 1782178281))
    entry = {
        "status": "valid",
        "options_version": app.LORA_NORMALIZATION_OPTIONS_VERSION,
        "source_path": str(source),
        "output_path": str(fixed),
        "source_size": source.stat().st_size,
        "source_mtime": 1782178293.2245584,
        "output_size": fixed.stat().st_size,
        "output_mtime": 1782178281.7354672,
    }

    assert app.lora_index_entry_valid(entry, source, verify_source_hash=False, verify_output_hash=False) == (True, "valid")

    app.os.utime(fixed, (1782178283, 1782178283))
    assert app.lora_index_entry_valid(entry, source, verify_source_hash=False, verify_output_hash=False) == (False, "fixed output mtime changed")
    app.os.utime(fixed, (1782178281, 1782178281))
    app.os.utime(source, (1782178295, 1782178295))
    assert app.lora_index_entry_valid(entry, source, verify_source_hash=False, verify_output_hash=False) == (False, "source mtime changed")

def test_lora_no_overwrite_preserves_file_created_during_merge(tmp_path, monkeypatch):
    weights = {"lora_unet_x": (np.ones((2, 1)), np.ones((1, 2)), 1.0)}
    output = tmp_path / "alpha_beta.safetensors"
    validate = app.validate_lora_safetensors

    def create_competing_file(temp, **kwargs):
        assert Path(temp) != output
        output.write_bytes(b"independent writer")
        return validate(temp, **kwargs)

    monkeypatch.setattr(app, "validate_lora_safetensors", create_competing_file)
    with pytest.raises(ValueError, match="already exists"):
        _merge_fixture(monkeypatch, tmp_path, weights, weights)
    assert output.read_bytes() == b"independent writer"


@pytest.mark.parametrize("header,size", [
    ({"x": {"dtype": "F32", "shape": [-1, -1], "data_offsets": [0, 4]}}, 4),
    ({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}, "ignored": None}, 4),
    ({"x": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}, 8),
    ({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, 8),
    ({key: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} for key in ("x", "y")}, 4),
])
def test_invalid_tensor_layout_cannot_be_certified_for_cleanup(header, size):
    with pytest.raises(ValueError):
        app.check_safetensors_extents(header, size)


def test_merge_rejects_mismatched_up_down_rank(monkeypatch, tmp_path):
    bad = {"lora_unet_x": (np.ones((2, 2)), np.ones((1, 2)), 1.0)}
    ok = {"lora_unet_x": (np.ones((2, 1)), np.ones((1, 2)), 1.0)}
    with pytest.raises(ValueError, match="incompatible up/down ranks"):
        _merge_fixture(monkeypatch, tmp_path, bad, ok)
    assert not (tmp_path / "alpha_beta.safetensors").exists()


def test_merge_refuses_source_replaced_while_factors_are_read(monkeypatch, tmp_path):
    weights = {"lora_unet_x": (np.ones((2, 1)), np.ones((1, 2)), 1.0)}
    replacement = tmp_path / "replacement.safetensors"
    _write_lora(replacement, weights)
    load_tensor = app._load_tensor_f32

    def replace_then_read(fh, data_start, spec):
        if replacement.exists():
            replacement.replace(tmp_path / "alpha.safetensors")
        return load_tensor(fh, data_start, spec)

    monkeypatch.setattr(app, "_load_tensor_f32", replace_then_read)
    with pytest.raises(OSError, match="LoRA changed"):
        _merge_fixture(monkeypatch, tmp_path, weights, weights)
    assert not (tmp_path / "alpha_beta.safetensors").exists()


def test_digest_does_not_publish_a_changed_file_revision(tmp_path, monkeypatch):
    path = tmp_path / "source.safetensors"
    path.write_bytes(b"first")
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"later")
    file_digest = app.hashlib.file_digest

    def replace_while_hashing(fh, algorithm):
        digest = file_digest(fh, algorithm)
        replacement.replace(path)
        return digest

    with monkeypatch.context() as m:
        m.setattr(app.hashlib, "file_digest", replace_while_hashing)
        with pytest.raises(OSError, match="changed while hashing"):
            app.lora_file_digest(path)
    assert app.lora_file_digest(path) == app.hashlib.sha256(b"later").hexdigest()


def test_merged_lora_does_not_inherit_its_parents_merge_recipe(tmp_path):
    source_metadata = {"openclaw.merge.source_a": "older.safetensors", "custom_label": "keep"}
    result = app.build_lora_merge_metadata(source_metadata, {"add_merge_recipe": False},
                                           tmp_path / "a", tmp_path / "b", "new", {2}, [])
    assert "openclaw.merge.source_a" not in result
    assert result["custom_label"] == "keep"
