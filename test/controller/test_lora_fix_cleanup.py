import os
import time
from pathlib import Path

import numpy as np
import pytest

import app


def _write_lora(path, values, *, title=None, key="lora_unet_x.lora_down.weight"):
    """A small real safetensors LoRA; ``title`` only changes __metadata__, never the tensors."""
    array = np.asarray(values, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    app.write_safetensors(path, {key: ({"dtype": "F32", "shape": list(array.shape)}, app._encode_tensor(array, "F32"))}, {"modelspec.title": title or path.stem})
    return path


_lora_choice_map = app.lora_choice_map


def _choices(*paths):
    return _lora_choice_map([{"name": app.lora_file_stem(path), "alias": app.lora_file_stem(path), "path": str(path)} for path in paths])


# --- resolution -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("requested", ["alpha", "alpha_FIX", "alpha_FIX_FIX", "alpha_FIX_FIX_FIX"])
def test_every_name_form_resolves_to_the_installed_original(requested):
    available = _choices(Path("/l/alpha.safetensors"), Path("/l/alpha_FIX.safetensors"), Path("/l/alpha_FIX_FIX.safetensors"))
    resolved = app.resolve_lora_normalization_source({"name": requested}, available)
    assert resolved["source_name"] == "alpha"
    assert resolved["source"]["path"] == "/l/alpha.safetensors"
    assert resolved["fixed_name"] == "alpha_FIX"
    assert resolved["standalone_fix"] is False
    assert resolved["already_fixed"] is (requested != "alpha")


@pytest.mark.parametrize("requested", ["alpha", "alpha_FIX", "alpha_FIX_FIX", "alpha_FIX_FIX_FIX"])
def test_without_the_original_every_form_uses_the_single_suffix_artifact(requested):
    available = _choices(Path("/l/alpha_FIX.safetensors"), Path("/l/alpha_FIX_FIX.safetensors"))
    resolved = app.resolve_lora_normalization_source({"name": requested}, available)
    assert resolved["standalone_fix"] is True
    assert resolved["source"] is None
    assert resolved["fixed_name"] == "alpha_FIX"
    assert resolved["fixed_choice"]["path"] == "/l/alpha_FIX.safetensors"


@pytest.mark.parametrize("requested", ["alpha", "alpha_FIX", "alpha_FIX_FIX"])
def test_only_multi_suffix_copies_installed_uses_the_shortest(requested):
    available = _choices(Path("/l/alpha_FIX_FIX_FIX.safetensors"), Path("/l/alpha_FIX_FIX.safetensors"))
    resolved = app.resolve_lora_normalization_source({"name": requested}, available)
    assert resolved["standalone_fix"] is True
    assert resolved["fixed_name"] == "alpha_FIX_FIX"


def test_alias_of_the_original_resolves_to_its_root():
    available = app.lora_choice_map([
        {"name": "alpha", "alias": "Alpha Style", "path": "/l/alpha.safetensors"},
        {"name": "alpha_FIX_FIX", "alias": "alpha", "path": "/l/alpha_FIX_FIX.safetensors"},
    ])
    resolved = app.resolve_lora_normalization_source({"name": "Alpha Style"}, available)
    assert (resolved["source_name"], resolved["fixed_name"], resolved["standalone_fix"]) == ("alpha", "alpha_FIX", False)


def test_nothing_installed_is_source_missing_with_a_single_suffix_name():
    resolved = app.resolve_lora_normalization_source({"name": "ghost_FIX_FIX"}, {})
    assert resolved["fixed_name"] == "ghost_FIX"
    assert app.standalone_fix_result(resolved)["status"] == "source-missing"


def test_name_helpers_use_root_semantics():
    assert app.lora_root_name("a_FIX_FIX_FIX") == "a"
    assert app.lora_fix_name("a_FIX_FIX") == "a_FIX"
    assert app.lora_fix_name("a") == "a_FIX"
    assert app.lora_fix_suffix_count("a_FIX_FIX") == 2
    assert app.lora_root_name("_FIX") == "_FIX"  # a file literally named _FIX is its own root


def test_replayed_fix_fix_request_never_converts_the_fix_file(monkeypatch, tmp_path):
    source = _write_lora(tmp_path / "alpha.safetensors", [1.0, 2.0])
    fixed = _write_lora(tmp_path / "alpha_FIX.safetensors", [1.0, 2.0])
    double = _write_lora(tmp_path / "alpha_FIX_FIX.safetensors", [1.0, 2.0], title="copy")
    conversions = []

    def fake_convert(src, temp_name):
        conversions.append((src, temp_name))
        out = tmp_path / f"{temp_name}.safetensors"
        _write_lora(out, [1.0, 2.0])
        return str(out)

    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: _choices(source, fixed, double))
    monkeypatch.setattr(app, "convert_lora_via_a1111", fake_convert)
    monkeypatch.setattr(app, "cleanup_redundant_lora_fixes", lambda **kwargs: {"refresh_error": None})
    monkeypatch.setattr(app, "_refresh_a1111_loras", lambda: None)

    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "alpha_FIX_FIX", "te": 0.5, "unet": 0.5}])

    assert swapped == [{"name": "alpha_FIX", "te": 0.5, "unet": 0.5}]
    assert [(Path(src).name, name.split(".")[0]) for src, name in conversions] == [("alpha.safetensors", "alpha_FIX")]
    assert results[0]["entry"]["source_name"] == "alpha"


# --- fail-closed guards -----------------------------------------------------------------------------------------

def test_converter_payload_refuses_fix_sources_and_multi_suffix_outputs():
    with pytest.raises(ValueError, match="never a conversion source"):
        app.converter_payload_for_lora("/l/alpha_FIX.safetensors", "alpha_FIX.__openclaw_tmp-1")
    with pytest.raises(ValueError, match="exactly one _FIX"):
        app.converter_payload_for_lora("/l/alpha.safetensors", "alpha_FIX_FIX.__openclaw_tmp-1")
    assert app.converter_payload_for_lora("/l/alpha.safetensors", "alpha_FIX")["custom_name"] == "alpha_FIX"


def test_normalize_one_refuses_a_fix_source(monkeypatch, tmp_path):
    fixed = _write_lora(tmp_path / "alpha_FIX.safetensors", [1.0])
    conversions = []
    monkeypatch.setattr(app, "convert_lora_via_a1111", lambda *args: conversions.append(args))
    # A resolver defect that hands back a _FIX file as the source must not reach the converter.
    monkeypatch.setattr(app, "resolve_lora_normalization_source", lambda item, available: {
        "name": "alpha_FIX", "source_name": "alpha_FIX", "fixed_name": "alpha_FIX_FIX", "already_fixed": True,
        "standalone_fix": False, "source": {"name": "alpha_FIX", "path": str(fixed)}, "fixed_choice": None,
    })
    index = {"entries": {}}

    result = app.normalize_one_lora_artifact({"name": "alpha_FIX"}, {}, index)

    assert result["status"] == "failed"
    assert "never a conversion source" in result["error"]
    assert conversions == [] and index == {"entries": {}}


def test_converter_path_with_internal_extension_is_read_to_the_end():
    path = "/models/archive.safetensors/alpha.v2.safetensors_FIX.__openclaw_tmp-123.safetensors"
    assert app.parse_converter_lora_saved_path(f"LoRA saved to {path}\nOpenClaw LoRA doctor report:\n{{}}") == path


@pytest.mark.parametrize("reported", ["source", "published", "other-directory", "symlink"])
def test_conversion_preserves_files_when_reported_output_is_not_its_temp(tmp_path, monkeypatch, reported):
    source = _write_lora(tmp_path / "alpha.safetensors", [1.0])
    fixed = _write_lora(tmp_path / "alpha_FIX.safetensors", [2.0])
    originals = {p: p.read_bytes() for p in (source, fixed)}
    def convert(_source, temp_name):
        temp = source.with_name(f"{temp_name}.safetensors")
        if reported == "symlink":
            temp.symlink_to(fixed)
            return str(temp)
        if reported == "other-directory":
            other = _write_lora(tmp_path / "other" / temp.name, [3.0])
            originals[other] = other.read_bytes()
            return str(other)
        return str(source if reported == "source" else fixed)

    monkeypatch.setattr(app, "convert_lora_via_a1111", convert)
    result = app.normalize_one_lora_artifact({"name": "alpha"}, _choices(source, fixed), {"entries": {}})
    assert result["status"] == "failed"
    assert all(path.read_bytes() == data for path, data in originals.items())


# --- originals mode ---------------------------------------------------------------------------------------------

def test_originals_mode_maps_fixed_names_back_to_the_original(monkeypatch):
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: _choices(
        Path("/l/alpha.safetensors"), Path("/l/alpha_FIX.safetensors"), Path("/l/alpha_FIX_FIX.safetensors"), Path("/l/beta_FIX.safetensors")))
    params = {"Prompt": "<lora:alpha_FIX_FIX:0.4:0.9> <lora:beta_FIX_FIX:1> <lora:gamma:1> subject"}
    loras = app.parse_lora_tags(params["Prompt"])[1]

    swapped, results = app.apply_lora_fix_mode_to_parameters(params, loras, {"lora_fix_mode": "originals"})

    assert [item["name"] for item in swapped] == ["alpha", "beta_FIX", "gamma"]
    assert results == []
    assert params["Prompt"] == "<lora:alpha:0.4:0.9> <lora:beta_FIX:1> <lora:gamma:1> subject"


# --- cleanup ----------------------------------------------------------------------------------------------------

@pytest.fixture
def lora_dir(monkeypatch):
    root = app.A1111_LORA_ROOT  # a temp dir (conftest)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _setup_cleanup(monkeypatch, root):
    files = {
        "x": _write_lora(root / "x.safetensors", [1.0, 2.0, 3.0]),
        "x_FIX": _write_lora(root / "x_FIX.safetensors", [1.5, 2.5, 3.5]),
        "x_FIX_FIX": _write_lora(root / "x_FIX_FIX.safetensors", [1.5, 2.5, 3.5], title="converted again"),
        # Not listed by A1111; found by the directory scan.
        "x_FIX_FIX_FIX": _write_lora(root / "x_FIX_FIX_FIX.safetensors", [1.5, 2.5, 3.5], title="third"),
        "y_FIX": _write_lora(root / "y_FIX.safetensors", [1.0]),
        "y_FIX_FIX": _write_lora(root / "y_FIX_FIX.safetensors", [9.0]),
        "z_FIX_FIX": _write_lora(root / "z_FIX_FIX.safetensors", [4.0]),
        "w_FIX": root / "w_FIX.safetensors",
        "w_FIX_FIX": _write_lora(root / "w_FIX_FIX.safetensors", [5.0]),
        "old_tmp": _write_lora(root / "x_FIX.__openclaw_tmp-1.safetensors", [0.0]),
        "ordinary": _write_lora(root / "x_FIX.__openclaw_tmp-backup.safetensors", [0.0]),
        "new_tmp": _write_lora(root / "x_FIX.__openclaw_tmp-2.safetensors", [0.0]),
    }
    files["w_FIX"].write_bytes(b"not a safetensors file")
    old = time.time() - 2 * app.LORA_FIX_TEMP_MAX_AGE_SECONDS
    os.utime(files["old_tmp"], (old, old))
    os.utime(files["ordinary"], (old, old))
    listed = [path for key, path in files.items() if key not in {"x_FIX_FIX_FIX", "old_tmp", "new_tmp"}]
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: _choices(*listed))
    refreshes = []
    monkeypatch.setattr(app, "_refresh_a1111_loras", lambda: refreshes.append(app._LONG_RUNTIME_JOB["label"]))
    app.save_lora_normalization_index({"entries": {
        "x": {"status": "valid", "source_name": "x", "output_path": str(files["x_FIX"])},
        "x_FIX": {"status": "valid", "source_name": "x_FIX", "output_path": str(files["x_FIX_FIX"])},
        "y_FIX": {"status": "valid", "source_name": "y_FIX", "output_path": str(files["y_FIX_FIX"])},
        "gone_FIX": {"status": "valid", "source_name": "gone_FIX", "output_path": str(root / "gone_FIX_FIX.safetensors")},
    }})
    app.save_state({
        "parameters": {"Prompt": "<lora:x_FIX_FIX:0.5:0.5> <lora:y_FIX:1> body", "Model": "MM_R2_FIX"},
        "last_settings": {"prompt": "body", "loras": [{"name": "x_FIX_FIX", "te": 0.5, "unet": 0.5}, {"name": "x_FIX", "te": 1, "unet": 1}, {"name": "y_FIX", "te": 1, "unet": 1}], "model": "MM_R2_FIX"},
        "last_generation": {"request_payload_summary": {"requested_loras": [{"name": "x_FIX_FIX"}]}},
        "lora_notes": {"x": {"notes": "keep"}},
    })
    app.save_presets({"p": {"name": "p", "settings": {"loras": [{"name": "z_FIX_FIX_FIX", "te": 1, "unet": 1}], "cfg_scale": "7"}}})
    return files, refreshes


def _snapshot(root):
    return {path.name: path.read_bytes() for path in sorted(root.iterdir())}, app.LORA_NORMALIZATION_INDEX_FILE.read_bytes(), app.STATE_FILE.read_bytes(), app.PRESETS_FILE.read_bytes()


def test_cleanup_dry_run_reports_the_plan_and_touches_nothing(monkeypatch, lora_dir):
    files, refreshes = _setup_cleanup(monkeypatch, lora_dir)
    before = _snapshot(lora_dir)

    report = app.cleanup_redundant_lora_fixes(dry_run=True)

    assert _snapshot(lora_dir) == before
    assert refreshes == []
    assert report["dry_run"] is True
    assert sorted(Path(path).name for path in report["deleted"]) == ["x_FIX.__openclaw_tmp-1.safetensors", "x_FIX_FIX.safetensors", "x_FIX_FIX_FIX.safetensors"]
    assert report["index_entries_removed"] == ["gone_FIX", "x_FIX"]
    assert report["state_rewrites"] == 3


def test_cleanup_deletes_only_identical_redundant_copies(monkeypatch, lora_dir):
    files, refreshes = _setup_cleanup(monkeypatch, lora_dir)
    x_fix_bytes = files["x_FIX"].read_bytes()

    report = app.cleanup_redundant_lora_fixes(dry_run=False)

    assert report["dry_run"] is False
    assert sorted(Path(path).name for path in report["deleted"]) == ["x_FIX.__openclaw_tmp-1.safetensors", "x_FIX_FIX.safetensors", "x_FIX_FIX_FIX.safetensors"]
    assert not files["x_FIX_FIX"].exists() and not files["x_FIX_FIX_FIX"].exists() and not files["old_tmp"].exists()
    assert files["ordinary"].is_file()
    assert files["new_tmp"].exists()  # a conversion may still be writing it
    assert files["x_FIX"].read_bytes() == x_fix_bytes and files["x"].exists()
    kept = {Path(row["path"]).name: row["reason"] for row in report["kept"]}
    assert set(kept) == {"y_FIX_FIX.safetensors", "z_FIX_FIX.safetensors", "w_FIX_FIX.safetensors"}
    assert "tensors differ" in kept["y_FIX_FIX.safetensors"]
    assert "missing" in kept["z_FIX_FIX.safetensors"]
    assert "not a valid safetensors" in kept["w_FIX_FIX.safetensors"]
    for key in ("y_FIX_FIX", "z_FIX_FIX", "w_FIX_FIX"):
        assert files[key].exists()

    entries = app.load_lora_normalization_index()["entries"]
    assert sorted(entries) == ["x", "y_FIX"]
    assert report["index_entries_removed"] == ["gone_FIX", "x_FIX"]

    state = app.load_state()
    assert state["parameters"] == {"Prompt": "<lora:x_FIX:0.5:0.5> <lora:y_FIX:1> body", "Model": "MM_R2_FIX"}
    assert state["last_settings"]["loras"] == [{"name": "x_FIX", "te": 0.5, "unet": 0.5}, {"name": "y_FIX", "te": 1, "unet": 1}]
    assert state["last_settings"]["model"] == "MM_R2_FIX"
    assert state["last_generation"] == {"request_payload_summary": {"requested_loras": [{"name": "x_FIX_FIX"}]}}
    assert state["lora_notes"] == {"x": {"notes": "keep"}}
    assert app.load_presets()["p"]["settings"] == {"loras": [{"name": "z_FIX", "te": 1, "unet": 1}], "cfg_scale": "7"}
    assert report["state_rewrites"] == 3

    # One refresh, made while the cleanup held the runtime lock.
    assert refreshes == ["LoRA _FIX cleanup"]
    assert report["refresh_error"] is None

    # Idempotent: a second run finds nothing more to do and does not refresh.
    again = app.cleanup_redundant_lora_fixes(dry_run=False)
    assert again["deleted"] == [] and again["index_entries_removed"] == [] and again["state_rewrites"] == 0
    assert refreshes == ["LoRA _FIX cleanup"]


def test_cleanup_reports_refresh_failure(monkeypatch, lora_dir):
    _setup_cleanup(monkeypatch, lora_dir)

    def failing_refresh():
        raise app.requests.ConnectionError("down")

    monkeypatch.setattr(app, "_refresh_a1111_loras", failing_refresh)
    report = app.cleanup_redundant_lora_fixes(dry_run=False)
    assert report["deleted"]
    assert "down" in report["refresh_error"]


def test_cleanup_never_deletes_outside_the_lora_root(monkeypatch, lora_dir, tmp_path):
    outside = tmp_path / "elsewhere"
    fixed = _write_lora(outside / "q_FIX.safetensors", [1.0])
    double = _write_lora(outside / "q_FIX_FIX.safetensors", [1.0], title="copy")
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: _choices(fixed, double))

    report = app.cleanup_redundant_lora_fixes(dry_run=False)

    assert double.exists()
    assert report["deleted"] == []
    assert "outside the LoRA root" in report["kept"][0]["reason"]


def test_tensor_comparison_ignores_metadata_but_not_dtype(tmp_path):
    a = _write_lora(tmp_path / "a.safetensors", [1.0, 2.0], title="one")
    b = _write_lora(tmp_path / "b.safetensors", [1.0, 2.0], title="two")
    c = tmp_path / "c.safetensors"
    app.write_safetensors(c, {"lora_unet_x.lora_down.weight": ({"dtype": "F16", "shape": [2]}, app._encode_tensor(np.asarray([1.0, 2.0]), "F16"))}, {})
    d = _write_lora(tmp_path / "d.safetensors", [1.0, 2.0], key="lora_unet_y.lora_down.weight")
    assert app.safetensors_tensors_identical(a, b) == (True, "identical tensors")
    assert app.safetensors_tensors_identical(a, c)[0] is False
    assert app.safetensors_tensors_identical(a, d) == (False, "tensor names differ")


def test_cleanup_route_previews_unless_dry_run_is_false(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "cleanup_redundant_lora_fixes", lambda *, dry_run: calls.append(dry_run) or {"dry_run": dry_run, "deleted": []})
    client = app.app.test_client()

    assert client.post("/api/lora-normalization/cleanup", json={}).get_json()["dry_run"] is True
    assert client.post("/api/lora-normalization/cleanup", json={"dry_run": "false"}).get_json()["dry_run"] is True
    assert client.post("/api/lora-normalization/cleanup", json={"dry_run": False}).get_json() == {"ok": True, "dry_run": False, "deleted": []}
    assert calls == [True, True, False]


# --- automatic runs ---------------------------------------------------------------------------------------------

def test_normalization_job_runs_cleanup_and_reports_failures(monkeypatch):
    statuses = {"b": "failed", "c": "reused", "d": "missing"}
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {})
    monkeypatch.setattr(app, "normalize_one_lora_artifact", lambda item, available, index: {"name": item["name"], "fixed_name": "a_FIX", "status": statuses.get(item["name"], "converted")})
    monkeypatch.setattr(app, "_refresh_a1111_loras", lambda: None)
    calls = []
    monkeypatch.setattr(app, "cleanup_redundant_lora_fixes", lambda *, dry_run, available=None: calls.append(dry_run) or {"deleted": ["a_FIX_FIX"]})

    app.run_lora_normalization_job([{"name": "a"}])
    state = app.load_lora_normalization_state()
    assert calls == [False]
    assert state["error"] is None
    assert state["result"]["cleanup"] == {"deleted": ["a_FIX_FIX"]}

    def failing(**kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(app, "cleanup_redundant_lora_fixes", failing)
    app.run_lora_normalization_job([{"name": "a"}])
    state = app.load_lora_normalization_state()
    assert state["error"] is None
    assert state["result"]["loras"][0]["status"] == "converted"
    assert "disk gone" in state["result"]["cleanup_error"]
    assert state["result"]["failed"] == 0

    app.run_lora_normalization_job([{"name": name} for name in "abcd"])
    state = app.load_lora_normalization_state()
    assert state["error"] is None and state["result"]["failed"] == 2


def test_generation_conversion_runs_cleanup_without_failing_generation(monkeypatch):
    listed = {"a": {"name": "a", "path": "/l/a.safetensors"}, "a_FIX": {"name": "a_FIX", "path": "/l/a_FIX.safetensors"}}
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: dict(listed))
    monkeypatch.setattr(app, "normalize_one_lora_artifact", lambda item, available, index, **kwargs: {"name": item["name"], "fixed_name": "a_FIX", "status": "converted"})
    monkeypatch.setattr(app, "_refresh_a1111_loras", lambda: None)

    def failing(**kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(app, "cleanup_redundant_lora_fixes", failing)
    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "a"}])
    assert swapped[0]["name"] == "a_FIX"
    assert "disk gone" in results[0]["cleanup_warning"]

    calls = []
    monkeypatch.setattr(app, "cleanup_redundant_lora_fixes", lambda *, dry_run, available=None: calls.append(dry_run) or {"refresh_error": None})
    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "a"}])
    assert calls == [False]
    assert "cleanup_warning" not in results[0]


def test_generation_reuse_does_not_run_cleanup(monkeypatch):
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {"a_FIX": {"name": "a_FIX", "path": "/l/a_FIX.safetensors"}})
    monkeypatch.setattr(app, "normalize_one_lora_artifact", lambda item, available, index, **kwargs: {"name": item["name"], "fixed_name": "a_FIX", "status": "reused"})
    monkeypatch.setattr(app, "cleanup_redundant_lora_fixes", lambda **kwargs: pytest.fail("cleanup ran without a conversion"))
    app.ensure_loras_have_valid_fixes([{"name": "a_FIX"}])


# --- picker listing ---------------------------------------------------------------------------------------------

def _listing(*names, notes=None):
    return app.collapse_lora_listing([{"name": name, "alias": name, "path": f"/l/{name}.safetensors"} for name in names], notes or {})


def test_listing_shows_one_entry_per_root():
    assert [item["name"] for item in _listing("x")] == ["x"]
    assert [(item["name"], item["hidden_names"]) for item in _listing("x", "x_FIX")] == [("x_FIX", ["x"])]
    assert [(item["name"], item["hidden_names"]) for item in _listing("x", "x_FIX", "x_FIX_FIX")] == [("x_FIX", ["x", "x_FIX_FIX"])]
    assert [item["name"] for item in _listing("x_FIX")] == ["x_FIX"]
    assert [(item["name"], item["hidden_names"]) for item in _listing("x", "x_FIX_FIX")] == [("x", ["x_FIX_FIX"])]
    assert [item["name"] for item in _listing("x_FIX_FIX_FIX", "x_FIX_FIX")] == ["x_FIX_FIX"]
    assert [item["name"] for item in _listing("a", "b_FIX", "b", "c")] == ["a", "b_FIX", "c"]
    assert "hidden_names" not in _listing("x")[0]


def test_listing_merges_notes_of_hidden_names():
    shown = _listing("x", "x_FIX", notes={"x": {"triggers": "foo", "notes": "from original"}, "x_FIX": {"notes": "from fix"}})[0]
    assert shown["notes"] == {"triggers": "foo", "notes": "from fix"}


def test_fetch_lora_choices_hides_originals_but_server_resolution_sees_them(monkeypatch):
    raw = [{"name": name, "alias": name, "path": f"/opt/stable-diffusion-webui/models/Lora/{name}.safetensors", "metadata": {}} for name in ("x", "x_FIX", "x_FIX_FIX", "y")]

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return raw

    monkeypatch.setattr(app.requests, "get", lambda *args, **kwargs: _Response())
    assert [item["name"] for item in app.fetch_lora_choices()] == ["x_FIX", "y"]
    # Generation still resolves a hidden original by name.
    available = app.lora_choice_map()
    resolved = app.resolve_lora_normalization_source({"name": "x"}, available)
    assert resolved["source_name"] == "x" and resolved["fixed_name"] == "x_FIX"
