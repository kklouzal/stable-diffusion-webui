import copy

import pytest

import app


class _Response:
    ok = True

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _progress(monkeypatch, state, *, backend_active=False, backend_ok=True):
    monkeypatch.setattr(app, "fetch_backend_status", lambda: {"ok": backend_ok, "active": backend_active, "phase": "model_load" if backend_active else None})
    monkeypatch.setattr(app.requests, "get", lambda *args, **kwargs: _Response({"progress": 0.0 if not state.get("job_count") else 0.5, "eta_relative": 0, "state": state}))
    return app.fetch_a1111_progress()


def test_idle_a1111_with_stale_sampling_step_is_not_active(monkeypatch):
    # A1111's State.end() zeroes job_count but leaves sampling_step from the finished job.
    monkeypatch.setitem(app._A1111_PROGRESS_WATCH, "signature", None)
    data = _progress(monkeypatch, {"job_count": 0, "sampling_step": 20, "sampling_steps": 20, "job": ""})
    assert data["native_active"] is False
    assert data["a1111_watchdog"]["wedged"] is False


def test_watchdog_judges_sampling_even_while_the_controller_waits(monkeypatch):
    seen = []
    monkeypatch.setattr(app, "maybe_restart_wedged_a1111", lambda progress, eta, state, active: seen.append(active) or {"wedged": False})
    with app.controller_activity("a1111_request", "Waiting for A1111 img2img generation"):
        _progress(monkeypatch, {"job_count": 1, "sampling_step": 3, "sampling_steps": 20, "job": "img2img"})
    _progress(monkeypatch, {"job_count": 1, "sampling_step": 3, "sampling_steps": 20, "job": "img2img"}, backend_active=True)
    _progress(monkeypatch, {"job_count": 1, "sampling_step": 3, "sampling_steps": 20, "job": "train-embedding"})
    _progress(monkeypatch, {"job_count": 1, "sampling_step": 3, "sampling_steps": 20, "job": "img2img"}, backend_ok=False)
    _progress(monkeypatch, {"job_count": 1, "sampling_step": 0, "sampling_steps": 0, "job": "img2img"})
    assert seen == [True, False, False, False, False]


def test_compose_keeps_typed_tags_for_loras_outside_the_selection():
    prompt = app.compose_prompt_with_loras("masterpiece, <lora:unknownThing>, <lora:sel:0.3>, <lora:other:0.7:unet=0.4>, 1girl", [{"name": "sel", "te": 0.8, "unet": 0.8}])
    assert prompt.startswith("<lora:sel:0.8:0.8> ")
    assert "<lora:unknownThing>" in prompt and "<lora:other:0.7:unet=0.4>" in prompt
    assert "<lora:sel:0.3>" not in prompt


def test_typed_hypernet_tags_survive_an_explicit_selection():
    prompt = app.compose_prompt_with_extra_networks("<hypernet:typed:0.5>, cat", [], [{"name": "picked", "strength": 1.0}])
    assert "<hypernet:typed:0.5>" in prompt and "<hypernet:picked:1>" in prompt


def test_quantization_applies_coverage_before_storage_and_accepts_enable():
    perf = app.normalize_performance_settings({"mxfp8_storage": True, "quantization_backend": "mxfp8", "mxfp8_unet_other": True})
    requested = app._requested_quantization_options(perf)
    changes = app._quantization_option_changes({"mxfp8_storage": "Disable", "mxfp8_linear_coverage": [], "nvfp4_storage": "Disable"}, requested)
    assert list(changes) == ["mxfp8_linear_coverage", "mxfp8_storage"]
    assert app._quantization_option_changes({"mxfp8_storage": "Enable", "mxfp8_linear_coverage": ["unet_other"], "nvfp4_storage": "Disable"}, requested) == {}


def test_alias_selected_lora_resolves_to_the_file_stem():
    available = app.lora_choice_map([{"name": "style_v2", "alias": "styleAlias", "path": "/opt/stable-diffusion-webui/models/Lora/style_v2.safetensors"}])
    resolved = app.resolve_lora_normalization_source({"name": "styleAlias", "te": 1, "unet": 1}, available)
    assert resolved["source_name"] == "style_v2"
    assert resolved["fixed_name"] == "style_v2_FIX"
    assert resolved["already_fixed"] is False


def test_unknown_loras_pass_through_fixed_mode(monkeypatch):
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: {"known": {"name": "known", "path": "/loras/known.safetensors"}, "known_FIX": {"name": "known_FIX", "path": "/loras/known_FIX.safetensors"}})
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})
    monkeypatch.setattr(app, "normalize_one_lora_artifact", lambda item, available, index, **kwargs: {"name": item["name"], "fixed_name": "known_FIX", "status": "reused"})
    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "typo", "te": 1.0, "unet": 1.0}])
    assert swapped == [{"name": "typo", "te": 1.0, "unet": 1.0}]
    assert results[0]["status"] == "unknown"

    params = {"Prompt": "<lora:known:0.7> <lora:notInstalled:0.5>, 1girl"}
    app.apply_lora_fix_mode_to_parameters(params, app.parse_lora_tags(params["Prompt"])[1], {"lora_fix_mode": "fixed"})
    assert params["Prompt"] == "<lora:known_FIX:0.7> <lora:notInstalled:0.5>, 1girl"


def test_fixed_mode_renames_tags_in_place_and_passes_unknown_fix_aliases(monkeypatch):
    # "cool_style" is only an alias of another file, so "<lora:cool_style_FIX>" names nothing A1111 can use.
    available = app.lora_choice_map([{"name": "cs_v2", "alias": "cool_style", "path": "/loras/cs_v2.safetensors"}, {"name": "known", "path": "/loras/known.safetensors"}, {"name": "known_FIX", "path": "/loras/known_FIX.safetensors"}])
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: available)
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})
    monkeypatch.setattr(app, "normalize_one_lora_artifact", lambda item, available, index, **kwargs: {"name": item["name"], "fixed_name": "known_FIX", "status": "reused"})
    params = {"Prompt": "EmbPos,<lora:known:0.8:0.8>,1girl, <lora:cool_style_FIX:0.5>, smile"}
    app.apply_lora_fix_mode_to_parameters(params, app.parse_lora_tags(params["Prompt"])[1], {"lora_fix_mode": "fixed"})
    assert params["Prompt"] == "EmbPos,<lora:known_FIX:0.8:0.8>,1girl, <lora:cool_style_FIX:0.5>, smile"


def test_training_info_classification_matches_the_fork_formats():
    assert app.a1111_training_info_error("create embedding filename: /x/emb.pt") is None
    assert app.a1111_training_info_error("train embedding complete: filename: /x/e.pt error: None") is None
    assert app.a1111_training_info_error("create hypernetwork error: exists") == "exists"
    assert app.a1111_training_info_error("train embedding complete: filename:  error: CUDA out of memory") == "CUDA out of memory"


def test_training_folders_are_the_webui_s_own(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "WEBUI_ROOT", tmp_path)
    (tmp_path / "outputs" / "data").mkdir(parents=True)
    payload = {"embedding_name": "style", "data_root": "outputs/data", "log_directory": "logs/../ti"}
    request = app.normalize_training_payload(payload)[1]
    assert request["data_root"] == str(tmp_path / "outputs" / "data") and request["log_directory"] == str(tmp_path / "outputs" / "ti")
    assert app.normalize_training_payload({**payload, "log_directory": ""})[1]["log_directory"] == str(tmp_path / "outputs" / "textual_inversion")
    for outside in ("../ti", "/tmp/ti", str(tmp_path / "ti")):
        with pytest.raises(ValueError, match="not inside outputs"):
            app.normalize_training_payload({**payload, "log_directory": outside})
    with pytest.raises(ValueError, match="There is no folder outputs/none"):
        app.inspect_training_dataset("outputs/none")


def test_restart_is_deduplicated_after_a_completed_restart(monkeypatch):
    calls = []
    monkeypatch.setitem(app._A1111_RESTART_STATE, "completed_at", 100.0)
    monkeypatch.setattr(app, "ask_supervisor_for_restart", lambda: calls.append(1))
    assert app.restart_a1111(unless_restarted_since=50.0) is True
    assert calls == []


@pytest.mark.parametrize("method, route, asks", [("post", "/api/txt2img", "prepare_generation"), ("get", "/api/options", "_parallel_fetch"), ("get", "/api/video/options", "a1111_video")])
def test_what_needs_a1111_waits_while_it_loads(monkeypatch, really_loading, method, route, asks):
    with app.socket.create_server(("127.0.0.1", 0)) as free_port:
        port = free_port.getsockname()[1]
    monkeypatch.setattr(app, "A1111_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setattr(app, "a1111_is_loading", really_loading)
    listening, dropped = [], []
    monkeypatch.setattr(app, "invalidate_runtime_caches", lambda: dropped.append(1))

    def ask(*args, **kwargs):  # the first step that asks A1111 for something
        assert listening
        raise app.ApiError(400, "far enough")
    monkeypatch.setattr(app, asks, ask)
    app.threading.Timer(.2, lambda: listening.append(app.socket.create_server(("127.0.0.1", port)))).start()
    for _ in range(2):  # the second time it is there already
        assert getattr(app.app.test_client(), method)(route).json["error"] == "far enough"
    assert dropped == [1]  # what the page knew of the one before
    listening[0].close()


def test_an_a1111_that_accepts_connections_or_cannot_be_reached_is_not_loading(monkeypatch, really_loading):
    with app.socket.create_server(("127.0.0.1", 0)) as hung:
        monkeypatch.setattr(app, "A1111_URL", f"http://127.0.0.1:{hung.getsockname()[1]}")
        assert really_loading() is False
    assert really_loading() is True
    monkeypatch.setattr(app.socket, "create_connection", lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError()))
    assert really_loading() is False


@pytest.mark.parametrize("answer, error", [("ok", None), ("A1111 did not end, not even when killed", "not even when killed"), ("", "the container is stopping"), (None, "No such file")])
def test_a_restart_is_asked_of_the_supervisor(monkeypatch, tmp_path, answer, error):
    monkeypatch.setattr(app, "SUPERVISOR_SOCKET", str(tmp_path / "s"))
    monkeypatch.setattr(app, "_A1111_RESTART_STATE", {"completed_at": 0.0, "error": ""})
    monkeypatch.setattr(app, "wait_for_a1111_ready", lambda timeout: True)
    asked = []
    if answer is not None:
        listener = app.socket.socket(app.socket.AF_UNIX)
        listener.bind(str(tmp_path / "s"))
        listener.listen()

        def serve():
            connection, _ = listener.accept()
            with connection, listener:
                asked.append(connection.recv(100))
                connection.sendall(answer.encode())
        app.threading.Thread(target=serve, daemon=True).start()
    assert app.restart_a1111(unless_restarted_since=1.0) is (error is None)
    assert asked == ([] if answer is None else [b"restart\n"])
    if error:
        assert error in app._A1111_RESTART_STATE["error"] and error in app._a1111_failure_message("img2img", 500, "CUDA error", recovered=False)


@pytest.mark.parametrize("probe_answers", [False, True])
def test_retry_after_restart_reapplies_runtime_and_pins_the_model(monkeypatch, probe_answers):
    sent, reapplied = [], []

    def post(url, json, timeout):
        sent.append(copy.deepcopy(json))
        if len(sent) == 1:
            if probe_answers:  # e.g. the watchdog restarted A1111 under this request
                app._A1111_RESTART_STATE["completed_at"] = app.time.time()
            raise app.requests.ConnectionError("connection reset")
        return _Response({"images": []})

    monkeypatch.setitem(app._A1111_RESTART_STATE, "completed_at", 0.0)
    monkeypatch.setattr(app.requests, "post", post)
    monkeypatch.setattr(app, "a1111_probe", lambda: {"progress": 0.0, "state": {"job_count": 0}} if probe_answers else None)
    monkeypatch.setattr(app, "restart_a1111", lambda **kwargs: True)
    monkeypatch.setattr(app, "_reapply_runtime_after_restart", lambda: reapplied.append(True))

    payload = {"prompt": "x", "override_settings": {"CLIP_stop_at_last_layers": 2}}
    app._post_a1111_generation("/sdapi/v1/txt2img", payload, "txt2img", "chosen.safetensors", lambda resubmit: reapplied.append("hook"))

    assert reapplied == [True, "hook"]
    assert sent[0]["override_settings"] == {"CLIP_stop_at_last_layers": 2}
    assert sent[1]["override_settings"] == {"CLIP_stop_at_last_layers": 2, "sd_model_checkpoint": "chosen.safetensors"}
    # Pinned in place, so submit_generation records (and caches) the checkpoint that was actually sent.
    assert payload["override_settings"]["sd_model_checkpoint"] == "chosen.safetensors"


@pytest.mark.parametrize(("caption_mode", "expected"), [("copy_or_filename", "sidecar tag"), ("copy", "sidecar tag"), ("filename", "red, fox"), ("none", None)])
def test_dataset_prep_honours_caption_mode_and_keeps_alpha(monkeypatch, tmp_path, caption_mode, expected):
    source, output = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    app.Image.new("RGBA", (80, 40), (255, 0, 0, 128)).save(source / "red_fox.png")
    (source / "red_fox.txt").write_text("sidecar tag")
    monkeypatch.setattr(app, "DATASET_PREP_STATE_FILE", tmp_path / "prep.json")
    request_payload = app.dataset_prep_request({"source": str(source), "output": str(output), "mode": "copy", "caption_mode": caption_mode, "split_oversized": False})
    app.run_dataset_prep_job(request_payload)

    assert app.load_dataset_prep_state()["error"] is None
    with app.Image.open(output / "red_fox.png") as prepared:
        assert prepared.mode == "RGBA"
    caption = output / "red_fox.txt"
    assert (caption.read_text().strip() if caption.exists() else None) == expected


def test_dataset_prep_rejects_unknown_modes_and_used_output(tmp_path):
    (tmp_path / "src").mkdir()
    for bad in ({"caption_mode": "blip"}, {"mode": "stretch"}):
        with pytest.raises(ValueError):
            app.dataset_prep_request({"source": str(tmp_path / "src"), "output": str(tmp_path / "out"), **bad})
    (tmp_path / "out").mkdir()
    app.dataset_prep_request({"source": str(tmp_path / "src"), "output": str(tmp_path / "out")})  # empty is fine
    (tmp_path / "out" / "old.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="not empty"):
        app.dataset_prep_request({"source": str(tmp_path / "src"), "output": str(tmp_path / "out")})


def test_dataset_audit_counts_the_top_level_a1111_trains_on(tmp_path):
    (tmp_path / "nested").mkdir()
    for path in (tmp_path / "a.png", tmp_path / "nested" / "b.png"):
        app.Image.new("RGB", (512, 512)).save(path)
    audit = app.inspect_training_dataset(str(tmp_path))
    assert (audit["total_images_seen"], audit["top_level_images"]) == (2, 1)
    assert any("subfolders" in line for line in audit["recommendations"])


def test_quantization_change_that_a1111_reverts_is_an_error(monkeypatch):
    options = {"mxfp8_storage": "Disable", "mxfp8_linear_coverage": [], "nvfp4_storage": "Disable", "nvfp4_linear_coverage": []}
    monkeypatch.setattr(app, "fetch_a1111_options", lambda: dict(options))  # the onchange raised, so nothing stuck
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: _Response({}))
    with pytest.raises(RuntimeError, match="mxfp8_storage"):
        app.apply_quantization_settings({"mxfp8_storage": True, "quantization_backend": "mxfp8", "mxfp8_unet_other": True})


def test_embedding_tokens_are_whole_top_level_chunks():
    place = app.place_embedding_tokens
    assert app.standalone_prompt_tokens("neg style, blurry", ["neg", "neg style"]) == ["neg style"]
    assert app.standalone_prompt_tokens("neg, cat, neg style, neg", ["neg style", "neg"]) == ["neg", "neg style"]
    assert place("neg style, blurry", ["neg", "neg style"], []) == ("blurry", [])  # known but not selected: removed
    # A known name inside a longer chunk is the user's text (A1111 still applies it): never deleted.
    assert app.standalone_prompt_tokens("cinematic style, (style:1.2)", ["style"]) == []
    assert place("cinematic style, style, (style:1.2)", ["style"], [])[0] == "cinematic style, (style:1.2)"
    # Inside an attention group the name keeps its weight; escaped brackets and unmatched other-kind closers don't
    # open/close a group (A1111 matches ( ) and [ ] separately).
    assert place("(worst quality, EasyNegative, low quality:1.4), x", ["EasyNegative"], [])[0] == "(worst quality, EasyNegative, low quality:1.4), x"
    assert app.standalone_prompt_tokens("x, \\(e1, e1", ["e1"]) == ["e1"]
    assert app.standalone_prompt_tokens("(a], emb1, x)", ["emb1"]) == []
    # A1111 removes <tags> before reading brackets and escapes: "\\<tag>(" becomes an escaped "\\(", not a group,
    # and a bracket inside a tag never counts.
    assert app._prompt_chunks("\\<lora:x:1>(a, EasyNegative")[1] == (" EasyNegative", True)
    assert app._prompt_chunks("a<lora:x:(1>, EasyNegative")[1] == (" EasyNegative", True)
    # A1111 drops <extra network> tags before reading the prompt, so a LoRA-prefixed first chunk still counts,
    # and its tag leads the next chunk as if the name had never been typed.
    assert place("<lora:bar:0.7:0.6> e1,x", ["e1"], []) == ("<lora:bar:0.7:0.6> x", [])
    # A comma inside an extra-network tag doesn't split a chunk (A1111 reads the tag whole).
    assert place("x, <lora:a,EMB,b:1> y, EMB", ["EMB"], []) == ("x, <lora:a,EMB,b:1> y", [])
    prompt = app.compose_prompt_with_extra_networks(app.compose_prompt_with_loras("e1, x", [{"name": "bar", "te": 0.7, "unet": 0.6}]), [{"name": "e1", "side": "negative"}], known_embeddings=["e1"])
    assert prompt == "<lora:bar:0.7:0.6> x"


def test_selected_embeddings_keep_their_position():
    known = ["emb1", "easynegative"]

    def regenerate(prompt, negative=""):
        net = app.split_prompt_networks({"Prompt": prompt, "Negative prompt": negative}, known)
        positive = app.compose_prompt_with_extra_networks(app.compose_prompt_with_loras(net["prompt"], net["loras"]), net["embeddings"], net["hypernetworks"], known_embeddings=known)
        return net["prompt"], positive, app.compose_negative_prompt_with_embeddings(net["negative_prompt"], net["embeddings"], known_embeddings=known)

    # Mid-prompt embeddings stay in the editable text and in place (CLIP context, BREAK segment).
    assert regenerate("masterpiece, 1girl, emb1, forest", "lowres, bad hands, easynegative") == ("masterpiece, 1girl, emb1, forest", "masterpiece,1girl,emb1,forest", "lowres,bad hands,easynegative")
    assert regenerate("1girl, BREAK, emb1, forest")[1] == "1girl,BREAK,emb1,forest"
    # The leading run is the controller's own prefix: a prompt it composed reproduces exactly.
    assert regenerate("emb1,<hypernet:h:1>,<lora:a:1:1> base") == ("base", "emb1,<hypernet:h:1>,<lora:a:1:1> base", "")
    # Repeats and other-side selections are removed; unplaced selections are prepended.
    assert app.place_embedding_tokens("x, emb1, y, emb1", known, ["emb1"]) == ("x, emb1, y", [])
    assert app.place_embedding_tokens("x, emb1", known, ["easynegative"]) == ("x", ["easynegative"])

@pytest.mark.parametrize(("route", "load", "save", "body"), [
    ("/api/training/prepare-dataset", app.load_dataset_prep_state, app.save_dataset_prep_state, {}),
    ("/api/training/start", app.load_training_state, app.save_training_state, {}),
    ("/api/lora-normalization/normalize", app.load_lora_normalization_state, app.save_lora_normalization_state,
     {"loras": [{"name": "alpha", "te": 1.0, "unet": 1.0}]}),
    ("/api/model-convert", app.load_model_converter_state, app.save_model_converter_state, {}),
])
def test_worker_start_failure_preserves_last_job(monkeypatch, route, load, save, body):
    previous = {**load(), "error": "prior job outcome"}
    save(previous)
    monkeypatch.setattr(app, "dataset_prep_request", lambda payload: payload)
    monkeypatch.setattr(app, "normalize_training_payload", lambda payload: ("embedding", payload))
    monkeypatch.setattr(app, "normalize_model_converter_payload", lambda payload: payload)

    def unavailable(thread):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(app.threading.Thread, "start", unavailable)
    response = app.app.test_client().post(route, json=body)
    assert response.status_code == 503
    assert load() == previous


@pytest.mark.parametrize("old_active", [False, True])
def test_interrupt_response_cannot_mark_a_new_training_job(monkeypatch, old_active):
    app.save_training_state({"active": old_active, "queued": False, "job_id": "previous"})

    def acknowledge(*args, **kwargs):
        # Another training job has been admitted by the time the global interrupt responds.
        app.save_training_state({"active": True, "queued": True, "job_id": "new"})
        return _Response({})

    monkeypatch.setattr(app, "a1111_probe", lambda: {"state": {"job": "train_embedding"}})
    monkeypatch.setattr(app.requests, "post", acknowledge)
    response = app.app.test_client().post("/api/training/interrupt", json={})
    assert response.status_code == 200
    state = app.load_training_state()
    assert state["active"] and state["queued"] and state["job_id"] == "new"
    assert "interrupt_requested_at" not in state


@pytest.mark.parametrize(("probe", "status"), [
    ({"state": {"job": "scripts_txt2img"}}, 409),  # another client's work still runs in A1111
    ({"state": {"job": ""}}, 409),
    ({"state": {"job": "train-embedding"}}, 200),
    (None, 200),  # no answer: interrupting is the best that can be done
])
def test_training_interrupt_waits_until_a1111_runs_the_training(monkeypatch, probe, status):
    app.save_training_state({"active": True, "queued": False, "job_id": "j1"})
    sent = []
    monkeypatch.setattr(app, "a1111_probe", lambda: probe)
    monkeypatch.setattr(app.requests, "post", lambda *args, **kwargs: sent.append(args) or _Response({}))
    response = app.app.test_client().post("/api/training/interrupt", json={})
    assert response.status_code == status
    assert bool(sent) is (status == 200)
    assert ("interrupt_requested_at" in app.load_training_state()) is (status == 200)


def test_interrupted_training_is_recorded_as_interrupted(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "TRAINING_STATE_FILE", tmp_path / "training.json")
    app.save_training_state({"active": True, "queued": True, "job_id": "j1", "started_at": 1.0, "history": []})

    def train(endpoint, payload, timeout):
        with app.TRAINING_LOCK:  # what /api/training/interrupt records while the run is going
            app.save_training_state({**app.load_training_state(), "interrupt_requested_at": 5.0})
        return {"info": "train embedding complete: filename: /x/e.pt error: None"}

    monkeypatch.setattr(app, "a1111_post_json", train)
    app.run_a1111_training_job("embedding", {"data_root": "/x"}, "j1")
    state = app.load_training_state()
    assert state["active"] is False and state["interrupted"] is True
    assert state["history"][-1]["interrupted"] is True


def test_detail_daemon_units_never_run_hires_only(monkeypatch):
    monkeypatch.setitem(app._RUNTIME_PERFORMANCE_CACHE, "options", {"detail_daemon_count": 2})
    args = app.detail_daemon_script_args({"enabled": True, "hires": True, "mode": "cond", "amount": 0.3})
    # script enabled, then per unit: active, hires, mode, start, end, bias, amount, exponent, start_offset, end_offset, fade, smooth
    assert len(args) == 1 + 2 * 12
    assert args[:4] == [True, True, False, "cond"] and args[7] == 0.3
    assert args[13:15] == [False, False]
    assert "hires" not in app.detail_daemon_from_parameters({"Detail Daemon": "D1:1,1,cond,0.3,0.2,0.8,0.5,1,0,0,0,1"})


def test_deleted_original_reuses_its_installed_fix(monkeypatch, tmp_path):
    fixed = tmp_path / "Z_FIX.safetensors"
    fixed.write_bytes(b"fixed")
    available = app.lora_choice_map([{"name": "Z_FIX", "path": str(fixed)}])
    monkeypatch.setattr(app, "lora_choice_map", lambda choices=None: available)
    monkeypatch.setattr(app, "load_lora_normalization_index", lambda: {"entries": {}})
    monkeypatch.setattr(app, "validate_lora_safetensors", lambda path, **kwargs: {"sha256": "x", "tensor_count": 1, **app.lora_stat(path)})
    swapped, results = app.ensure_loras_have_valid_fixes([{"name": "Z", "te": 0.6, "unet": 0.6}])
    assert swapped == [{"name": "Z_FIX", "te": 0.6, "unet": 0.6}] and results[0]["status"] == "reused"


def test_results_come_back_in_the_response_when_a1111_does_not_save():
    assert app.saved_result_format({"samples_save": False, "samples_format": "png", "export_for_4chan": False}) is None


def test_watchdog_is_fed_while_a_generation_waits(monkeypatch):
    ticks = []
    monkeypatch.setattr(app, "_WATCHDOG_TICK_SECONDS", 0.02)
    monkeypatch.setattr(app, "fetch_a1111_progress_cached", lambda: ticks.append(1) or {})
    monkeypatch.setattr(app, "_post_a1111_generation", lambda *args: app.time.sleep(0.15) or _Response({"images": [], "info": "{}"}))
    app.run_a1111_generation("txt2img", {}, model=None)
    fed = len(ticks)
    app.time.sleep(0.1)
    assert fed >= 3 and len(ticks) == fed  # ticks while waiting, none after


def test_results_are_found_where_a1111_says_it_saved_them(monkeypatch, tmp_path):
    """Its configured folders are relative to the webui's; ones set by hand may be absolute."""
    monkeypatch.setattr(app, "WEBUI_ROOT", tmp_path)
    saved = tmp_path / "outputs" / "img2img-images" / "1.png"
    saved.parent.mkdir(parents=True)
    saved.touch()
    assert app.map_a1111_output_path("outputs/img2img-images/1.png") == app.map_a1111_output_path(str(saved)) == saved
    assert app.map_a1111_output_path("outputs/img2img-images/2.png") is None and app.map_a1111_output_path(None) is None
