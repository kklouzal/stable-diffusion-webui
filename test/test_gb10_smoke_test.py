"""gb10/smoke-test.sh, run for real against a stand-in API server and stand-in sudo/docker: the in-container check runs
as the app's UID/GID 2323, so what it compiles into the mounted compile cache stays writable by the app."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ["controlnet", "tiled diffusion"]
RESPONSES = {
    "/sdapi/v1/progress": {"progress": 0},
    "/sdapi/v1/sd-models": [],
    "/sdapi/v1/scripts": {"txt2img": EXPECTED, "img2img": []},
    "/sdapi/v1/openclaw/precision-map": {"ok": True, "checkpoint": {"title": "m"}, "summary": {"precision": "bf16"}},
    "/sdapi/v1/openclaw/vae-decode-graphs": {"enabled": True, "cache_size": 0},
}
VIDEO_READY = {"jobs": [], "engine_prepared": True, "engine_error": None, "loaded_model": None}
VIDEO = {
    "/sdapi/v1/video/models": {"models": [{"id": "ltx-2.5", "available": True}, {"id": "minimax-h3", "available": False}]},
    "/sdapi/v1/video/jobs": VIDEO_READY,
    "/sdapi/v1/video/unload": {},
}
PAGE = {"/": {}, "/api/video/options": {"ok": True, "models": []}}
# The warm-up states /sdapi/v1/openclaw/warmup answers in turn; the last one repeats.
WARMUP_STATES = []
REQUESTED = []


class _Api(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        REQUESTED.append(path)
        if path == "/sdapi/v1/openclaw/warmup":
            state = WARMUP_STATES.pop(0) if len(WARMUP_STATES) > 1 else WARMUP_STATES[0]
            body = json.dumps({"mode": "generation-last", "state": state, "seconds": 1.5, "error": "boom" if state == "failed" else None}).encode()
        else:
            body = json.dumps({**RESPONSES, **VIDEO, **PAGE}[path]).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_POST = do_GET

    def log_message(self, *args):
        pass


def _script(path: Path, body: str):
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def _smoke(tmp_path, warmup_states, warmup_timeout="60", image=("controller/app.py", "modules/video")):
    WARMUP_STATES[:] = warmup_states
    REQUESTED.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _script(bin_dir / "sudo", '#!/bin/sh\nexec "$@"\n')
    # Knows what the image has; otherwise records its arguments and the script it is handed on stdin.
    has = [f"/opt/stable-diffusion-webui/{path}" for path in image]
    _script(bin_dir / "docker", f'#!{sys.executable}\nimport json, sys\nif sys.argv[3] == "test": sys.exit(sys.argv[-1] not in {has!r})\njson.dump([sys.argv[1:], sys.stdin.read()], open({str(tmp_path / "exec.json")!r}, "w"))\n')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "DOCKER_BIN": str(bin_dir / "docker"),
           "BASE_URL": f"http://127.0.0.1:{server.server_address[1]}", "CONTROLLER_PORT": str(server.server_address[1]), "EXPECTED_SCRIPTS": ",".join(EXPECTED), "CONTAINER_NAME": "c",
           "WARMUP_TIMEOUT": warmup_timeout}
    try:
        return subprocess.run(["bash", str(ROOT / "gb10" / "smoke-test.sh")], env=env, capture_output=True, text=True, timeout=60)
    finally:
        server.shutdown()


def test_the_container_check_runs_as_the_app_user(tmp_path):
    result = _smoke(tmp_path, ["off"])

    assert result.returncode == 0, result.stderr
    assert "/sdapi/v1/openclaw/warmup: off" in result.stdout
    assert "/sdapi/v1/scripts: ok (2 expected scripts loaded)" in result.stdout
    argv, script = json.loads((tmp_path / "exec.json").read_text(encoding="utf-8"))
    assert argv == ["exec", "-i", "-u", "2323:2323", "c", "python", "-"]
    assert "container dependencies: ok" in script


def test_the_video_engine_is_set_up_and_stopped_again(tmp_path):
    result = _smoke(tmp_path, ["off"])

    assert result.returncode == 0, result.stderr
    assert "/sdapi/v1/video/models: ok (downloaded: ltx-2.5)" in result.stdout and "video engine: ok" in result.stdout
    assert REQUESTED[-1] == "/sdapi/v1/video/unload"


def test_a_video_engine_that_does_not_start_fails(tmp_path, monkeypatch):
    monkeypatch.setitem(VIDEO, "/sdapi/v1/video/jobs", {**VIDEO_READY, "engine_prepared": False, "engine_error": "The video engine did not start"})
    result = _smoke(tmp_path, ["off"])

    assert result.returncode != 0 and "video engine: The video engine did not start" in result.stderr


def test_the_video_engine_is_not_checked_when_memory_is_short(tmp_path, monkeypatch):
    monkeypatch.setitem(VIDEO, "/sdapi/v1/video/jobs", {**VIDEO_READY, "engine_prepared": False, "engine_error": "Not enough free memory: 10 GB"})
    result = _smoke(tmp_path, ["off"])

    assert result.returncode == 0 and "WARNING: video engine not checked" in result.stderr


def test_the_api_checks_wait_for_the_warmup(tmp_path):
    """The precision-map check takes queue_lock, which the warm-up holds: the smoke test waits for it to finish."""
    result = _smoke(tmp_path, ["pending", "running", "succeeded"])

    assert result.returncode == 0, result.stderr
    assert "/sdapi/v1/openclaw/warmup: succeeded (mode=generation-last, seconds=1.5)" in result.stdout
    assert REQUESTED[:4] == ["/sdapi/v1/openclaw/warmup"] * 3 + ["/sdapi/v1/progress"]


def test_a_failed_warmup_is_reported_but_does_not_fail_the_smoke_test(tmp_path):
    result = _smoke(tmp_path, ["failed"])

    assert result.returncode == 0, result.stderr
    assert "WARNING: /sdapi/v1/openclaw/warmup: failed: boom" in result.stderr


def test_a_warmup_still_running_after_the_timeout_fails(tmp_path):
    result = _smoke(tmp_path, ["running"], warmup_timeout="0")

    assert result.returncode != 0
    assert "/sdapi/v1/openclaw/warmup: still running after 0 s" in result.stderr
    assert "/sdapi/v1/openclaw/precision-map" not in REQUESTED


def test_the_controller_page_has_to_answer(tmp_path, monkeypatch):
    assert "controller page: ok" in _smoke(tmp_path, ["done"]).stdout
    assert {"/", "/api/video/options"} <= set(REQUESTED)
    monkeypatch.setitem(PAGE, "/api/video/options", {"ok": False, "error": "A1111 is not running"})
    (tmp_path / "second").mkdir()
    assert _smoke(tmp_path / "second", ["done"]).returncode != 0


def test_an_older_image_is_only_checked_for_what_it_has(tmp_path, monkeypatch):
    """Going back to it would otherwise fail its smoke test and end in the newer image again."""
    for path in list(PAGE):
        monkeypatch.delitem(PAGE, path)
    for path in list(VIDEO):
        monkeypatch.delitem(VIDEO, path)
    result = _smoke(tmp_path, ["done"], image=())
    assert result.returncode == 0, result.stderr
    assert "controller page: not in this image" in result.stdout and "video engine: not in this image" in result.stdout
