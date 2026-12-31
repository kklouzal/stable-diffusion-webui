"""modules/video/service.py and engine.py against a stand-in engine that sends ComfyUI's events in ComfyUI's order."""
import base64
import io
import json
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")  # for the stand-in

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from modules import call_queue
from modules.video import engine as engine_module
from modules.video import models
from modules.video.service import VideoService

STAND_IN = r'''
import asyncio, json, os, sys, uuid
from aiohttp import web
option = lambda name: sys.argv[sys.argv.index(name) + 1]
sockets, running, interrupted, prepared = {}, [], set(), {}

async def send(client, kind, **data):
    if not sockets[client].closed:
        await sockets[client].send_json({"type": kind, "data": data})

async def execute(job, client, graph):
    text = str(graph)
    running.append(job)
    await send(client, "executing", node="sample", prompt_id=job)
    for step in range(20 if "slow" in text else 2):
        if "crash" in text:
            os._exit(1)
        if job in interrupted:
            await send(client, "execution_interrupted", prompt_id=job, node_id="sample")
            break
        if step and "SpeedSteps" in text:
            await send(client, "speed_skipped", prompt_id=job)  # and no progress: it would come too soon after the last
        else:
            await send(client, "progress", node="sample", value=step + 1, max=8, prompt_id=job)
        await asyncio.sleep(0.05)
    else:
        name = graph["save"]["inputs"]["filename_prefix"] + "_00001_.mp4"
        with open(os.path.join(option("--output-directory"), name), "wb") as f:
            f.write(b"video")
        await send(client, "executed", node="save", prompt_id=job, output={"images": [{"filename": name, "subfolder": ""}]})
        await send(client, "execution_success", prompt_id=job)
    await asyncio.sleep(0.05)
    running.remove(job)
    await send(client, "executing", node=None, prompt_id=job)

async def prompt(request):
    body = await request.json()
    job = str(uuid.uuid4())
    if "ready" in body["prompt"]:
        with open(os.path.join(option("--temp-directory"), "prepared.json"), "w") as f:
            json.dump(body["prompt"], f)
        prepared[job] = {"status": {"status_str": "success"}}
        return web.json_response({"prompt_id": job})
    asyncio.create_task(execute(job, body["client_id"], body["prompt"]))
    return web.json_response({"prompt_id": job})

async def interrupt(request):
    interrupted.add((await request.json())["prompt_id"])
    return web.Response()

async def queue(request):
    return web.json_response({"queue_running": running, "queue_pending": []})

async def history(request):
    job = request.match_info["job"]
    return web.json_response({job: prepared[job]} if job in prepared else {})

async def socket(request):
    ws = sockets[request.query["clientId"]] = web.WebSocketResponse()
    await ws.prepare(request)
    async for _ in ws:
        pass
    return ws

app = web.Application()
app.add_routes([web.post("/api/prompt", prompt), web.post("/api/interrupt", interrupt), web.get("/api/queue", queue), web.get("/api/history/{job}", history), web.get("/api/ws", socket)])
web.run_app(app, host="127.0.0.1", port=int(option("--port")), print=None)
'''


def picture() -> str:
    stream = io.BytesIO()
    Image.new("RGB", (640, 480), "red").save(stream, "PNG")
    return base64.b64encode(stream.getvalue()).decode()


def eventually(question, what: str):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if answer := question():
            return answer
        time.sleep(0.02)
    pytest.fail(f"not within 15 s: {what}")


class Video:
    """The service on a FastAPI app, with the stand-in as its engine."""

    def __init__(self, root: Path, monkeypatch):
        self.root, self.free_gb = root, 100.0
        (root / "program").mkdir()
        (root / "program" / "main.py").write_text(STAND_IN)
        for model in models.MODELS.values():
            for name in model.files:
                (root / "models" / name).parent.mkdir(parents=True, exist_ok=True)
                (root / "models" / name).touch()
        monkeypatch.setattr(engine_module, "available_memory_gb", lambda: self.free_gb)
        self.engine = engine_module.Engine(root / "program", root / "models", root / "work", keep_free_gb=lambda: 20)
        self.service = VideoService(self.engine, root / "outputs", idle_seconds=lambda: 0.6)
        app = FastAPI()
        self.service.add_routes(app)
        self.client = TestClient(app)
        threading.Thread(target=self.service.work, daemon=True).start()

    def get(self, path):
        return self.client.get(f"/sdapi/v1/video/{path}").json()

    def post(self, path, body=None):
        return self.client.post(f"/sdapi/v1/video/{path}", json=body)

    def refused(self, **changes):
        response = self.post("jobs", self.body(**changes))
        return response.status_code, response.json()["detail"]

    @staticmethod
    def body(prompt="waves", **changes):
        return {"model": "ltx-2.5", "prompt": prompt, "width": 640, "height": 512, "seed": 5, "start_image": picture(), **changes}

    def make(self, prompt="waves", **changes):
        response = self.post("jobs", self.body(prompt, **changes))
        assert response.status_code == 200, response.text
        return response.json()["job"]["id"]

    def job(self, job_id):
        return next(job for job in self.get("jobs")["jobs"] if job["id"] == job_id)

    def until(self, job_id, *states):
        return eventually(lambda: (job := self.job(job_id))["state"] in states and job, f"{self.job(job_id)} to be {states}")

    def end(self, job_id):
        return self.until(job_id, "done", "failed", "cancelled")

    def prepared(self):
        """The loaders an engine started early was asked for."""
        self.get("models")
        path = self.root / "work" / "temp" / "prepared.json"
        eventually(lambda: self.engine.prepared, "an engine that is set up")
        graph = json.loads(path.read_text())
        assert set(graph.pop("ready")["inputs"]) == set(graph)
        return graph


@pytest.fixture
def video(tmp_path, monkeypatch):
    video = Video(tmp_path, monkeypatch)
    yield video
    for job in video.get("jobs")["jobs"]:
        video.post(f"jobs/{job['id']}/cancel")
    video.post("unload") if not any(job["state"] == "running" for job in video.get("jobs")["jobs"]) else video.engine.stop()


def test_a_video_is_kept_with_its_settings_and_the_engine_stops_when_idle(video):
    first, second = video.make(), video.make()
    files = [video.end(job)["file"] for job in (first, second)]
    assert [Path(name).name for name in files] == ["00000-5-ltx-2.5.mp4", "00001-5-ltx-2.5.mp4"]
    assert (video.root / "outputs" / files[1]).read_bytes() == b"video"
    assert video.client.get(f"/sdapi/v1/video/jobs/{second}/file").content == b"video"
    settings = json.loads((video.root / "outputs" / files[1]).with_suffix(".json").read_text())
    assert (settings["prompt"], settings["seed"], settings["frames"]) == ("waves", 5, 121)
    assert video.get("jobs")["engine_running"]
    eventually(lambda: not video.get("jobs")["engine_running"], "the idle engine to stop")
    assert video.end(video.make())["state"] == "done"  # and it starts again


def test_the_steps_easycache_left_out_are_counted_and_kept(video):
    jobs = [video.end(video.make(model="minimax-h3", easycache=wanted)) for wanted in (True, False)]
    records = [json.loads((video.root / "outputs" / job["file"]).with_suffix(".json").read_text()) for job in jobs]
    assert [job["skipped"] for job in jobs] == [record["skipped_steps"] for record in records] == [1, 0]
    assert [record["easycache"] for record in records] == [True, False]
    assert [job["step"] for job in jobs] == [2, 2]


def test_asking_for_the_models_starts_the_engine_for_the_first_job(video):
    video.get("models")
    early = eventually(lambda: video.engine.running and video.engine.process, "an early engine")
    assert video.end(video.make())["state"] == "done"
    assert video.engine.process is early
    eventually(lambda: not video.get("jobs")["engine_running"], "the idle engine to stop")


def test_an_engine_started_early_starts_anew_when_memory_has_become_scarce(video):
    video.prepared()
    early, video.free_gb = video.engine.process, 36.0
    assert video.end(video.make())["state"] == "done"
    assert video.engine.process is not early
    assert video.engine.leaves_gb == pytest.approx(12, abs=0.2)  # with the little the first engine held


def test_an_engine_started_early_sets_up_the_model_used_last(video):
    assert models.H3_MODEL in str(video.prepared())  # no video yet: the first model of the list
    assert video.end(video.make())["state"] == "done"
    video.post("unload")
    graph = video.prepared()
    request = models.VideoRequest.parse({"model": "ltx-2.5", "prompt": "waves", "width": 640, "height": 512}, random_seed=1)
    job = models.build_graph(request, "a.png", None, "x")
    assert graph == {name: job[name] for name in graph}  # the engine finds the job's own loaders done
    assert {node["class_type"] for node in job.values()} & models.LOADERS == {node["class_type"] for node in graph.values()}
    assert video.service.last_used().id == "ltx-2.5"  # from the files, for a server that has just started


def test_an_engine_that_cannot_start_early_says_why_and_the_next_job_tries_again(video):
    video.free_gb = 10.0
    video.get("models")
    assert "Not enough free memory" in eventually(lambda: video.get("jobs")["engine_error"], "the reason")
    video.free_gb = 100.0
    assert video.end(video.make())["state"] == "done"
    assert video.get("jobs")["engine_error"] is None


def test_changing_the_model_keeps_the_engine(video):
    assert video.end(video.make())["state"] == "done"
    process = video.engine.process
    assert video.end(video.make(model="minimax-h3"))["state"] == "done"
    assert video.engine.process is process
    assert video.get("jobs")["loaded_model"] == "minimax-h3"


def test_the_engine_gets_packages_of_its_own_and_goes_first_when_memory_runs_out(video, monkeypatch):
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    video.prepared()
    process = Path("/proc", str(video.engine.process.pid))
    environment = (process / "environ").read_text().split("\0")
    assert f"PYTHONPATH={video.root}/program/packages" in environment
    assert not any(entry.startswith("PYTORCH_ALLOC_CONF=") for entry in environment)
    assert (process / "oom_score_adj").read_text().strip() == "1000"
    assert Path("/proc/self/oom_score_adj").read_text().strip() != "1000"


def test_pictures_and_videos_take_turns(video):
    picture_done = threading.Event()

    def make_a_picture():
        with call_queue.queue_lock, call_queue.gpu_turn(lambda: None):
            picture_started.set()
            picture_done.wait(15)

    picture_started = threading.Event()
    threading.Thread(target=make_a_picture).start()
    assert picture_started.wait(5)
    first, second = video.make(), video.make("slow")
    eventually(lambda: video.job(first)["phase"] == "Waiting for a picture to finish", "the first video to wait")
    assert video.post(f"jobs/{first}/cancel").json()["job"]["state"] == "cancelled"  # at once, not after the picture
    video.get("models")
    assert not video.engine.running  # nothing starts beside a picture
    picture_done.set()
    video.until(second, "running")
    assert not call_queue.gpu_lock.acquire(blocking=False)
    assert call_queue.queue_lock.acquire(blocking=False)  # settings can be changed during a video
    call_queue.queue_lock.release()
    waited = []
    with call_queue.gpu_turn(lambda: waited.append(video.job(second)["state"])):
        assert waited == ["running"] and video.job(second)["state"] == "done"
    assert video.job(first)["file"] is None


def test_cancel_stops_only_that_job(video):
    running, waiting, last = video.make("slow"), video.make(), video.make()
    video.until(running, "running")
    for job_id in (waiting, running):
        video.post(f"jobs/{job_id}/cancel")
    assert video.end(running)["state"] == "cancelled"
    assert video.end(waiting)["state"] == "cancelled"
    assert video.end(last)["state"] == "done"
    assert list((video.root / "work" / "input").iterdir()) == []
    assert video.client.get(f"/sdapi/v1/video/jobs/{running}/file").status_code == 404


def test_a_crashed_engine_fails_its_job_and_the_next_one_runs(video):
    crashed, following = video.make("crash"), video.make()
    assert "stopped unexpectedly" in video.end(crashed)["error"]
    assert video.end(following)["state"] == "done"


def test_an_engine_that_ends_while_idle_holds_nothing_any_more(video):
    assert video.end(video.make())["state"] == "done"
    video.engine.process.kill()
    eventually(lambda: not video.get("jobs")["engine_running"], "the engine to end")
    assert video.get("jobs")["loaded_model"] is None
    assert video.end(video.make())["state"] == "done"


def test_a_file_that_cannot_be_removed_does_not_end_the_worker(video, monkeypatch):
    unlink = Path.unlink

    def refuse(path, missing_ok=False):
        if path.suffix == ".png":
            raise PermissionError(path)
        unlink(path, missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)
    assert [video.end(job)["state"] for job in (video.make(), video.make())] == ["done", "done"]


def test_a_job_cancelled_as_it_begins_to_wait_stays_cancelled(video):
    running = video.make("slow")
    video.until(running, "running")
    waiting = video.service.job(video.make())
    assert video.post(f"jobs/{waiting.id}/cancel").json()["job"]["phase"] == "Cancelled"
    video.service.wait_for_picture(waiting)
    assert (waiting.state, waiting.phase) == ("cancelled", "Cancelled")
    assert video.end(running)["state"] == "done"


def test_an_unload_outdates_an_earlier_wish_for_a_video(video, monkeypatch):
    video.prepared()
    preparing, go_on = threading.Event(), threading.Event()
    monkeypatch.setattr(video.engine, "prepare", lambda model: preparing.set() or go_on.wait(15))
    video.get("models")
    assert preparing.wait(5)
    video.get("models")  # while the worker is busy with the wish before
    unloading = threading.Thread(target=video.post, args=("unload",))
    unloading.start()
    eventually(lambda: video.service.unloads, "the request to unload")
    preparing.clear()
    go_on.set()
    unloading.join(15)
    assert not preparing.wait(1) and not video.engine.running


def test_unload_stops_the_engine_but_not_a_video(video):
    job = video.make("slow")
    video.until(job, "running")
    assert video.post("unload").status_code == 409
    assert video.end(job)["state"] == "done"
    assert video.post("unload").status_code == 200
    assert not video.get("jobs")["engine_running"]
    for pause in (0, 0.05, 0.3):  # also while it starts early, and with a job right behind
        video.get("models")
        time.sleep(pause)
        assert video.post("unload").status_code == 200
        assert video.end(video.make())["state"] == "done"


def test_the_engine_leaves_memory_to_other_programs(video):
    assert [video.engine.memory_to_leave(free) for free in (100, 44, 40, 32)] == [20, 20, 16, 8]


def test_too_little_memory_and_bad_requests_are_explained(video, monkeypatch):
    video.free_gb = 10.0
    assert "Not enough free memory" in video.end(video.make())["error"]
    assert video.refused(prompt="") == (400, "Write a prompt first: say what should happen in the video")
    assert video.refused(start_image="bm8=")[0] == 400
    assert video.refused(model=["ltx-2.5"])[0] == 400
    monkeypatch.setattr("modules.video.service.MAX_IMAGE_PIXELS", 1000)
    assert "is too large" in video.refused()[1]
    (video.root / "models" / "vae" / "ltx-2.5-video-vae-bf16.safetensors").unlink()
    assert "not downloaded" in video.refused()[1]
    assert video.post("jobs/0/cancel").status_code == 404


def test_a_picture_behind_a_video_says_so(initialize):
    from modules import sd_models, shared  # noqa: F401  the API module only imports after sd_models
    from modules.api.api import Api

    release, seen = threading.Event(), []

    def make_a_video():
        with call_queue.gpu_turn(lambda: None):
            started.set()
            release.wait(15)

    def make_a_picture():
        with Api._gpu_turn(None):
            seen.append(shared.state.textinfo)

    started = threading.Event()
    threading.Thread(target=make_a_video).start()
    assert started.wait(5)
    picture_thread = threading.Thread(target=make_a_picture)
    picture_thread.start()
    eventually(lambda: shared.state.textinfo == "Waiting for a video to finish", "the picture to say why it waits")
    release.set()
    picture_thread.join(5)
    assert seen == [None]


def test_settings_without_a_value_mean_the_default(initialize, monkeypatch):
    from modules import sd_models, shared  # noqa: F401
    from modules.video import service

    for name in ("video_engine_idle_minutes", "video_keep_free_gb", "outdir_img2vid_videos"):  # null is a value the options API takes
        monkeypatch.setitem(shared.opts.data, name, None)
    installed = service.install(FastAPI())
    assert (installed.idle_seconds(), installed.engine.keep_free_gb()) == (600, 20)
    assert installed.output.name == "img2vid-videos"
