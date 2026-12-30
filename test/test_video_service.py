"""video/service.py against a stand-in engine that sends ComfyUI's events in ComfyUI's order.

The webui's own environment has no reason to carry the service's packages; run this in the video image:
docker run --rm --entrypoint python -v "$PWD:/src:ro" -w /src <video image> -m unittest -v test/test_video_service.py
"""
import asyncio
import base64
import importlib.util
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

if importlib.util.find_spec("aiohttp") is None:
    raise unittest.SkipTest("aiohttp is not installed here")

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

STAND_IN = r'''
import asyncio, json, os, sys
from aiohttp import web
option = lambda name: sys.argv[sys.argv.index(name) + 1]
sockets, running, interrupted = {}, [], set()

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
    job = f"p{id(body)}"
    if "ready" in body["prompt"]:
        with open(os.path.join(option("--temp-directory"), "prepared.json"), "w") as f:
            json.dump(body["prompt"], f)
        return web.json_response({"prompt_id": job})
    asyncio.create_task(execute(job, body["client_id"], body["prompt"]))
    return web.json_response({"prompt_id": job})

async def interrupt(request):
    interrupted.add((await request.json())["prompt_id"])
    return web.Response()

async def queue(request):
    return web.json_response({"queue_running": running, "queue_pending": []})

async def socket(request):
    ws = sockets[request.query["clientId"]] = web.WebSocketResponse()
    await ws.prepare(request)
    async for _ in ws:
        pass
    return ws

app = web.Application()
app.add_routes([web.post("/api/prompt", prompt), web.post("/api/interrupt", interrupt), web.get("/api/queue", queue), web.get("/api/ws", socket)])
web.run_app(app, host="127.0.0.1", port=int(option("--port")), print=None)
'''


def picture() -> str:
    stream = io.BytesIO()
    Image.new("RGB", (640, 480), "red").save(stream, "PNG")
    return base64.b64encode(stream.getvalue()).decode()


class ServiceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in ("models", "outputs", "run", "engine"):
            (self.root / name).mkdir()
        (self.root / "engine" / "main.py").write_text(STAND_IN)
        os.environ.update(VIDEO_MODEL_ROOT=str(self.root / "models"), VIDEO_OUTPUT_ROOT=str(self.root / "outputs"), VIDEO_RUN_ROOT=str(self.root / "run"),
                          VIDEO_ENGINE_ROOT=str(self.root / "engine"), VIDEO_ENGINE_PORT="18188", VIDEO_IDLE_SECONDS="0.6")
        source = Path(__file__).resolve().parents[1] / "video"
        sys.path.insert(0, str(source))
        self.addCleanup(sys.path.remove, str(source))
        for name in ("service", "models"):
            sys.modules.pop(name, None)
        import service
        self.free_gb = 100.0
        service.available_memory_gb = lambda: self.free_gb
        for model in service.MODELS.values():
            for name in model.files:
                (self.root / "models" / name).parent.mkdir(exist_ok=True)
                (self.root / "models" / name).touch()
        self.app, self.key = service.build_app(), service.SERVICE
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def make(self, prompt="waves", **changes):
        body = {"model": "ltx-2.5", "prompt": prompt, "width": 640, "height": 512, "seed": 5, "start_image": picture(), **changes}
        response = await self.client.post("/video/v1/jobs", json=body)
        data = await response.json()
        return data["job"]["id"] if response.status == 200 else (response.status, data["error"])

    async def status(self):
        return await (await self.client.get("/video/v1/jobs")).json()

    async def until(self, job_id, *states):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            job = next(job for job in (await self.status())["jobs"] if job["id"] == job_id)
            if job["state"] in states:
                return job
            await asyncio.sleep(0.02)
        self.fail(f"still {job}")

    async def test_a_video_is_kept_with_its_settings_and_the_engine_stops_when_idle(self):
        first, second = await self.make(), await self.make()
        done = await self.until(second, "done")
        files = [(await self.until(first, "done"))["file"], done["file"]]
        self.assertEqual([Path(name).name for name in files], ["00000-5-ltx-2.5.mp4", "00001-5-ltx-2.5.mp4"])
        self.assertEqual((self.root / "outputs" / files[1]).read_bytes(), b"video")
        settings = json.loads((self.root / "outputs" / files[1]).with_suffix(".json").read_text())
        self.assertEqual((settings["prompt"], settings["seed"], settings["frames"]), ("waves", 5, 121))
        self.assertTrue((await self.status())["engine_running"])
        await asyncio.sleep(1.5)
        self.assertFalse((await self.status())["engine_running"])
        self.assertEqual((await self.until(await self.make(), "done"))["state"], "done")  # and it starts again

    async def test_asking_for_the_models_starts_the_engine_for_the_first_job(self):
        await self.client.get("/video/v1/models")
        while not (await self.status())["engine_running"]:
            await asyncio.sleep(0.02)
        service = self.app[self.key]
        early = service.engine.process
        self.assertEqual((await self.until(await self.make(), "done", "failed"))["state"], "done")
        self.assertIs(service.engine.process, early)
        await asyncio.sleep(1.5)
        self.assertFalse((await self.status())["engine_running"])  # expected or not, an idle engine stops

    async def test_an_engine_started_early_starts_anew_when_memory_has_become_scarce(self):
        await self.client.get("/video/v1/models")
        while not (await self.status())["engine_running"]:
            await asyncio.sleep(0.02)
        service = self.app[self.key]
        early, self.free_gb = service.engine.process, 36.0
        self.assertEqual((await self.until(await self.make(), "done", "failed"))["state"], "done")
        self.assertIsNot(service.engine.process, early)
        self.assertEqual(service.engine.leaves_gb, 12.0)

    async def prepared(self):
        """The loaders an engine started early was asked for."""
        await self.client.get("/video/v1/models")
        path, deadline = self.root / "run" / "temp" / "prepared.json", time.monotonic() + 15
        while time.monotonic() < deadline:
            await asyncio.sleep(0.05)
            if path.is_file() and (text := path.read_text()):
                graph = json.loads(text)
                self.assertEqual(set(graph.pop("ready")["inputs"]), set(graph))
                return graph
        self.fail("the engine was not asked to set anything up")

    async def test_an_engine_started_early_sets_up_the_model_used_last(self):
        import models
        self.assertIn(models.H3_MODEL, str(await self.prepared()))  # no video yet: the first model of the list
        await self.until(await self.make(), "done")
        await self.client.post("/video/v1/unload")
        graph = await self.prepared()
        request = models.VideoRequest.parse({"model": "ltx-2.5", "prompt": "waves", "width": 640, "height": 512}, random_seed=1)
        job = models.build_graph(request, "a.png", None, "x")
        self.assertEqual(graph, {name: job[name] for name in graph})  # the engine finds the job's own loaders done
        self.assertEqual({node["class_type"] for node in job.values()} & models.LOADERS, {node["class_type"] for node in graph.values()})
        self.assertEqual(self.app[self.key].last_used().id, "ltx-2.5")  # from the files, for a service that has just started

    async def test_changing_the_model_keeps_the_engine(self):
        self.assertEqual((await self.until(await self.make(), "done", "failed"))["state"], "done")
        engine = self.app[self.key].engine.process
        self.assertEqual((await self.until(await self.make(model="minimax-h3"), "done", "failed"))["state"], "done")
        self.assertIs(self.app[self.key].engine.process, engine)
        self.assertEqual((await self.status())["loaded_model"], "minimax-h3")

    async def test_cancel_stops_only_that_job(self):
        running, waiting, last = await self.make("slow"), await self.make(), await self.make()
        await self.until(running, "running")
        for job_id in (waiting, running):
            await self.client.post(f"/video/v1/jobs/{job_id}/cancel")
        self.assertEqual((await self.until(running, "cancelled", "done"))["state"], "cancelled")
        self.assertEqual((await self.until(waiting, "cancelled", "done"))["state"], "cancelled")
        self.assertEqual((await self.until(last, "done", "failed"))["state"], "done")
        self.assertEqual(list((self.root / "run" / "input").iterdir()), [])

    async def test_a_crashed_engine_fails_its_job_and_the_next_one_runs(self):
        crashed, following = await self.make("crash"), await self.make()
        self.assertIn("stopped unexpectedly", (await self.until(crashed, "failed"))["error"])
        self.assertEqual((await self.until(following, "done", "failed"))["state"], "done")

    async def test_a_job_started_while_the_engine_is_being_unloaded_runs(self):
        await self.until(await self.make(), "done")
        unload = asyncio.create_task(self.client.post("/video/v1/unload"))
        await asyncio.sleep(0.01)
        job = await self.make()
        await unload
        self.assertEqual((await self.until(job, "done", "failed"))["state"], "done")

    async def test_an_engine_unloaded_while_it_starts_early_does_not_stop_the_service(self):
        for pause in (0, 0.05, 0.3):
            await self.client.get("/video/v1/models")
            await asyncio.sleep(pause)
            await self.client.post("/video/v1/unload")
            self.assertEqual((await self.until(await self.make(), "done", "failed"))["state"], "done")
            await self.client.post("/video/v1/unload")

    async def test_the_engine_leaves_memory_to_other_programs(self):
        import service
        self.assertEqual([service.memory_to_leave(free) for free in (100, 44, 40, 32)], [20, 20, 16, 8])

    async def test_too_little_memory_and_bad_requests_are_explained(self):
        self.free_gb = 10.0
        self.assertIn("Not enough free memory", (await self.until(await self.make(), "failed"))["error"])
        self.assertEqual((await self.make(prompt=""))[0], 400)
        self.assertEqual((await self.make(start_image="bm8="))[0], 400)
        self.assertEqual((await self.make(model=["ltx-2.5"]))[0], 400)
        (self.root / "models" / "vae" / "ltx-2.5-video-vae-bf16.safetensors").unlink()
        self.assertIn("not downloaded", (await self.make())[1])


if __name__ == "__main__":
    unittest.main()
