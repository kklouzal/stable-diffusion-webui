"""The image-to-video service: a small JSON API in front of a headless ComfyUI process.

Jobs run one at a time. The engine process starts when someone asks for the models, or with the first job, and stops after
VIDEO_IDLE_SECONDS without a job, which returns all of its memory: on the GB10 the GPU shares system memory with everything else on the machine.
"""
import asyncio
import base64
import binascii
import collections
import contextlib
import datetime
import hashlib
import io
import json
import logging
import os
import re
import secrets
import shutil
import signal
import time
from pathlib import Path

import aiohttp
from aiohttp import web
from PIL import Image, ImageOps

from models import MAX_SEED, MODELS, PHASES, InvalidRequest, Model, VideoRequest, build_graph, preparing_graph

MODEL_ROOT = Path(os.environ.get("VIDEO_MODEL_ROOT", "/models"))
OUTPUT_ROOT = Path(os.environ.get("VIDEO_OUTPUT_ROOT", "/outputs"))
RUN_ROOT = Path(os.environ.get("VIDEO_RUN_ROOT", "/opt/video/run"))
ENGINE_ROOT = Path(os.environ.get("VIDEO_ENGINE_ROOT", "/opt/video/engine"))
PORT = int(os.environ.get("VIDEO_PORT", "7861"))  # on this machine only: the controller is the one client
ENGINE_PORT = int(os.environ.get("VIDEO_ENGINE_PORT", "8188"))
IDLE_SECONDS = float(os.environ.get("VIDEO_IDLE_SECONDS", "600"))
KEEP_FREE_GB = float(os.environ.get("VIDEO_KEEP_FREE_GB", "20"))  # the engine drops idle models rather than use this memory
ENGINE_GB = 24  # either model works in this; LTX is about a fifth slower than with plenty
LEAST_FREE_GB = 8  # what a machine with little free memory still keeps
ENGINE_READY_SECONDS = 180
CANCEL_SECONDS = 20  # an engine that has not stopped a cancelled job by then is stopped itself
MAX_WAITING = 10
MAX_JOBS_KEPT = 50
MAX_BODY_BYTES = 200 * 2**20
MAX_IMAGE_PIXELS = 64_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
log = logging.getLogger("video")


class JobFailed(Exception):
    """The job cannot be finished; the text is shown to the user."""


class Cancelled(Exception):
    pass


def memory_gb(entry: str) -> float:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(entry + ":")) / 2**20


def available_memory_gb() -> float:
    return memory_gb("MemAvailable")


def drop_file_cache() -> None:
    """The engine reads model files past the system's file cache.  What a download or a copy has left of them there would only delay its requests for memory."""
    for path in {MODEL_ROOT / name for model in MODELS.values() for name in model.files}:
        with contextlib.suppress(FileNotFoundError), open(path, "rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def memory_to_leave(free_gb: float) -> float:
    """What the engine must leave free: KEEP_FREE_GB, or less where that would not leave ENGINE_GB for the engine."""
    return max(LEAST_FREE_GB, min(KEEP_FREE_GB, free_gb - ENGINE_GB))


def decode_image(value, label: str, size: tuple[int, int]) -> Image.Image:
    """The picture cropped and scaled to the video's size, so that a waiting job holds no more than that."""
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{label} is missing")
    try:
        data = base64.b64decode(value.partition(",")[2] if value.startswith("data:") else value, validate=True)
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            image = ImageOps.exif_transpose(image)
            if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
                image = image.convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
            return ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS)
    except (binascii.Error, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidRequest(f"{label} is not a picture this service can read") from exc


class Engine:
    """The ComfyUI child process and one websocket to it."""

    def __init__(self):
        self.process = None
        self.model_id = None  # the model that made the last video, which the engine may still hold in memory
        self.prepared = False
        self.leaves_gb = 0.0  # the memory this process leaves to other programs
        self.client = secrets.token_hex(8)
        self.url = f"http://127.0.0.1:{ENGINE_PORT}/api"
        self.http = None
        self.changing = asyncio.Lock()  # held while the process is started or stopped

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.returncode is None

    def holds_gb(self) -> float:
        """Ordinary memory of the process, about all that one without a video yet takes."""
        with contextlib.suppress(OSError, StopIteration), open(f"/proc/{self.process.pid}/status") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("RssAnon:")) / 2**20
        return 0.0

    async def start(self) -> None:
        """Starts the engine unless it runs; refuses when the machine has too little memory for a video."""
        async with self.changing:
            free_gb = await asyncio.to_thread(available_memory_gb)
            if self.running and (self.model_id is not None or abs(memory_to_leave(free_gb + self.holds_gb()) - self.leaves_gb) < 2):
                return  # one that has done nothing yet starts anew when the machine's free memory has changed since
            await self.end()
            if free_gb < ENGINE_GB + LEAST_FREE_GB:
                raise JobFailed(f"Not enough free memory: a video needs about {ENGINE_GB + LEAST_FREE_GB} GB and {free_gb:.0f} GB is free. "
                                "Stop another program that holds a lot of memory, then try again.")
            for name in ("input", "output", "temp", "user"):
                shutil.rmtree(RUN_ROOT / name, ignore_errors=True)
                (RUN_ROOT / name).mkdir(parents=True)
            await asyncio.to_thread(drop_file_cache)
            self.leaves_gb = memory_to_leave(free_gb)
            self.process = await asyncio.create_subprocess_exec(
                "python", str(ENGINE_ROOT / "main.py"), "--listen", "127.0.0.1", "--port", str(ENGINE_PORT),
                "--models-directory", str(MODEL_ROOT), "--input-directory", str(RUN_ROOT / "input"),
                "--output-directory", str(RUN_ROOT / "output"), "--temp-directory", str(RUN_ROOT / "temp"),
                "--user-directory", str(RUN_ROOT / "user"), "--front-end-root", "/opt/video/no-web-page",
                "--disable-all-custom-nodes", "--whitelist-custom-nodes", "gb10_speed",
                "--disable-partner-nodes", "--disable-assets", "--disable-product-tips",
                # the engine leaves another sixteenth of the machine's memory of its own accord
                "--vram-headroom", f"{max(0.0, self.leaves_gb - memory_gb('MemTotal') / 16):.1f}",
                "--database-url", "sqlite:///:memory:", cwd=RUN_ROOT, start_new_session=True)
            self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))
            deadline = time.monotonic() + ENGINE_READY_SECONDS
            while time.monotonic() < deadline:
                if not self.running:
                    raise JobFailed("The video engine did not start; its log says why")
                with contextlib.suppress(aiohttp.ClientError, asyncio.TimeoutError):
                    async with self.http.get(f"{self.url}/queue") as response:
                        if response.status == 200:
                            return
                await asyncio.sleep(0.1)
            await self.end()
            raise JobFailed(f"The video engine did not answer within {ENGINE_READY_SECONDS} seconds")

    async def prepare(self, model: Model) -> None:
        """Has a fresh engine set up the model that the first video will probably use, 2 seconds that nobody then waits for.  The weights stay on the disk."""
        if self.model_id is None and not self.prepared and not model.missing(MODEL_ROOT):
            self.prepared = True
            await self.post("prompt", {"prompt": preparing_graph(model)})

    async def stop(self) -> None:
        self.model_id = None
        async with self.changing:  # a job that begins meanwhile waits here for the end, then starts a new engine
            await self.end()

    async def end(self) -> None:
        self.model_id, self.prepared = None, False
        if self.http is not None:
            await self.http.close()
            self.http = None
        if self.running:
            for sig, patience in ((signal.SIGTERM, 15), (signal.SIGKILL, 15)):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, sig)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self.process.wait(), patience)
                    break
        self.process = None

    async def post(self, path: str, body: dict) -> dict:
        async with self.http.post(f"{self.url}/{path}", json=body) as response:
            text = await response.text()
            data = {}
            with contextlib.suppress(json.JSONDecodeError):
                data = json.loads(text)
            if response.status != 200:
                log.error("engine %s: %s", path, text[:4000])
                raise JobFailed(f"The video engine refused the job: {engine_error(data)}")
            return data

    async def ended(self) -> str:
        """What to say about an engine that is gone, or whose connection is."""
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.process.wait(), 5)
        log.error("the engine ended during a job, exit code %s", self.process.returncode)
        return "The video engine stopped unexpectedly" + (", most likely because memory ran out" if self.process.returncode == -signal.SIGKILL else "; its log says why")

    async def run(self, graph: dict, job: "Job") -> Path:
        """Runs a graph to its end and returns the file its "save" node wrote."""
        async with self.http.ws_connect(f"{self.url}/ws?clientId={self.client}", max_msg_size=0, timeout=aiohttp.ClientWSTimeout(ws_close=5)) as ws:
            prompt_id = (await self.post("prompt", {"prompt": graph, "client_id": self.client}))["prompt_id"]
            cancelled_at = None
            while True:
                if job.cancel_requested and cancelled_at is None:
                    cancelled_at = time.monotonic()
                    with contextlib.suppress(asyncio.TimeoutError):  # an engine that hangs may not answer
                        await asyncio.wait_for(self.post("interrupt", {"prompt_id": prompt_id}), CANCEL_SECONDS)
                if cancelled_at is not None and time.monotonic() - cancelled_at > CANCEL_SECONDS:
                    await self.stop()
                    raise Cancelled
                try:
                    message = await ws.receive(timeout=1)
                except asyncio.TimeoutError:
                    if not self.running:
                        raise JobFailed(await self.ended()) from None
                    continue
                if message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.ERROR):
                    raise JobFailed(await self.ended())
                if message.type != aiohttp.WSMsgType.TEXT:
                    continue
                event = json.loads(message.data)
                data = event.get("data") or {}
                if data.get("prompt_id") != prompt_id:
                    continue
                if event["type"] == "executing":
                    if data.get("node") is None:  # the engine is done with the job; without a result only after an interrupt
                        raise Cancelled
                    job.enter(data["node"])
                elif event["type"] == "progress":
                    job.advance(data.get("node"), data["value"], data["max"])
                elif event["type"] == "executed" and data.get("node") == "save":
                    saved = data["output"]["images"][0]
                    path = RUN_ROOT / "output" / saved["subfolder"] / saved["filename"]
                elif event["type"] == "execution_error":
                    log.error("engine error in %s: %s\n%s", data.get("node_id"), data.get("exception_message"), "".join(data.get("traceback") or []))
                    if "out of memory" in str(data.get("exception_message")).lower() or "OutOfMemory" in str(data.get("exception_type")):
                        raise JobFailed("Not enough memory for this video: choose a smaller size or a shorter length")
                    raise JobFailed(f"The video engine failed: {str(data.get('exception_message')).strip()[:300]}")
                elif event["type"] == "execution_success":
                    return path


def engine_error(data: dict) -> str:
    details = [f"{node}: {error.get('message')} {error.get('details') or ''}".strip()
               for node, entry in (data.get("node_errors") or {}).items() for error in entry.get("errors") or []]
    return "; ".join(details)[:500] or str((data.get("error") or {}).get("message") or "unknown error")


class Job:
    def __init__(self, request: VideoRequest, start_image: Image.Image, end_image: Image.Image | None):
        self.id = secrets.token_hex(8)
        self.request = request
        self.images = [start_image, end_image]
        self.state = "waiting"  # running, done, failed, cancelled
        self.phase = "Waiting for its turn"
        self.step = self.steps = 0
        self.error = None
        self.file = None
        self.created = time.time()
        self.started = self.finished = None
        self.cancel_requested = False

    @property
    def active(self) -> bool:
        return self.state in ("waiting", "running")

    def enter(self, node: str) -> None:
        if node in PHASES and not self.cancel_requested:
            self.phase = PHASES[node]
            self.step = self.steps = 0

    def advance(self, node: str, value: int, total: int) -> None:
        if node in ("sample", "sample2"):
            self.step, self.steps = int(value), int(total)

    def describe(self) -> dict:
        end = self.finished or time.time()
        return {
            "id": self.id, "state": self.state, "phase": self.phase, "step": self.step, "steps": self.steps, "error": self.error,
            "file": self.file, "created": self.created, "seconds": round(end - self.started, 1) if self.started else 0,
            "settings": self.request.settings(), "cancel_requested": self.cancel_requested,
        }


class Service:
    def __init__(self):
        self.engine = Engine()
        self.jobs = collections.OrderedDict()
        self.wake = asyncio.Event()
        self.expected = False  # a video will probably be asked for soon
        self.usual = self.last_used()  # the model it will probably be made with

    @staticmethod
    def last_used() -> Model:
        """The model of the newest video, or the first in the list."""
        with contextlib.suppress(OSError):
            for day in sorted(OUTPUT_ROOT.glob("*-*-*"), reverse=True):
                if names := sorted(path.stem for path in day.glob("*.mp4")):  # numbered in the order they were made
                    return next((model for model in MODELS.values() if names[-1].endswith(f"-{model.id}")), next(iter(MODELS.values())))
        return next(iter(MODELS.values()))

    def expect(self) -> None:
        """Has the engine started before the first job needs it, 4 seconds that nobody then waits for."""
        self.expected = True
        self.wake.set()

    def waiting(self) -> list[Job]:
        return [job for job in self.jobs.values() if job.state == "waiting"]

    async def work(self) -> None:
        while True:
            self.wake.clear()
            job = next(iter(self.waiting()), None)
            expected, self.expected = self.expected, False
            if job is None and expected:
                try:
                    await self.engine.start()
                    await self.engine.prepare(self.usual)
                except (JobFailed, OSError, aiohttp.ClientError) as exc:
                    log.info("the engine was not made ready ahead of a job: %s", exc)
                    await self.engine.stop()
            elif job is None:
                try:
                    await asyncio.wait_for(self.wake.wait(), IDLE_SECONDS if self.engine.running else None)
                except asyncio.TimeoutError:
                    log.info("idle for %.0f s: stopping the engine to return its memory", IDLE_SECONDS)
                    await self.engine.stop()
            else:
                await self.run(job)

    async def run(self, job: Job) -> None:
        job.state, job.phase, job.started = "running", "Starting the video engine", time.time()
        try:
            await self.engine.start()
            if job.cancel_requested:
                raise Cancelled
            names = []
            for image in job.images:
                if image is None:
                    names.append(None)
                    continue
                # named by content, so that the engine recognises a picture it has already encoded
                name = f"{hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()[:32]}.png"
                await asyncio.to_thread(image.save, RUN_ROOT / "input" / name, compress_level=1)
                names.append(name)
            self.usual = job.request.model
            self.engine.model_id = job.request.model.id
            video = await self.engine.run(build_graph(job.request, *names, prefix=job.id), job)
            job.phase = PHASES["save"]
            job.file = await asyncio.to_thread(self.keep, video, job)
            job.state, job.phase = "done", "Done"
        except Cancelled:
            job.state, job.phase = "cancelled", "Cancelled"
        except Exception as exc:
            log.exception("job %s failed", job.id)
            await self.engine.stop()  # while the job still counts as running, so that its end is the end of the engine too
            job.state, job.phase = "failed", "Failed"
            job.error = str(exc) if isinstance(exc, JobFailed) else f"The video could not be made: {str(exc) or type(exc).__name__}"
        finally:
            job.finished = time.time()
            job.images = []
            for path in (RUN_ROOT / "input").glob("*.png"):
                path.unlink(missing_ok=True)

    @staticmethod
    def keep(video: Path, job: Job) -> str:
        """Moves a finished video into today's output folder, with its settings beside it; returns "<day>/<name>.mp4"."""
        day = OUTPUT_ROOT / datetime.date.today().isoformat()
        day.mkdir(parents=True, exist_ok=True)
        numbers = [int(match[1]) for path in day.iterdir() if (match := re.match(r"(\d{5,})-", path.name))]
        target = day / f"{max(numbers, default=-1) + 1:05}-{job.request.seed}-{job.request.model.id}.mp4"
        partial, settings = target.with_suffix(".part"), target.with_suffix(".json")
        record = job.request.settings() | {"made_in_seconds": round(time.time() - job.started, 1), "created": time.time()}
        try:
            shutil.copyfile(video, partial)
            settings.write_text(json.dumps(record, ensure_ascii=False, indent=1))
            partial.rename(target)
        except OSError:  # most likely a full disk: leave nothing behind
            partial.unlink(missing_ok=True)
            settings.unlink(missing_ok=True)
            raise
        video.unlink()
        return f"{day.name}/{target.name}"


@web.middleware
async def json_errors(request, handler):
    try:
        return await handler(request)
    except InvalidRequest as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except web.HTTPException as exc:
        return web.json_response({"error": exc.reason}, status=exc.status)


SERVICE = web.AppKey("service", Service)


def build_app() -> web.Application:
    service = Service()
    routes = web.RouteTableDef()

    def job_or_404(request) -> Job:
        job = service.jobs.get(request.match_info["id"])
        if job is None:
            raise web.HTTPNotFound(reason="This video job is not known any more")
        return job

    @routes.get("/video/v1/models")
    async def models(request):
        service.expect()
        return web.json_response({"models": [model.describe(MODEL_ROOT) for model in MODELS.values()], "max_seed": MAX_SEED})

    @routes.get("/video/v1/jobs")
    async def jobs(request):
        return web.json_response({"jobs": [job.describe() for job in reversed(service.jobs.values())], "engine_running": service.engine.running,
                                  "loaded_model": service.engine.model_id, "available_memory_gb": round(available_memory_gb(), 1)})

    @routes.post("/video/v1/jobs")
    async def create(request):
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = None
        if not isinstance(body, dict):
            raise InvalidRequest("Expected a JSON object")
        wanted = VideoRequest.parse(body, random_seed=secrets.randbelow(MAX_SEED + 1))
        if missing := wanted.model.missing(MODEL_ROOT):
            raise InvalidRequest(f"{wanted.model.label.split(' ·')[0]} is not downloaded yet ({len(missing)} of {len(wanted.model.files)} files missing)")
        if len(service.waiting()) >= MAX_WAITING:
            raise InvalidRequest(f"{MAX_WAITING} videos are already waiting: let some finish first")
        size = (wanted.width, wanted.height)
        start = await asyncio.to_thread(decode_image, body.get("start_image"), "The start picture", size)
        end = await asyncio.to_thread(decode_image, body["end_image"], "The end picture", size) if body.get("end_image") else None
        job = Job(wanted, start, end)
        service.jobs[job.id] = job
        for old in [old.id for old in service.jobs.values() if not old.active][:max(0, len(service.jobs) - MAX_JOBS_KEPT)]:
            del service.jobs[old]
        service.wake.set()
        return web.json_response({"job": job.describe()})

    @routes.post("/video/v1/jobs/{id}/cancel")
    async def cancel(request):
        job = job_or_404(request)
        if job.state == "waiting":
            job.state, job.phase, job.images = "cancelled", "Cancelled", []
        elif job.state == "running":
            job.cancel_requested, job.phase = True, "Stopping"
        return web.json_response({"job": job.describe()})

    @routes.post("/video/v1/unload")
    async def unload(request):
        if any(job.active for job in service.jobs.values()):
            raise web.HTTPConflict(reason="A video is being made; cancel it first")
        await service.engine.stop()
        return web.json_response({"available_memory_gb": round(available_memory_gb(), 1)})

    async def lifespan(app):
        worker = asyncio.create_task(service.work())
        yield
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker
        await service.engine.stop()

    app = web.Application(client_max_size=MAX_BODY_BYTES, middlewares=[json_errors])
    app[SERVICE] = service
    app.add_routes(routes)
    app.cleanup_ctx.append(lifespan)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(build_app(), host="127.0.0.1", port=PORT, access_log=None)
