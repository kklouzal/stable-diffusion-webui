"""Image to video: the queue of video jobs and their routes, /sdapi/v1/video/*, in the webui's API.

Jobs run one at a time on a thread of their own. Videos and pictures take turns on the GPU (modules/call_queue.gpu_turn).
The engine (modules/video/engine.py) starts when somebody asks for the models, or with the first job, and stops some
minutes after the last video. See docs/gb10/VIDEO.md.
"""
from __future__ import annotations

import base64
import binascii
import collections
import contextlib
import datetime
import hashlib
import io
import json
import logging
import re
import secrets
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path

from fastapi import Body, HTTPException
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from modules import call_queue
from modules.video.engine import Cancelled, Engine, JobFailed, available_memory_gb
from modules.video.models import MAX_SEED, MODELS, PHASES, InvalidRequest, Model, VideoRequest, build_graph

MAX_WAITING = 10
MAX_JOBS_KEPT = 50
MAX_IMAGE_PIXELS = 64_000_000
log = logging.getLogger(__name__)


def decode_image(value, label: str, size: tuple[int, int]) -> Image.Image:
    """The picture cropped and scaled to the video's size, so that a waiting job holds no more than that."""
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{label} is missing")
    try:
        data = base64.b64decode(value.partition(",")[2] if value.startswith("data:") else value, validate=True)
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidRequest(f"{label} is too large: the most is {MAX_IMAGE_PIXELS // 1_000_000} million pixels")
            image.load()
            image = ImageOps.exif_transpose(image)
            if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
                image = image.convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
            return ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS)
    except (binascii.Error, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        if isinstance(exc, InvalidRequest):
            raise
        raise InvalidRequest(f"{label} is not a picture this service can read") from exc


class Job:
    def __init__(self, request: VideoRequest, start_image: Image.Image, end_image: Image.Image | None):
        self.id = secrets.token_hex(8)
        self.request = request
        self.images = [start_image, end_image]
        self.state = "waiting"  # running, done, failed, cancelled
        self.phase = "Waiting for its turn"
        self.step = self.steps = self.skipped = 0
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

    def skip(self) -> None:
        """A step was left out. It counts as done here: the engine tells of its progress at most every tenth of a second, too seldom for such a step."""
        self.skipped += 1
        self.step += 1

    def describe(self) -> dict:
        end = self.finished or time.time()
        return {
            "id": self.id, "state": self.state, "phase": self.phase, "step": self.step, "steps": self.steps, "skipped": self.skipped, "error": self.error,
            "file": self.file, "created": self.created, "seconds": round(end - self.started, 1) if self.started else 0,
            "settings": self.request.settings(), "cancel_requested": self.cancel_requested,
        }


class VideoService:
    """output: the folder for finished videos. idle_seconds: how long the engine stays without a video, asked each time."""

    def __init__(self, engine: Engine, output: Path, idle_seconds: Callable[[], float]):
        self.engine, self.output, self.idle_seconds = engine, output, idle_seconds
        self.jobs: collections.OrderedDict[str, Job] = collections.OrderedDict()
        self.changed = threading.Condition()  # guards the jobs' states and the two requests to the worker below
        self.expected = False  # a video will probably be asked for soon
        self.unloads: list[threading.Event] = []  # set when the engine has ended
        self.engine_error = None  # why the engine could not be made ready
        self.usual = self.last_used()  # the model the next video will probably be made with

    def last_used(self) -> Model:
        """The model of the newest video, or the first in the list."""
        with contextlib.suppress(OSError):
            for day in sorted(self.output.glob("*-*-*"), reverse=True):
                if names := sorted(path.stem for path in day.glob("*.mp4")):  # numbered in the order they were made
                    return next((model for model in MODELS.values() if names[-1].endswith(f"-{model.id}")), next(iter(MODELS.values())))
        return next(iter(MODELS.values()))

    def waiting(self) -> list[Job]:
        return [job for job in self.jobs.values() if job.state == "waiting"]

    # The worker thread, the only one that uses the engine.

    def next_task(self) -> Job | str:
        """Waits for something to do: a job, "prepare" or "stop"."""
        with self.changed:
            while True:
                if self.unloads:
                    return "stop"
                if job := next(iter(self.waiting()), None):
                    return job
                if self.expected:
                    self.expected = False
                    return "prepare"
                if not self.changed.wait(self.idle_seconds() if self.engine.running else None):
                    return "stop"

    def work(self) -> None:
        while True:
            task = self.next_task()
            if task == "stop":
                with self.changed:
                    unloads, self.unloads = self.unloads, []
                self.engine.stop()
                for done in unloads:
                    done.set()
            elif task == "prepare":
                self.prepare()
            else:
                with call_queue.gpu_turn(lambda job=task: self.wait_for_picture(job)):
                    self.run(task)

    def wait_for_picture(self, job: Job) -> None:
        with self.changed:
            if job.state == "waiting":
                job.phase = "Waiting for a picture to finish"

    def prepare(self) -> None:
        """Has the engine ready before the first job needs it, 6 seconds that nobody then waits for."""
        self.engine_error = None
        model = next((model for model in (self.usual, *MODELS.values()) if not model.missing(self.engine.models)), None)
        if model is None or not call_queue.gpu_lock.acquire(blocking=False):
            return  # nothing to make videos with, or a picture is being made: do not slow it down
        call_queue.gpu_lock.release()
        try:
            self.engine.start()
            self.engine.prepare(model)
        except Exception as exc:
            log.warning("the video engine was not made ready ahead of a job: %s", exc)
            self.engine_error = str(exc)
            self.engine.stop()

    def run(self, job: Job) -> None:
        with self.changed:
            if job.state != "waiting":  # cancelled while a picture was made
                return
            job.state, job.phase, job.started = "running", "Starting the video engine", time.time()
        pictures, videos = self.engine.work / "input", self.engine.work / "output"
        try:
            self.engine.start()
            self.engine_error = None
            names = []
            for image in job.images:
                # named by content, so that the engine recognises a picture it has already encoded
                names.append(image and f"{hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()[:32]}.png")
                if image:
                    image.save(pictures / names[-1], compress_level=1)
            if job.cancel_requested:
                raise Cancelled
            self.usual = job.request.model
            self.engine.model_id = job.request.model.id
            video = self.engine.run(build_graph(job.request, *names, prefix=job.id), job)
            job.phase = PHASES["save"]
            job.file = self.keep(video, job)
            state, job.phase = "done", "Done"
        except Cancelled:
            state, job.phase = "cancelled", "Cancelled"
        except Exception as exc:
            log.exception("video job %s failed", job.id)
            self.engine.stop()  # while the job still counts as running, so that its end is the end of the engine too
            state, job.phase = "failed", "Failed"
            job.error = str(exc) if isinstance(exc, JobFailed) else f"The video could not be made: {str(exc) or type(exc).__name__}"
        job.images = []
        for path in (*pictures.glob("*.png"), *videos.glob("*.mp4")):  # also what a cancelled job has left
            with contextlib.suppress(OSError):  # the engine's next start empties the folders in any case
                path.unlink()
        with self.changed:
            job.state, job.finished = state, time.time()

    def keep(self, video: Path, job: Job) -> str:
        """Moves a finished video into today's output folder, with its settings beside it; returns "<day>/<name>.mp4"."""
        day = self.output / datetime.date.today().isoformat()
        day.mkdir(parents=True, exist_ok=True)
        numbers = [int(match[1]) for path in day.iterdir() if (match := re.match(r"(\d{5,})-", path.name))]
        target = day / f"{max(numbers, default=-1) + 1:05}-{job.request.seed}-{job.request.model.id}.mp4"
        partial, settings = target.with_suffix(".part"), target.with_suffix(".json")
        record = job.request.settings() | {"skipped_steps": job.skipped, "made_in_seconds": round(time.time() - job.started, 1), "created": time.time()}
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

    # The API, on the server's threads.

    def add_routes(self, api) -> None:
        api.add_api_route("/sdapi/v1/video/models", self.get_models, methods=["GET"])
        api.add_api_route("/sdapi/v1/video/jobs", self.get_jobs, methods=["GET"])
        api.add_api_route("/sdapi/v1/video/jobs", self.create_job, methods=["POST"])
        api.add_api_route("/sdapi/v1/video/jobs/{job_id}/cancel", self.cancel_job, methods=["POST"])
        api.add_api_route("/sdapi/v1/video/jobs/{job_id}/file", self.get_file, methods=["GET"])
        api.add_api_route("/sdapi/v1/video/unload", self.unload, methods=["POST"])

    def job(self, job_id: str) -> Job:
        if job := self.jobs.get(job_id):
            return job
        raise HTTPException(status_code=404, detail="This video job is not known any more")

    def get_models(self) -> dict:
        """What each model can do. Whoever asks will probably want a video soon, so the engine starts."""
        with self.changed:
            self.expected = True
            self.changed.notify_all()
        return {"models": [model.describe(self.engine.models) for model in MODELS.values()], "max_seed": MAX_SEED}

    def get_jobs(self) -> dict:
        with self.changed:
            jobs = [job.describe() for job in reversed(self.jobs.values())]
        running = self.engine.running  # one that ended by itself holds nothing, whatever the worker still notes about it
        return {"jobs": jobs, "engine_running": running, "engine_prepared": running and self.engine.prepared, "engine_error": self.engine_error,
                "loaded_model": self.engine.model_id if running else None, "available_memory_gb": round(available_memory_gb(), 1)}

    def create_job(self, body: dict = Body(...)) -> dict:
        """The fields of modules/video/models.py VideoRequest, plus start_image and optionally end_image as base64."""
        try:
            wanted = VideoRequest.parse(body, random_seed=secrets.randbelow(MAX_SEED + 1))
            if missing := wanted.model.missing(self.engine.models):
                raise InvalidRequest(f"{wanted.model.label.split(' ·')[0]} is not downloaded yet ({len(missing)} of {len(wanted.model.files)} files missing)")
            size = (wanted.width, wanted.height)
            start = decode_image(body.get("start_image"), "The start picture", size)
            end = decode_image(body["end_image"], "The end picture", size) if body.get("end_image") else None
            job = Job(wanted, start, end)
            with self.changed:
                if len(self.waiting()) >= MAX_WAITING:
                    raise InvalidRequest(f"{MAX_WAITING} videos are already waiting: let some finish first")
                self.jobs[job.id] = job
                for old in [old.id for old in self.jobs.values() if not old.active][:max(0, len(self.jobs) - MAX_JOBS_KEPT)]:
                    del self.jobs[old]
                self.changed.notify_all()
        except InvalidRequest as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job": job.describe()}

    def cancel_job(self, job_id: str) -> dict:
        job = self.job(job_id)
        with self.changed:
            if job.state == "waiting":
                job.state, job.phase, job.images = "cancelled", "Cancelled", []
            elif job.state == "running":
                job.cancel_requested, job.phase = True, "Stopping"
        return {"job": job.describe()}

    def get_file(self, job_id: str) -> FileResponse:
        job = self.job(job_id)
        if not job.file or not (self.output / job.file).is_file():
            raise HTTPException(status_code=404, detail="This job has no finished video")
        return FileResponse(self.output / job.file, media_type="video/mp4", filename=Path(job.file).name)

    def unload(self) -> dict:
        """Stops the engine now, which returns its memory."""
        done = threading.Event()
        with self.changed:
            if any(job.active for job in self.jobs.values()):
                raise HTTPException(status_code=409, detail="A video is being made; cancel it first")
            self.unloads.append(done)
            self.expected = False  # else the engine would start again at once
            self.changed.notify_all()
        done.wait()
        return {"available_memory_gb": round(available_memory_gb(), 1)}


def install(api) -> VideoService:
    """Adds the routes to the webui's API and starts the worker."""
    from modules import paths_internal, shared

    def setting(name: str):
        """The options API may also store null or an empty text: the default then."""
        value = getattr(shared.opts, name)
        return shared.opts.get_default(name) if value in (None, "") else value

    root = Path(paths_internal.script_path)
    engine = Engine(program=root / "repositories" / "ComfyUI", models=Path(paths_internal.models_path) / "Video", work=root / "tmp" / "video",
                    keep_free_gb=lambda: setting("video_keep_free_gb"))
    service = VideoService(engine, output=root / setting("outdir_img2vid_videos"), idle_seconds=lambda: setting("video_engine_idle_minutes") * 60)
    service.add_routes(api)
    threading.Thread(target=service.work, name="video", daemon=True).start()
    return service
