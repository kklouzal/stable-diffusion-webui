"""The video engine: ComfyUI's model code as a headless child process of the webui.

It is a process of its own because it needs other versions of some packages than the webui (they are in its `packages`
folder, which only this process gets to see), and because its end returns all of its memory: on the GB10 the GPU shares
system memory with everything else on the machine. One thread uses an Engine; `running` and `model_id` may be read by any.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import requests
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from modules.video.models import MODELS, Model, preparing_graph

ENGINE_GB = 24  # either model works in this; LTX is about a fifth slower than with plenty
LEAST_FREE_GB = 8  # what a machine with little free memory still keeps
READY_SECONDS = 180
CANCEL_SECONDS = 20  # an engine that has not stopped a cancelled job by then is stopped itself
log = logging.getLogger(__name__)


class JobFailed(Exception):
    """The job cannot be finished; the text is shown to the user."""


class Cancelled(Exception):
    pass


def memory_gb(entry: str) -> float:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(entry + ":")) / 2**20


def available_memory_gb() -> float:
    return memory_gb("MemAvailable")


def engine_error(data: dict) -> str:
    details = [f"{node}: {error.get('message')} {error.get('details') or ''}".strip()
               for node, entry in (data.get("node_errors") or {}).items() for error in entry.get("errors") or []]
    return "; ".join(details)[:500] or str((data.get("error") or {}).get("message") or "unknown error")


class Engine:
    """program: the ComfyUI folder. models: the video models. work: a folder of its own for pictures and videos in the making.
    keep_free_gb: the memory it should leave to other programs, asked at every start; it drops idle models rather than use that."""

    def __init__(self, program: Path, models: Path, work: Path, keep_free_gb: Callable[[], float]):
        self.program, self.models, self.work, self.keep_free_gb = program, models, work, keep_free_gb
        self.process = None
        self.model_id = None  # the model that made the last video, which the engine may still hold in memory
        self.prepared = False
        self.leaves_gb = 0.0  # the memory this process leaves to other programs
        self.address = ""
        self.client = secrets.token_hex(8)
        self.http = requests.Session()
        self.http.trust_env = False  # no proxy for this machine

    @property
    def running(self) -> bool:
        process = self.process
        return process is not None and process.poll() is None

    def holds_gb(self) -> float:
        """Ordinary memory of the process, about all that one without a video yet takes."""
        with contextlib.suppress(OSError, StopIteration, AttributeError), open(f"/proc/{self.process.pid}/status") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("RssAnon:")) / 2**20
        return 0.0

    def memory_to_leave(self, free_gb: float) -> float:
        """What the engine must leave free: keep_free_gb, or less where that would not leave ENGINE_GB for the engine."""
        return max(LEAST_FREE_GB, min(self.keep_free_gb(), free_gb - ENGINE_GB))

    def drop_file_cache(self) -> None:
        """The engine reads model files past the system's file cache. What a download or a copy has left of them there would
        only delay its requests for memory."""
        for path in {self.models / name for model in MODELS.values() for name in model.files}:
            with contextlib.suppress(OSError), open(path, "rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def start(self) -> None:
        """Starts the engine unless it runs; refuses when the machine has too little memory for a video."""
        free_gb = available_memory_gb() + self.holds_gb()
        if self.running and (self.model_id is not None or abs(self.memory_to_leave(free_gb) - self.leaves_gb) < 2):
            return  # one that has made nothing yet starts anew when the machine's free memory has changed since
        self.stop()
        if free_gb < ENGINE_GB + LEAST_FREE_GB:
            raise JobFailed(f"Not enough free memory: a video needs about {ENGINE_GB + LEAST_FREE_GB} GB and {free_gb:.0f} GB is free. "
                            "Stop another program that holds a lot of memory, then try again.")
        for name in ("input", "output", "temp", "user"):
            shutil.rmtree(self.work / name, ignore_errors=True)
            (self.work / name).mkdir(parents=True)
        self.drop_file_cache()
        self.leaves_gb = self.memory_to_leave(free_gb)
        with socket.create_server(("127.0.0.1", 0)) as free_port:
            port = free_port.getsockname()[1]
        self.address = f"127.0.0.1:{port}"
        # The allocator setting is meant for the webui: the engine brings an allocator of its own.
        environment = {name: value for name, value in os.environ.items() if name != "PYTORCH_ALLOC_CONF"} | {"PYTHONPATH": str(self.program / "packages")}
        self.process = subprocess.Popen([
            "choom", "-n", "1000", "--",  # when the machine runs out of memory, the engine goes before the webui or anything else
            "setpriv", "--pdeathsig", "KILL",  # and it never outlives the thread that uses it
            sys.executable, str(self.program / "main.py"), "--listen", "127.0.0.1", "--port", str(port),
            "--models-directory", str(self.models), "--input-directory", str(self.work / "input"),
            "--output-directory", str(self.work / "output"), "--temp-directory", str(self.work / "temp"),
            "--user-directory", str(self.work / "user"), "--front-end-root", str(self.program / "no-web-page"),
            "--disable-all-custom-nodes", "--whitelist-custom-nodes", "gb10_speed",
            "--disable-partner-nodes", "--disable-assets", "--disable-product-tips",
            # the engine leaves another sixteenth of the machine's memory of its own accord
            "--vram-headroom", f"{max(0.0, self.leaves_gb - memory_gb('MemTotal') / 16):.1f}",
            "--database-url", "sqlite:///:memory:"], cwd=self.work, env=environment, start_new_session=True)
        deadline = time.monotonic() + READY_SECONDS
        while time.monotonic() < deadline:
            if not self.running:
                raise JobFailed("The video engine did not start; the server's log says why")
            with contextlib.suppress(requests.RequestException):
                if self.http.get(f"http://{self.address}/api/queue", timeout=5).ok:
                    return
            time.sleep(0.1)
        self.stop()
        raise JobFailed(f"The video engine did not answer within {READY_SECONDS} seconds")

    def stop(self) -> None:
        self.model_id, self.prepared = None, False
        if self.running:
            for sig, patience in ((signal.SIGTERM, 15), (signal.SIGKILL, 15)):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, sig)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.process.wait(patience)
                    break
        self.process = None

    def post(self, path: str, body: dict, timeout: float = 60) -> dict:
        response = self.http.post(f"http://{self.address}/api/{path}", json=body, timeout=timeout)
        data = {}
        with contextlib.suppress(ValueError):
            data = response.json()
        if response.status_code != 200:
            log.error("video engine, %s: %s", path, response.text[:4000])
            raise JobFailed(f"The video engine refused the job: {engine_error(data)}")
        return data

    def prepare(self, model: Model) -> None:
        """Has a fresh engine set up the model that the first video will probably use, 2 seconds that nobody then waits for.
        The weights stay on the disk, and no GPU memory is taken."""
        if self.model_id is not None or self.prepared or model.missing(self.models):
            return
        prompt_id = self.post("prompt", {"prompt": preparing_graph(model)})["prompt_id"]
        deadline = time.monotonic() + READY_SECONDS
        while self.running:
            if time.monotonic() > deadline:
                raise JobFailed(f"The video engine did not set up {model.id} within {READY_SECONDS} seconds")
            if entry := self.http.get(f"http://{self.address}/api/history/{prompt_id}", timeout=60).json().get(prompt_id):
                if entry["status"]["status_str"] != "success":
                    raise JobFailed(f"The video engine could not set up {model.id}: {json.dumps(entry['status'])[:2000]}")
                self.prepared = True
                return
            time.sleep(0.1)
        raise JobFailed(self.ended())

    def ended(self) -> str:
        """What to say about an engine that is gone, or whose connection is."""
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(5)
        code = self.process.poll()
        log.error("the video engine ended during a job, exit code %s", code)
        return "The video engine stopped unexpectedly" + (", most likely because memory ran out" if code == -signal.SIGKILL else "; the server's log says why")

    def run(self, graph: dict, job) -> Path:
        """Runs a graph to its end and returns the file its "save" node wrote. job hears of the progress (enter, advance, skip) and may
        ask for the end (cancel_requested)."""
        with connect(f"ws://{self.address}/api/ws?clientId={self.client}", max_size=None, close_timeout=5, proxy=None) as events:
            prompt_id = self.post("prompt", {"prompt": graph, "client_id": self.client})["prompt_id"]
            cancelled_at = path = None
            while True:
                if job.cancel_requested:
                    cancelled_at = cancelled_at or time.monotonic()
                    if time.monotonic() - cancelled_at > CANCEL_SECONDS:
                        self.stop()
                        raise Cancelled
                    with contextlib.suppress(requests.RequestException, JobFailed):  # an engine that hangs may not answer
                        self.post("interrupt", {"prompt_id": prompt_id}, timeout=5)  # again each time: it is ignored until the graph runs
                try:
                    message = events.recv(timeout=1)
                except TimeoutError:
                    if not self.running:
                        raise JobFailed(self.ended()) from None
                    continue
                except ConnectionClosed:
                    raise JobFailed(self.ended()) from None
                if not isinstance(message, str):
                    continue
                event = json.loads(message)
                data = event.get("data") or {}
                if data.get("prompt_id") != prompt_id:
                    continue
                if event["type"] == "executing":
                    if data.get("node") is None:  # the engine is done with the job; without a result only after an interrupt
                        raise Cancelled
                    job.enter(data["node"])
                elif event["type"] == "speed_skipped":  # by modules/video/speed/steps.py
                    job.skip()
                elif event["type"] == "progress":
                    job.advance(data.get("node"), data["value"], data["max"])
                elif event["type"] == "executed" and data.get("node") == "save":
                    saved = data["output"]["images"][0]
                    path = self.work / "output" / saved["subfolder"] / saved["filename"]
                elif event["type"] == "execution_error":
                    log.error("video engine, %s: %s\n%s", data.get("node_id"), data.get("exception_message"), "".join(data.get("traceback") or []))
                    if "out of memory" in str(data.get("exception_message")).lower() or "OutOfMemory" in str(data.get("exception_type")):
                        raise JobFailed("Not enough memory for this video: choose a smaller size or a shorter length")
                    raise JobFailed(f"The video engine failed: {str(data.get('exception_message')).strip()[:300]}")
                elif event["type"] == "execution_success":
                    return path
