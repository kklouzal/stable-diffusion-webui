#!/usr/bin/env python3
"""Runs the container's two programs: A1111, and the controller page that people use it with.

Either is started again when it ends by itself, and the other one stays: the page repeats the generation that a crash of A1111
cost it. Only an A1111 that ends soon after its start ends the container: a deploy (gb10/run.sh) notices that, and Docker spaces
out the attempts. The page can have A1111 restarted, which it does when A1111 hangs: it connects to the socket, sends "restart",
and gets "ok" once A1111 was started again, or the reason why not.
"""
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

STOP_SECONDS = 110  # for A1111 to end by itself; below the 120 s after which `docker stop` (gb10/run.sh) kills the container
KILL_SECONDS = 30  # a killed process stays until the GPU driver lets go of it
SOON_SECONDS = 600  # an A1111 that ends within them does not work; loading and the warm-up take one or two minutes
PAGE_PAUSE_SECONDS = 5  # before a page that ended is started again


def log(text):
    print(f"[supervisor] {text}", flush=True)


class Program:
    def __init__(self, name, command, ended):
        self.name, self.command, self.ended = name, command, ended
        self.process, self.started = None, 0.0

    def start(self):
        self.started = time.monotonic()
        self.process = subprocess.Popen(self.command)
        threading.Thread(target=self._watch, args=(self.process,), daemon=True).start()

    def _watch(self, process):
        process.wait()
        self.ended(self, process)

    def stop(self, seconds):
        """TimeoutExpired when not even a kill ends it."""
        self.process.terminate()
        try:
            self.process.wait(seconds)
        except subprocess.TimeoutExpired:
            log(f"{self.name} did not end within {seconds} s: killing it")
            self.process.kill()
            self.process.wait(KILL_SECONDS)


class Supervisor:
    """All decisions are made by the thread in run(); the others only put events into its queue."""

    def __init__(self, webui, page, socket_path):
        self.events = queue.SimpleQueue()  # its put() may be called from a signal handler
        ended = lambda program, process: self.events.put(("ended", (program, process)))
        self.webui, self.page = Program("A1111", webui, ended), Program("the controller page", page, ended)
        self.socket_path = Path(socket_path)

    def listen(self):
        self.socket_path.unlink(missing_ok=True)
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(self.socket_path))
        self.socket_path.chmod(0o600)
        listener.listen()
        threading.Thread(target=self._accept, args=(listener,), daemon=True).start()

    def _accept(self, listener):
        while True:
            connection, _ = listener.accept()
            with connection:
                try:
                    connection.settimeout(10)
                    if connection.recv(64).strip() != b"restart":
                        answer = "unknown request"
                    else:
                        done = queue.SimpleQueue()
                        self.events.put(("restart", done))
                        answer = done.get()
                    connection.sendall(answer.encode())
                except OSError as exc:  # whoever asked is gone
                    log(f"a request was cut short: {exc}")

    def restart(self):
        log("restarting A1111, as the controller page asked")
        try:
            self.webui.stop(STOP_SECONDS)
        except subprocess.TimeoutExpired:
            return "A1111 did not end, not even when killed"
        self.webui.start()
        return "ok"

    def run(self):
        """Returns A1111's exit status."""
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: self.events.put(("stop", None)))
        self.listen()
        self.webui.start()
        self.page.start()
        while True:
            event, detail = self.events.get()
            if event == "restart":
                detail.put(self.restart())
            elif event == "start page":
                self.page.start()
            elif event == "stop":
                break
            elif event == "ended":
                program, process = detail
                if process is not program.process:
                    continue  # the one that a restart replaced
                log(f"{program.name} ended with status {process.returncode}")
                if program is self.webui:
                    if time.monotonic() - program.started < SOON_SECONDS:
                        break
                    program.start()
                    continue
                threading.Timer(PAGE_PAUSE_SECONDS, self.events.put, [("start page", None)]).start()
        self.page.process.terminate()
        if self.webui.process.poll() is None:
            self.webui.stop(STOP_SECONDS)
        status = self.webui.process.returncode
        return status if status >= 0 else 128 - status


if __name__ == "__main__":
    home = Path(os.environ.get("A1111_HOME", "/opt/stable-diffusion-webui"))
    os.environ["A1111_SUPERVISOR_SOCKET"] = str(home / "tmp" / "supervisor.sock")
    status = Supervisor(["/usr/local/bin/gb10-a1111-launch"], [sys.executable, str(home / "controller" / "app.py")],
                        os.environ["A1111_SUPERVISOR_SOCKET"]).run()
    sys.stdout.flush()
    os._exit(status)  # without waiting for a page that is about to be started again
