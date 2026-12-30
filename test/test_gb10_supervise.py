"""docker/supervise.py, run for real with stand-in programs."""
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "docker" / "supervise.py"
RUN = """
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("supervise", {script!r}); supervise = importlib.util.module_from_spec(spec); spec.loader.exec_module(supervise)
supervise.STOP_SECONDS, supervise.PAGE_PAUSE_SECONDS, supervise.SOON_SECONDS = 2, .1, {soon}
program = lambda name, code: [sys.executable, "-c", f"import os, signal, sys, time; open({folder!r} + '/' + {{name!r}}, 'a').write(f'{{{{os.getpid()}}}}\\\\n'); " + code]
status = supervise.Supervisor(program("webui", {webui!r}), program("page", {page!r}), {folder!r} + "/s").run()
sys.stdout.flush(); os._exit(status)
"""
STAY = "time.sleep(60)"
DEAF = "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"


def wait_for(condition, seconds=10):
    end = time.monotonic() + seconds
    while not (value := condition()):
        assert time.monotonic() < end, "timed out"
        time.sleep(.02)
    return value


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.fixture
def supervised(tmp_path):
    processes = []

    def start(webui=STAY, page=STAY, soon=600):
        process = subprocess.Popen([sys.executable, "-c", RUN.format(script=str(SCRIPT), folder=str(tmp_path), webui=webui, page=page, soon=soon)], stdout=subprocess.PIPE, text=True)
        processes.append(process)
        return process, lambda name: [int(line) for line in (tmp_path / name).read_text().split()] if (tmp_path / name).exists() else []

    yield start
    for process in processes:
        if process.poll() is None:
            process.terminate()
            process.wait(10)


def ask(tmp_path, text=b"restart\n"):
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(10)
        connection.connect(str(tmp_path / "s"))
        connection.sendall(text)
        return connection.recv(100)


@pytest.mark.parametrize("webui", [STAY, DEAF])
def test_a_restart_replaces_a1111_and_leaves_the_page_alone(supervised, tmp_path, webui):
    process, pids = supervised(webui=webui)
    wait_for(lambda: pids("webui") and pids("page"))
    time.sleep(.2)  # the deaf one is deaf by now
    assert ask(tmp_path) == b"ok"
    old, new = wait_for(lambda: len(pids("webui")) == 2 and pids("webui"))
    assert not alive(old) and alive(new)
    assert len(pids("page")) == 1 and process.poll() is None


def test_an_unknown_request_does_nothing(supervised, tmp_path):
    _process, pids = supervised()
    wait_for(lambda: pids("webui") and pids("page"))
    assert ask(tmp_path, b"stop\n") == b"unknown request"
    assert ask(tmp_path, b"restart\n") == b"ok"  # and still answers
    assert (tmp_path / "s").stat().st_mode & 0o777 == 0o600


def test_the_page_is_started_again_when_it_ends(supervised):
    process, pids = supervised(page="sys.exit(1)")
    wait_for(lambda: len(pids("page")) >= 3)
    assert len(pids("webui")) == 1 and process.poll() is None


@pytest.mark.parametrize("code, status", [("sys.exit(3)", 3), ("os.kill(os.getpid(), signal.SIGKILL)", 137)])
def test_a1111_ending_soon_ends_the_container_with_its_status(supervised, code, status):
    process, pids = supervised(webui="time.sleep(.5); " + code)
    assert process.wait(10) == status
    wait_for(lambda: not alive(pids("page")[0]))


def test_a1111_crashing_later_is_started_again_and_the_page_stays(supervised, tmp_path):
    process, pids = supervised(webui="time.sleep(.5); os.kill(os.getpid(), signal.SIGKILL)", soon=.2)
    wait_for(lambda: len(pids("webui")) >= 3)
    assert len(pids("page")) == 1 and process.poll() is None
    assert ask(tmp_path) == b"ok"


def test_stopping_the_container_ends_both(supervised):
    process, pids = supervised(webui="signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); time.sleep(60)")
    wait_for(lambda: pids("webui") and pids("page"))
    time.sleep(.2)
    process.send_signal(signal.SIGTERM)
    assert process.wait(10) == 0
    assert not alive(pids("webui")[0])
    wait_for(lambda: not alive(pids("page")[0]))
