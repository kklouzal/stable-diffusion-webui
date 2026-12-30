import io
import json

import pytest
import requests
from PIL import Image

import app


class Answer:
    def __init__(self, body, status=200):
        self.status_code = status
        self.ok = status < 400
        self._body = body

    def json(self):
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


JOB = {"id": "0123456789abcdef", "state": "waiting", "file": None}


@pytest.fixture
def service(monkeypatch):
    """Records calls to A1111's video API; ``service.answers`` maps "METHOD path" to what it returns or raises."""
    class Service:
        calls = []
        answers = {}

    recorded = Service()
    recorded.calls, recorded.answers = [], {}

    def request(method, url, json=None, timeout=None):
        path = url.removeprefix(f"{app.A1111_URL}/sdapi/v1/video/")
        recorded.calls.append((method, path, json))
        answer = recorded.answers[f"{method} {path}"]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(app.requests, "request", request)
    return recorded


@pytest.fixture
def client():
    return app.app.test_client()


def picture(size=(40, 20), color="red"):
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, "PNG")
    stream.seek(0)
    return stream


def sent_image(body, key):
    return Image.open(io.BytesIO(app.base64.b64decode(body[key])))


def test_generate_sends_the_settings_and_both_pictures(client, service):
    service.answers["POST jobs"] = Answer({"job": JOB})
    response = client.post("/api/video/generate", data={
        "settings": json.dumps({"model": "minimax-h3", "prompt": "waves"}),
        "image": (picture(), "start.png"), "input_rotation": "90", "end_image": (picture((30, 30), "blue"), "end.png"),
    })
    assert response.status_code == 200, response.json
    assert response.json["job"] == {**JOB, "url": None}
    (_, _, body), = service.calls
    assert (body["model"], body["prompt"]) == ("minimax-h3", "waves")
    assert sent_image(body, "start_image").size == (20, 40)  # turned as shown on the page
    assert sent_image(body, "end_image").size == (30, 30)


@pytest.mark.parametrize("settings", [None, "[]", "{"])
def test_generate_without_settings_is_refused(client, service, settings):
    data = {"image": (picture(), "start.png"), **({} if settings is None else {"settings": settings})}
    assert client.post("/api/video/generate", data=data).status_code == 400
    assert service.calls == []


@pytest.mark.parametrize("answer,status,text", [
    (requests.ConnectionError("refused"), 503, "not running"),
    (requests.Timeout("slow"), 502, "did not answer"),
    (Answer(None), 502, "did not answer"),
    (Answer({"detail": "Not enough free memory"}, 409), 409, "Not enough free memory"),
])
def test_service_failures_reach_the_page(client, service, answer, status, text):
    service.answers["GET jobs"] = answer
    response = client.get("/api/video/status")
    assert response.status_code == status
    assert text in response.json["error"]


def test_status_links_finished_videos(client, service):
    service.answers["GET jobs"] = Answer({"jobs": [{**JOB, "state": "done", "file": "2026-12-29/00000-1-minimax-h3.mp4"}], "engine_running": True})
    assert client.get("/api/video/status").json["jobs"][0]["url"] == "/files/video/2026-12-29/00000-1-minimax-h3.mp4"


def test_cancel_takes_only_a_job_id(client, service):
    service.answers[f"POST jobs/{JOB['id']}/cancel"] = Answer({"job": {**JOB, "state": "cancelled"}})
    assert client.post("/api/video/cancel", json={"id": "../unload"}).status_code == 400
    assert client.post("/api/video/cancel", json={"id": JOB["id"]}).json["job"]["state"] == "cancelled"
    assert len(service.calls) == 1


def test_history_and_files_come_from_the_output_folder(client, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "VIDEO_OUTPUT_ROOT", tmp_path / "videos")
    assert client.get("/api/video/history").json["videos"] == []  # nothing was made yet
    for day, name, settings in (("2026-12-28", "00000-1-a", '{"seed": 1}'), ("2026-12-29", "00000-2-a", None), ("2026-12-29", "00001-3-a", "[broken"), ("other", "00009-9-a", None)):
        folder = tmp_path / "videos" / day
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.mp4").write_bytes(b"0123456789")
        if settings is not None:
            (folder / f"{name}.json").write_text(settings)
    videos = client.get("/api/video/history").json["videos"]
    assert [(video["name"], video["settings"]) for video in videos] == [("00001-3-a.mp4", {}), ("00000-2-a.mp4", {}), ("00000-1-a.mp4", {"seed": 1})]
    part = client.get(videos[0]["url"], headers={"Range": "bytes=2-4"})  # players seek with ranges
    assert (part.status_code, part.data, part.mimetype) == (206, b"234", "video/mp4")
    assert client.get("/files/video/other/00009-9-a.mp4").status_code == 404
    assert client.get("/files/video/2026-12-28/00000-1-a.json").status_code == 404
