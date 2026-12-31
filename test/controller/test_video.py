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
    assert client.get("/api/video/history").json == {"ok": True, "videos": [], "total": 0, "bytes": 0}  # nothing was made yet
    for day, name, settings in (("2026-12-28", "00000-1-a", '{"seed": 1}'), ("2026-12-29", "00000-2-a", None), ("2026-12-29", "00001-3-a", "[broken"), ("other", "00009-9-a", None)):
        folder = tmp_path / "videos" / day
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.mp4").write_bytes(b"0123456789")
        if settings is not None:
            (folder / f"{name}.json").write_text(settings)
    history = client.get("/api/video/history").json
    videos = history["videos"]
    assert (history["total"], history["bytes"]) == (3, 30)
    newest = client.get("/api/video/history?limit=1").json
    assert (newest["videos"], newest["total"]) == (videos[:1], 3)
    assert [(video["name"], video["settings"]) for video in videos] == [("00001-3-a.mp4", {}), ("00000-2-a.mp4", {}), ("00000-1-a.mp4", {"seed": 1})]
    part = client.get(videos[0]["url"], headers={"Range": "bytes=2-4"})  # players seek with ranges
    assert (part.status_code, part.data, part.mimetype) == (206, b"234", "video/mp4")
    assert client.get("/files/video/other/00009-9-a.mp4").status_code == 404
    assert client.get("/files/video/2026-12-28/00000-1-a.json").status_code == 404


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """Two videos with their settings, and files next to the folder that nobody may delete."""
    root = tmp_path / "videos"
    monkeypatch.setattr(app, "VIDEO_OUTPUT_ROOT", root)
    for name in ("videos/2026-12-29/00000-1-a", "videos/2026-12-29/00001-2-a", "pictures/2026-12-29/00000-1-a", "videos/other/00000-1-a"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".mp4").write_bytes(b"clip")
        path.with_suffix(".json").write_text("{}")
    (root / "2026-12-29/00002-link-a.mp4").symlink_to(tmp_path / "pictures/2026-12-29/00000-1-a.mp4")
    return tmp_path


def files(folder):
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if not path.is_dir())


def test_delete_removes_one_video_and_its_settings(client, saved):
    before = files(saved)
    url = "/files/video/2026-12-29/00001-2-a.mp4"
    assert client.post("/api/video/delete", json={"url": url}).json == {"ok": True}
    assert sorted(set(before) - set(files(saved))) == ["videos/2026-12-29/00001-2-a.json", "videos/2026-12-29/00001-2-a.mp4"]
    again = client.post("/api/video/delete", json={"url": url})
    assert (again.status_code, again.json["error"]) == (404, "This video is no longer in the output folder")


def test_a_video_without_settings_can_be_deleted(client, saved):
    (saved / "videos/2026-12-29/00000-1-a.json").unlink()
    assert client.post("/api/video/delete", json={"url": "/files/video/2026-12-29/00000-1-a.mp4"}).status_code == 200
    assert not (saved / "videos/2026-12-29/00000-1-a.mp4").exists()


@pytest.mark.parametrize("url", [
    None, "", "/files/video/", "/files/video/2026-12-29", "/files/video/2026-12-29/", "/files/video/2026-12-29/00000-1-a.json", "/files/video/other/00000-1-a.mp4",
    "/files/video/2026-12-29/../../pictures/2026-12-29/00000-1-a.mp4", "/files/video/2026-12-29/00002-link-a.mp4", "/files/last-result",
])
def test_delete_touches_nothing_but_saved_videos(client, saved, url):
    before = files(saved)
    assert client.post("/api/video/delete", json={"url": url}).status_code == 404
    assert files(saved) == before


def test_a_video_that_cannot_be_deleted_is_reported(client, saved, monkeypatch):
    def refuse(self, missing_ok=False):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(app.Path, "unlink", refuse)
    answer = client.post("/api/video/delete", json={"url": "/files/video/2026-12-29/00000-1-a.mp4"})
    assert (answer.status_code, answer.json["error"]) == (500, "The video could not be deleted")
