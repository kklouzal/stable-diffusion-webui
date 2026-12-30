import os
from io import BytesIO
from pathlib import Path

from PIL import Image
import pytest

import app


def _decoded_solid_webp(rgb):
    data = BytesIO()
    Image.new("RGB", (8, 8), rgb).save(data, format="WEBP", quality=78, method=4)
    data.seek(0)
    with Image.open(data) as image:
        return image.convert("RGB").tobytes()


def test_gallery_thumbnail_caches_transparency_and_revalidates_replaced_source(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "GALLERY_THUMB_ROOT", tmp_path / "thumbnails")
    source = tmp_path / "portrait.png"
    replacement = tmp_path / "next.png"
    image = Image.new("P", (8, 8), 0)
    image.putpalette([255, 0, 0, 0, 0, 0])
    image.save(source, transparency=bytes([0, 255]))
    image.save(replacement, transparency=bytes([255, 0]))
    stamp = source.stat()
    assert replacement.stat().st_size == stamp.st_size

    path = app.ensure_gallery_thumbnail(source, Path(source.name))
    with Image.open(path) as thumb:
        assert thumb.convert("RGB").tobytes() == _decoded_solid_webp((17, 19, 24))
    inode = path.stat().st_ino
    app.ensure_gallery_thumbnail(source, Path(source.name))
    assert path.stat().st_ino == inode

    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(source)
    assert app.ensure_gallery_thumbnail(source, Path(source.name)) == path
    with Image.open(path) as thumb:
        assert thumb.convert("RGB").tobytes() == _decoded_solid_webp((255, 0, 0))


def test_failed_gallery_permission_repair_is_not_recorded_as_success(monkeypatch):
    monkeypatch.setattr(app, "GALLERY_PERMISSIONS_REPAIR_CMD", "exit 7")
    monkeypatch.setattr(app, "_GALLERY_REPAIR_STATE", {"started_at": 0.0, "completed_at": 0.0})
    assert not app.repair_gallery_permissions(failure_observed_at=1.0)
    assert app._GALLERY_REPAIR_STATE["completed_at"] == 0.0


def _gallery(monkeypatch, tmp_path):
    root = tmp_path / "gallery"
    root.mkdir()
    monkeypatch.setattr(app, "GALLERY_ROOT", root)
    monkeypatch.setattr(app, "_GALLERY_INDEX", {"loaded_at": 0.0, "failed_at": 0.0, "root": None, "items": [], "complete": False})
    monkeypatch.setattr(app, "_GALLERY_PERSISTED_SIGNATURE", {"value": None})
    return root


def test_one_undecodable_file_name_does_not_hide_the_gallery(tmp_path, monkeypatch, caplog):
    root = _gallery(monkeypatch, tmp_path)
    (root / "good.png").write_bytes(b"x")
    with open(os.fsencode(root) + b"/bad-\xff.png", "wb") as f:
        f.write(b"x")
    app._refresh_gallery_index_background()
    assert [item["name"] for item in app._GALLERY_INDEX["items"]] == ["good.png"]
    assert app._GALLERY_INDEX["complete"] and "not valid UTF-8" in caplog.text


@pytest.mark.parametrize("failure", ["root gone", "folder error"])
def test_a_failed_scan_keeps_the_previous_index(tmp_path, monkeypatch, failure):
    root = _gallery(monkeypatch, tmp_path)
    (root / "sub").mkdir()
    (root / "sub" / "a.png").write_bytes(b"x")
    app._refresh_gallery_index_background()
    before = dict(app._GALLERY_INDEX)
    cache = app.GALLERY_INDEX_CACHE_FILE.read_bytes()
    assert [item["name"] for item in before["items"]] == ["a.png"]

    if failure == "root gone":
        root.rename(tmp_path / "elsewhere")
    else:
        scandir = os.scandir

        def stale(path):
            if os.fspath(path).endswith("sub"):
                raise OSError(116, "Stale file handle")
            return scandir(path)

        monkeypatch.setattr(app.os, "scandir", stale)
    app._refresh_gallery_index_background()
    assert {**app._GALLERY_INDEX, "failed_at": 0.0} == before
    assert app.GALLERY_INDEX_CACHE_FILE.read_bytes() == cache

    # The page shows what is known and is not told to keep polling for a scan that just failed.
    app._GALLERY_INDEX["loaded_at"] -= app.GALLERY_INDEX_TTL_SECONDS + 1
    monkeypatch.setattr(app, "_schedule_gallery_index_refresh", lambda: pytest.fail("scanned again at once"))
    items, refreshing = app.sorted_gallery_items_nonblocking()
    assert [item["name"] for item in items] == ["a.png"] and refreshing is False


def test_a_stale_mount_is_an_unavailable_gallery(monkeypatch):
    class Stale:
        def is_dir(self):
            raise OSError(116, "Stale file handle")

    monkeypatch.setattr(app, "GALLERY_ROOT", Stale())
    assert app.gallery_available() is False
