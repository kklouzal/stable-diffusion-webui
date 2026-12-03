import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("download_fails", [False, True])
def test_interrogate_categories_publish_as_one_directory(tmp_path, monkeypatch, download_fails):
    from modules import interrogate

    destination = tmp_path / "categories"
    errors = []
    failure = OSError("download interrupted")

    def download(url, *, model_dir, file_name):
        assert not destination.exists()
        if download_fails and file_name == "flavors.txt":
            (Path(model_dir) / f"{file_name}.tmp").write_text("partial")
            raise failure
        path = Path(model_dir) / file_name
        path.write_text(f"{path.stem}\n")
        return str(path)

    monkeypatch.setattr(interrogate.modelloader, "load_file_from_url", download)
    monkeypatch.setattr(interrogate.errors, "display", lambda error, context: errors.append(error))

    interrogate.download_default_clip_interrogate_categories(destination)

    if download_fails:
        assert errors == [failure]
        assert list(tmp_path.iterdir()) == []
    else:
        assert errors == []
        assert list(tmp_path.iterdir()) == [destination]
        assert {path.stem: path.read_text().strip() for path in destination.iterdir()} == {
            category: category for category in ("artists", "flavors", "mediums", "movements")
        }


def test_failed_category_download_is_retried_instead_of_cached(tmp_path, monkeypatch):
    from modules import interrogate

    destination = tmp_path / "categories"
    attempts = []

    def download(directory):
        attempts.append(directory)
        if len(attempts) == 2:
            directory.mkdir()
            (directory / "flavors.top2.txt").write_text("cinematic\nmoody\n")

    monkeypatch.setattr(interrogate, "download_default_clip_interrogate_categories", download)
    monkeypatch.setattr(interrogate.shared, "opts", SimpleNamespace(interrogate_clip_skip_categories=[]))
    model = interrogate.InterrogateModels(destination)

    assert model.categories() == []
    expected = [interrogate.Category("flavors.top2", 2, ["cinematic", "moody"])]
    assert model.categories() == expected
    assert model.categories() == expected
    assert attempts == [destination, destination]



def test_category_cache_tracks_same_size_file_replacement_and_mutated_skip_options(tmp_path, monkeypatch):
    from modules import interrogate

    path = tmp_path / "flavors.txt"
    path.write_text("warm\n")
    skipped = []
    monkeypatch.setattr(interrogate.shared, "opts", SimpleNamespace(interrogate_clip_skip_categories=skipped))
    model = interrogate.InterrogateModels(tmp_path)

    assert model.categories() == [interrogate.Category("flavors", 1, ["warm"])]
    stat = path.stat()
    replacement = tmp_path / "revised"
    replacement.write_text("cool\n")
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(path)
    assert model.categories() == [interrogate.Category("flavors", 1, ["cool"])]

    skipped.append("flavors")
    assert model.categories() == []
    skipped.clear()
    assert model.categories() == [interrogate.Category("flavors", 1, ["cool"])]
