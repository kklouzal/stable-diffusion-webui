import multiprocessing
import os
import time
from pathlib import Path

import pytest

from modules import persistent_artifact_cache


def _writer(path, payload):
    with persistent_artifact_cache.exclusive_lock(path):
        persistent_artifact_cache.atomic_write(path, payload)


def test_atomic_publication_leaves_no_partial_and_concurrent_writers(tmp_path):
    path = tmp_path / "artifact.pt"
    payloads = [bytes([index]) * 8192 for index in range(1, 5)]
    processes = [multiprocessing.Process(target=_writer, args=(str(path), payload)) for payload in payloads]
    for process in processes:
        process.start()
    for process in processes:
        process.join(10)
        assert process.exitcode == 0
    assert path.read_bytes() in payloads
    assert not list(tmp_path.glob(".partial-*"))


def test_quota_order_bounds_dry_run_and_active_lease(tmp_path):
    paths = []
    for index in range(3):
        path = tmp_path / f"artifact-{index}.pt"
        path.write_bytes(bytes([index]) * 100)
        timestamp = time.time() - (300 - index)
        os.utime(path, (timestamp, timestamp))
        paths.append(path)
    with persistent_artifact_cache.active_lease(paths[0]):
        report = persistent_artifact_cache.enforce_quota(paths, max_bytes=100, dry_run=True)
        assert report["protected"] == [str(paths[0])]
        assert [Path(item["primary"]).name for item in report["evicted"]] == ["artifact-1.pt", "artifact-2.pt"]
        assert all(path.exists() for path in paths)
        applied = persistent_artifact_cache.enforce_quota(paths, max_bytes=100, dry_run=False)
        assert applied["within_quota"]
        assert paths[0].exists() and not paths[1].exists() and not paths[2].exists()


def test_quota_respects_writer_lock_and_exact_sidecar_names(tmp_path):
    artifact = tmp_path / "artifact [1].pt"
    sidecar = Path(f"{artifact}.json")
    unrelated = Path(f"{artifact}.another.pt.json")
    for path in (artifact, sidecar, unrelated):
        path.write_bytes(b"data")
    with persistent_artifact_cache.exclusive_lock(artifact):
        report = persistent_artifact_cache.enforce_quota([artifact], max_bytes=0, dry_run=False)
        assert report["protected"] == [str(artifact)]
        assert not report["within_quota"] and artifact.exists() and sidecar.exists()

    report = persistent_artifact_cache.enforce_quota([artifact], max_bytes=0, dry_run=False)
    assert report["within_quota"] and not artifact.exists() and not sidecar.exists()
    assert unrelated.read_bytes() == b"data"


def test_atomic_write_with_failing_writer_keeps_the_old_file_and_no_partial(tmp_path):
    path = tmp_path / "artifact.pt"
    path.write_bytes(b"old")

    def fail(stream):
        stream.write(b"partial")
        raise RuntimeError("writer failed")

    with pytest.raises(RuntimeError, match="writer failed"):
        persistent_artifact_cache.atomic_write_with(path, fail)
    assert path.read_bytes() == b"old"
    assert not list(tmp_path.glob(".partial-*"))


def test_sha256_file_matches_hashlib(tmp_path):
    import hashlib

    path = tmp_path / "data.bin"
    data = os.urandom(3 * 1024 * 1024 + 17)
    path.write_bytes(data)
    assert persistent_artifact_cache.sha256_file(path) == hashlib.sha256(data).hexdigest()
