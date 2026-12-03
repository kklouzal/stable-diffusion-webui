from __future__ import annotations

import contextlib
import glob
import hashlib
import os
import time
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Callable, Iterable

SCHEMA_VERSION = 1


def sha256_file(filename: str | os.PathLike[str]) -> str:
    """Hex SHA-256 of a file's bytes, streamed."""
    with open(filename, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write_with(path: str | os.PathLike[str], write: Callable[[BinaryIO], object]) -> None:
    """Publish what `write(stream)` writes as `path`, atomically and durably.

    The bytes go to a unique temporary in the same directory, which is fsynced, renamed over `path`, and then the
    directory is fsynced: readers see the old file or the complete new one, never a partial one. The temporary is
    removed when `write` or any step fails, and the failure propagates.
    """
    path = os.fspath(path)
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("wb", delete=False, dir=parent, prefix=".partial-", suffix="-" + uuid.uuid4().hex) as stream:
            temporary = stream.name
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)


def atomic_write(path: str | os.PathLike[str], data: bytes) -> None:
    atomic_write_with(path, lambda stream: stream.write(data))


@contextlib.contextmanager
def exclusive_lock(path: str | os.PathLike[str], *, blocking: bool = True):
    import fcntl

    lock_path = os.fspath(path) + ".lock"
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    with open(lock_path, "a+b") as stream:
        flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            fcntl.flock(stream, flags)
        except BlockingIOError:
            if blocking:
                raise
            yield False
        else:
            yield True


@contextlib.contextmanager
def active_lease(path: str | os.PathLike[str]):
    lease = os.fspath(path) + ".lease." + str(os.getpid()) + "." + uuid.uuid4().hex
    fd = os.open(lease, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        try:
            os.write(fd, str(time.time_ns()).encode("ascii"))
            os.fsync(fd)
        finally:
            os.close(fd)
        yield lease
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(lease)


def has_active_lease(path: str | os.PathLike[str]) -> bool:
    base = Path(path)
    return any(base.parent.glob(glob.escape(base.name) + ".lease.*"))


def enforce_quota(
    artifacts: Iterable[str | os.PathLike[str]],
    *,
    max_bytes: int,
    dry_run: bool = True,
    sidecar_suffix: str = ".json",
) -> dict:
    """Evict oldest inactive artifact groups until total bytes fit max_bytes.

    Each input is the primary artifact. Its exact sidecar path (same path plus ``sidecar_suffix``)
    is counted and deleted with it. Active leases and concurrent writers make a group ineligible.
    """
    groups = []
    for value in artifacts:
        primary = Path(value)
        if not primary.is_file():
            continue
        members = [primary]
        sidecar = Path(f"{primary}{sidecar_suffix}")
        if sidecar.is_file():
            members.append(sidecar)
        try:
            stats = [member.stat() for member in members]
        except FileNotFoundError:
            continue
        size = sum(stat.st_size for stat in stats)
        atime = max(stat.st_atime_ns for stat in stats)
        versions = [(stat.st_dev, stat.st_ino, stat.st_ctime_ns) for stat in stats]
        groups.append(({"primary": str(primary), "members": [str(x) for x in members], "bytes": size, "atime_ns": atime, "active": has_active_lease(primary)}, versions))
    total = sum(group["bytes"] for group, _ in groups)
    evicted = []
    remaining = total
    for group, versions in sorted(groups, key=lambda item: (item[0]["atime_ns"], item[0]["primary"])):
        if remaining <= max_bytes:
            break
        if group["active"]:
            continue
        if not dry_run:
            with exclusive_lock(group["primary"], blocking=False) as acquired:
                if not acquired or has_active_lease(group["primary"]):
                    group["active"] = True
                    continue
                try:
                    current = [os.stat(member) for member in group["members"]]
                except FileNotFoundError:
                    continue
                if [(stat.st_dev, stat.st_ino, stat.st_ctime_ns) for stat in current] != versions:
                    continue
                for member in group["members"]:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(member)
        evicted.append(group)
        remaining -= group["bytes"]
    return {"schema_version": SCHEMA_VERSION, "dry_run": dry_run, "max_bytes": max_bytes, "before_bytes": total, "after_bytes": remaining, "evicted": evicted, "protected": [g["primary"] for g, _ in groups if g["active"]], "within_quota": remaining <= max_bytes}


def enforce_directory_quota(root: str | os.PathLike[str], *, max_bytes: int, dry_run: bool = True, sidecar_suffix: str = ".json") -> dict:
    root = Path(root)
    return enforce_quota(root.rglob("*.pt") if root.is_dir() else (), max_bytes=max_bytes, dry_run=dry_run, sidecar_suffix=sidecar_suffix)
