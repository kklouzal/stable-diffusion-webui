"""Model files from disk to the GPU at the disk's full speed, without stopping the engine; see kernels/reader.cu.

The engine reads weight after weight through one thread and the system's file cache.  That holds every weight a second time, and each page of GPU memory then
waits until the system has thrown some of that cache away.

VAEs, tokenizers and the thousands of small tensors it reads through that cache in any case, one after the other.  They are put there at the start of a job, by
many threads at once.
"""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import comfy_aimdo.host_buffer
import execution
import folder_paths

from . import native

PART = 128 * 2**20  # of a weight: a quarter of the reader's ring
PIECE = 4 * 2**20
SMALL = 2**16
_files = {}
_cached = set()
_read, _execute = comfy_aimdo.host_buffer.read_file_to_device, execution.PromptExecutor.execute_async


def direct(fd):
    """The same file opened past the file cache, or None where the file system cannot do that."""
    stat = os.fstat(fd)
    key = stat.st_dev, stat.st_ino, stat.st_mtime_ns
    if key not in _files:
        try:
            _files[key] = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_DIRECT)
        except OSError:
            _files[key] = None
    return _files[key]


def read_file_to_device(file_obj, file_offset, size, stream, device_ptr, device, mark_cold=True):
    fd = direct(file_obj if isinstance(file_obj, int) else file_obj.fileno())
    if fd is None or device != 0:
        return _read(file_obj, file_offset, size, stream, device_ptr, device, mark_cold)
    for start in range(0, size, PART):
        native.read(fd, file_offset + start, min(PART, size - start), device_ptr + start, stream)


def small_parts(path):
    """Where a file holds its tokenizer, scales, settings and small tensors, as (start, end) with short gaps filled."""
    with open(path, "rb") as file:
        size = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(size))
    parts = [[0, 8 + size]]
    for name, entry in sorted(header.items(), key=lambda item: item[1].get("data_offsets", [0])[0]):
        if name == "__metadata__":
            continue
        start, end = (8 + size + at for at in entry["data_offsets"])
        if end - start <= SMALL or name.endswith(".weight_scale") or (entry["dtype"] == "U8" and len(entry["shape"]) == 1):
            if start - parts[-1][1] <= SMALL:
                parts[-1][1] = end
            else:
                parts.append([start, end])
    return parts


def fill_cache(paths):
    """Has the system hold in its file cache what the engine is going to read through it: all of the VAEs, the small parts of the others."""
    buffers = threading.local()

    def read(piece):
        path, start, end = piece
        buffers.piece = getattr(buffers, "piece", None) or memoryview(bytearray(PIECE))
        with open(path, "rb", buffering=0) as file:
            file.seek(start)
            file.readinto(buffers.piece[:end - start])

    parts = [(path, *part) for folder, path in paths for part in ([[0, os.path.getsize(path)]] if folder == "vae" else small_parts(path))]
    with ThreadPoolExecutor(16) as threads:
        for _ in threads.map(read, sorted(((path, at, min(at + PIECE, end)) for path, start, end in parts for at in range(start, end, PIECE)), key=lambda piece: piece[2] - piece[1])):
            pass


async def execute(self, prompt, *args, **options):
    names = {value for node in prompt.values() for value in node["inputs"].values() if isinstance(value, str) and value.endswith(".safetensors")}
    paths = {(folder, path) for folder in ("vae", "text_encoders", "loras", "diffusion_models") for name in names if (path := folder_paths.get_full_path(folder, name))} - _cached
    if paths:
        _cached.update(paths)
        threading.Thread(target=fill_cache, args=(paths,), name="file cache").start()  # a file that cannot be read fails when the engine opens it
    return await _execute(self, prompt, *args, **options)


def install():
    comfy_aimdo.host_buffer.read_file_to_device = read_file_to_device
    execution.PromptExecutor.execute_async = execute
