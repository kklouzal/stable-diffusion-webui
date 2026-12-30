"""Model files from disk to the GPU at the disk's full speed, without stopping the engine; see kernels/reader.cu.

The engine reads weight after weight through one thread and the system's file cache.  That holds every weight a second time, and each page of GPU memory then
waits until the system has thrown some of that cache away.
"""
import os

import comfy_aimdo.host_buffer

from . import native

LARGEST = 256 * 2**20
_files = {}
_read = comfy_aimdo.host_buffer.read_file_to_device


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
    if fd is None or device != 0 or size > LARGEST:
        return _read(file_obj, file_offset, size, stream, device_ptr, device, mark_cold)
    native.read(fd, file_offset, size, device_ptr, stream)


def install():
    comfy_aimdo.host_buffer.read_file_to_device = read_file_to_device
