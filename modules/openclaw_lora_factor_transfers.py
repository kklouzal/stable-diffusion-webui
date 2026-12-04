"""CPU and GPU transfers during eager LoRA publication."""

from contextlib import contextmanager
from functools import cache
from mmap import PAGESIZE
import threading
import time

import torch

from modules import openclaw_gb10_triton


_WINDOW = 4
# Bound each slot to the largest qualified pair: up/down for a 10240 by 1280 rank-118 layer.
_MAX_PAIR_ELEMENTS = (10240 + 1280) * 118
# Smaller backups did not benefit from CPU page preparation. Time the larger backups, including
# allocation and stream waits, until there is sustained evidence to prepare the remaining pages.
_BACKUP_MIN_BYTES = 1024 * 1024
_BACKUP_RECENT_COPIES_MASK = 0b1111
_BACKUP_MIN_SLOW_COPIES = 3
_active = threading.local()
# Publication is serialized by Lora's application lock. At most one failed window can keep sources
# alive until process teardown if CUDA cannot certify retirement. Such a window bars further eager merges.
_unretired_sources = ()


@cache
def _integrated_device(index):
    return openclaw_gb10_triton.device_supported(index) and torch.cuda.get_device_properties(index).is_integrated


def _eligible_factor(tensor):
    return (
        type(tensor) is torch.nn.Parameter and tensor.device.type == "cpu" and tensor.layout == torch.strided
        and tensor.dtype in (torch.float16, torch.bfloat16) and tensor.ndim == 2 and tensor.is_contiguous()
        and not tensor.is_neg() and not tensor.requires_grad and tensor.storage_offset() == 0
    )


class _TransferWindow:
    def __init__(self, device, stream):
        self.device = device
        self.stream = stream
        self.pending = [None] * _WINDOW
        self.events = [None] * _WINDOW
        self.next_slot = 0
        self.backup_slow_history = 0
        self.prepare_backup_pages = False

    def try_copy_backup(self, weight):
        size = weight.numel() * weight.element_size()
        if (
            size < _BACKUP_MIN_BYTES or weight.device != self.device or weight.layout != torch.strided
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32) or not weight.is_contiguous()
            or weight.is_neg() or weight.is_conj() or torch.cuda.current_device() != self.device.index
            or torch.cuda.current_stream(self.device) != self.stream or torch.cuda.is_current_stream_capturing()
        ):
            return None

        if not self.prepare_backup_pages:
            started = time.perf_counter_ns()
            backup = weight.to("cpu", copy=True)
            # Bytes/ns is decimal GB/s. Three of the last four copies must be slow. Early allocations
            # can reuse resident host pages, so continue sampling until the larger copies slow down.
            slow = (time.perf_counter_ns() - started) * 2 > size
            self.backup_slow_history = (self.backup_slow_history << 1 | slow) & _BACKUP_RECENT_COPIES_MASK
            self.prepare_backup_pages = self.backup_slow_history.bit_count() >= _BACKUP_MIN_SLOW_COPIES
            return backup

        backup = torch.empty_like(weight, device="cpu")
        flat = backup.view(-1)
        # Fault in the private destination's writable pages from the CPU before CUDA copies into it.
        # The last partial page can be missed when the allocator's pointer starts inside a page.
        flat[:: PAGESIZE // flat.element_size()].zero_()
        flat[-1].zero_()
        return backup.copy_(weight)

    def try_copy_pair(self, up, down, target_device):
        if (
            target_device != self.device or torch.cuda.current_device() != self.device.index
            or torch.cuda.current_stream(self.device) != self.stream or torch.cuda.is_current_stream_capturing()
            or not _eligible_factor(up) or not _eligible_factor(down)
            or up.numel() + down.numel() > _MAX_PAIR_ELEMENTS
        ):
            return None

        slot = self.next_slot
        event = self.events[slot]
        if self.pending[slot] is not None:
            event.synchronize()
        elif event is None:
            event = self.events[slot] = torch.cuda.Event()

        # Save both owners before enqueueing either copy. The second copy or event record can fail.
        self.pending[slot] = (up, down)
        converted_up = up.to(self.device, dtype=torch.float32, non_blocking=True)
        converted_down = down.to(self.device, dtype=torch.float32, non_blocking=True)
        event.record(self.stream)
        self.next_slot = (slot + 1) % _WINDOW
        return converted_up, converted_down

    def retire(self):
        global _unretired_sources
        if not any(self.pending):
            return
        try:
            # Includes a copy enqueued just before a failing launch, with no recorded slot event.
            self.stream.synchronize()
        except BaseException:
            _unretired_sources = tuple(pair for pair in self.pending if pair is not None)
            raise
        self.pending = [None] * _WINDOW


def current_window():
    return getattr(_active, "window", None)


@contextmanager
def eager_factor_transfers(device, *, enabled):
    """Keep the same-stream CUDA destinations ready and CPU sources alive through the publication boundary."""
    if _unretired_sources:
        raise RuntimeError("Cannot publish LoRA weights after an incomplete CUDA factor transfer")

    previous = current_window()
    window = None
    if previous is not None:
        # A reentrant publication must not retire or use its caller's active window after it returns.
        previous.retire()
    elif enabled and device is not None and openclaw_gb10_triton.torch_build_supported():
        device = torch.device(device)
        if device.type == "cuda":
            index = torch.cuda.current_device()
            if device.index in (None, index) and _integrated_device(index) and not torch.cuda.is_current_stream_capturing():
                device = torch.device("cuda", index)
                window = _TransferWindow(device, torch.cuda.current_stream(device))

    _active.window = window
    try:
        yield
    except BaseException as application_error:
        if window is not None:
            try:
                window.retire()
            except BaseException as retirement_error:
                raise application_error from retirement_error
        raise
    else:
        if window is not None:
            window.retire()
    finally:
        _active.window = previous
