import weakref
from types import SimpleNamespace

import pytest
import torch

from modules import openclaw_lora_factor_transfers as transfers


class Stream:
    def __init__(self, log):
        self.log = log
        self.error = None

    def synchronize(self):
        self.log.append("stream drained")
        if self.error is not None:
            raise self.error


class Event:
    def __init__(self, log, stream):
        self.log = log
        self.stream = stream

    def record(self, stream):
        assert stream is self.stream
        self.log.append("event recorded")

    def synchronize(self):
        self.log.append("slot retired")


class Factor:
    def __init__(self, name, log, device, *, elements=16_384, error=None):
        self.name = name
        self.log = log
        self.device = device
        self.elements = elements
        self.error = error

    def numel(self):
        return self.elements

    def to(self, device, *, dtype, non_blocking):
        assert (device, dtype, non_blocking) == (self.device, torch.float32, True)
        self.log.append(self.name)
        if self.error is not None:
            raise self.error
        return self.name


@pytest.fixture
def transfer_fixture(monkeypatch):
    log = []
    device = torch.device("cuda", 0)
    stream = Stream(log)
    monkeypatch.setattr(transfers, "_unretired_sources", ())
    monkeypatch.setattr(transfers.openclaw_gb10_triton, "torch_build_supported", lambda: True)
    monkeypatch.setattr(transfers, "_integrated_device", lambda index: index == 0)
    monkeypatch.setattr(transfers, "_eligible_factor", lambda source: isinstance(source, Factor))
    monkeypatch.setattr(torch.cuda, "Event", lambda: Event(log, stream))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return device, stream, log


def test_window_holds_sources_and_retires_slots_before_reuse(transfer_fixture):
    device, _stream, log = transfer_fixture

    with transfers.eager_factor_transfers(device, enabled=True):
        window = transfers.current_window()
        first = Factor("first up", log, device)
        first_owner = weakref.ref(first)
        assert window.try_copy_pair(first, Factor("first down", log, device), device) == ("first up", "first down")
        del first
        assert first_owner() is not None

        for i in range(1, transfers._WINDOW):
            window.try_copy_pair(Factor(f"up {i}", log, device), Factor(f"down {i}", log, device), device)
        assert "slot retired" not in log
        assert first_owner() is not None

        window.try_copy_pair(Factor("reused up", log, device), Factor("reused down", log, device), device)
        assert log[-4:] == ["slot retired", "reused up", "reused down", "event recorded"]
        assert first_owner() is None

    assert log[-1] == "stream drained"
    assert transfers.current_window() is None


def test_other_streams_capture_and_oversized_pairs_stay_on_reference(transfer_fixture, monkeypatch):
    device, _stream, log = transfer_fixture
    with transfers.eager_factor_transfers(device, enabled=True):
        window = transfers.current_window()
        up = Factor("up", log, device)
        down = Factor("down", log, device)
        assert window.try_copy_pair(up, down, torch.device("cuda", 1)) is None
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "current_stream", lambda _device: object())
            assert window.try_copy_pair(up, down, device) is None
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            assert window.try_copy_pair(up, down, device) is None
        too_large = Factor("large", log, device, elements=transfers._MAX_PAIR_ELEMENTS)
        assert window.try_copy_pair(too_large, down, device) is None
    assert log == []


def test_inactive_and_nested_scopes_cannot_borrow_the_window(transfer_fixture):
    device, _stream, log = transfer_fixture
    with transfers.eager_factor_transfers(device, enabled=False):
        assert transfers.current_window() is None

    with transfers.eager_factor_transfers(device, enabled=True):
        outer = transfers.current_window()
        outer.try_copy_pair(Factor("up", log, device), Factor("down", log, device), device)
        with transfers.eager_factor_transfers(device, enabled=True):
            assert log[-1] == "stream drained"
            assert transfers.current_window() is None
        assert transfers.current_window() is outer


@pytest.mark.parametrize("drain_fails", [False, True])
def test_partial_enqueue_retires_before_propagating_original_failure(transfer_fixture, drain_fails):
    device, stream, log = transfer_fixture
    application_error = RuntimeError("second copy failed")
    retirement_error = RuntimeError("stream could not retire")
    if drain_fails:
        stream.error = retirement_error
    up = Factor("enqueued up", log, device)
    down = Factor("failed down", log, device, error=application_error)

    with pytest.raises(RuntimeError, match="second copy failed") as captured:
        with transfers.eager_factor_transfers(device, enabled=True):
            transfers.current_window().try_copy_pair(up, down, device)

    assert log == ["enqueued up", "failed down", "stream drained"]
    assert captured.value is application_error
    assert transfers.current_window() is None
    if drain_fails:
        assert captured.value.__cause__ is retirement_error
        assert transfers._unretired_sources == ((up, down),)
        with pytest.raises(RuntimeError, match="incomplete CUDA factor transfer"):
            with transfers.eager_factor_transfers(device, enabled=True):
                pytest.fail("publication must not reuse an unretired window")
    else:
        assert transfers._unretired_sources == ()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires native CUDA backup copies")
@pytest.mark.parametrize("dtype,integer_dtype", [(torch.bfloat16, torch.int16), (torch.float16, torch.int16), (torch.float32, torch.int32)])
def test_backup_preparation_keeps_owned_bits_and_requires_sustained_slow_copies(dtype, integer_dtype, monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.current_stream(device)
    raw = torch.arange(9 * 65536 + 1, dtype=torch.int32).to(integer_dtype)
    source = torch.nn.Parameter(raw.view(dtype).to(device), requires_grad=False)
    stock = source.to("cpu", copy=True)

    def sample(delays):
        clock = iter(value for delay in delays for value in (0, delay))
        monkeypatch.setattr(transfers, "time", SimpleNamespace(perf_counter_ns=lambda: next(clock)))
        window = transfers._TransferWindow(device, stream)
        for _ in delays:
            assert torch.equal(window.try_copy_backup(source).view(integer_dtype), stock.view(integer_dtype))
        return window

    slow, fast = 8_000_000, 20_000
    assert not sample([slow, fast, slow, fast, fast, slow]).prepare_backup_pages

    window = sample([fast, fast, fast, fast, slow, fast, slow, slow])
    assert window.prepare_backup_pages
    assert window.try_copy_backup(source[:32]) is None
    backup = window.try_copy_backup(source)
    assert backup.stride() == stock.stride()
    assert not backup.is_pinned()
    source.zero_()
    assert torch.equal(backup.view(integer_dtype), raw)
