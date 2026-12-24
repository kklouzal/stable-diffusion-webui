"""The tuned GB10 kernels are limited to validated builds; leaving that set must be visible, not just slower."""

import pytest
import torch

from modules import openclaw_gb10_triton as qualification


@pytest.fixture(autouse=True)
def cuda_present(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def test_this_image_matches_the_validated_builds(capsys):
    """Fails on a base refresh, where the kernels' own CUDA tests would only skip. Requalify them, then update the pins."""
    assert qualification.unqualified_runtime() == []
    qualification.report_unqualified_runtime()
    assert capsys.readouterr().out == ""


def test_another_build_is_reported_at_startup(monkeypatch, capsys):
    monkeypatch.setattr(torch, "__version__", "2.16.0a0+0000000000.nv27.01")
    monkeypatch.setattr(qualification, "toolkit_libraries", lambda: None)
    qualification.report_unqualified_runtime()
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert "2.16.0a0+0000000000.nv27.01" in out and "Triton" in out


def test_no_report_without_cuda(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "__version__", "0")
    qualification.report_unqualified_runtime()
    assert capsys.readouterr().out == ""
