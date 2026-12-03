"""The generation check rejects non-finite values anywhere in a tensor."""

import pytest
import torch

from test.helpers import init_shared

shared = init_shared()

from modules import devices  # noqa: E402


@pytest.fixture(autouse=True)
def nan_check_enabled(monkeypatch):
    monkeypatch.setattr(shared.cmd_opts, "disable_nan_check", False)


def with_nonfinite(shape, index, value=float("nan")):
    x = torch.zeros(shape)
    x[index] = value
    return x


@pytest.mark.parametrize(("where", "message"), [("unet", "Unet"), ("vae", "VAE"), ("other", "A tensor with NaNs")])
@pytest.mark.parametrize("x", [
    with_nonfinite((1, 4, 8, 8), (0, 0, 0, 0)),
    with_nonfinite((2, 4, 8, 8), (1,)),  # one image of the batch
    with_nonfinite((1, 4, 8, 8), (0, 3, 5, 7)),  # one region
    with_nonfinite((3, 64, 64), (2, 63, 63)).to(torch.bfloat16),
], ids=["first", "second-image", "region", "bf16-last"])
def test_any_nan_raises(x, where, message):
    with pytest.raises(devices.NansException, match=message):
        devices.test_for_nans(x, where)


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_any_infinity_raises(value):
    x = with_nonfinite((2, 3, 4, 4), (1, 2, 3, 3), value).to(torch.bfloat16)
    with pytest.raises(devices.NansException, match="infinities"):
        devices.test_for_nans(x, "vae")


@pytest.mark.parametrize("x", [torch.zeros(2, 4, 8, 8), torch.empty(0, 3, 4, 4)])
def test_finite_tensors_pass(x):
    devices.test_for_nans(x, "vae")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_disabled_check_never_raises(monkeypatch, value):
    monkeypatch.setattr(shared.cmd_opts, "disable_nan_check", True)
    devices.test_for_nans(with_nonfinite((2, 4, 8, 8), (1,), value), "unet")
