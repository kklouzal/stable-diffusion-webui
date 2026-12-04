import importlib

import numpy as np
import pytest
import torch

importlib.import_module("extensions.sd-webui-controlnet.tests.utils")

from annotator import densepose  # noqa: E402


class NoDetections(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("offset", torch.ones(3, 1, 1, dtype=torch.uint8))

    def forward(self, image):
        # Use a non-scalar buffer so TorchScript checks its device against the image.
        empty = (image + self.offset).flatten().eq(0).nonzero()
        return empty, empty, empty, empty, empty


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Exercises CPU offload followed by CUDA inference")
def test_densepose_reuses_its_model_after_preview_offload(tmp_path, monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    model_path = tmp_path / "densepose_r50_fpn_dl.torchscript"
    torch.jit.trace(NoDetections(), torch.zeros(3, 16, 16, dtype=torch.uint8)).save(str(model_path))
    monkeypatch.setattr(densepose, "model_dir", str(tmp_path))
    monkeypatch.setattr(densepose, "torchscript_model", None)
    monkeypatch.setattr(densepose.devices, "get_device_for", lambda task: device)
    image = np.zeros((16, 16, 3), dtype=np.uint8)

    expected = densepose.apply_densepose(image)
    loaded = densepose.torchscript_model
    densepose.unload_model()
    assert loaded.offset.device.type == "cpu"

    np.testing.assert_array_equal(densepose.apply_densepose(image), expected)
    assert densepose.torchscript_model is loaded
    assert loaded.offset.device == device
