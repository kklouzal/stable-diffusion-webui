import os
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("backend", ["TAESD", "VAEApprox"])
def test_approximate_vae_cache_tracks_actual_source_and_precision(monkeypatch, tmp_path, backend):
    from modules import devices, sd_vae_approx, sd_vae_taesd

    def build(_channels):
        return torch.nn.Linear(2, 2, bias=False)

    if backend == "TAESD":
        module = sd_vae_taesd
        source = tmp_path / "VAE-taesd" / "taesdxl_encoder.pth"
        monkeypatch.setattr(module.paths_internal, "models_path", str(tmp_path))
        monkeypatch.setattr(module, "sd_vae_taesd_models", {})
        load = lambda: module._taesd_model("encoder", build)
    else:
        module = sd_vae_approx
        source = tmp_path / "VAE-approx" / "vaeapprox-sdxl.pt"
        monkeypatch.setattr(module.paths, "models_path", str(tmp_path))
        monkeypatch.setattr(module, "VAEApprox", lambda *, latent_channels: build(latent_channels))
        monkeypatch.setattr(module, "sd_vae_approx_models", {})
        load = module.model

    monkeypatch.setattr(module, "shared", SimpleNamespace(sd_model=SimpleNamespace(is_sd3=False, is_sdxl=True, latent_channels=4)))
    monkeypatch.setattr(devices, "device", torch.device("cpu"))
    monkeypatch.setattr(devices, "dtype", torch.float32)
    source.parent.mkdir()
    torch.save({"weight": torch.full((2, 2), 0.25)}, source)
    first = load()
    assert load() is first
    assert first.weight.dtype == torch.float32

    replacement = tmp_path / "replacement" / source.name
    replacement.parent.mkdir()
    torch.save({"weight": torch.full((2, 2), 0.75)}, replacement)
    stat = source.stat()
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(replacement, source)
    changed = load()
    assert changed is not first
    assert torch.equal(changed.weight, torch.full((2, 2), 0.75))
    assert load() is changed

    monkeypatch.setattr(devices, "dtype", torch.bfloat16)
    different_precision = load()
    assert different_precision is not changed
    assert different_precision.weight.dtype == torch.bfloat16
    assert torch.equal(different_precision.weight, changed.weight.bfloat16())
