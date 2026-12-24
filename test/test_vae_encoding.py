"""Latents of input images: independent of the global random state, and aligned with the training weight map."""

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture
def no_autocast(initialize, monkeypatch):
    from modules import devices, sd_models, shared  # noqa: F401
    monkeypatch.setattr(devices, "autocast", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(devices, "dtype_vae", torch.float32)
    monkeypatch.setattr(shared, "device", torch.device("cpu"))
    return shared


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("family", ["ldm", "sd3"])
def test_an_init_latent_is_the_posterior_mean(no_autocast, family, batch):
    """The encoders sampled it from the unseeded global generator: the same request and seed gave another image."""
    from modules import sd_samplers_common

    if family == "sd3":
        from modules.models.sd3 import sd3_impls
        vae, scale = sd3_impls.SDVAE(), 1.0
        encoder = vae.encoder
        model = SimpleNamespace(first_stage_model=vae, encode_first_stage=vae.encode, get_first_stage_encoding=lambda latent: latent)
    else:
        from ldm.models.autoencoder import AutoencoderKL
        from ldm.models.diffusion.ddpm import LatentDiffusion
        vae, scale = AutoencoderKL(
            ddconfig=dict(double_z=True, z_channels=4, resolution=64, in_channels=3, out_ch=3, ch=32, ch_mult=[1, 2], num_res_blocks=1, attn_resolutions=[], dropout=0.0),
            lossconfig=dict(target="torch.nn.Identity"), embed_dim=4,
        ), 0.5
        def encoder(x):
            return vae.quant_conv(vae.encoder(x))
        model = SimpleNamespace(first_stage_model=vae, encode_first_stage=vae.encode, scale_factor=scale)
        model.get_first_stage_encoding = lambda posterior: LatentDiffusion.get_first_stage_encoding(model, posterior)
    image = torch.rand(batch, 3, 64, 64)

    with torch.no_grad():
        latent = sd_samplers_common.images_tensor_to_samples(image, 0, model)
        mean = encoder(image * 2 - 1).chunk(2, dim=1)[0]

    torch.testing.assert_close(latent, scale * mean, rtol=1e-4, atol=1e-5)


def test_training_weights_line_up_with_a_non_square_latent(no_autocast, tmp_path, monkeypatch):
    from modules.textual_inversion import dataset

    for name, value in {"dataset_filename_word_regex": "", "dataset_filename_join_string": " "}.items():
        monkeypatch.setitem(no_autocast.opts.data, name, value)
    width, height = 128, 64
    pixels = np.full((height, width, 4), 128, np.uint8)
    pixels[..., 3] = np.where(np.arange(width) < width // 2, 0, 255)  # the right half is opaque
    (tmp_path / "images").mkdir()
    Image.fromarray(pixels, "RGBA").save(tmp_path / "images" / "a.png")
    (tmp_path / "template.txt").write_text("[name]")
    model = SimpleNamespace(encode_first_stage=lambda x: torch.nn.functional.avg_pool2d(x, 8).repeat(1, 2, 1, 1)[:, :4], get_first_stage_encoding=lambda z: z)

    data = dataset.PersonalizedBase(str(tmp_path / "images"), width, height, 1, model=model, device="cpu", template_file=str(tmp_path / "template.txt"), latent_sampling_method="once", use_weight=True)
    weight = data.dataset[0].weight

    assert weight.shape == (4, height // 8, width // 8)
    assert (weight[..., :7] < 0.2).all() and (weight[..., 9:] > 1.5).all()
