"""
Tiny AutoEncoder for Stable Diffusion
(DNN for encoding / decoding SD's latent space)

https://github.com/madebyollin/taesd
"""
import os
import torch
import torch.nn as nn

from modules import cache, devices, paths_internal, shared
from modules.util import load_file_from_url

sd_vae_taesd_models = {}


def conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class Clamp(nn.Module):
    @staticmethod
    def forward(x):
        return torch.tanh(x / 3) * 3


class Block(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Sequential(conv(n_in, n_out), nn.ReLU(), conv(n_out, n_out), nn.ReLU(), conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.fuse = nn.ReLU()

    def forward(self, x):
        return self.fuse(self.conv(x) + self.skip(x))


def decoder(latent_channels=4):
    return nn.Sequential(
        Clamp(), conv(latent_channels, 64), nn.ReLU(),
        Block(64, 64), Block(64, 64), Block(64, 64), nn.Upsample(scale_factor=2), conv(64, 64, bias=False),
        Block(64, 64), Block(64, 64), Block(64, 64), nn.Upsample(scale_factor=2), conv(64, 64, bias=False),
        Block(64, 64), Block(64, 64), Block(64, 64), nn.Upsample(scale_factor=2), conv(64, 64, bias=False),
        Block(64, 64), conv(64, 3),
    )


def encoder(latent_channels=4):
    return nn.Sequential(
        conv(3, 64), Block(64, 64),
        conv(64, 64, stride=2, bias=False), Block(64, 64), Block(64, 64), Block(64, 64),
        conv(64, 64, stride=2, bias=False), Block(64, 64), Block(64, 64), Block(64, 64),
        conv(64, 64, stride=2, bias=False), Block(64, 64), Block(64, 64), Block(64, 64),
        conv(64, latent_channels),
    )


def _taesd_weights(kind, model):
    if model.is_sd3:
        name, channels = f"taesd3_{kind}.pth", 16
    elif model.is_sdxl:
        name, channels = f"taesdxl_{kind}.pth", 4
    else:
        name, channels = f"taesd_{kind}.pth", 4
    return os.path.join(paths_internal.models_path, "VAE-taesd", name), channels


def encoder_source_identity(model):
    path, _ = _taesd_weights("encoder", model)
    return cache.file_cache_key(path)


def _taesd_model(kind, build):
    model_path, channels = _taesd_weights(kind, shared.sd_model)
    device, dtype = devices.device, devices.dtype
    identity = cache.file_cache_key(model_path, device, dtype)
    cached = sd_vae_taesd_models.get(model_path)
    if identity[1] is not None and cached is not None and cached[0] == identity:
        return cached[1]

    name = os.path.basename(model_path)
    model_path = load_file_from_url(
        'https://github.com/madebyollin/taesd/raw/main/' + name,
        model_dir=os.path.dirname(model_path),
        file_name=name,
    )
    identity = cache.file_cache_key(model_path, device, dtype)
    weights = cache.load_tensor_weights(identity)

    loaded_model = build(channels)
    loaded_model.load_state_dict(weights)
    loaded_model.eval().to(device, dtype)
    sd_vae_taesd_models[model_path] = (identity, loaded_model)
    return loaded_model


def decoder_model():
    return _taesd_model("decoder", decoder)


def encoder_model():
    return _taesd_model("encoder", encoder)
