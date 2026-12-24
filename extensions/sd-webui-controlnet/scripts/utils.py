import torch
import os
import functools
import time
import numpy as np
import safetensors.torch
import cv2
import logging
import sys
from inspect import signature

from modules.safe import unsafe_torch_load
from modules.modelloader import load_file_from_url  # noqa: F401
from scripts.logging import logger


_supports_pread = sys.platform == "linux" and "backend" in signature(safetensors.torch.load_file).parameters


def load_state_dict(ckpt_path, location="cpu", *, owned_safetensors=False):
    _, extension = os.path.splitext(ckpt_path)
    if extension.lower() == ".safetensors":
        own_cpu_weights = (
            owned_safetensors and isinstance(location, (str, torch.device)) and torch.device(location).type == "cpu"
        )
        if own_cpu_weights and _supports_pread:
            state_dict = safetensors.torch.load_file(ckpt_path, device=location, backend="pread")
        else:
            state_dict = safetensors.torch.load_file(ckpt_path, device=location)
            if own_cpu_weights:
                state_dict = {key: value.clone() for key, value in state_dict.items()}
    else:
        # Model files hold tensors only; explicit so TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD cannot make a pickled
        # .pth/.ckpt run code.
        state_dict = unsafe_torch_load(ckpt_path, map_location=torch.device(location), weights_only=True)
    state_dict = get_state_dict(state_dict)
    logger.info(f"Loaded state_dict from [{ckpt_path}]")
    return state_dict


def get_state_dict(d):
    return d.get("state_dict", d)


def timer_decorator(func):
    """Time the decorated function and output the result to debug logger."""
    if logger.level != logging.DEBUG:
        return func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        duration = end_time - start_time
        # Only report function that are significant enough.
        if duration > 1e-3:
            logger.debug(f"{func.__name__} ran in: {duration:.3f} sec")
        return result

    return wrapper


class TimeMeta(type):
    """Metaclass to record execution time on all methods of the
    child class."""

    def __new__(cls, name, bases, attrs):
        for attr_name, attr_value in attrs.items():
            if callable(attr_value):
                attrs[attr_name] = timer_decorator(attr_value)
        return super().__new__(cls, name, bases, attrs)


def get_unique_axis0(data):
    arr = np.asanyarray(data)
    idxs = np.lexsort(arr.T)
    arr = arr[idxs]
    unique_idxs = np.empty(len(arr), dtype=np.bool_)
    unique_idxs[:1] = True
    unique_idxs[1:] = np.any(arr[:-1, :] != arr[1:, :], axis=-1)
    return arr[unique_idxs]


def is_gray_map(x) -> bool:
    """Whether the three channels of [H, W, 3] are equal."""
    return bool((x[:, :, 0] == x[:, :, 1]).all() and (x[:, :, 0] == x[:, :, 2]).all())


def count_unique_colors(x) -> int:
    """Number of different pixels of [H, W, 3]."""
    if x.dtype != np.uint8:
        return len(get_unique_axis0(x.reshape(-1, 3)))
    if is_gray_map(x):
        return int(np.count_nonzero(cv2.calcHist([x], [0], None, [256], [0, 256])))
    packed = x[:, :, 0].astype(np.uint32) | x[:, :, 1].astype(np.uint32) << 8 | x[:, :, 2].astype(np.uint32) << 16
    return len(np.unique(packed))


def align_dim_latent(x: int) -> int:
    """Align the pixel dimension (w/h) to latent dimension.
    Stable diffusion 1:8 ratio for latent/pixel, i.e.,
    1 latent unit == 8 pixel unit."""
    return (x // 8) * 8


def pad64(x):
    return int(np.ceil(float(x) / 64.0) * 64 - x)


def safer_memory(x):
    # Fix many MAC/AMD problems
    return np.ascontiguousarray(x.copy()).copy()


def resize_image_short_side(img: np.ndarray, resolution: int) -> np.ndarray:
    """Resize so that the short side is `resolution`, keeping the aspect ratio (greyscale becomes RGB). This is
    resize_image_with_pad's image without its padding, for models that take any size and whose output
    normalization must see only image content."""
    # Convert greyscale image to RGB.
    if img.ndim == 2:
        img = img[:, :, None]
        img = np.concatenate([img, img, img], axis=2)

    H_raw, W_raw, _ = img.shape
    k = float(resolution) / float(min(H_raw, W_raw))
    interpolation = cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA
    H_target = int(np.round(float(H_raw) * k))
    W_target = int(np.round(float(W_raw) * k))
    return cv2.resize(img, (W_target, H_target), interpolation=interpolation)


def resize_image_with_pad(img: np.ndarray, resolution: int):
    img = resize_image_short_side(img, resolution)
    H_target, W_target = img.shape[:2]
    H_pad, W_pad = pad64(H_target), pad64(W_target)
    img_padded = np.pad(img, [[0, H_pad], [0, W_pad], [0, 0]], mode="edge")

    def remove_pad(x):
        return safer_memory(x[:H_target, :W_target])

    return safer_memory(img_padded), remove_pad


def visualize_inpaint_mask(img):
    if img.ndim == 3 and img.shape[2] == 4:
        result = img.copy()
        mask = result[:, :, 3]
        mask = 255 - mask // 2
        result[:, :, 3] = mask
        return np.ascontiguousarray(result.copy())
    return img
