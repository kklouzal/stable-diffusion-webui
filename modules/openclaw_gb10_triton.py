"""Runtime qualification shared by bit-exact Triton specializations on GB10."""

from functools import cache
import hashlib
from importlib import metadata
import os

import torch


_TORCH_BUILD = "2.15.0a0+fd23299d96.nv26.11"
_CUDA_VERSION = "13.5"
_TRITON_BUILD = "3.9.0+git20469696.nv26.11"
_LIBDEVICE_DIGEST = "7e46db290976f7d8988b85c8820a135595ede636faa1ca7de63e67f8c775456f"


def torch_dispatch_intercepted():
    """Raw kernels bypass active Torch overrides and transformations, including forward AD under no_grad."""
    return (torch.overrides._is_torch_function_mode_enabled() or torch.utils._python_dispatch.is_in_torch_dispatch_mode()
            or torch._C._are_functorch_transforms_active() or torch.autograd.forward_ad._current_level >= 0)


def torch_build_supported():
    return torch.__version__ == _TORCH_BUILD and torch.version.cuda == _CUDA_VERSION


@cache
def device_supported(device_index):
    # CUDA device capabilities are stable for the lifetime of the process.
    return torch.cuda.get_device_capability(device_index) == (12, 1)


@cache
def toolkit_libraries():
    """Resolve the validated Triton/toolkit pair once for this immutable runtime image."""
    try:
        if metadata.version("triton") != _TRITON_BUILD:
            return None
    except metadata.PackageNotFoundError:
        return None

    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    libdevice = os.path.join(cuda_home, "nvvm", "libdevice", "libdevice.10.bc")
    try:
        with open(libdevice, "rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != _LIBDEVICE_DIGEST:
                return None
    except OSError:
        return None

    return (("libdevice", libdevice),)


def unqualified_runtime():
    """The validated builds this runtime does not match. Any entry turns specializations off; output stays correct."""
    gaps = []
    if not torch_build_supported():
        gaps.append(f"Torch {torch.__version__} with CUDA {torch.version.cuda} (validated: {_TORCH_BUILD} with CUDA {_CUDA_VERSION})")
    if toolkit_libraries() is None:
        gaps.append(f"Triton or the CUDA toolkit's libdevice (validated: Triton {_TRITON_BUILD})")
    return gaps


def report_unqualified_runtime():
    """Say at startup that a new base image runs without the tuned kernels, which otherwise only shows as slower requests."""
    if torch.cuda.is_available() and (gaps := unqualified_runtime()):
        print("GB10 tuned kernels and LoRA factor transfers are partly or fully off. Not validated for: " + "; ".join(gaps) + ".")
