"""PyTorch's RMS norm without its kernel compiler."""
import torch

from . import native

_rms_norm = torch.nn.functional.rms_norm


def rms_norm(input, normalized_shape, weight=None, eps=None):
    out = None
    if tuple(normalized_shape) == input.shape[-1:] and eps is not None and not (torch.is_grad_enabled() and (input.requires_grad or (weight is not None and weight.requires_grad))):
        out = native.rms_norm(input, weight, eps)
    return _rms_norm(input, normalized_shape, weight, eps) if out is None else out


def install():
    torch.nn.functional.rms_norm = rms_norm
