"""Fewer and faster copies on a machine where the GPU shares the ordinary memory.

A GPU copy that starts in a memory page already in use and runs into untouched ones takes a fault for every 4 KB: 0.14 GB/s instead of 50.  PyTorch's
allocator keeps a header in front of every block, so that is what each copy into a new block does.  Moving something "off the GPU" frees nothing here either.

What CUDA reports as free leaves out the system's file cache, which it gives back on demand and which here holds the model files.  Going by that figure the
engine throws out models that would have fitted.
"""
import dataclasses

import comfy.model_management
import comfy.sd
import comfy.sd1_clip
import comfy.system_memory
import torch
from comfy.cli_args import args
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from comfy_kitchen.tensor.base import BaseLayoutParams

from . import native


def touched(t):
    """Makes an ordinary-memory tensor's pages exist, 15 ms per GB."""
    return t.zero_()


class _Memory:
    """comfy.model_management as the text encoders see it: their results, all layers of a 12 billion parameter model, stay on the GPU that reads them next."""
    intermediate_device = staticmethod(comfy.model_management.get_torch_device)

    def __getattr__(self, name):
        return getattr(comfy.model_management, name)


_free_memory = comfy.model_management.get_free_memory


def get_free_memory(dev=None, torch_free_too=False):
    """What the engine may still use: available memory less what it must leave (--vram-headroom, and a sixteenth of the machine's memory of its own accord)."""
    free, inside = _free_memory(dev, True)
    dev = dev or comfy.model_management.get_torch_device()
    if getattr(dev, "type", "") == "cuda":
        leave = args.vram_headroom * 2**30 + comfy.model_management.get_total_memory(dev) / 16
        free = max(0, int(comfy.system_memory.virtual_memory_available() - leave)) + inside
    return (free, inside) if torch_free_too else free


_load_models_gpu = comfy.model_management.load_models_gpu


def load_models_gpu(models, memory_required=0, **options):
    """The engine makes room for a dynamically loaded model page by page while that model already runs, and each time waits for all the work queued so far.
    This makes the room beforehand, out of the models that have been idle for longest.  With the kernels here both video models work in less than a third of
    what the engine expects them to need besides their weights."""
    wanted = [model for model in models if model.is_dynamic()]
    if wanted:
        missing = sum(model.model_size() - model.loaded_size() for model in wanted) + memory_required / 3 - get_free_memory(wanted[0].load_device)
        for other in reversed(comfy.model_management.current_loaded_models):
            if missing > 0 and other.model is not None and other.model.is_dynamic() and not any(other.model.is_clone(model) for model in wanted):
                missing -= other.model.partially_unload(None, missing)
    return _load_models_gpu(models, memory_required, **options)


_decode = MiniMaxH3VideoVAE.decode


def decode(self, z, output_buffer=None):
    """The decoder finishes a few frames at a time and copies them into a channels-first clip, each time through a temporary copy.  So it gets a clip without
    memory, and each channel of the new frames goes from the GPU to its place in the real one in one piece.  If the model has an attribute finished_frames, that is
    called instead, with new frames [3, n, height, width] on the GPU, the number of the first one and the number of frames in the clip, which then stays empty."""
    if output_buffer is None or output_buffer.device == z.device or z.shape[0] != 1 or z.shape[2] == 1:
        return _decode(self, z, output_buffer)
    done, finalize, take = 0, self._finalize_pixels, getattr(self, "finished_frames", None)
    if not take:
        touched(output_buffer)

    def finished(part):
        nonlocal done
        part = finalize(part)
        count = min(part.shape[2], output_buffer.shape[2] - done)
        if take:
            take(part[0, :, :count], done, output_buffer.shape[2])
        else:
            for to, source in zip(output_buffer[0], part[0]):
                to[done:done + count].copy_(source[:count])
        done += count
        return part

    self._finalize_pixels = finished
    try:
        _decode(self, z, torch.empty_like(output_buffer, device="meta"))
    finally:
        del self._finalize_pixels
    return output_buffer


_copy_from = BaseLayoutParams.copy_from


def copy_from(self, src, non_blocking=False):
    """A weight's scales, on their way to the GPU.  Waiting for each copy would also wait for the disk and for all work queued so far."""
    pairs = [(getattr(self, name), getattr(src, name)) for name in self._tensor_fields()]
    if any(not to.is_cuda or source.is_cuda or to.dtype != source.dtype or to.shape != source.shape or not to.is_contiguous() or not source.is_contiguous() for to, source in pairs):
        return _copy_from(self, src, non_blocking)
    for to, source in pairs:
        native.upload(to, source)
    for field in dataclasses.fields(self):
        if field.name not in self._tensor_fields():
            object.__setattr__(self, field.name, getattr(src, field.name))


_load_clip = comfy.sd.load_clip


def load_clip(*args, **options):
    """A prompt needs a thousand rows of its model's word table, not the 0.7 to 1.9 GB of all of them.  The engine can take single rows, but only does so elsewhere."""
    clip = _load_clip(*args, **options)
    for module in clip.cond_stage_model.modules():
        if isinstance(module, torch.nn.Embedding) and module.num_embeddings > 2**16 and hasattr(module, "host_rows"):
            module.forward = module.host_rows
    return clip


def install():
    comfy.sd.load_clip = load_clip
    comfy.model_management.get_free_memory = get_free_memory
    comfy.model_management.load_models_gpu = load_models_gpu
    comfy.model_management.vae_offload_device = comfy.model_management.get_torch_device
    comfy.sd1_clip.model_management = _Memory()
    MiniMaxH3VideoVAE.decode = decode
    BaseLayoutParams.copy_from = copy_from
