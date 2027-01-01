"""Speed-up for MiniMax-H3: attention that looks closely only at the parts of the clip that matter to a group of 192 neighbouring tokens, and at the mean of each other part.

Parts are runs of 64 tokens, so what lies close together in the clip has to lie close together in memory: for these model calls the video's tokens are put in the order
of a space-filling curve (h3.py).  Which parts matter is found anew for every group, head and block (kernels/plan.cu); every group looks at the same number of them.
"""
import functools

import torch

SHARE = 0.2  # of the parts are looked at closely
START = 0.2  # the first fifth of the schedule, which settles the composition, stays exact
SHORT = 12288  # tokens below which it is not worth it


@functools.lru_cache(maxsize=4)
def curve(frames, height, width, bits=10):
    """The tokens of a clip, numbered frame by frame and row by row, in the order in which a Hilbert curve meets them (J. Skilling, Programming the Hilbert curve, 2004).
    Runs of 64 tokens are compact lumps, a little longer in time than in the picture."""
    x = [n * scale for n, scale in zip(torch.meshgrid(*(torch.arange(n) for n in (frames, height, width)), indexing="ij"), (1, 2, 2))]
    for bit in reversed(range(1, bits)):
        below = (1 << bit) - 1
        for i in range(3):
            on = (x[i] >> bit & 1).bool()
            swap = (x[0] ^ x[i]) & below
            x[0], x[i] = torch.where(on, x[0] ^ below, x[0] ^ swap), torch.where(on, x[i], x[i] ^ swap) if i else torch.where(on, x[0] ^ below, x[0])
    x[1] = x[1] ^ x[0]
    x[2] = x[2] ^ x[1]
    flip = torch.zeros_like(x[0])
    for bit in reversed(range(1, bits)):
        flip = torch.where((x[2] >> bit & 1).bool(), flip ^ ((1 << bit) - 1), flip)
    place = torch.zeros_like(flip)
    for bit in reversed(range(bits)):
        for axis in x:
            place = place * 2 + ((axis ^ flip) >> bit & 1)
    return place.flatten().argsort()


class SpeedSparse:
    RETURN_TYPES, FUNCTION, CATEGORY = ("MODEL",), "patch", "gb10"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    def patch(self, model):
        model = model.clone()
        model.model_options["transformer_options"]["speed_sparse"] = model.get_model_object("model_sampling").percent_to_sigma(START)
        return (model,)


def share(tokens, options):
    """How much of the clip each group of tokens looks at closely in this model call; None: all of it."""
    begin = options.get("speed_sparse")
    return SHARE if begin is not None and tokens >= SHORT and float(options["sigmas"][0]) <= begin else None
