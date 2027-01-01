"""Faster video generation on the GB10: own GPU kernels behind the engine's model code.

The engine loads this folder as its only custom node.  Each part replaces one function of the engine and hands everything it does not cover back to it.
SPEED_OFF lists parts to leave out ("attention,ltx"), for comparisons.
"""
import importlib
import os

from comfy_extras.nodes_minimax_h3 import _resize
from node_helpers import conditioning_set_values

for _part in ("attention", "ltx", "h3", "h3_decoder", "decoder", "memory", "reader", "norms", "sound", "text", "process"):
    if _part not in os.environ.get("SPEED_OFF", "").split(","):
        importlib.import_module("." + _part, __name__).install()

from .grow import SpeedGrow, SpeedSmallNoise  # noqa: E402  (the parts come first)
from .sparse import SpeedSparse  # noqa: E402
from .steps import SpeedSteps  # noqa: E402
from .writer import SpeedVideoFile  # noqa: E402


class SpeedReady:
    """Has the engine run the loaders linked to it, whose results it then keeps for the next graph that contains them.  That takes no GPU memory."""
    RETURN_TYPES, OUTPUT_NODE, FUNCTION, CATEGORY = (), True, "ready", "gb10"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def ready(self, **_):
        return {}


class SpeedPictures:
    """A MiniMax-H3 conditioning for another size of the clip: the text stays as it was read beside the pictures of the first size; the start and the end picture are encoded at the new one."""
    RETURN_TYPES, FUNCTION, CATEGORY = ("CONDITIONING",), "encode", "gb10"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",), "vae": ("VAE",), "width": ("INT",), "height": ("INT",)}, "optional": {"first_frame": ("IMAGE",), "last_frame": ("IMAGE",)}}

    def encode(self, conditioning, vae, width, height, first_frame=None, last_frame=None):
        pictures = [_resize(picture[:1], width, height, crop) for picture, crop in ((first_frame, "disabled"), (last_frame, "center")) if picture is not None]  # as MiniMaxH3ImageToVideo fits them
        frames = [{**frame, "latent": vae.encode(picture)} for frame, picture in zip(conditioning[0][1]["minimax_keyframes"], pictures, strict=True)]
        return (conditioning_set_values(conditioning, {"minimax_keyframes": frames}),)


NODE_CLASS_MAPPINGS = {"SpeedVideoFile": SpeedVideoFile, "SpeedReady": SpeedReady, "SpeedPictures": SpeedPictures, "SpeedSmallNoise": SpeedSmallNoise, "SpeedGrow": SpeedGrow, "SpeedSparse": SpeedSparse, "SpeedSteps": SpeedSteps}
