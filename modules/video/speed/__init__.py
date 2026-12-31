"""Faster video generation on the GB10: own GPU kernels behind the engine's model code.

The engine loads this folder as its only custom node.  Each part replaces one function of the engine and hands everything it does not cover back to it.
SPEED_OFF lists parts to leave out ("attention,ltx"), for comparisons.
"""
import importlib
import os

for _part in ("attention", "ltx", "h3", "h3_decoder", "decoder", "memory", "reader", "norms", "sound", "process"):
    if _part not in os.environ.get("SPEED_OFF", "").split(","):
        importlib.import_module("." + _part, __name__).install()

from .steps import SpeedSteps  # noqa: E402  (the parts come first)
from .writer import SpeedVideoFile  # noqa: E402


class SpeedReady:
    """Has the engine run the loaders linked to it, whose results it then keeps for the next graph that contains them.  That takes no GPU memory."""
    RETURN_TYPES, OUTPUT_NODE, FUNCTION, CATEGORY = (), True, "ready", "gb10"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def ready(self, **_):
        return {}


NODE_CLASS_MAPPINGS = {"SpeedVideoFile": SpeedVideoFile, "SpeedReady": SpeedReady, "SpeedSteps": SpeedSteps}
