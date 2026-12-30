"""Faster video generation on the GB10: own GPU kernels behind the engine's model code.

The engine loads this folder as its only custom node.  Each part replaces one function of the engine and hands everything it does not cover back to it.
SPEED_OFF lists parts to leave out ("attention,ltx"), for comparisons.
"""
import importlib
import os

for _part in ("attention", "ltx", "h3", "h3_decoder", "decoder", "memory", "reader", "norms", "sound", "process"):
    if _part not in os.environ.get("SPEED_OFF", "").split(","):
        importlib.import_module("." + _part, __name__).install()

from .writer import SpeedVideoFile

NODE_CLASS_MAPPINGS = {"SpeedVideoFile": SpeedVideoFile}
