"""Two settings of the whole process."""
import ctypes

import torch.backends.python_native

SCHEDULE_BLOCKING_SYNC = 4


def install():
    # The processor sleeps while it waits for the GPU, where CUDA would spin: the two share one power budget, and under load the GPU's clock follows what is left of it.
    error = ctypes.CDLL("libcuda.so.1").cuDevicePrimaryCtxSetFlags_v2(0, SCHEDULE_BLOCKING_SYNC)
    if error:
        raise RuntimeError(f"cuDevicePrimaryCtxSetFlags: error {error}")
    # This PyTorch would start a kernel compiler for the one small product behind the text models' position tables, 2 seconds in every new process.
    torch.backends.python_native.disable_operations("bmm")
