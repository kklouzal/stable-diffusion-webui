from functools import cache
import math
import struct

import torch

import lyco_helpers
import modules.models.sd3.mmdit
import network
from modules import devices, openclaw_gb10_triton, openclaw_lora_factor_transfers


_POINTWISE_MIN_ELEMENTS = 1280 * 1280
_POINTWISE_BLOCK = 1024
_FLOAT32_MAX = torch.finfo(torch.float32).max
_FACTOR_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@cache
def _pointwise_kernel_config():
    """Resolve the native-tested Triton/toolkit pair once for this runtime image."""
    extern_libs = openclaw_gb10_triton.toolkit_libraries()
    if extern_libs is None:
        return None

    from modules.openclaw_lora_pointwise_kernel import merge_dense_lora_pointwise

    return merge_dense_lora_pointwise, extern_libs


def _plain_factor(factor):
    if type(factor) is not torch.nn.Linear:
        return False
    weight = factor.weight
    return (
        type(weight) is torch.nn.Parameter and weight.layout == torch.strided and weight.ndim == 2
        and weight.dtype in _FACTOR_DTYPES and weight.is_contiguous() and not weight.is_neg()
    )


def _dense_fp32_span(tensor, elements):
    if (
        type(tensor) is not torch.Tensor or tensor.layout != torch.strided or tensor.dtype != torch.float32
        or tensor.is_neg() or tensor.stride() != (tensor.shape[1], 1)
    ):
        return None
    byte_count = elements * tensor.element_size()
    start = tensor.data_ptr()
    if start % 16 or tensor.storage_offset() * tensor.element_size() + byte_count > tensor.untyped_storage().nbytes():
        return None
    return start, start + byte_count


def _scalar_bits(scalar):
    return struct.unpack("<i", struct.pack("<f", scalar))[0]


def plain_pointwise_dispatch():
    """Whether plain tensor copies and sums can establish private CUDA scratch."""
    return (
        openclaw_gb10_triton.torch_build_supported()
        and not torch.overrides._is_torch_function_mode_enabled()
        and not torch.utils._python_dispatch.is_in_torch_dispatch_mode()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
    )


class ModuleTypeLora(network.ModuleType):
    def create_module(self, net: network.Network, weights: network.NetworkWeights):
        if all(x in weights.w for x in ["lora_up.weight", "lora_down.weight"]):
            return NetworkModuleLora(net, weights)

        if all(x in weights.w for x in ["lora_A.weight", "lora_B.weight"]):
            # Rename in place: alpha, dora_scale and the other keys of this module still apply.
            weights.w["lora_up.weight"] = weights.w.pop("lora_B.weight")
            weights.w["lora_down.weight"] = weights.w.pop("lora_A.weight")

            return NetworkModuleLora(net, weights)

        return None


class NetworkModuleLora(network.NetworkModule):
    def __init__(self,  net: network.Network, weights: network.NetworkWeights):
        super().__init__(net, weights)

        self.up_model = self.create_module(weights.w, "lora_up.weight")
        self.down_model = self.create_module(weights.w, "lora_down.weight")
        self.mid_model = self.create_module(weights.w, "lora_mid.weight", none_ok=True)

        self.dim = weights.w["lora_down.weight"].shape[0]

    def create_module(self, weights, key, none_ok=False):
        weight = weights.get(key)

        if weight is None and none_ok:
            return None

        is_linear = type(self.sd_module) in [torch.nn.Linear, torch.nn.modules.linear.NonDynamicallyQuantizableLinear, torch.nn.MultiheadAttention, modules.models.sd3.mmdit.QkvLinear, network.OpenCLIPTextProjection]
        is_conv = type(self.sd_module) in [torch.nn.Conv2d]

        # Built without storage: the file's factor becomes the parameter below. Allocating and randomly initialising one
        # that is overwritten at once took more than half of the time to parse a file.
        if is_linear:
            weight = weight.reshape(weight.shape[0], -1)
            module = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
        elif is_conv and key == "lora_down.weight":
            if len(weight.shape) == 2:
                weight = weight.reshape(weight.shape[0], -1, 1, 1)

            if weight.shape[2] != 1 or weight.shape[3] != 1:
                module = torch.nn.Conv2d(weight.shape[1], weight.shape[0], self.sd_module.kernel_size, self.sd_module.stride, self.sd_module.padding, bias=False, device="meta")
            else:
                module = torch.nn.Conv2d(weight.shape[1], weight.shape[0], (1, 1), bias=False, device="meta")
        elif is_conv and key == "lora_mid.weight":
            module = torch.nn.Conv2d(weight.shape[1], weight.shape[0], self.sd_module.kernel_size, self.sd_module.stride, self.sd_module.padding, bias=False, device="meta")
        elif is_conv and key == "lora_up.weight":
            module = torch.nn.Conv2d(weight.shape[1], weight.shape[0], (1, 1), bias=False, device="meta")
        else:
            raise AssertionError(f'Lora layer {self.network_key} matched a layer with unsupported type: {type(self.sd_module).__name__}')

        # The factors keep the file's dtype: calc_updown computes the delta in float32, and rounding fp16/fp32 factors
        # to a bf16 devices.dtype first moved every merged weight away from the file's exact delta. forward() casts
        # them to the activations' dtype where they are used. A copy: the file may be mapped, and is closed after parsing.
        weight = weight.detach().reshape(module.weight.shape).to(devices.cpu, copy=True, memory_format=torch.contiguous_format)
        module.weight = torch.nn.Parameter(weight, requires_grad=False)

        return module

    def _raw_updown(self, orig_weight):
        window = openclaw_lora_factor_transfers.current_window()
        transferred = None
        if (
            window is not None and type(self) is NetworkModuleLora and type(self.sd_module) is torch.nn.Linear
            and self.mid_model is None and self.bias is None and self.dora_scale is None and self.network.dyn_dim is None
            and type(self.up_model) is torch.nn.Linear and type(self.down_model) is torch.nn.Linear
            and plain_pointwise_dispatch() and not torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")
        ):
            transferred = window.try_copy_pair(self.up_model.weight, self.down_model.weight, orig_weight.device)
        if transferred is None:
            up = self.up_model.weight.to(orig_weight.device, dtype=torch.float32)
            down = self.down_model.weight.to(orig_weight.device, dtype=torch.float32)
        else:
            up, down = transferred

        output_shape = [up.size(0), down.size(1)]
        if self.mid_model is not None:
            # cp-decomposition
            mid = self.mid_model.weight.to(orig_weight.device, dtype=torch.float32)
            updown = lyco_helpers.rebuild_cp_decomposition(up, down, mid)
            output_shape += mid.shape[2:]
        else:
            if len(down.shape) == 4:
                output_shape += down.shape[2:]
            updown = lyco_helpers.rebuild_conventional(up, down, output_shape, self.network.dyn_dim)

        return updown, output_shape

    def calc_updown(self, orig_weight):
        updown, output_shape = self._raw_updown(orig_weight)
        return self.finalize_updown(updown, orig_weight, output_shape)

    def forward(self, x, y):
        if self.mid_model is not None or self.dora_scale is not None or self.network.dyn_dim is not None or self.bias is not None:
            # up(down(x)) does not express CP-decomposed (lora_mid), DoRA, dyn_dim or bias deltas; apply the full delta.
            return super().forward(x, y)

        self.up_model.to(device=devices.device)
        self.down_model.to(device=devices.device)

        return y + self._apply_factor(self.up_model, self._apply_factor(self.down_model, x)) * self.multiplier() * self.calc_scale()

    @staticmethod
    def _apply_factor(factor, x):
        """factor(x) with factor's weight cast to x's dtype (the stored factors keep the file's dtype)."""
        weight = factor.weight.to(x.dtype)
        if isinstance(factor, torch.nn.Conv2d):
            return torch.nn.functional.conv2d(x, weight, None, factor.stride, factor.padding, factor.dilation, factor.groups)
        return torch.nn.functional.linear(x, weight)


_POINTWISE_REFERENCE_METHODS = (
    ("calc_updown", NetworkModuleLora.calc_updown), ("_raw_updown", NetworkModuleLora._raw_updown),
    ("finalize_updown", network.NetworkModule.finalize_updown), ("calc_scale", network.NetworkModule.calc_scale),
    ("multiplier", network.NetworkModule.multiplier),
)
_REBUILD_CONVENTIONAL = lyco_helpers.rebuild_conventional


def merge_into_owned_scratch(layer, module, weight):
    """Try a plain Linear merge. The FP32 weight is private to ordered adapter accumulation."""
    if (
        type(weight) is not torch.Tensor or not plain_pointwise_dispatch()
        or not weight.is_cuda or weight.ndim != 2 or weight.numel() < _POINTWISE_MIN_ELEMENTS
        or torch.is_grad_enabled() or weight.requires_grad or torch.is_autocast_enabled("cuda")
    ):
        return None
    if (
        module.sd_module is not layer or module.bias is not None or module.dora_scale is not None
        or module.mid_model is not None or type(module.network) is not network.Network or module.network.dyn_dim is not None
        or getattr(layer, "fp16_weight", None) is not None or type(layer.weight) is not torch.nn.Parameter
        or layer.weight.layout != torch.strided or layer.weight.dtype not in _FACTOR_DTYPES or layer.weight.is_neg()
        or lyco_helpers.rebuild_conventional is not _REBUILD_CONVENTIONAL
        or any(name in vars(module) or getattr(NetworkModuleLora, name) is not method for name, method in _POINTWISE_REFERENCE_METHODS)
        or not _plain_factor(module.up_model) or not _plain_factor(module.down_model)
    ):
        return None

    rows, columns = weight.shape
    rank = module.dim
    if (
        type(rank) is not int or rank <= 0
        or module.up_model.weight.shape != (rows, rank) or module.down_model.weight.shape != (rank, columns)
        or module.up_model.weight.device not in (devices.cpu, weight.device)
        or module.down_model.weight.device not in (devices.cpu, weight.device)
    ):
        return None
    elements = rows * columns
    blocks = (elements + _POINTWISE_BLOCK - 1) // _POINTWISE_BLOCK
    if blocks >= 2**31:
        return None
    weight_span = _dense_fp32_span(weight, elements)
    if weight_span is None:
        return None
    config = _pointwise_kernel_config()
    if (
        config is None or weight.device.index != torch.cuda.current_device()
        or not openclaw_gb10_triton.device_supported(weight.device.index) or torch.cuda.is_current_stream_capturing()
    ):
        return None

    scale, multiplier = module.calc_scale(), module.multiplier()
    if any(type(value) is not float or not math.isfinite(value) or abs(value) > _FLOAT32_MAX for value in (scale, multiplier)):
        return None

    # The stock rebuild computes this same shape from the checked factors. GEMM creates a fresh delta on this stream.
    delta, output_shape = module._raw_updown(weight)
    delta_span = _dense_fp32_span(delta, elements)
    if (
        delta_span is None or delta.device != weight.device or delta.requires_grad
        or (weight_span[0] < delta_span[1] and delta_span[0] < weight_span[1])
    ):
        # Retain the actual GEMM result if its physical representation requires ATen.
        return weight + module.finalize_updown(delta, weight, output_shape)[0]

    kernel, extern_libs = config
    kernel[(blocks,)](
        weight, delta, elements, _scalar_bits(scale), _scalar_bits(multiplier), BLOCK=_POINTWISE_BLOCK,
        num_warps=4, extern_libs=extern_libs, enable_reflect_ftz=False, enable_fp_fusion=False,
    )
    return weight


