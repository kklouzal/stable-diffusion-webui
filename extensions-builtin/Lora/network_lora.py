import torch

import lyco_helpers
import modules.models.sd3.mmdit
import network
from modules import devices, openclaw_lora_factor_transfers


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
        # them to the activations' dtype where they are used.
        weight = weight.detach().reshape(module.weight.shape).to(devices.cpu).contiguous()
        module.weight = torch.nn.Parameter(weight, requires_grad=False)

        return module

    def factors(self, device):
        """The up and down matrices in float32 on `device`, with a convolution's kernel flattened into the columns of down."""
        window = openclaw_lora_factor_transfers.current_window()
        pair = window.try_copy_pair(self.up_model.weight, self.down_model.weight, device) if window is not None else None
        if pair is None:
            pair = (factor.weight.to(device, dtype=torch.float32) for factor in (self.up_model, self.down_model))
        return tuple(factor.flatten(1) for factor in pair)

    def is_plain_product(self, weight):
        """Whether the whole delta for `weight` is up @ down times the module's scale and multiplier."""
        up, down = self.up_model.weight, self.down_model.weight
        return (
            getattr(self.calc_updown, "__func__", None) is _CALC_UPDOWN  # an extension may compute the delta its own way
            and self.mid_model is None and self.bias is None and self.dora_scale is None and self.network.dyn_dim is None
            and (up.shape[0], *down.shape[1:]) == tuple(weight.shape) and up.numel() == up.shape[0] * down.shape[0]
        )

    def calc_updown(self, orig_weight):
        up = self.up_model.weight.to(orig_weight.device, dtype=torch.float32)
        down = self.down_model.weight.to(orig_weight.device, dtype=torch.float32)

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


_CALC_UPDOWN = NetworkModuleLora.calc_updown


def merge_products(weight, modules):
    """Add the deltas of `modules`, which are all plain products for `weight`, to the float32 `weight` in place.

    Their factors are joined, so the weight is read and written once instead of once or more per network: 16 adapters
    take a third of the time, and half of the float32 rounding error is gone.
    """
    ups, downs = [], []
    for module in modules:
        up, down = module.factors(weight.device)
        ups.append(up)
        downs.append(down * (module.calc_scale() * module.multiplier()))
    up, down = torch.cat(ups, 1), torch.cat(downs)
    if weight.ndim == 2:
        weight.addmm_(up, down)
    else:
        weight.add_((up @ down).reshape(weight.shape))
