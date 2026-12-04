from __future__ import annotations
import math
import os
import weakref
from collections import namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import sd_models, cache, devices, errors, hashes, shared
import modules.models.sd3.mmdit

NetworkWeights = namedtuple('NetworkWeights', ['network_key', 'sd_key', 'w', 'sd_module'])

metadata_tags_order = {"ss_sd_model_name": 1, "ss_resolution": 2, "ss_clip_skip": 3, "ss_num_train_images": 10, "ss_tag_frequency": 20}


class NetworkOnDisk:
    def __init__(self, name, filename):
        self.name = name
        self.filename = filename
        self.metadata = {}
        self.is_safetensors = os.path.splitext(filename)[1].lower() == ".safetensors"
        self.catalog_revision = cache.file_revision(os.stat(filename))
        if self.is_safetensors:
            try:
                self.metadata = self._read_metadata(filename)
            except Exception as e:
                errors.display(e, f"reading lora {filename}")

        if self.metadata:
            m = {}
            for k, v in sorted(self.metadata.items(), key=lambda x: metadata_tags_order.get(x[0], 999)):
                m[k] = v

            self.metadata = m

        self.alias = self.metadata.get('ss_output_name', self.name)

        digest = self._metadata_hash(self.metadata) or hashes.sha256_from_cache(
            filename, "lora/" + self.name, use_addnet_hash=self.is_safetensors,
        ) or ""
        if cache.file_revision(os.stat(filename)) != self.catalog_revision:
            raise OSError(f"LoRA source changed while cataloging {filename}")
        self._hash_identity = (self.catalog_revision, digest)

    def _read_metadata(self, filename):
        def read_metadata():
            return sd_models.read_metadata_from_safetensors(filename)

        return cache.cached_data_for_file('safetensors-metadata', "lora/" + self.name, filename, read_metadata) or {}

    @staticmethod
    def _metadata_hash(metadata):
        digest = metadata.get('sshs_model_hash')
        return digest if isinstance(digest, str) else ""

    @property
    def hash(self):
        return self._hash_identity[1]

    @property
    def shorthash(self):
        return self.hash[:12]

    def hash_for_source(self, filename, revision):
        """Resolve the legacy infotext hash before publication, for the source being parsed."""
        safetensors_source = os.path.splitext(filename)[1].lower() == ".safetensors"
        hash_revision, digest = self._hash_identity
        if hash_revision == revision and self.is_safetensors == safetensors_source and digest:
            return digest
        if safetensors_source:
            metadata = self.metadata if self.catalog_revision == revision and self.is_safetensors else self._read_metadata(filename)
            digest = self._metadata_hash(metadata)
            if digest:
                return digest
        return hashes.sha256(filename, "lora/" + self.name, use_addnet_hash=safetensors_source) or ""

    def has_current_hash(self, shorthash):
        revision, digest = self._hash_identity
        if not digest or digest[:12] != shorthash:
            return False
        try:
            return cache.file_revision(os.stat(self.filename)) == revision
        except OSError:
            return False

    def get_alias(self):
        import networks
        if shared.opts.lora_preferred_name == "Filename" or self.alias.lower() in networks.forbidden_network_aliases:
            return self.name
        else:
            return self.alias


SDXL_CLIP_G_TEXT_PROJECTION = "1_model_text_projection_parameter"


class OpenCLIPTextProjection:
    """A linear-style view of the raw right-multiplied OpenCLIP parameter."""

    network_layer_name = SDXL_CLIP_G_TEXT_PROJECTION
    bias = None

    def __init__(self, clip):
        self._clip_ref = weakref.ref(clip)

    @property
    def clip(self):
        clip = self._clip_ref()
        if clip is None:
            raise RuntimeError("SDXL CLIP-G text projection owner was released")
        return clip

    @property
    def network_weights_backup(self):
        return getattr(self.clip, "network_weights_backup", None)

    @network_weights_backup.setter
    def network_weights_backup(self, value):
        # Model teardown already releases backups on registered modules.
        self.clip.network_weights_backup = value

    @property
    def weight(self):
        # Standard LoRA factors are [out, rank] and [rank, in]. Pooling multiplies by [in, out].
        return self.clip.text_projection.T


def is_text_encoder_key(sd_key):
    """Whether a layer key (NetworkModule.sd_key) names a text encoder layer: the layers that use te_multiplier. The
    U-Net's keys start with diffusion_model_, so their transformer blocks are past the first 20 characters."""
    return sd_key == SDXL_CLIP_G_TEXT_PROJECTION or 'transformer' in sd_key[:20]


class Network:  # LoraModule
    def __init__(self, name, network_on_disk: NetworkOnDisk):
        self.name = name
        self.network_on_disk = network_on_disk
        self.te_multiplier = 1.0
        self.unet_multiplier = 1.0
        self.dyn_dim = None
        self.modules = {}
        self.bundle_embeddings = {}
        self.mtime = None
        self.source_revision = None
        self.infotext_hash = getattr(network_on_disk, "shorthash", "") or ""
        self.may_borrow_cpu_weights = False

        self.mentioned_name = None
        """the text that was used to add the network to prompt - can be either name or an alias"""

        self.unmatched_keys = ()
        """state dict keys of the file that name no layer of the model it was loaded for (networks.load_network)"""

    def retain_tensor(self, tensor):
        """Keep adapter state independent of a CPU Safetensors file mapping."""
        if tensor is not None and self.may_borrow_cpu_weights and tensor.device.type == 'cpu':
            return tensor.clone()
        return tensor


class ModuleType:
    def create_module(self, net: Network, weights: NetworkWeights) -> Network | None:
        return None


class NetworkModule:
    def __init__(self, net: Network, weights: NetworkWeights):
        self.network = net
        self.network_key = weights.network_key
        self.sd_key = weights.sd_key
        self.sd_module = weights.sd_module

        if isinstance(self.sd_module, nn.MultiheadAttention):
            target = self.sd_module.in_proj_weight
        else:
            target = getattr(self.sd_module, "weight", None)
        if target is None:
            raise ValueError(f"LoRA layer {self.network_key} has no compatible weight on {type(self.sd_module).__name__}")

        self.shape = target.shape
        if isinstance(self.sd_module, (nn.MultiheadAttention, modules.models.sd3.mmdit.QkvLinear)):
            # Split projection keys map to their packed parent when the model has no individual Q/K/V children.
            layer_name = getattr(self.sd_module, "network_layer_name", None)
            if any(self.sd_key == f"{layer_name}_{projection}_proj" for projection in "qkv"):
                self.shape = (target.shape[0] // 3, target.shape[1])

        self.ops = None
        self.extra_kwargs = {}
        if isinstance(self.sd_module, nn.Conv2d):
            self.ops = F.conv2d
            self.extra_kwargs = {
                'stride': self.sd_module.stride,
                'padding': self.sd_module.padding
            }
        elif isinstance(self.sd_module, nn.Linear):
            self.ops = F.linear
        elif isinstance(self.sd_module, nn.LayerNorm):
            self.ops = F.layer_norm
            self.extra_kwargs = {
                'normalized_shape': self.sd_module.normalized_shape,
                'eps': self.sd_module.eps
            }
        elif isinstance(self.sd_module, nn.GroupNorm):
            self.ops = F.group_norm
            self.extra_kwargs = {
                'num_groups': self.sd_module.num_groups,
                'eps': self.sd_module.eps
            }

        self.dim = None
        self.bias = net.retain_tensor(weights.w.get("bias"))
        self.alpha = weights.w["alpha"].item() if "alpha" in weights.w else None
        self.scale = weights.w["scale"].item() if "scale" in weights.w else None
        for name, value in (("alpha", self.alpha), ("scale", self.scale)):
            if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError(f"LoRA layer {self.network_key} has a non-finite or non-real {name}")

        self.dora_scale = net.retain_tensor(weights.w.get("dora_scale"))
        self.dora_norm_dims = len(self.shape) - 1

    def multiplier(self):
        if is_text_encoder_key(self.sd_key):
            return self.network.te_multiplier
        else:
            return self.network.unet_multiplier

    def calc_scale(self):
        if self.scale is not None:
            return self.scale
        if self.dim is not None and self.alpha is not None:
            return self.alpha / self.dim

        return 1.0

    def apply_weight_decompose(self, updown, orig_weight):
        # Match the device/dtype
        orig_weight = orig_weight.to(updown.dtype)
        dora_scale = self.dora_scale.to(device=orig_weight.device, dtype=updown.dtype)
        updown = updown.to(orig_weight.device)

        merged_scale1 = updown + orig_weight
        # dora_scale holds the magnitude per output row ([out, 1, ...]: LyCORIS wd_on_out, its default since
        # 2025-04) or per input column ([1, in, ...]); the matching norm of the merged weight is taken over the
        # remaining axes, plus eps against all-zero rows/columns as in LyCORIS.
        same_rank = dora_scale.dim() == merged_scale1.dim() >= 2
        if same_rank and dora_scale.shape[0] == merged_scale1.shape[0] and dora_scale.shape[1] == 1:
            merged_scale1_norm = (
                merged_scale1.reshape(merged_scale1.shape[0], -1)
                .norm(dim=1, keepdim=True)
                .reshape(merged_scale1.shape[0], *[1] * self.dora_norm_dims)
            )
        elif same_rank and dora_scale.shape[0] == 1 and dora_scale.shape[1] == merged_scale1.shape[1]:
            merged_scale1_norm = (
                merged_scale1.transpose(0, 1)
                .reshape(merged_scale1.shape[1], -1)
                .norm(dim=1, keepdim=True)
                .reshape(merged_scale1.shape[1], *[1] * self.dora_norm_dims)
                .transpose(0, 1)
            )
        else:
            raise RuntimeError(f"dora_scale shape {tuple(dora_scale.shape)} does not match weight shape {tuple(merged_scale1.shape)}")
        merged_scale1_norm = merged_scale1_norm + torch.finfo(merged_scale1_norm.dtype).eps

        dora_merged = (
            merged_scale1 * (dora_scale / merged_scale1_norm)
        )
        final_updown = dora_merged - orig_weight
        return final_updown

    def finalize_updown(self, updown, orig_weight, output_shape, ex_bias=None):
        if self.bias is not None:
            # A full or normalization delta may alias the adapter tensor shared by multiple prompt occurrences.
            updown = updown.reshape(self.bias.shape) + self.bias.to(orig_weight.device, dtype=updown.dtype)
            updown = updown.reshape(output_shape)

        if len(output_shape) == 4:
            updown = updown.reshape(output_shape)

        # A matrix can represent a pointwise convolution without its two singleton spatial dimensions.
        if orig_weight.ndim == 4 and orig_weight.shape[-2:] == (1, 1) and updown.shape == orig_weight.shape[:2]:
            updown = updown[:, :, None, None]

        if ex_bias is not None:
            ex_bias = ex_bias * self.multiplier()

        updown = updown * self.calc_scale()

        if self.dora_scale is not None:
            updown = self.apply_weight_decompose(updown, orig_weight)

        return updown * self.multiplier(), ex_bias

    def calc_updown(self, target):
        """Return (weight delta, extra bias or None) for the layer whose current weight is `target`.

        Deltas are computed in float32 on target's device whatever the stored dtypes of the network
        tensors and of target; merges add them to a float32 copy of the base weight and round once.
        """
        raise NotImplementedError()

    def forward(self, x, y):
        """A general forward implementation for all modules"""
        if self.ops is None:
            raise NotImplementedError()
        else:
            target = self.sd_module.weight
            with devices.ieee_matmul_precision(), torch.autocast(target.device.type, enabled=False):
                updown, ex_bias = self.calc_updown(target)
            ex_bias = ex_bias.to(x.dtype) if ex_bias is not None else None
            return y + self.ops(x, weight=updown.to(x.dtype), bias=ex_bias, **self.extra_kwargs)

