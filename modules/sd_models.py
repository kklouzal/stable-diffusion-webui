import collections
import contextlib
import functools
import importlib
import os
import sys
import threading
import enum
import typing

import torch
import re
import safetensors.torch
from omegaconf import OmegaConf, ListConfig
from urllib import request
import ldm.modules.midas as midas

from modules import paths, shared, modelloader, devices, script_callbacks, sd_vae, sd_disable_initialization, errors, hashes, sd_models_config, sd_unet, sd_models_xl, cache, extra_networks, processing, lowvram, sd_hijack, patches, torchao_model_cache, torchao_weight_quant, util, openclaw_cuda_graphs, openclaw_vae_decode_graphs, openclaw_lifecycle_epochs
from modules.hashes import partial_hash_from_cache as model_hash  # noqa: F401 for backwards compatibility
from modules.timer import Timer
from modules.shared import opts
import tomesd
import numpy as np

model_dir = "Stable-diffusion"
model_path = os.path.abspath(os.path.join(paths.models_path, model_dir))

checkpoints_list = {}
checkpoint_aliases = {}
checkpoints_loaded = collections.OrderedDict()


class _CheckpointStateDict(dict):
    """Checkpoint tensors with the file revision they came from. mapped: they are pages of the file, not copies of it."""

    def __init__(self, tensors, source_file_key, mapped=False):
        super().__init__(tensors)
        self.source_file_key = source_file_key
        self.mapped = mapped

    def copy(self):
        return _CheckpointStateDict(self, self.source_file_key, self.mapped)


class CheckpointWeights(typing.NamedTuple):
    """The mapped checkpoint tensors of one UNet layer, by parameter name."""
    filename: str
    file_key: tuple
    tensors: dict


def remember_unet_checkpoint_weights(model, state_dict, filename):
    """Leave each UNet layer the checkpoint tensors it is about to be loaded from: the Lora extension merges into them
    instead of into weights that were already rounded to devices.dtype. A mapping costs address space, not memory, so
    only a checkpoint that is mapped is remembered. None as state_dict forgets the previous checkpoint's."""
    prefix = "model.diffusion_model."
    for name, module in model.model.diffusion_model.named_modules():
        module.__dict__.pop("checkpoint_weights", None)
        if state_dict is None:
            continue
        tensors = {field: state_dict[key] for field in ("weight", "bias") if (key := f"{prefix}{name}.{field}") in state_dict}
        if tensors:
            module.checkpoint_weights = CheckpointWeights(filename, state_dict.source_file_key, tensors)


def own_unconverted_weights(model, state_dict):
    """Replace the mapped tensors that load_state_dict would copy to CUDA in the dtype they have by copies in memory.

    A conversion runs on the CPU and reads the mapping at 10-20 GB/s. Without one, CUDA reads the pages of the file
    itself, at 0.2 GB/s on GB10 even when all of them are cached: 17 s for SDXL's float32 text encoders."""
    for name, parameter in model.named_parameters():
        tensor = state_dict.get(name)
        if tensor is not None and parameter.is_cuda and tensor.device.type == "cpu" and tensor.dtype == parameter.dtype:
            state_dict[name] = tensor.clone()


def _state_dict_cache_key(checkpoint_info, file_key):
    return (*file_key, getattr(checkpoint_info, "sha256", None))


def _model_matches_checkpoint_file(model, file_key):
    return getattr(model, "checkpoint_file_key", None) == file_key


class ModelType(enum.Enum):
    SD1 = 1
    SD2 = 2
    SDXL = 3
    SSD = 4
    SD3 = 5


path_is_parent = util.path_is_parent


def replace_key(d, key, new_key, value):
    keys = list(d.keys())

    d[new_key] = value

    if key not in keys:
        return d

    index = keys.index(key)
    keys[index] = new_key

    new_d = {k: d[k] for k in keys}

    d.clear()
    d.update(new_d)
    return d


class CheckpointInfo:
    def __init__(self, filename):
        self.filename = filename
        abspath = os.path.abspath(filename)
        abs_ckpt_dir = os.path.abspath(shared.cmd_opts.ckpt_dir) if shared.cmd_opts.ckpt_dir is not None else None

        self.is_safetensors = os.path.splitext(filename)[1].lower() == ".safetensors"

        if abs_ckpt_dir and path_is_parent(abs_ckpt_dir, abspath):
            name = os.path.relpath(abspath, abs_ckpt_dir)
        elif path_is_parent(model_path, abspath):
            name = os.path.relpath(abspath, model_path)
        else:
            name = os.path.basename(filename)

        if name.startswith("\\") or name.startswith("/"):
            name = name[1:]

        def read_metadata():
            metadata = read_metadata_from_safetensors(filename)
            metadata.pop('modelspec.thumbnail', None)

            return metadata

        self.metadata = {}
        if self.is_safetensors:
            try:
                self.metadata = cache.cached_data_for_file('safetensors-metadata', "checkpoint/" + name, filename, read_metadata)
            except Exception as e:
                errors.display(e, f"reading metadata for {filename}")

        self.name = name
        self.name_for_extra = os.path.splitext(os.path.basename(filename))[0]
        self.model_name = os.path.splitext(name.replace("/", "_").replace("\\", "_"))[0]
        self.hash = hashes.partial_hash_from_cache(filename)

        self.sha256 = hashes.sha256_from_cache(self.filename, f"checkpoint/{name}")
        self.shorthash = self.sha256[0:10] if self.sha256 else None

        self.title = name if self.shorthash is None else f'{name} [{self.shorthash}]'
        self.short_title = self.name_for_extra if self.shorthash is None else f'{self.name_for_extra} [{self.shorthash}]'

        self.ids = [self.hash, self.model_name, self.title, name, self.name_for_extra, f'{name} [{self.hash}]']
        if self.shorthash:
            self.ids += [self.shorthash, self.sha256, f'{self.name} [{self.shorthash}]', f'{self.name_for_extra} [{self.shorthash}]']

    def register(self):
        checkpoints_list[self.title] = self
        for id in self.ids:
            checkpoint_aliases[id] = self

    def calculate_shorthash(self):
        self.sha256 = hashes.sha256(self.filename, f"checkpoint/{self.name}")
        if self.sha256 is None:
            return

        shorthash = self.sha256[0:10]
        if self.shorthash == self.sha256[0:10]:
            return self.shorthash

        self.shorthash = shorthash

        if self.shorthash not in self.ids:
            self.ids += [self.shorthash, self.sha256, f'{self.name} [{self.shorthash}]', f'{self.name_for_extra} [{self.shorthash}]']

        old_title = self.title
        self.title = f'{self.name} [{self.shorthash}]'
        self.short_title = f'{self.name_for_extra} [{self.shorthash}]'

        replace_key(checkpoints_list, old_title, self.title, self)
        self.register()

        return self.shorthash


try:
    # this silences the annoying "Some weights of the model checkpoint were not used when initializing..." message at start.
    from transformers import logging, CLIPModel  # noqa: F401

    logging.set_verbosity_error()
except Exception:
    pass


def setup_model():
    """called once at startup to do various one-time tasks related to SD models"""

    os.makedirs(model_path, exist_ok=True)

    enable_midas_autodownload()
    patch_given_betas()


def checkpoint_tiles(use_short=False):
    return [x.short_title if use_short else x.title for x in checkpoints_list.values()]


def list_models():
    checkpoints_list.clear()
    checkpoint_aliases.clear()

    cmd_ckpt = shared.cmd_opts.ckpt
    if shared.cmd_opts.no_download_sd_model or cmd_ckpt != shared.sd_model_file or os.path.exists(cmd_ckpt):
        model_url = None
        expected_sha256 = None
    else:
        model_url = f"{shared.hf_endpoint}/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors"
        expected_sha256 = '6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa'

    model_list = modelloader.load_models(model_path=model_path, model_url=model_url, command_path=shared.cmd_opts.ckpt_dir, ext_filter=[".ckpt", ".safetensors"], download_name="v1-5-pruned-emaonly.safetensors", ext_blacklist=[".vae.ckpt", ".vae.safetensors"], hash_prefix=expected_sha256)

    if os.path.exists(cmd_ckpt):
        checkpoint_info = CheckpointInfo(cmd_ckpt)
        checkpoint_info.register()

        shared.opts.data['sd_model_checkpoint'] = checkpoint_info.title
    elif cmd_ckpt is not None and cmd_ckpt != shared.default_sd_model_file:
        print(f"Checkpoint in --ckpt argument not found (Possible it was moved to {model_path}: {cmd_ckpt}", file=sys.stderr)

    for filename in model_list:
        checkpoint_info = CheckpointInfo(filename)
        checkpoint_info.register()


re_strip_checksum = re.compile(r"\s*\[[^]]+]\s*$")


def get_closet_checkpoint_match(search_string):
    if not search_string:
        return None

    checkpoint_info = checkpoint_aliases.get(search_string, None)
    if checkpoint_info is not None:
        return checkpoint_info

    found = sorted([info for info in checkpoints_list.values() if search_string in info.title], key=lambda x: len(x.title))
    if found:
        return found[0]

    search_string_without_checksum = re.sub(re_strip_checksum, '', search_string)
    found = sorted([info for info in checkpoints_list.values() if search_string_without_checksum in info.title], key=lambda x: len(x.title))
    if found:
        return found[0]

    return None


def select_checkpoint():
    """Raises `FileNotFoundError` if no checkpoints are found."""
    model_checkpoint = shared.opts.sd_model_checkpoint

    checkpoint_info = checkpoint_aliases.get(model_checkpoint, None)
    if checkpoint_info is not None:
        return checkpoint_info

    if len(checkpoints_list) == 0:
        error_message = "No checkpoints found. When searching for checkpoints, looked at:"
        if shared.cmd_opts.ckpt is not None:
            error_message += f"\n - file {os.path.abspath(shared.cmd_opts.ckpt)}"
        error_message += f"\n - directory {model_path}"
        if shared.cmd_opts.ckpt_dir is not None:
            error_message += f"\n - directory {os.path.abspath(shared.cmd_opts.ckpt_dir)}"
        error_message += "Can't run without a checkpoint. Find and place a .ckpt or .safetensors file into any of those locations."
        raise FileNotFoundError(error_message)

    checkpoint_info = next(iter(checkpoints_list.values()))
    if model_checkpoint is not None:
        print(f"Checkpoint {model_checkpoint} not found; loading fallback {checkpoint_info.title}", file=sys.stderr)

    return checkpoint_info


checkpoint_dict_replacements_sd1 = {
    'cond_stage_model.transformer.embeddings.': 'cond_stage_model.transformer.text_model.embeddings.',
    'cond_stage_model.transformer.encoder.': 'cond_stage_model.transformer.text_model.encoder.',
    'cond_stage_model.transformer.final_layer_norm.': 'cond_stage_model.transformer.text_model.final_layer_norm.',
}

checkpoint_dict_replacements_sd2_turbo = { # Converts SD 2.1 Turbo from SGM to LDM format.
    'conditioner.embedders.0.': 'cond_stage_model.',
}


def transform_checkpoint_dict_key(k, replacements):
    for text, replacement in replacements.items():
        if k.startswith(text):
            k = replacement + k[len(text):]

    return k


def get_state_dict_from_checkpoint(pl_sd):
    pl_sd = pl_sd.pop("state_dict", pl_sd)
    pl_sd.pop("state_dict", None)

    is_sd2_turbo = 'conditioner.embedders.0.model.ln_final.weight' in pl_sd and pl_sd['conditioner.embedders.0.model.ln_final.weight'].size()[0] == 1024

    sd = {}
    for k, v in pl_sd.items():
        if is_sd2_turbo:
            new_key = transform_checkpoint_dict_key(k, checkpoint_dict_replacements_sd2_turbo)
        else:
            new_key = transform_checkpoint_dict_key(k, checkpoint_dict_replacements_sd1)

        if new_key is not None:
            sd[new_key] = v

    pl_sd.clear()
    pl_sd.update(sd)

    return pl_sd


def read_metadata_from_safetensors(filename):
    import json

    with open(filename, mode="rb") as file:
        metadata_len = file.read(8)
        metadata_len = int.from_bytes(metadata_len, "little")
        json_start = file.read(2)

        assert metadata_len > 2 and json_start in (b'{"', b"{'"), f"{filename} is not a safetensors file"

        res = {}

        try:
            json_data = json_start + file.read(metadata_len-2)
            json_obj = json.loads(json_data)
            for k, v in json_obj.get("__metadata__", {}).items():
                res[k] = v
                if isinstance(v, str) and v[0:1] == '{':
                    try:
                        res[k] = json.loads(v)
                    except Exception:
                        pass
        except Exception:
             errors.report(f"Error reading metadata from file: {filename}", exc_info=True)

        return res


def read_state_dict(checkpoint_file, print_global_state=False, map_location=None, owned=False):
    """The tensors of a checkpoint, VAE or adapter file, safetensors ones in the order of their data.

    CPU tensors of a safetensors file borrow the mapped file, which can still be edited and is read page by page, unless
    `owned` is set or the "Disable memmapping" option is on. `owned` is far faster for many small tensors that are kept:
    copying 2.6 GB of LoRA factors out of the mapping took 6.8 s, reading them 0.5 s."""
    _, extension = os.path.splitext(checkpoint_file)
    if extension.lower() == ".safetensors":
        device = map_location or shared.weight_load_location or devices.get_optimal_device_name()

        backend = "pread" if owned or shared.opts.disable_mmap_load_safetensors else "mmap"
        pl_sd = safetensors.torch.load_file(checkpoint_file, device=device, backend=backend)
    else:
        pl_sd = torch.load(checkpoint_file, map_location=map_location or shared.weight_load_location)

    if print_global_state and "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")

    sd = get_state_dict_from_checkpoint(pl_sd)
    return sd


def read_ahead(filename):
    """Fetch a checkpoint into the page cache while the load consumes its mapping. The page faults of a cold mapping read
    128 KB at a time and wait for each. Advisory: pages that are cached already cost nothing."""
    block = 128 * 1024  # the kernel's default read-ahead window; it cuts longer requests down to it

    def request_blocks():
        with open(filename, "rb") as file:
            for offset in range(0, os.path.getsize(filename), block):
                os.posix_fadvise(file.fileno(), offset, block, os.POSIX_FADV_WILLNEED)

    threading.Thread(target=request_blocks, name="checkpoint-read-ahead", daemon=True).start()


def _read_checkpoint_state_dict(filename, file_key):
    mapped = filename.lower().endswith(".safetensors") and not shared.opts.disable_mmap_load_safetensors
    if mapped and hasattr(os, "posix_fadvise"):
        read_ahead(filename)
    state_dict = read_state_dict(filename)
    if cache.file_cache_key(filename) != file_key:
        raise RuntimeError(f"Checkpoint source changed while reading weights: {filename}")
    mapped = mapped and all(tensor.device.type == "cpu" for tensor in state_dict.values())
    return _CheckpointStateDict(state_dict, file_key if file_key[1] is not None else None, mapped)


def get_checkpoint_state_dict(checkpoint_info: CheckpointInfo, timer):
    file_key = cache.file_cache_key(checkpoint_info.filename)
    sd_model_hash = checkpoint_info.calculate_shorthash()
    timer.record("calculate hash")
    cache_key = _state_dict_cache_key(checkpoint_info, file_key)
    cache.drop_stale_file_entries(checkpoints_loaded, cache_key)

    if cache_key in checkpoints_loaded:
        if cache.file_cache_key(checkpoint_info.filename) != file_key:
            raise RuntimeError(f"Checkpoint source changed before reusing cached weights: {checkpoint_info.filename}")
        # use checkpoint cache
        print(f"Loading weights [{sd_model_hash}] from cache")
        # move to end as latest
        checkpoints_loaded.move_to_end(cache_key)
        return checkpoints_loaded[cache_key].copy()

    print(f"Loading weights [{sd_model_hash}] from {checkpoint_info.filename}")
    res = _read_checkpoint_state_dict(checkpoint_info.filename, file_key)
    timer.record("load weights from disk")

    return res


class SkipWritingToConfig:
    """This context manager prevents load_model_weights from writing checkpoint name to the config when it loads weight."""

    skip = False
    previous = None

    def __enter__(self):
        self.previous = SkipWritingToConfig.skip
        SkipWritingToConfig.skip = True
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        SkipWritingToConfig.skip = self.previous


def check_fp8(model):
    if model is None:
        return None
    if shared.opts.fp8_storage == "Enable":
        enable_fp8 = True
    elif getattr(model, "is_sdxl", False) and shared.opts.fp8_storage == "Enable for SDXL":
        enable_fp8 = True
    else:
        enable_fp8 = False
    return enable_fp8


def weight_quant_storage_enabled(backend, model):
    """Whether the `<backend>_storage` option requests TorchAO weight quantization for `model`; None without a model."""
    if model is None:
        return None
    storage = getattr(shared.opts, f"{backend.name}_storage")
    return storage == "Enable" or (storage == "Enable for SDXL" and bool(getattr(model, "is_sdxl", False)))


def torchao_weight_quant_requested(model):
    return any(weight_quant_storage_enabled(backend, model) for backend in torchao_weight_quant.BACKENDS.values())


FLOAT32_TEXT_ENCODER_MODULES = ("conditioner", "cond_stage_model")


def float32_text_encoder_names(model):
    """Names of `model`'s text encoder submodules that keep float32 weights under a lower-precision devices.dtype.

    The SD1/SD2 cond_stage_model and the SDXL conditioner (CLIP-L, OpenCLIP-G) keep float32 weights and run with
    autocast off (sd_hijack_clip.text_encoder_precision): with bfloat16 weights and residual stream their output
    is ~1e-2 (CLIP-L) to 3e-2 (OpenCLIP-G penultimate) relative L2 off a float64 reference, against 1e-6..2e-5 in
    float32. A low-precision weight storage that covers the text encoder keeps the devices.dtype path instead:
    fp8 storage, or TorchAO quantization with the "conditioner" coverage (it quantizes bfloat16 weights only).
    SD3's text encoders (text_encoders) keep their own precision handling.
    """
    if check_fp8(model) or any(
        weight_quant_storage_enabled(backend, model) and torchao_weight_quant.LINEAR_COVERAGE_CONDITIONER in selected_linear_coverage(backend)
        for backend in torchao_weight_quant.BACKENDS.values()
    ):
        return ()
    return tuple(name for name in FLOAT32_TEXT_ENCODER_MODULES if name in model._modules)


class DisableFastModelLoadingForTorchAOQuant:
    def __enter__(self):
        self.previous = None
        if any(getattr(shared.opts, f"{backend.name}_storage", "Disable") != "Disable" for backend in torchao_weight_quant.BACKENDS.values()):
            self.previous = shared.cmd_opts.disable_model_loading_ram_optimization
            shared.cmd_opts.disable_model_loading_ram_optimization = True

    def __exit__(self, exc_type, exc_value, exc_traceback):
        if self.previous is not None:
            shared.cmd_opts.disable_model_loading_ram_optimization = self.previous


def check_weight_quantization_mutual_exclusion(model):
    modes = [("FP8 weight", check_fp8(model))] + [(f"{backend.label} weight", weight_quant_storage_enabled(backend, model)) for backend in torchao_weight_quant.BACKENDS.values()]
    enabled = [name for name, active in modes if active]
    if len(enabled) > 1:
        raise RuntimeError(f"Weight quantization modes are mutually exclusive; disable all but one: {', '.join(enabled)}")


def torchao_quant_policy_signature(model):
    """Return the active TorchAO quantization policy that affects loaded weights."""
    if model is None:
        return None
    signature = []
    for backend in torchao_weight_quant.BACKENDS.values():
        enabled = bool(weight_quant_storage_enabled(backend, model))
        signature += [enabled, tuple(sorted(selected_linear_coverage(backend))) if enabled else (), backend.config_name if enabled else None]
    return (*signature, devices.dtype)


def model_matches_torchao_quant_policy(model):
    return getattr(model, "openclaw_torchao_quant_policy_signature", None) == torchao_quant_policy_signature(model)


def selected_linear_coverage(backend):
    selected = getattr(shared.opts, f"{backend.name}_linear_coverage", None)
    if selected is None:
        selected = torchao_weight_quant.LINEAR_COVERAGE_DEFAULT
    if isinstance(selected, str):
        selected = [selected]

    valid = set(torchao_weight_quant.LINEAR_COVERAGE_CHOICES)
    return {item for item in selected if item in valid}


def linear_region(fqn):
    if fqn.startswith("first_stage_model."):
        return "vae"
    if fqn.startswith("conditioner.") or fqn.startswith("cond_stage_model."):
        return torchao_weight_quant.LINEAR_COVERAGE_CONDITIONER
    if ".attn1." in fqn:
        return torchao_weight_quant.LINEAR_COVERAGE_SELF_ATTENTION
    if ".attn2." in fqn:
        return torchao_weight_quant.LINEAR_COVERAGE_CROSS_ATTENTION
    if fqn.startswith("model.diffusion_model."):
        return torchao_weight_quant.LINEAR_COVERAGE_UNET_OTHER
    return "other"


def linear_policy_skip_reason(backend, fqn):
    region = linear_region(fqn)
    if region in ("vae", "other"):
        return region
    if region not in selected_linear_coverage(backend):
        return region
    return None


def linear_skip_reason(backend, module, fqn):
    if not isinstance(module, torch.nn.Linear):
        return "not_linear"
    policy_reason = linear_policy_skip_reason(backend, fqn)
    if policy_reason is not None:
        return policy_reason
    return lora_backup_skip_reason(fqn) or backend.technical_linear_skip_reason(module)


def lora_backup_skip_reason(fqn):
    # The A1111 LoRA hook for torch.nn.MultiheadAttention mutates the parent
    # module in_proj_weight/out_proj.weight directly instead of flowing through
    # Linear.forward. When out_proj.weight is a TorchAO tensor subclass, the backup
    # path attempts weight.to(cpu, copy=True), which MXTensor/NVFP4Tensor reject.
    # Leave those out_proj linears BF16 so active LoRAs remain safe; ordinary
    # Linear layers still use the merge-then-quantize path.
    if fqn.endswith((".attn.out_proj", ".self_attn.out_proj")):
        return "multihead_attention_out_proj_lora_backup"
    return None


def apply_weight_quantization(backend, model, timer, source_path=None, *, source_file_key=None, source_parameters=()):
    name, label = backend.name, backend.label
    if devices.dtype != torch.bfloat16:
        raise RuntimeError(f"{label} weight requires --dtype bfloat16; TorchAO {label} kernels do not support float16 activations")
    if not torch.cuda.is_available():
        raise RuntimeError(f"{label} weight requires CUDA")

    first_stage = model.first_stage_model
    model.first_stage_model = None
    eligible = 0
    technical_compatible_linear = 0
    policy_skipped_linear = 0
    incompatible_linear = 0
    skipped_linear = 0
    skipped_reasons = {}
    policy_skipped_reasons = {}
    incompatible_reasons = {}
    skipped_names = []
    managed_modules = []
    managed_ids = set()
    for fqn, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            technical_reason = backend.technical_linear_skip_reason(module)
            policy_reason = linear_policy_skip_reason(backend, fqn)
            if technical_reason is None:
                technical_compatible_linear += 1
            if policy_reason is not None:
                policy_skipped_linear += 1
                policy_skipped_reasons[policy_reason] = policy_skipped_reasons.get(policy_reason, 0) + 1
                reason = policy_reason
            elif technical_reason is not None:
                incompatible_linear += 1
                incompatible_reasons[technical_reason] = incompatible_reasons.get(technical_reason, 0) + 1
                reason = technical_reason
            else:
                reason = lora_backup_skip_reason(fqn)

            if reason is None:
                eligible += 1
                managed_modules.append((fqn, module))
                managed_ids.add(id(module))
            else:
                skipped_linear += 1
                skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
                skipped_names.append({"name": fqn, "reason": reason, "shape": tuple(module.weight.shape) if module.weight is not None else None})
    quant_filter = lambda module, fqn: id(module) in managed_ids
    cache_source = source_path
    if source_file_key is None or not all(
        f"{fqn}.weight" in source_parameters
        and (module.bias is None or f"{fqn}.bias" in source_parameters)
        for fqn, module in managed_modules
    ):
        # A checkpoint digest cannot identify missing weights supplied by another file or by initialization.
        cache_source = None
    cache_loaded = False
    try:
        try:
            delattr(model, f"network_{name}_managed_modules")
        except AttributeError:
            pass
        for _fqn, module in managed_modules:
            backend.capture_base(module)
        backend.clear_prepared_markers(model)

        selected_coverage = sorted(selected_linear_coverage(backend))
        cache_loaded = torchao_model_cache.load_into_model(
            backend, model, cache_source, quant_filter, shared.device, selected_coverage, source_file_key=source_file_key,
        )
        if not cache_loaded:
            from torchao.quantization import quantize_
            config = backend.make_config()
            backend.validate_config(config)
            # Move the BF16 model to CUDA before inserting TorchAO tensor
            # subclasses. Passing device= to quantize_ makes TorchAO call
            # Module.to() on parent modules after earlier children may already
            # be tensor-subclass-backed, which hits unsupported shallow-copy dispatch.
            model.to(devices.device)
            quantize_(model, config, filter_fn=quant_filter)
            if cache_source is not None:
                try:
                    torchao_model_cache.save_from_model(
                        backend, model, cache_source, quant_filter, eligible, skipped_linear, skipped_reasons,
                        selected_coverage, source_file_key=source_file_key,
                    )
                except (OSError, RuntimeError) as error:
                    print(f"Could not save {label} cache for {cache_source}: {error}", flush=True)
        # Fresh or cache-verified weights already implement the empty adapter set.
        setattr(model, f"network_{name}_new_base_config", (backend.config_name, tuple(selected_coverage)))
        setattr(model, f"{name}_quantization_stats", {"eligible_linear": eligible, "technical_compatible_linear": technical_compatible_linear, "policy_allowed_linear": eligible, "selected_linear_coverage": selected_coverage, "policy_skipped_linear": policy_skipped_linear, "incompatible_linear": incompatible_linear, "skipped_linear": skipped_linear, "skipped_reasons": skipped_reasons, "policy_skipped_reasons": policy_skipped_reasons, "incompatible_reasons": incompatible_reasons, "skipped_names": skipped_names, "config": backend.config_name, "cache_loaded": cache_loaded})
    finally:
        model.first_stage_model = first_stage
    action = "Loaded cached" if cache_loaded else "Applied"
    print(f"{action} {label} weight quantization for {eligible} policy-allowed Linear modules with coverage {selected_coverage}; policy-skipped {policy_skipped_linear}, technically incompatible {incompatible_linear} ({skipped_reasons})", flush=True)
    timer.record(f"load {name} cache" if cache_loaded else f"apply {name}")


def set_model_type(model, state_dict):
    model.is_sd1 = False
    model.is_sd2 = False
    model.is_sdxl = False
    model.is_ssd = False
    model.is_sd3 = False

    if "model.diffusion_model.x_embedder.proj.weight" in state_dict:
        model.is_sd3 = True
        model.model_type = ModelType.SD3
    elif hasattr(model, 'conditioner'):
        model.is_sdxl = True

        if 'model.diffusion_model.middle_block.1.transformer_blocks.0.attn1.to_q.weight' not in state_dict.keys():
            model.is_ssd = True
            model.model_type = ModelType.SSD
        else:
            model.model_type = ModelType.SDXL
    elif hasattr(model.cond_stage_model, 'model'):
        model.is_sd2 = True
        model.model_type = ModelType.SD2
    else:
        model.is_sd1 = True
        model.model_type = ModelType.SD1


def set_model_fields(model):
    if not hasattr(model, 'latent_channels'):
        model.latent_channels = 4


def remap_sdxl_clip_text_model_state_dict_if_needed(model, state_dict):
    if not getattr(model, 'is_sdxl', False) or not hasattr(model, 'conditioner'):
        return

    remapped = 0
    for embedder_index, embedder in enumerate(getattr(model.conditioner, 'embedders', [])):
        transformer = getattr(embedder, 'transformer', None)
        if transformer is None or hasattr(transformer, 'text_model'):
            continue

        prefix = f'conditioner.embedders.{embedder_index}.transformer.text_model.'
        for key in [k for k in list(state_dict.keys()) if k.startswith(prefix)]:
            new_key = f'conditioner.embedders.{embedder_index}.transformer.{key[len(prefix):]}'
            state_dict[new_key] = state_dict.pop(key)
            remapped += 1

    if remapped > 0:
        print(f'Remapped {remapped} SDXL CLIP checkpoint keys for flat CLIPTextModel layout')


def load_model_weights(model, checkpoint_info: CheckpointInfo, state_dict, timer):
    sd_model_hash = checkpoint_info.calculate_shorthash()
    timer.record("calculate hash")

    if state_dict is None:
        state_dict = get_checkpoint_state_dict(checkpoint_info, timer)
    source_file_key = getattr(state_dict, "source_file_key", None)
    if source_file_key is not None and cache.file_cache_key(checkpoint_info.filename) != source_file_key:
        raise RuntimeError(f"Checkpoint source changed before applying weights: {checkpoint_info.filename}")

    # Some published checkpoints ship only the denoiser and conditioner. The meta loader materializes absent
    # parameters as zeros, so a successful strict=False load alone cannot certify a usable VAE.
    requires_external_vae = (
        not any(key.startswith("first_stage_model.") for key in state_dict)
        and next(model.first_stage_model.parameters(), None) is not None
    )
    vae_file, vae_source = sd_vae.resolve_vae(checkpoint_info.filename).tuple()
    sd_vae.validate_vae_selection(vae_file, requires_external_vae, checkpoint_info)

    if devices.fp8:
        # prevent model to load state dict in fp8
        model.half()

    set_model_type(model, state_dict)
    set_model_fields(model)
    if 'ztsnr' in state_dict:
        model.ztsnr = True
    else:
        model.ztsnr = False

    if model.is_sdxl:
        sd_models_xl.extend_sdxl(model)

    if model.is_ssd:
        sd_hijack.model_hijack.convert_sdxl_to_ssd(model)

    remap_sdxl_clip_text_model_state_dict_if_needed(model, state_dict)

    torchao_quant_enabled = torchao_weight_quant_requested(model)
    source_parameters = set(state_dict) if torchao_quant_enabled and source_file_key is not None else ()
    cache_key = _state_dict_cache_key(checkpoint_info, source_file_key) if source_file_key is not None else None
    cache_candidate = None
    if shared.opts.sd_checkpoint_cache > 0 and not torchao_quant_enabled and cache_key is not None:
        # LoadStateDictOnMeta consumes its dictionary. Keep a separate mapping for the cache,
        # which is published only after the load has succeeded.
        cache_candidate = state_dict.copy()
    elif torchao_quant_enabled:
        # TorchAO quantized paths must never retain checkpoint state-dict cache
        # entries: the optimized/meta loading path can mutate cached tensors
        # into meta placeholders, and later reloads need pristine disk reads.
        checkpoints_loaded.clear()

    check_weight_quantization_mutual_exclusion(model)

    if hasattr(model, "before_load_weights"):
        model.before_load_weights(state_dict)

    model.checkpoint_file_key = None
    restore_torchao_quantized_linears_for_reload(model)
    float32_text_encoders = float32_text_encoder_names(model) if devices.dtype != torch.float32 else ()
    for name in float32_text_encoders:
        # Before the load: copy_ into the lower-precision parameters a model loaded under another policy kept (or
        # model.half() above) would round the checkpoint's weights.
        getattr(model, name).float()
    # A model that held fp8 weights is loaded in fp16 (above), so its weights are not one rounding of the checkpoint's.
    mapped = getattr(state_dict, "mapped", False) and source_file_key is not None and not devices.fp8
    remember_unet_checkpoint_weights(model, state_dict if mapped else None, checkpoint_info.filename)
    if getattr(state_dict, "mapped", False):
        own_unconverted_weights(model, state_dict)
    model.load_state_dict(state_dict, strict=False)
    timer.record("apply weights to model")

    if hasattr(model, "after_load_weights"):
        model.after_load_weights(state_dict)

    # CPU Safetensors mappings can change during parameter copies or their hooks.
    # Validate after the last source-tensor read, before any cache or checkpoint commit.
    if source_file_key is not None and cache.file_cache_key(checkpoint_info.filename) != source_file_key:
        checkpoints_loaded.pop(cache_key, None)
        raise RuntimeError(f"Checkpoint source changed while applying weights: {checkpoint_info.filename}")

    del state_dict

    # Set is_sdxl_inpaint flag.
    # Checks Unet structure to detect inpaint model. The inpaint model's
    # checkpoint state_dict does not contain the key
    # 'diffusion_model.input_blocks.0.0.weight'.
    diffusion_model_input = model.model.state_dict().get(
        'diffusion_model.input_blocks.0.0.weight'
    )
    model.is_sdxl_inpaint = (
        model.is_sdxl and
        diffusion_model_input is not None and
        diffusion_model_input.shape[1] == 9
    )

    if shared.cmd_opts.opt_channelslast:
        model.to(memory_format=torch.channels_last)
        timer.record("apply channels_last")

    if devices.dtype == torch.float32:
        model.float()
        model.alphas_cumprod_original = model.alphas_cumprod
        devices.dtype_unet = torch.float32
        assert shared.cmd_opts.precision != "half", "Cannot use --precision half with --dtype float32/--no-half"
        timer.record("apply float()")
    else:
        vae = model.first_stage_model
        depth_model = getattr(model, 'depth_model', None)

        # remove VAE from model-wide dtype conversion; VAE policy is applied explicitly below
        model.first_stage_model = None
        # with --upcast-sampling, don't convert the depth model weights to the low-precision UNet dtype
        if shared.cmd_opts.upcast_sampling and depth_model:
            model.depth_model = None

        text_encoders = {name: getattr(model, name) for name in float32_text_encoders}
        for name in text_encoders:
            setattr(model, name, None)

        alphas_cumprod = model.alphas_cumprod
        model.alphas_cumprod = None
        model.to(devices.dtype)
        model.alphas_cumprod = alphas_cumprod
        model.alphas_cumprod_original = alphas_cumprod
        model.first_stage_model = vae
        for name, text_encoder in text_encoders.items():
            setattr(model, name, text_encoder)
        if depth_model:
            model.depth_model = depth_model

        devices.dtype_unet = devices.dtype
        timer.record(f"apply {devices.dtype} to model")

    apply_alpha_schedule_override(model)

    for module in model.modules():
        if hasattr(module, 'fp16_weight'):
            del module.fp16_weight
        if hasattr(module, 'fp16_bias'):
            del module.fp16_bias

    if check_fp8(model):
        devices.fp8 = True
        first_stage = model.first_stage_model
        model.first_stage_model = None
        for module in model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                if shared.opts.cache_fp16_weight:
                    module.fp16_weight = module.weight.data.clone().cpu().half()
                    if module.bias is not None:
                        module.fp16_bias = module.bias.data.clone().cpu().half()
                module.to(torch.float8_e4m3fn)
        model.first_stage_model = first_stage
        timer.record("apply fp8")
    else:
        devices.fp8 = False

    for backend in torchao_weight_quant.BACKENDS.values():
        enabled = bool(weight_quant_storage_enabled(backend, model))
        if enabled and lowvram.is_needed(model):
            raise RuntimeError(f"{backend.label} weight is not supported with --lowvram/--medvram; TorchAO tensor subclasses cannot use lowvram's generic module.to() shuttling safely")
        # devices.<backend name> records which backend the loaded model uses.
        setattr(devices, backend.name, enabled)
        if enabled:
            apply_weight_quantization(
                backend, model, timer, checkpoint_info.filename,
                source_file_key=source_file_key, source_parameters=source_parameters,
            )

    model.openclaw_torchao_quant_policy_signature = torchao_quant_policy_signature(model)

    devices.unet_needs_upcast = shared.cmd_opts.upcast_sampling and devices.dtype_unet in (torch.float16, torch.bfloat16)

    vae_dtype = torch.float32 if shared.cmd_opts.no_half_vae else devices.dtype
    model.first_stage_model.to(vae_dtype)
    devices.dtype_vae = model.vae_runtime_dtype = vae_dtype
    timer.record("apply dtype to VAE")

    if not SkipWritingToConfig.skip:
        shared.opts.data["sd_model_checkpoint"] = checkpoint_info.title
    model.sd_model_hash = sd_model_hash
    model.sd_model_checkpoint = checkpoint_info.filename
    model.sd_checkpoint_info = checkpoint_info
    model.requires_external_vae = requires_external_vae
    shared.opts.data["sd_checkpoint_hash"] = checkpoint_info.sha256

    if hasattr(model, 'logvar'):
        model.logvar = model.logvar.to(devices.device)  # fix for training

    sd_vae.delete_base_vae()
    sd_vae.clear_loaded_vae()
    sd_vae.load_vae(model, vae_file, vae_source)
    timer.record("load VAE")

    if cache_candidate is not None:
        cache.drop_stale_file_entries(checkpoints_loaded, cache_key)
        checkpoints_loaded[cache_key] = cache_candidate
    while len(checkpoints_loaded) > shared.opts.sd_checkpoint_cache:
        checkpoints_loaded.popitem(last=False)

    model.checkpoint_file_key = source_file_key
    model.checkpoint_load_token = object()


def enable_midas_autodownload():
    """
    Gives the ldm.modules.midas.api.load_model function automatic downloading.

    When the 512-depth-ema model, and other future models like it, is loaded,
    it calls midas.api.load_model to load the associated midas depth model.
    This function applies a wrapper to download the model to the correct
    location automatically.
    """

    midas_path = os.path.join(paths.models_path, 'midas')

    # stable-diffusion-stability-ai hard-codes the midas model path to
    # a location that differs from where other scripts using this model look.
    # HACK: Overriding the path here.
    for k, v in midas.api.ISL_PATHS.items():
        file_name = os.path.basename(v)
        midas.api.ISL_PATHS[k] = os.path.join(midas_path, file_name)

    midas_urls = {
        "dpt_large": "https://github.com/intel-isl/DPT/releases/download/1_0/dpt_large-midas-2f21e586.pt",
        "dpt_hybrid": "https://github.com/intel-isl/DPT/releases/download/1_0/dpt_hybrid-midas-501f0c75.pt",
        "midas_v21": "https://github.com/AlexeyAB/MiDaS/releases/download/midas_dpt/midas_v21-f6b98070.pt",
        "midas_v21_small": "https://github.com/AlexeyAB/MiDaS/releases/download/midas_dpt/midas_v21_small-70d6b9c8.pt",
    }

    midas.api.load_model_inner = midas.api.load_model

    def load_model_wrapper(model_type):
        path = midas.api.ISL_PATHS[model_type]
        if not os.path.exists(path):
            if not os.path.exists(midas_path):
                os.mkdir(midas_path)

            print(f"Downloading midas model weights for {model_type} to {path}")
            request.urlretrieve(midas_urls[model_type], path)
            print(f"{model_type} downloaded")

        return midas.api.load_model_inner(model_type)

    midas.api.load_model = load_model_wrapper


def patch_given_betas():
    import ldm.models.diffusion.ddpm

    def patched_register_schedule(*args, **kwargs):
        """a modified version of register_schedule function that converts plain list from Omegaconf into numpy"""

        if isinstance(args[1], ListConfig):
            args = (args[0], np.array(args[1]), *args[2:])

        original_register_schedule(*args, **kwargs)

    original_register_schedule = patches.patch(__name__, ldm.models.diffusion.ddpm.DDPM, 'register_schedule', patched_register_schedule)


def repair_config(sd_config, state_dict=None):
    if not hasattr(sd_config.model.params, "use_ema"):
        sd_config.model.params.use_ema = False

    if hasattr(sd_config.model.params, 'unet_config'):
        if devices.dtype == torch.float32:
            sd_config.model.params.unet_config.params.use_fp16 = False
        elif devices.dtype == torch.float16 and (shared.cmd_opts.upcast_sampling or shared.cmd_opts.precision == "half"):
            sd_config.model.params.unet_config.params.use_fp16 = True

    if hasattr(sd_config.model.params, 'first_stage_config'):
        if getattr(sd_config.model.params.first_stage_config.params.ddconfig, "attn_type", None) == "vanilla-xformers":
            sd_config.model.params.first_stage_config.params.ddconfig.attn_type = "vanilla"

    # For UnCLIP-L, override the hardcoded karlo directory: a copy in models/karlo, else the one shipped in configs/karlo
    if hasattr(sd_config.model.params, "noise_aug_config") and hasattr(sd_config.model.params.noise_aug_config.params, "clip_stats_path"):
        params = sd_config.model.params.noise_aug_config.params
        candidates = [params.clip_stats_path.replace("checkpoints/karlo_models", os.path.join(root, "karlo")) for root in (paths.models_path, shared.sd_configs_path)]
        params.clip_stats_path = next((path for path in candidates if os.path.isfile(path)), candidates[0])

    # Do not use checkpoint for inference.
    # This helps prevent extra performance overhead on checking parameters.
    # The perf overhead is about 100ms/it on 4090 for SDXL.
    if hasattr(sd_config.model.params, "network_config"):
        sd_config.model.params.network_config.params.use_checkpoint = False
    if hasattr(sd_config.model.params, "unet_config"):
        sd_config.model.params.unet_config.params.use_checkpoint = False



def rescale_zero_terminal_snr_abar(alphas_cumprod):
    alphas_bar_sqrt = alphas_cumprod.sqrt()

    # Store old values.
    alphas_bar_sqrt_0 = alphas_bar_sqrt[0].clone()
    alphas_bar_sqrt_T = alphas_bar_sqrt[-1].clone()

    # Shift so the last timestep is zero.
    alphas_bar_sqrt -= (alphas_bar_sqrt_T)

    # Scale so the first timestep is back to the old value.
    alphas_bar_sqrt *= alphas_bar_sqrt_0 / (alphas_bar_sqrt_0 - alphas_bar_sqrt_T)

    # Convert alphas_bar_sqrt to betas
    alphas_bar = alphas_bar_sqrt ** 2  # Revert sqrt
    alphas_bar[-1] = 4.8973451890853435e-08
    return alphas_bar


def apply_alpha_schedule_override(sd_model, p=None):
    """
    Applies an override to the alpha schedule of the model according to settings.
    - downcasts the alpha schedule to half precision
    - rescales the alpha schedule to have zero terminal SNR
    """

    if not hasattr(sd_model, 'alphas_cumprod') or not hasattr(sd_model, 'alphas_cumprod_original'):
        return

    sd_model.alphas_cumprod = sd_model.alphas_cumprod_original.to(shared.device)

    if opts.use_downcasted_alpha_bar:
        if p is not None:
            p.extra_generation_params['Downcast alphas_cumprod'] = opts.use_downcasted_alpha_bar
        sd_model.alphas_cumprod = sd_model.alphas_cumprod.half().to(shared.device)

    if opts.sd_noise_schedule == "Zero Terminal SNR" or (hasattr(sd_model, 'ztsnr') and sd_model.ztsnr):
        if p is not None:
            p.extra_generation_params['Noise Schedule'] = opts.sd_noise_schedule
        sd_model.alphas_cumprod = rescale_zero_terminal_snr_abar(sd_model.alphas_cumprod).to(shared.device)


sd1_clip_weight = 'cond_stage_model.transformer.text_model.embeddings.token_embedding.weight'
sd2_clip_weight = 'cond_stage_model.model.transformer.resblocks.0.attn.in_proj_weight'
sdxl_clip_weight = 'conditioner.embedders.1.model.ln_final.weight'
sdxl_refiner_clip_weight = 'conditioner.embedders.0.model.ln_final.weight'


class SdModelData:
    def __init__(self):
        self.sd_model = None
        self.loaded_sd_models = []
        self.was_loaded_at_least_once = False
        # Held for every model load: the first one (get_sd_model, e.g. on the startup load thread) and every
        # reload_model_weights. Re-entrant because a load can reach get_sd_model again (shared.sd_model) on its thread.
        self.lock = threading.RLock()

    def get_sd_model(self):
        if self.was_loaded_at_least_once:
            return self.sd_model

        if self.sd_model is None:
            with self.lock:
                if self.sd_model is not None or self.was_loaded_at_least_once:
                    return self.sd_model

                try:
                    load_model()

                except Exception as e:
                    errors.display(e, "loading stable diffusion model", full_traceback=True)
                    print("", file=sys.stderr)
                    print("Stable diffusion model failed to load", file=sys.stderr)
                    self.sd_model = None

        return self.sd_model

    def set_sd_model(self, v, already_loaded=False):
        self.sd_model = v
        if already_loaded:
            sd_vae.base_vae = getattr(v, "base_vae", None)
            sd_vae.loaded_vae_file = getattr(v, "loaded_vae_file", None)
            sd_vae.checkpoint_info = v.sd_checkpoint_info
            # A resident checkpoint retains its VAE precision, including a successful automatic retry.
            devices.dtype_vae = getattr(v, "vae_runtime_dtype", devices.dtype_vae)

        try:
            self.loaded_sd_models.remove(v)
        except ValueError:
            pass

        if v is not None:
            self.loaded_sd_models.insert(0, v)


model_data = SdModelData()


def empty_prompt_clip_policy(sd_model):
    if getattr(sd_model, "is_sdxl", False) and opts.sdxl_clip_l_skip is not True:
        return None
    return opts.CLIP_stop_at_last_layers


def get_empty_cond(sd_model):
    p = processing.StableDiffusionProcessingTxt2Img(disable_extra_networks=True)
    extra_networks.activate(p, {})
    policy = empty_prompt_clip_policy(sd_model)
    padding = encode_empty_prompt_crossattn(sd_model)
    sd_model.cond_stage_model_empty_prompt_clip_policy = policy
    return padding


def encode_empty_prompt_crossattn(sd_model):
    """Encode padding using the model's current text encoder weights."""
    if hasattr(sd_model, 'get_learned_conditioning'):
        d = sd_model.get_learned_conditioning([""])
    else:
        d = sd_model.cond_stage_model([""])

    if isinstance(d, dict):
        d = d['crossattn']

    return d


def torchao_quantization_active_or_requested(m):
    """True while a TorchAO backend is active (devices flag), applied to `m`, or requested for `m`; `m` may be None."""
    return any(
        getattr(devices, backend.name) or bool(getattr(m, f"{backend.name}_quantization_stats", None)) or bool(weight_quant_storage_enabled(backend, m))
        for backend in torchao_weight_quant.BACKENDS.values()
    )


def model_has_torchao_quantization(m):
    return m is not None and torchao_quantization_active_or_requested(m)


@contextlib.contextmanager
def _model_acceleration_boundary(reason, model):
    """Drop captured UNet and VAE CUDA graphs, and keep graph replay/capture out, while `model` moves or is torn down."""
    details = getattr(getattr(model, "sd_checkpoint_info", None), "filename", None)
    with openclaw_cuda_graphs.mutable_runtime_boundary(reason, details), openclaw_vae_decode_graphs.mutable_runtime_boundary(reason):
        yield


def send_model_to_cpu(m):
    if m is not None:
        movement_before = openclaw_lifecycle_epochs.model_location_marker(m)
        with _model_acceleration_boundary("model_to_cpu", m):
            if m.lowvram:
                lowvram.send_everything_to_cpu()
            else:
                if model_has_torchao_quantization(m):
                    restore_torchao_quantized_linears_for_reload(m, target_device=devices.cpu, target_dtype=devices.dtype)
                    send_torchao_quant_model_to_device(m, target=devices.cpu)
                else:
                    m.to(devices.cpu)
        openclaw_lifecycle_epochs.publish_model_movement_commit(m, before=movement_before, to_cpu=True)

    devices.torch_gc()


@functools.cache
def _device_has_unified_memory(device):
    """True for an integrated CUDA GPU (GB10): host and device allocations share one physical memory pool."""
    return device.type == "cuda" and bool(torch.cuda.get_device_properties(device).is_integrated)


def weights_load_in_place_on_device(m):
    """Whether new weights for the device-resident model `m` load straight into it instead of a CPU round trip.

    On unified memory, parking the model on the CPU to load weights frees no physical memory; it costs a full
    device-to-host copy, a CPU-side load and a full host-to-device copy, briefly holding both. Loading in place
    gives the same weights: copy_ from the CPU state_dict converts dtype on the CPU either way, and the remaining
    load steps are layout changes, same-dtype no-ops, or round-to-nearest-even casts that match the CPU bit for bit
    on non-NaN values. lowvram/medvram and TorchAO-quantized models keep their own movement paths.
    """
    return (
        m is not None
        and not m.lowvram
        and not model_has_torchao_quantization(m)
        and _device_has_unified_memory(devices.device)
    )


def checkpoint_switch_in_place_on_device(m):
    """Whether a checkpoint switch loads the new weights straight into the device-resident model `m`.

    Only with sd_checkpoints_limit == 1: the outgoing model is then never kept as a cached copy, so it is either
    reused as the container for the new weights or trashed. See weights_load_in_place_on_device.
    """
    return shared.opts.sd_checkpoints_limit == 1 and weights_load_in_place_on_device(m)


def release_model_for_in_place_reload(m):
    """send_model_to_cpu without the move: drop captured graphs before the weights are overwritten in place."""
    with _model_acceleration_boundary("model_reload_in_place", m):
        pass
    devices.torch_gc()


def model_target_device(m):
    if lowvram.is_needed(m):
        return devices.cpu
    else:
        return devices.device


def torchao_quant_tensor_types():
    return tuple(backend.tensor_type() for backend in torchao_weight_quant.BACKENDS.values())


def is_torchao_quant_tensor(tensor):
    return isinstance(tensor, torchao_quant_tensor_types())


def restore_torchao_quantized_linears_for_reload(model, *, target_device=None, target_dtype=None):
    """Replace TorchAO-quantized Linear params with BF16 backups before generic reload/move paths."""
    if model is None:
        return 0

    target_device = target_device or devices.device
    target_dtype = target_dtype or devices.dtype
    backups = []
    missing_backup = []
    for fqn, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or not is_torchao_quant_tensor(getattr(module, "weight", None)):
            continue

        for backend in torchao_weight_quant.BACKENDS.values():
            base_weight = getattr(module, f"network_{backend.name}_base_weight", None)
            if base_weight is not None:
                base_bias = getattr(module, f"network_{backend.name}_base_bias", None)
                backups.append((module, base_weight, base_bias))
                break
        else:
            missing_backup.append(fqn)

    if missing_backup:
        raise RuntimeError(f"Cannot safely reload TorchAO-quantized model; missing BF16 backup weights for {len(missing_backup)} Linear modules, first={missing_backup[:5]}")
    if not backups:
        return 0

    # A conversion can fail after earlier layers were restored. Invalidate prepared state before any writes.
    for backend in torchao_weight_quant.BACKENDS.values():
        backend.clear_prepared_markers(model)

    with torch.no_grad():
        for module, base_weight, base_bias in backups:
            weight = torch.nn.Parameter(base_weight.to(device=target_device, dtype=target_dtype), requires_grad=False)
            bias = None if base_bias is None else torch.nn.Parameter(base_bias.to(device=target_device, dtype=target_dtype), requires_grad=False)
            module._parameters["weight"] = weight
            if bias is not None or module.bias is not None:
                module._parameters["bias"] = bias

    print(f"Restored {len(backups)} TorchAO-quantized Linear modules to BF16 before reload or move", flush=True)
    return len(backups)


def send_torchao_quant_model_to_device(m, *, target=None):
    torchao_tensor_types = torchao_quant_tensor_types()
    target = torch.device(target or shared.device)
    if target.type == "cuda" and target.index is None:
        # Tensors report an indexed device ("cuda:0" != "cuda"): compare against the device `to("cuda")` resolves to,
        # or every resident parameter is re-wrapped in a new Parameter (same storage, new identity) on each move.
        target = torch.device("cuda", torch.cuda.current_device())
    for module in m.modules():
        for name, param in list(module._parameters.items()):
            if param is None or isinstance(param, torchao_tensor_types):
                continue
            if getattr(param, "device", None) != target:
                module._parameters[name] = torch.nn.Parameter(param.to(target), requires_grad=param.requires_grad)

        for name, buffer in list(module._buffers.items()):
            if buffer is None or isinstance(buffer, torchao_tensor_types):
                continue
            if getattr(buffer, "device", None) != target:
                module._buffers[name] = buffer.to(target)


def send_model_to_device(m):
    if m is None:
        return
    movement_before = openclaw_lifecycle_epochs.model_location_marker(m)
    with _model_acceleration_boundary("model_to_device", m):
        lowvram.apply(m)

        if not m.lowvram:
            if model_has_torchao_quantization(m):
                # TorchAO tensor subclasses do not implement all tensor-moving /
                # aliasing ops that nn.Module.to() may call. Move ordinary
                # parameters/buffers around quantized leaves instead so skipped
                # BF16 regions are not stranded on CPU.
                send_torchao_quant_model_to_device(m)
                openclaw_lifecycle_epochs.publish_model_movement_commit(m, before=movement_before, to_cpu=False)
                return
            m.to(shared.device)
    openclaw_lifecycle_epochs.publish_model_movement_commit(m, before=movement_before, to_cpu=False)


def send_model_to_trash(m):
    with _model_acceleration_boundary("model_to_trash", m):
        # The Lora extension's CPU copies of each merged layer's base weights are plain attributes: Module.to(meta)
        # leaves them, and they live as long as anything still references a layer.
        for module in m.modules():
            module.__dict__.pop("network_weights_backup", None)
            module.__dict__.pop("network_bias_backup", None)
            module.__dict__.pop("checkpoint_weights", None)
        if model_has_torchao_quantization(m):
            # TorchAO tensor subclasses are not safe on the generic Module.to(meta)
            # trash path. The caller is discarding the tree, so just drop references
            # and let GC reclaim it.
            devices.torch_gc()
            return
        m.to(device="meta")
        devices.torch_gc()


def load_model_config(checkpoint_config, state_dict=None):
    """The `model` section of a checkpoint's yaml, repaired, as plain containers: sgm tests isinstance(context_dim,
    list), which an OmegaConf ListConfig (the refiner's context_dim) is not."""
    sd_config = OmegaConf.load(checkpoint_config)
    repair_config(sd_config, state_dict)
    return OmegaConf.to_container(sd_config.model, resolve=True)


def instantiate_from_config(config, state_dict=None):
    constructor = get_obj_from_str(config["target"])

    params = {**config.get("params", {})}

    if state_dict and "state_dict" in params and params["state_dict"] is None:
        params["state_dict"] = state_dict

    return constructor(**params)


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def load_model(checkpoint_info=None, already_loaded_state_dict=None, checkpoint_config=None):
    from modules import sd_hijack
    checkpoint_info = checkpoint_info or select_checkpoint()

    timer = Timer()

    if model_data.sd_model:
        send_model_to_trash(model_data.sd_model)
        model_data.sd_model = None
        devices.torch_gc()

    timer.record("unload existing model")

    if already_loaded_state_dict is not None:
        state_dict = already_loaded_state_dict
    else:
        state_dict = get_checkpoint_state_dict(checkpoint_info, timer)

    if not checkpoint_config:
        checkpoint_config = sd_models_config.find_checkpoint_config(state_dict, checkpoint_info)
    clip_is_included_into_sd = any(x for x in [sd1_clip_weight, sd2_clip_weight, sdxl_clip_weight, sdxl_refiner_clip_weight] if x in state_dict)

    timer.record("find config")

    model_config = load_model_config(checkpoint_config, state_dict)

    timer.record("load config")

    print(f"Creating model from config: {checkpoint_config}")

    sd_model = None
    try:
        with sd_disable_initialization.DisableInitialization(disable_clip=clip_is_included_into_sd or shared.cmd_opts.do_not_download_clip):
            with DisableFastModelLoadingForTorchAOQuant():
                with sd_disable_initialization.InitializeOnMeta():
                    sd_model = instantiate_from_config(model_config, state_dict)

    except Exception as e:
        errors.display(e, "creating model quickly", full_traceback=True)

    if sd_model is None:
        print('Failed to create model quickly; will retry using slow method.', file=sys.stderr)

        with DisableFastModelLoadingForTorchAOQuant():
            with sd_disable_initialization.InitializeOnMeta():
                sd_model = instantiate_from_config(model_config, state_dict)

    sd_model.used_config = checkpoint_config

    timer.record("create model")

    if devices.dtype == torch.float32:
        weight_dtype_conversion = None
    else:
        weight_dtype_conversion = {
            'first_stage_model': None,
            'alphas_cumprod': None,
            # float32_text_encoder_names: the text encoders load as float32; where a low-precision storage covers
            # them, load_model_weights then casts them to devices.dtype (the same single rounding of the source).
            **dict.fromkeys(FLOAT32_TEXT_ENCODER_MODULES, torch.float32),
            '': devices.dtype,
        }

    # TorchAO quantized load/reload correctness matters more than the generic
    # meta-device RAM optimization: the optimized path can strand meta placeholders when
    # custom SDXL/OpenCLIP/VAE loaders bypass the patched Module path, producing
    # "Cannot copy out of meta tensor; no data!" on later reloads.
    if torchao_weight_quant_requested(sd_model):
        # Load TorchAO-targeted trees eagerly. LoadStateDictOnMeta intentionally
        # pops used tensors from the checkpoint dict and swaps meta placeholders
        # in-place; when MXFP8/NVFP4 later needs to fall back through refiner
        # model switches, that lifecycle can leave stale CUDA/TorchAO storage and
        # poison the next repeated request. Keep the generic meta optimization for
        # non-TorchAO loads, but preserve a fully materialized TorchAO source tree.
        load_model_weights(sd_model, checkpoint_info, state_dict, timer)
    else:
        with sd_disable_initialization.LoadStateDictOnMeta(state_dict, device=model_target_device(sd_model), weight_dtype_conversion=weight_dtype_conversion):
            load_model_weights(sd_model, checkpoint_info, state_dict, timer)

    timer.record("load weights from state dict")

    send_model_to_device(sd_model)
    timer.record("move model to device")

    sd_hijack.model_hijack.hijack(sd_model)

    timer.record("hijack")

    sd_model.eval()
    # Initialization hooks need shared.sd_model to refer to this model while they run.
    model_data.set_sd_model(sd_model)
    try:
        sd_hijack.model_hijack.embedding_db.load_textual_inversion_embeddings(force_reload=True)
        timer.record("load textual inversion embeddings")

        script_callbacks.model_loaded_callback(sd_model)
        timer.record("scripts callbacks")

        with devices.autocast(), torch.no_grad():
            sd_model.cond_stage_model_empty_prompt = get_empty_cond(sd_model)
        timer.record("calculate empty prompt")
    except Exception:
        _retire_failed_checkpoint_model(sd_model)
        raise

    print(f"Model loaded in {timer.summary()}.")

    vae_bytes_changed, vae_object_changed = openclaw_lifecycle_epochs.take_pending_vae_commit(sd_model)
    openclaw_lifecycle_epochs.publish_checkpoint_commit(changed=True, vae_bytes_changed=vae_bytes_changed, vae_object_changed=vae_object_changed)
    model_data.was_loaded_at_least_once = True

    return sd_model


def reuse_model_from_already_loaded(sd_model, checkpoint_info, timer):
    """
    Checks if the desired checkpoint from checkpoint_info is not already loaded in model_data.loaded_sd_models.
    If it is loaded, returns that (moving it to GPU if necessary, and moving the currently loadded model to CPU if necessary).
    If not, returns the model that can be used to load weights from checkpoint_info's file.
    If no such model exists, returns None.
    Additionally deletes loaded models that are over the limit set in settings (sd_checkpoints_limit).
    """

    if sd_model is not None and sd_model.sd_checkpoint_info.filename == checkpoint_info.filename:
        return sd_model

    if shared.opts.sd_checkpoints_keep_in_cpu and not checkpoint_switch_in_place_on_device(sd_model):
        send_model_to_cpu(sd_model)
        timer.record("send model to cpu")

    already_loaded = None
    file_key = cache.file_cache_key(checkpoint_info.filename)
    for i in reversed(range(len(model_data.loaded_sd_models))):
        loaded_model = model_data.loaded_sd_models[i]
        if loaded_model.sd_checkpoint_info.filename == checkpoint_info.filename:
            if _model_matches_checkpoint_file(loaded_model, file_key) and model_matches_torchao_quant_policy(loaded_model):
                already_loaded = loaded_model
                continue

            print(f"Unloading cached model with stale checkpoint source or quantization policy: {loaded_model.sd_checkpoint_info.title}")
            del model_data.loaded_sd_models[i]
            send_model_to_trash(loaded_model)
            timer.record("send stale checkpoint model to trash")
            continue

        if len(model_data.loaded_sd_models) > shared.opts.sd_checkpoints_limit > 0:
            print(f"Unloading model {len(model_data.loaded_sd_models)} over the limit of {shared.opts.sd_checkpoints_limit}: {loaded_model.sd_checkpoint_info.title}")
            del model_data.loaded_sd_models[i]
            send_model_to_trash(loaded_model)
            timer.record("send model to trash")

    if already_loaded is not None:
        send_model_to_device(already_loaded)
        timer.record("send model to device")

        model_data.set_sd_model(already_loaded, already_loaded=True)

        if not SkipWritingToConfig.skip:
            shared.opts.data["sd_model_checkpoint"] = already_loaded.sd_checkpoint_info.title
            shared.opts.data["sd_checkpoint_hash"] = already_loaded.sd_checkpoint_info.sha256

        print(f"Using already loaded model {already_loaded.sd_checkpoint_info.title}: done in {timer.summary()}")
        try:
            # The shared folder index was built for the outgoing checkpoint's tokenizer and embedding width.
            # Rebind before a VAE reload can call model-loaded hooks or refiner sampling reads embeddings.
            sd_hijack.model_hijack.embedding_db.load_textual_inversion_embeddings(force_reload=True)
        except Exception as error:
            try:
                _retire_failed_checkpoint_model(already_loaded)
            except Exception as retirement_error:
                error.add_note(f"Retiring the cached checkpoint after its TI refresh failed: {retirement_error}")
            raise
        sd_vae.reload_vae_weights(already_loaded)
        return model_data.sd_model
    elif shared.opts.sd_checkpoints_limit > 1 and len(model_data.loaded_sd_models) < shared.opts.sd_checkpoints_limit:
        print(f"Loading model {checkpoint_info.title} ({len(model_data.loaded_sd_models) + 1} out of {shared.opts.sd_checkpoints_limit})")

        model_data.sd_model = None
        load_model(checkpoint_info)
        return model_data.sd_model
    elif len(model_data.loaded_sd_models) > 0:
        sd_model = model_data.loaded_sd_models.pop()
        model_data.sd_model = sd_model

        sd_vae.base_vae = getattr(sd_model, "base_vae", None)
        sd_vae.loaded_vae_file = getattr(sd_model, "loaded_vae_file", None)
        sd_vae.checkpoint_info = sd_model.sd_checkpoint_info

        print(f"Reusing loaded model {sd_model.sd_checkpoint_info.title} to load {checkpoint_info.title}")
        return sd_model
    else:
        return None


def _retire_failed_checkpoint_model(model):
    """Remove an uncertified model from generation and checkpoint reuse while the model lock is held."""
    model.checkpoint_file_key = None
    model.cond_stage_model_empty_prompt = None
    openclaw_lifecycle_epochs.discard_pending_vae_commit(model)
    model_data.loaded_sd_models = [loaded for loaded in model_data.loaded_sd_models if loaded is not model]
    if model_data.sd_model is model:
        model_data.sd_model = None
        shared.opts.data["sd_checkpoint_hash"] = ""
        sd_vae.delete_base_vae()
        sd_vae.clear_loaded_vae()


def reload_model_weights(sd_model=None, info=None, forced_reload=False):
    """Load `info` (default: the selected checkpoint) into the model, reusing or replacing it; returns the model.

    Serialized with every other model load by model_data.lock: a reload that ran while another load was in progress
    (the startup load thread, a lazy first load) could build a second model and replace model_data.sd_model under it."""
    with model_data.lock:
        return _reload_model_weights(sd_model, info, forced_reload)


def _reload_model_weights(sd_model, info, forced_reload):
    checkpoint_info = info or select_checkpoint()
    file_key = cache.file_cache_key(checkpoint_info.filename)

    timer = Timer()

    if not sd_model:
        sd_model = model_data.sd_model

    torchao_quant_mode_changed = False
    if sd_model is not None:
        if check_fp8(sd_model) != devices.fp8:
            # load from state dict again to prevent extra numerical errors
            forced_reload = True
        elif any(
            bool(weight_quant_storage_enabled(backend, sd_model)) != getattr(devices, backend.name)
            or (getattr(devices, backend.name) and sorted(getattr(sd_model, f"{backend.name}_quantization_stats", {}).get("selected_linear_coverage", [])) != sorted(selected_linear_coverage(backend)))
            for backend in torchao_weight_quant.BACKENDS.values()
        ):
            # MXTensor/NVFP4Tensor parameters cannot safely be overwritten by the
            # normal state_dict reload path. Switching a backend on/off, or changing
            # its Linear coverage (which can move already-quantized parameters back
            # out of the active policy), needs a fresh model instance rather than
            # copying BF16 checkpoint tensors into the quantized module tree.
            forced_reload = True
            torchao_quant_mode_changed = True
        elif not _model_matches_checkpoint_file(sd_model, file_key) and torchao_quantization_active_or_requested(sd_model):
            # Switching checkpoints while the current tree is TorchAO-mutated is
            # just as unsafe as changing quantization mode/coverage: the normal
            # reload path can copy BF16 checkpoint tensors into MXTensor/NVFP4Tensor
            # backed modules and then ask TorchAO quantize_() to move a parent module
            # that still contains tensor subclasses. Build a fresh model instance.
            forced_reload = True
            torchao_quant_mode_changed = True
        elif forced_reload and any(getattr(devices, backend.name) and weight_quant_storage_enabled(backend, sd_model) for backend in torchao_weight_quant.BACKENDS.values()):
            # Option onchange hooks pass forced_reload=True even when the selected
            # coverage value resolves to the same effective policy. The normal
            # forced reload path is still unsafe for a TorchAO-mutated tree because
            # it can reuse meta-mutated checkpoint cache tensors and/or copy into
            # TorchAO tensor-backed modules. Treat any forced reload of an active
            # TorchAO quantized model as a fresh reload.
            torchao_quant_mode_changed = True
        elif not forced_reload and _model_matches_checkpoint_file(sd_model, file_key):
            return sd_model

    if forced_reload and torchao_quantization_active_or_requested(sd_model):
        # forced_reload can be set before the TorchAO-quant-specific branches above
        # get a chance to classify the reload, including early option-onchange calls
        # while model_data.sd_model is temporarily unset. Once MXFP8/NVFP4 is active
        # or currently requested, the generic reload path is unsafe; force the fresh
        # uncached TorchAO quantized path.
        torchao_quant_mode_changed = True

    if torchao_quant_mode_changed:
        # Drop UNet and VAE decode graphs (and their pool memory) before the old model is released.
        with _model_acceleration_boundary("quantization_changed", sd_model):
            pass
        # Keep TorchAO model loads on the fresh checkpoint path. No old state dict
        # should survive a transition into this mode.
        checkpoints_loaded.clear()
        print(f"Reloading TorchAO-quantized model from uncached checkpoint storage: {checkpoint_info.filename}")
        state_dict = _read_checkpoint_state_dict(checkpoint_info.filename, file_key)
        timer.record("load weights from disk")
        checkpoint_config = sd_models_config.find_checkpoint_config(state_dict, checkpoint_info)
        timer.record("find config")

        # load_model() normally moves the existing model to meta before
        # replacing it. TorchAO tensor subclasses do not support that path
        # reliably (meta/cuda storage alias correction can throw), so detach
        # the old MXFP8/NVFP4-mutated tree before constructing the fresh model
        # instance.
        old_sd_model = model_data.sd_model
        model_data.sd_model = None
        model_data.loaded_sd_models = [model for model in model_data.loaded_sd_models if model is not old_sd_model]
        if old_sd_model is not None:
            try:
                sd_hijack.model_hijack.undo_hijack(old_sd_model)
            except Exception:
                pass
            del old_sd_model
            devices.torch_gc()

        load_model(checkpoint_info, already_loaded_state_dict=state_dict, checkpoint_config=checkpoint_config)
        openclaw_cuda_graphs.note_model_loaded(model_data.sd_model)
        return model_data.sd_model

    sd_model = reuse_model_from_already_loaded(sd_model, checkpoint_info, timer)
    if not forced_reload and sd_model is not None and _model_matches_checkpoint_file(sd_model, file_key):
        openclaw_cuda_graphs.note_model_loaded(sd_model)
        return sd_model

    state_dict = get_checkpoint_state_dict(checkpoint_info, timer)

    checkpoint_config = sd_models_config.find_checkpoint_config(state_dict, checkpoint_info)

    timer.record("find config")

    if sd_model is not None:
        sd_unet.apply_unet("None")
        if checkpoint_switch_in_place_on_device(sd_model):
            release_model_for_in_place_reload(sd_model)
            timer.record("keep model on device")
        else:
            send_model_to_cpu(sd_model)
        sd_hijack.model_hijack.undo_hijack(sd_model)

    if sd_model is None or checkpoint_config != sd_model.used_config:
        if sd_model is not None:
            send_model_to_trash(sd_model)

        load_model(checkpoint_info, already_loaded_state_dict=state_dict, checkpoint_config=checkpoint_config)
        openclaw_cuda_graphs.note_model_loaded(model_data.sd_model)
        return model_data.sd_model

    previous_checkpoint = sd_model.sd_checkpoint_info
    previous_file_key = getattr(sd_model, "checkpoint_file_key", None)
    previous_vae_key = getattr(sd_model, "loaded_vae_file_key", None)
    previous_vae_dtype = getattr(sd_model, "vae_runtime_dtype", devices.dtype_vae)
    reload_exc_info = None
    try:
        load_model_weights(sd_model, checkpoint_info, state_dict, timer)
    except Exception:
        reload_exc_info = sys.exc_info()
        print("Failed to load checkpoint, restoring previous")
        try:
            if previous_file_key is not None and cache.file_cache_key(previous_checkpoint.filename) != previous_file_key:
                raise RuntimeError(f"Previous checkpoint source changed before restoring weights: {previous_checkpoint.filename}")
            load_model_weights(sd_model, previous_checkpoint, None, timer)
            # Reopening the same path can load a successor revision. Its conditioning state needs a fresh commit.
            if getattr(sd_model, "checkpoint_file_key", None) != previous_file_key:
                raise RuntimeError(f"Previous checkpoint revision could not be restored: {previous_checkpoint.filename}")
            if getattr(sd_model, "loaded_vae_file_key", None) != previous_vae_key:
                raise RuntimeError(f"Previous VAE revision could not be restored for checkpoint: {previous_checkpoint.filename}")
            # A VAE installed after precision promotion may have had full-precision weights. Widening the
            # normally configured rollback weights cannot recover the discarded bits.
            if sd_model.vae_runtime_dtype != previous_vae_dtype:
                raise RuntimeError(f"Previous VAE precision {previous_vae_dtype} could not be restored for checkpoint: {previous_checkpoint.filename}")
        except Exception as rollback_exception:
            _retire_failed_checkpoint_model(sd_model)
            print(f"Failed to restore previous checkpoint after reload failure; preserving original exception: {rollback_exception}", flush=True)
            raise reload_exc_info[1].with_traceback(reload_exc_info[2]) from rollback_exception

    try:
        sd_hijack.model_hijack.hijack(sd_model)
        timer.record("hijack")

        if not sd_model.lowvram:
            send_model_to_device(sd_model)
            timer.record("move model to device")

        script_callbacks.model_loaded_callback(sd_model)
        timer.record("script callbacks")
    except Exception as finalization_exception:
        _retire_failed_checkpoint_model(sd_model)
        if reload_exc_info is not None:
            print(f"Failed to finalize model after checkpoint reload failure; preserving original exception: {finalization_exception}", flush=True)
            raise reload_exc_info[1].with_traceback(reload_exc_info[2]) from finalization_exception
        raise

    model_data.set_sd_model(sd_model)
    if reload_exc_info is not None:
        openclaw_lifecycle_epochs.discard_pending_vae_commit(sd_model)
        raise reload_exc_info[1].with_traceback(reload_exc_info[2])

    # The previous text encoder's empty prompt is stale from here: until the recompute below succeeds, padding has
    # none to use (pad_cond_uncond fails) instead of the previous checkpoint's.
    sd_model.cond_stage_model_empty_prompt = None

    sd_unet.apply_unet()
    openclaw_cuda_graphs.note_model_loaded(sd_model)
    vae_bytes_changed, vae_object_changed = openclaw_lifecycle_epochs.take_pending_vae_commit(sd_model)
    openclaw_lifecycle_epochs.publish_checkpoint_commit(changed=True, vae_bytes_changed=vae_bytes_changed, vae_object_changed=vae_object_changed)

    # The pad_cond_uncond padding is the new text encoder's empty prompt, computed as load_model does. It runs after
    # the commit: the new weights are in place and published whether or not it succeeds, so a failure here leaves a
    # fully committed checkpoint without padding rather than a half-committed lifecycle.
    with devices.autocast(), torch.no_grad():
        sd_model.cond_stage_model_empty_prompt = get_empty_cond(sd_model)
    timer.record("calculate empty prompt")

    print(f"Weights loaded in {timer.summary()}.")

    return sd_model


def unload_model_weights(sd_model=None, info=None):
    send_model_to_cpu(sd_model or shared.sd_model)

    return sd_model


def apply_token_merging(sd_model, token_merging_ratio):
    """
    Applies speed and memory optimizations from tomesd.
    """

    current_token_merging_ratio = getattr(sd_model, 'applied_token_merged_ratio', 0)

    if current_token_merging_ratio == token_merging_ratio:
        return

    if current_token_merging_ratio > 0:
        tomesd.remove_patch(sd_model)

    if token_merging_ratio > 0:
        tomesd.apply_patch(
            sd_model,
            ratio=token_merging_ratio,
            use_rand=False,  # can cause issues with some samplers
            merge_attn=True,
            merge_crossattn=False,
            merge_mlp=False
        )

    sd_model.applied_token_merged_ratio = token_merging_ratio
