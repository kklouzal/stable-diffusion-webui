from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
from typing import Callable, Optional

import torch

from modules import cache, openclaw_env, persistent_artifact_cache, safe

SUPPORTED_ROOT_NAMES = ("Stable-diffusion",)
ARTIFACT_SCHEMA_VERSION = 3
_CACHE_QUOTA_BYTES = openclaw_env.env_int("OPENCLAW_TORCHAO_CACHE_MAX_BYTES", 256 * 1024 ** 3, minimum=0)
_CACHE_QUOTA_DRY_RUN = openclaw_env.env_bool("OPENCLAW_TORCHAO_CACHE_QUOTA_DRY_RUN", False)


def runtime_compatibility() -> dict:
    try:
        import torchao
        torchao_version = getattr(torchao, "__version__", "unknown")
    except Exception:
        torchao_version = "unavailable"
    cuda = getattr(torch.version, "cuda", None)
    device = None
    if torch.cuda.is_available():
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        device = {
            "name": props.name,
            "capability": list(torch.cuda.get_device_capability(index)),
            "total_memory": props.total_memory,
        }
    return {
        "python": list(sys.version_info[:3]),
        "platform": platform.platform(),
        # torch.__version__ is a TorchVersion; the weights_only cache unpickler only accepts plain str.
        "torch": str(torch.__version__),
        "torchao": torchao_version,
        "cuda_runtime": cuda,
        "device": device,
    }


def artifact_contract(config_name: str, coverage=None) -> dict:
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "quantization": {"implementation": config_name, "options": {}, "coverage": sorted(coverage) if coverage is not None else None},
        "runtime": runtime_compatibility(),
    }


def contract_matches(actual: dict | None, expected: dict) -> bool:
    return isinstance(actual, dict) and actual == expected


def is_safetensors(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() == ".safetensors"


sha256_file = persistent_artifact_cache.sha256_file  # called through this module global, which tests patch


def file_identity(filename: str) -> dict:
    return {"path": os.path.abspath(filename), **cache.file_revision(os.stat(filename))}


def stat_source(filename: str, *, identity_trusted: bool = True) -> dict:
    identity = file_identity(filename)
    digest = sha256_file(filename)
    if file_identity(filename) != identity:
        raise RuntimeError(f"File changed while hashing TorchAO artifact input: {filename}")
    return {
        **identity,
        "sha256": digest,
        "identity_trusted": identity_trusted,
    }


_IDENTITY_KEYS = ("path", "device", "inode", "size", "mtime_ns", "ctime_ns")


def _same_identity(identity: dict, metadata: dict) -> bool:
    return all(identity.get(key) == metadata.get(key) for key in _IDENTITY_KEYS)


def file_metadata_matches(filename: str, metadata: dict | None) -> bool:
    """True when `filename` has the bytes `metadata["sha256"]` describes; re-hashes only after its identity changed.

    A replacement during hashing invalidates the current read and leaves `metadata` alone.
    """
    if not isinstance(metadata, dict) or not metadata.get("sha256"):
        return False

    current = file_identity(filename)
    if _same_identity(current, metadata):
        # Fast path: unchanged path/device/inode/size/mtime/ctime identity matches a previously
        # strong-hashed file. The recorded SHA-256 remains part of the trusted
        # metadata, so this path skips repeat hashing but never accepts metadata
        # that was not originally hash-backed.
        return metadata.get("identity_trusted") is True

    if current.get("path") != metadata.get("path") or current.get("size") != metadata.get("size"):
        return False

    if sha256_file(filename) != metadata.get("sha256") or file_identity(filename) != current:
        return False

    metadata.update(current)
    metadata["identity_trusted"] = True
    return True


def tensor_meta(tensor) -> dict:
    return {
        "shape": list(getattr(tensor, "shape", []) or []),
        "dtype": str(getattr(tensor, "dtype", None)),
        "device": str(getattr(tensor, "device", None)),
        "tensor_type": type(tensor).__module__ + "." + type(tensor).__name__,
    }


def device_matches(actual, expected) -> bool:
    actual_device = torch.device(str(actual))
    expected_device = torch.device(expected)
    if expected_device.index is None:
        return actual_device.type == expected_device.type
    return actual_device == expected_device


def metadata_matches(tensor, metadata: dict | None, expected_device, keys=("shape", "dtype", "tensor_type")) -> bool:
    """`tensor` is on `expected_device` and agrees with the recorded `metadata` (when there is any) on `keys`."""
    if metadata:
        actual = tensor_meta(tensor)
        if any(actual.get(key) != metadata.get(key) for key in keys):
            return False
    return device_matches(getattr(tensor, "device", None), expected_device)


def cached_bias_matches(bias, bias_meta: dict | None, module, expected_device) -> bool:
    if bias is None:
        return module.bias is None
    if module.bias is None or list(bias.shape) != list(module.bias.shape):
        return False
    # Biases are compared without tensor_type: older artifacts recorded them as torch.nn.Parameter.
    return metadata_matches(bias, bias_meta, expected_device, keys=("shape", "dtype"))


def parameter_on_device(tensor, device: torch.device | str) -> torch.nn.Parameter:
    if device_matches(getattr(tensor, "device", None), device):
        return torch.nn.Parameter(tensor, requires_grad=False)
    return torch.nn.Parameter(tensor.to(device=device), requires_grad=False)


def is_cache_path(filename: str, cache_dir_name: str) -> bool:
    return cache_dir_name in Path(filename).parts


def cache_path_for(filename: Optional[str], cache_dir_name: str) -> Optional[str]:
    if not filename or not is_safetensors(filename):
        return None

    path = Path(filename).resolve()
    parts = path.parts
    if cache_dir_name in parts:
        return None

    root_index = None
    for root_name in SUPPORTED_ROOT_NAMES:
        try:
            root_index = parts.index(root_name)
            break
        except ValueError:
            continue

    if root_index is None:
        return None

    root = Path(*parts[:root_index + 1])
    relative = Path(*parts[root_index + 1:])
    if not relative.parts:
        return None

    return str(root / cache_dir_name / relative.with_suffix(relative.suffix + ".pt"))


def sidecar_path(cache_path: str, suffix: str) -> str:
    return cache_path + suffix


def load_sidecar(cache_path: str, suffix: str) -> Optional[dict]:
    try:
        with open(sidecar_path(cache_path, suffix), "r", encoding="utf8") as f:
            return json.load(f)
    except Exception:
        return None


def verified_sidecar(filename: str, cache_path: str, cache_version: int, config_name: str, sidecar_suffix: str, coverage=None) -> Optional[dict]:
    """Return the sidecar of `cache_path` if it matches this request and the current source and artifact bytes, else None."""
    if not os.path.exists(cache_path):
        return None

    sidecar = load_sidecar(cache_path, sidecar_suffix)
    if not isinstance(sidecar, dict):
        return None

    expected_coverage = sorted(coverage) if coverage is not None else None
    if not (
        sidecar.get("cache_version") == cache_version
        and sidecar.get("config") == config_name
        and contract_matches(sidecar.get("contract"), artifact_contract(config_name, coverage))
        and (coverage is None or sidecar.get("coverage") in (None, expected_coverage))
    ):
        return None

    sidecar_source = sidecar.get("source")
    sidecar_cache = sidecar.get("cache")
    if not isinstance(sidecar_source, dict) or not isinstance(sidecar_cache, dict):
        return None
    original_source = sidecar_source.copy()
    original_cache = sidecar_cache.copy()
    if not file_metadata_matches(filename, sidecar_source) or not file_metadata_matches(cache_path, sidecar_cache):
        return None
    if sidecar_source != original_source or sidecar_cache != original_cache:
        persistent_artifact_cache.atomic_write(sidecar_path(cache_path, sidecar_suffix), json.dumps(sidecar, indent=2, sort_keys=True).encode("utf8"))
    return sidecar


def payload_source_matches(payload_source, verified_source: dict) -> bool:
    """True when the payload was built from the bytes `verified_source` (a sidecar source just verified) describes.

    The sidecar check already proved the current file has `verified_source["sha256"]` (re-hashing it if its identity
    changed), so comparing digests here is as strong as hashing the file again, which the payload's own identity
    would otherwise force on every load once the file's metadata changes (the payload is never rewritten).
    """
    return (
        isinstance(payload_source, dict)
        and bool(verified_source.get("sha256"))
        and all(payload_source.get(key) == verified_source.get(key) for key in ("path", "size", "sha256"))
    )


def torch_load_cache(cache_path: str, device: torch.device | str, register_safe_globals: Callable[[], None]):
    # A1111 monkey-patches torch.load with a legacy checkpoint pre-check that
    # rejects TorchAO tensor subclasses before PyTorch's weights_only safe
    # unpickler gets a chance to apply add_safe_globals(). Bypass only that
    # outer A1111 pre-check for our own sidecar-validated cache while keeping
    # weights_only=True.
    register_safe_globals()
    return safe.unsafe_torch_load(cache_path, map_location=device, weights_only=True)


def iter_eligible_linear_modules(model, filter_fn: Callable):
    for fqn, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and filter_fn(module, fqn):
            yield fqn, module


def load_into_model(
    backend,
    model,
    source_path: Optional[str],
    filter_fn: Callable,
    device: torch.device | str,
    coverage=None,
    *,
    source_file_key=None,
) -> bool:
    """Assign a cached quantized state for `backend` (a torchao_weight_quant.Backend) if one matches."""
    cache_dir_name, cache_version, config_name = backend.cache_dir_name, backend.cache_version, backend.config_name
    sidecar_suffix, label, is_quant_tensor = backend.sidecar_suffix, backend.label, backend.is_quant_tensor
    register_safe_globals = backend.register_safe_globals
    cache_path = cache_path_for(source_path, cache_dir_name)
    if cache_path is None or source_path is None or not os.path.isfile(cache_path):
        return False

    try:
        # The payload and its verified sidecar belong to one commit. Hold the writer/eviction lock until the
        # payload has been deserialized, including any durable update to the sidecar's stat fields.
        with persistent_artifact_cache.exclusive_lock(cache_path):
            if source_file_key is not None and cache.file_cache_key(source_path) != source_file_key:
                return False
            sidecar = verified_sidecar(source_path, cache_path, cache_version, config_name, sidecar_suffix, coverage)
            if sidecar is None:
                return False
            print(f"Loading {label} cache for {source_path} from {cache_path}", flush=True)
            with persistent_artifact_cache.active_lease(cache_path):
                payload = torch_load_cache(cache_path, device, register_safe_globals)
            if any(not _same_identity(file_identity(path), sidecar[key]) for path, key in ((source_path, "source"), (cache_path, "cache"))):
                return False
    except Exception as e:
        print(f"Ignoring unreadable {label} cache {cache_path}: {e}")
        return False

    if not isinstance(payload, dict):
        print(f"Ignoring unreadable {label} cache {cache_path}: payload is not a dict")
        return False

    expected_coverage = sorted(coverage) if coverage is not None else None
    payload_coverage_matches = coverage is None or payload.get("coverage") in (None, expected_coverage)
    if not (
        payload.get("cache_version") == cache_version
        and payload.get("config") == config_name
        and contract_matches(payload.get("contract"), artifact_contract(config_name, coverage))
        and payload_source_matches(payload.get("source"), sidecar["source"])
        and payload_coverage_matches
    ):
        print(f"Ignoring stale {label} cache {cache_path}: payload metadata does not match requested source/config/coverage")
        return False

    tensors = payload.get("tensors", {})
    metadata = payload.get("metadata", {})
    if not isinstance(tensors, dict) or not isinstance(metadata, dict):
        print(f"Ignoring malformed {label} cache {cache_path}: the tensor and metadata fields must be mappings")
        return False
    eligible_modules = list(iter_eligible_linear_modules(model, filter_fn))
    print(f"Validating {label} cache for {source_path}: expected {len(eligible_modules)} Linear modules", flush=True)
    missing = []
    incompatible = []
    for fqn, module in eligible_modules:
        entry = tensors.get(fqn)
        weight = entry.get("weight") if isinstance(entry, dict) else None
        if not is_quant_tensor(weight):
            missing.append(fqn)
            continue
        expected_shape = list(module.weight.shape) if module.weight is not None else []
        layer_meta = metadata.get(fqn, {})
        if not isinstance(layer_meta, dict):
            return False
        weight_meta = layer_meta.get("weight", {})
        if not isinstance(weight_meta, dict):
            return False
        cached_shape = list(getattr(weight, "shape", []) or weight_meta.get("shape", []))
        if cached_shape != expected_shape or not metadata_matches(weight, weight_meta, device):
            incompatible.append({"name": fqn, "expected": expected_shape, "cached": tensor_meta(weight)})
        bias = entry.get("bias")
        bias_meta = layer_meta.get("bias")
        if (bias is not None and not torch.is_tensor(bias)) or (bias_meta is not None and not isinstance(bias_meta, dict)):
            return False
        if not cached_bias_matches(bias, bias_meta, module, device):
            expected_bias = None if module.bias is None else list(module.bias.shape)
            cached_bias = None if bias is None else tensor_meta(bias)
            incompatible.append({"name": fqn + ".bias", "expected": expected_bias, "cached": cached_bias})

    if missing:
        print(f"Ignoring incomplete {label} cache {cache_path}: expected {len(eligible_modules)}, missing {len(missing)}")
        return False
    if incompatible:
        print(f"Ignoring incompatible {label} cache {cache_path}: {incompatible[:5]}")
        return False

    # Materialize every Parameter wrapper before assignment so a failure cannot leave a partially cached model.
    try:
        replacements = [
            (module, torch.nn.Parameter(tensors[fqn]["weight"], requires_grad=False),
             parameter_on_device(bias, device) if (bias := tensors[fqn].get("bias")) is not None else None)
            for fqn, module in eligible_modules
        ]
    except (TypeError, RuntimeError, ValueError) as error:
        print(f"Ignoring incompatible {label} cache {cache_path}: {error}")
        return False

    print(f"Assigning {label} cache for {source_path}: {len(eligible_modules)} Linear modules", flush=True)
    for module, weight, bias in replacements:
        module._parameters["weight"] = weight
        module._parameters["bias"] = bias

    print(f"Loaded {label} cache for {source_path} from {cache_path}", flush=True)
    return True


def save_from_model(
    backend,
    model,
    source_path: Optional[str],
    filter_fn: Callable,
    eligible: int,
    skipped_linear: int,
    skipped_reasons: dict,
    coverage=None,
    *,
    source_file_key=None,
) -> Optional[str]:
    """Persist `model`'s quantized Linear state for `backend` (a torchao_weight_quant.Backend)."""
    cache_dir_name, cache_version, config_name = backend.cache_dir_name, backend.cache_version, backend.config_name
    sidecar_suffix, label, is_quant_tensor = backend.sidecar_suffix, backend.label, backend.is_quant_tensor
    cache_path = cache_path_for(source_path, cache_dir_name)
    if cache_path is None or source_path is None or eligible == 0:
        return None

    tensors = {}
    metadata = {}
    for fqn, module in iter_eligible_linear_modules(model, filter_fn):
        if not is_quant_tensor(module.weight):
            return None
        tensors[fqn] = {
            "weight": module.weight.detach(),
            "bias": module.bias.detach() if module.bias is not None else None,
        }
        metadata[fqn] = {
            "weight": tensor_meta(module.weight),
            "bias": tensor_meta(module.bias) if module.bias is not None else None,
        }

    if source_file_key is not None and cache.file_cache_key(source_path) != source_file_key:
        return None
    source_stat = stat_source(source_path)
    if source_file_key is not None and cache.file_cache_key(source_path) != source_file_key:
        return None
    payload = {
        "cache_version": cache_version,
        "config": config_name,
        "source": source_stat,
        "coverage": sorted(coverage) if coverage is not None else None,
        "contract": artifact_contract(config_name, coverage),
        "eligible_linear": eligible,
        "skipped_linear": skipped_linear,
        "skipped_reasons": skipped_reasons,
        "metadata": metadata,
        "tensors": tensors,
    }

    with persistent_artifact_cache.exclusive_lock(cache_path):
        if source_file_key is not None and cache.file_cache_key(source_path) != source_file_key:
            return None
        # Readers never observe a partially serialized artifact (atomic replace). The sidecar is the commit record: a
        # crash before it is published leaves an artifact that validation rejects. Writers are serialized per destination.
        persistent_artifact_cache.atomic_write_with(cache_path, lambda stream: torch.save(payload, stream))

        sidecar = {
            "cache_version": cache_version,
            "config": config_name,
            "source": source_stat,
            "coverage": sorted(coverage) if coverage is not None else None,
            "contract": artifact_contract(config_name, coverage),
            "cache": stat_source(cache_path),
            "eligible_linear": eligible,
            "skipped_linear": skipped_linear,
            "skipped_reasons": skipped_reasons,
        }
        persistent_artifact_cache.atomic_write(sidecar_path(cache_path, sidecar_suffix), json.dumps(sidecar, indent=2, sort_keys=True).encode("utf8"))
    # One quota over every artifact of this backend (cache_path_for puts cache_dir_name exactly once in the path), not
    # just the subdirectory of this checkpoint.
    parts = Path(cache_path).parts
    quota_root = Path(*parts[:parts.index(cache_dir_name) + 1])
    quota = persistent_artifact_cache.enforce_directory_quota(
        quota_root, max_bytes=_CACHE_QUOTA_BYTES, dry_run=_CACHE_QUOTA_DRY_RUN, sidecar_suffix=sidecar_suffix,
    )
    if quota["evicted"] or not quota["within_quota"]:
        print(f"{label} cache quota: {json.dumps(quota, sort_keys=True)}", flush=True)
    print(f"Created {label} cache for {source_path} -> {cache_path}")
    return cache_path
