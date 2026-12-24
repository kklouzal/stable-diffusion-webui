import base64
import contextvars
import functools
import json
import io
import os
import sys
import time
import types
import typing
import datetime
import uvicorn
import ipaddress
import requests
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from io import BytesIO
from fastapi import BackgroundTasks, Depends, FastAPI, Request, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.exceptions import HTTPException
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from secrets import compare_digest
from weakref import ref

import modules.shared as shared
from modules import png_writer
from modules import sd_samplers, deepbooru, sd_hijack, sd_hijack_optimizations, images, scripts, headless_setup, postprocessing, errors, restart, shared_items, script_callbacks, infotext_utils, sd_models, sd_schedulers, openclaw_cache_epochs, generation_last, openclaw_env, torchao_weight_quant, options
from modules import openclaw_cuda_graphs, openclaw_vae_decode_graphs, openclaw_nhwc_groupnorm, openclaw_generation_diagnostics
from modules.api import models
from modules.shared import opts
from modules.processing import StableDiffusionProcessingTxt2Img, StableDiffusionProcessingImg2Img, process_images
from modules.textual_inversion.textual_inversion import create_embedding, train_embedding
from modules.hypernetworks.hypernetwork import create_hypernetwork, train_hypernetwork
from PIL import Image, PngImagePlugin
from modules.sd_models_config import find_checkpoint_config_near_filename
from modules.realesrgan_model import get_realesrgan_models
from modules import devices
from typing import Any
from contextlib import closing
from modules import progress as progress_module
from modules.progress import create_task_id, start_task, finish_task


def _normalize_controlnet_remote_aliases(args: dict[str, Any]) -> None:
    """Normalize accepted ControlNet top-level API aliases to legacy remote-call attrs."""
    for alias, canonical in models.CONTROL_NET_REMOTE_ALIASES.items():
        if alias in args:
            value = args.pop(alias)
            if args.get(canonical) is None:
                args[canonical] = value


_CONTROLNET_UNIT_IMAGE_FIELDS = ("image", "input_image", "mask", "mask_image", "effective_region_mask", "batch_images", "ipadapter_input")


def _validate_override_settings(override_settings, opts) -> None:
    """Reject, as a malformed request (422) before the job starts, override_settings that opts.set(is_api=True) would
    refuse once the generation runs (it raised there as a 500): an unknown option, or a value whose type differs from
    the option's default (int and float interchangeable, None accepted). API-restricted options stay ignored.
    A checkpoint or VAE that is not available is a 422 too: the generation would otherwise replace it silently (the
    configured checkpoint, no VAE). Checkpoints resolve as POST /options resolves them (checkpoint_aliases)."""
    for key, value in (override_settings or {}).items():
        if key == "sd_model_checkpoint" and not (isinstance(value, str) and value in sd_models.checkpoint_aliases):
            raise HTTPException(status_code=422, detail=f"override_settings: option 'sd_model_checkpoint': checkpoint {value!r} not found")
        if key == "sd_vae" and not (isinstance(value, str) and value in shared_items.sd_vae_items()):
            raise HTTPException(status_code=422, detail=f"override_settings: option 'sd_vae': VAE {value!r} not found")
        if opts.data.get(key) == value:
            continue  # opts.set leaves an unchanged value alone before looking the option up
        if key not in opts.data_labels:
            raise HTTPException(status_code=422, detail=f"override_settings: unknown option {key!r}")
        if mismatch := opts.api_type_mismatch(key, value):
            raise HTTPException(status_code=422, detail=f"override_settings: option {key!r} {mismatch}")


def _response_parameters(request, *, include_images: bool) -> dict[str, Any]:
    """The request echoed back as response parameters, without ControlNet input images unless images were requested.

    ControlNet units carry full-size base64 images (megabytes each), so echoing them turned every response into a
    second copy of the request. Like init_images, they are returned only when the caller asks for its images back.
    The request object itself is left unchanged."""
    params = dict(vars(request))
    if include_images:
        return params
    for key in models.CONTROL_NET_REMOTE_IMAGE_KEYS:
        if params.get(key) is not None:
            params[key] = None
    scripts = params.get("alwayson_scripts")
    if isinstance(scripts, dict):
        echoed_scripts = {}
        for name, entry in scripts.items():
            if str(name).lower() == "controlnet" and isinstance(entry, dict) and isinstance(entry.get("args"), list):
                echoed_entry = {**entry, "args": [
                    {**unit, **{field: None for field in _CONTROLNET_UNIT_IMAGE_FIELDS if unit.get(field) is not None}}
                    if isinstance(unit, dict) else unit
                    for unit in entry["args"]
                ]}
            else:
                echoed_entry = entry
            echoed_scripts[name] = echoed_entry
        params["alwayson_scripts"] = echoed_scripts
    return params


def _pop_controlnet_remote_args(args: dict[str, Any]) -> dict[str, Any]:
    remote_args = {}
    for key in models.CONTROL_NET_REMOTE_KEYS:
        value = args.pop(key, None)
        if value is not None:
            remote_args[key] = value
    return remote_args


def _attach_controlnet_remote_args(p, remote_args: dict[str, Any]) -> None:
    for key, value in remote_args.items():
        setattr(p, key, value)


def _precision_lora_signature(lora_networks):
    if lora_networks is None:
        return ()

    signature = []
    for net in getattr(lora_networks, "loaded_networks", []) or []:
        on_disk = getattr(net, "network_on_disk", None)
        modules = getattr(net, "modules", {}) or {}
        signature.append((
            getattr(net, "name", None),
            getattr(net, "mentioned_name", None),
            getattr(net, "te_multiplier", None),
            getattr(net, "unet_multiplier", None),
            getattr(net, "dyn_dim", None),
            getattr(on_disk, "filename", None),
            getattr(on_disk, "shorthash", None),
            tuple(sorted(modules.keys())),
        ))
    return tuple(signature)


def _precision_selected_coverage(name: str):
    return tuple(sorted(sd_models.selected_linear_coverage(torchao_weight_quant.BACKENDS[name])))


def _precision_option_mismatch_warnings(sd_model, counts):
    warnings = []
    for backend in torchao_weight_quant.BACKENDS.values():
        prefix, label = backend.name, backend.label
        storage = getattr(shared.opts, f"{prefix}_storage", None)
        requested = bool(sd_models.weight_quant_storage_enabled(backend, sd_model))
        quantized = counts.get(prefix, 0)
        if requested and quantized == 0:
            warnings.append({
                "kind": prefix,
                "message": f"{label} storage is configured as {storage!r} but no {label} Linear weights are active in the loaded model.",
                "storage": storage,
                "requested": requested,
                "quantized_layers": quantized,
            })
    return warnings


def _precision_model_signature(sd_model, lora_networks):
    checkpoint = getattr(sd_model, "sd_checkpoint_info", None)
    return (
        openclaw_cache_epochs.epoch_subset((
            "checkpoint_object_epoch", "model_movement_epoch", "vae_object_epoch",
            "precision_epoch", "device_epoch", "lora_applied_epoch",
        )),
        getattr(checkpoint, "filename", None),
        getattr(checkpoint, "sha256", None),
        getattr(sd_model, "sd_model_hash", None),
        getattr(sd_model, "loaded_vae_file", None) or getattr(sd_model, "base_vae", None),
        str(getattr(devices, "dtype", None)),
        str(getattr(devices, "dtype_unet", None)),
        str(getattr(devices, "dtype_vae", None)),
        bool(getattr(devices, "fp8", False)),
        bool(getattr(devices, "mxfp8", False)),
        bool(getattr(devices, "nvfp4", False)),
        getattr(shared.opts, "mxfp8_storage", None),
        _precision_selected_coverage("mxfp8"),
        getattr(shared.opts, "nvfp4_storage", None),
        _precision_selected_coverage("nvfp4"),
        _precision_lora_signature(lora_networks),
    )


def _precision_tensor_info(tensor):
    if tensor is None:
        return None

    tensor_type = type(tensor)
    is_mxfp8 = torchao_weight_quant.MXFP8.is_quant_tensor(tensor)
    is_nvfp4 = torchao_weight_quant.NVFP4.is_quant_tensor(tensor)
    return {
        "dtype": str(getattr(tensor, "dtype", None)).replace("torch.", ""),
        "device": str(getattr(tensor, "device", "")),
        "shape": list(getattr(tensor, "shape", []) or []),
        "tensor_type": tensor_type.__name__,
        "tensor_module": tensor_type.__module__,
        "is_mxfp8": is_mxfp8,
        "is_nvfp4": is_nvfp4,
        "is_torchao_quantized": is_mxfp8 or is_nvfp4,
    }


def _precision_name_from_info(weight_info):
    if not weight_info:
        return "unknown"
    if weight_info.get("is_mxfp8"):
        return "mxfp8"
    if weight_info.get("is_nvfp4"):
        return "nvfp4"
    return weight_info.get("dtype") or "unknown"


def _precision_module_source(name: str) -> str:
    if name.startswith(("conditioner.", "cond_stage_model.")):
        return "text_conditioner"
    if name.startswith("first_stage_model."):
        return "vae"
    if name.startswith("model."):
        return "unet"
    return "base_model"


def _precision_layer_kind(name: str, module) -> str:
    lowered = name.lower()
    if "attn" in lowered or "attention" in lowered or any(x in lowered for x in ("q_proj", "k_proj", "v_proj", "out_proj", "to_q", "to_k", "to_v", "to_out")):
        return "attention"
    if "conditioner" in lowered or "text_model" in lowered or "cond_stage" in lowered:
        return "text"
    if "first_stage_model" in lowered:
        return "vae"
    return type(module).__name__


def _precision_skip_reason(backend: str, module, fqn: str):
    try:
        return sd_models.linear_skip_reason(torchao_weight_quant.BACKENDS[backend], module, fqn)
    except Exception as exc:
        return f"error:{type(exc).__name__}"


def _build_precision_map(sd_model, lora_networks):
    lora_targets = {}
    loras = []
    if lora_networks is not None:
        for net in getattr(lora_networks, "loaded_networks", []) or []:
            on_disk = getattr(net, "network_on_disk", None)
            modules = getattr(net, "modules", {}) or {}
            lora = {
                "name": getattr(net, "name", None),
                "mentioned_name": getattr(net, "mentioned_name", None),
                "te_multiplier": getattr(net, "te_multiplier", None),
                "unet_multiplier": getattr(net, "unet_multiplier", None),
                "dyn_dim": getattr(net, "dyn_dim", None),
                "path": getattr(on_disk, "filename", None),
                "hash": getattr(on_disk, "hash", None),
                "shorthash": getattr(on_disk, "shorthash", None),
                "alias": getattr(on_disk, "alias", None),
                "target_count": len(modules),
                "targets": sorted(modules.keys()),
            }
            loras.append(lora)
            for layer_name, module in modules.items():
                lora_targets.setdefault(layer_name, []).append({
                    "name": lora["name"],
                    "te_multiplier": lora["te_multiplier"],
                    "unet_multiplier": lora["unet_multiplier"],
                    "network_key": getattr(module, "network_key", None),
                    "sd_key": getattr(module, "sd_key", None),
                    "module_type": type(module).__name__,
                    "path": lora["path"],
                })

    checkpoint = getattr(sd_model, "sd_checkpoint_info", None)
    checkpoint_filename = getattr(checkpoint, "filename", None)
    vae_filename = getattr(sd_model, "loaded_vae_file", None) or getattr(sd_model, "base_vae", None)
    layers = []
    counts = {}
    for fqn, module in sd_model.named_modules():
        weight = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        mha_out = getattr(getattr(module, "out_proj", None), "weight", None)
        if weight is None and mha_out is None and bias is None:
            continue

        network_layer_name = getattr(module, "network_layer_name", None)
        weight_info = _precision_tensor_info(weight if weight is not None else mha_out)
        bias_info = _precision_tensor_info(bias)
        precision = _precision_name_from_info(weight_info)
        target_entries = list(lora_targets.get(network_layer_name, [])) if network_layer_name else []
        mha_lora_targets = []
        if type(module).__name__ == "MultiheadAttention" and network_layer_name:
            for suffix in ("_q_proj", "_k_proj", "_v_proj", "_out_proj"):
                mha_lora_targets.extend(lora_targets.get(network_layer_name + suffix, []))
        source = _precision_module_source(fqn)
        source_file = vae_filename if source == "vae" and vae_filename else checkpoint_filename
        lora_paths = sorted({item.get("path") for item in [*target_entries, *mha_lora_targets] if item.get("path")})
        entry = {
            "name": fqn,
            "network_layer_name": network_layer_name,
            "source": source,
            "source_file": source_file,
            "lora_files": lora_paths,
            "kind": _precision_layer_kind(fqn, module),
            "module_type": type(module).__name__,
            "precision": precision,
            "weight": weight_info,
            "bias": bias_info,
            "has_mxfp8_base_backup": hasattr(module, "network_mxfp8_base_weight"),
            "has_nvfp4_base_backup": hasattr(module, "network_nvfp4_base_weight"),
            "network_current_names": list(getattr(module, "network_current_names", ()) or ()),
            "lora_targets": target_entries,
            "mha_lora_targets": mha_lora_targets,
            "mxfp8_skip_reason": _precision_skip_reason("mxfp8", module, fqn),
            "nvfp4_skip_reason": _precision_skip_reason("nvfp4", module, fqn),
            "mxfp8_mha_lora_skipped": bool(weight_info and weight_info.get("is_mxfp8") and mha_lora_targets),
            "nvfp4_mha_lora_skipped": bool(weight_info and weight_info.get("is_nvfp4") and mha_lora_targets),
        }
        layers.append(entry)
        counts[precision] = counts.get(precision, 0) + 1

    by_source = {}
    for layer in layers:
        src = layer.get("source") or "unknown"
        by_source.setdefault(src, {"total": 0, "precision": {}})
        by_source[src]["total"] += 1
        by_source[src]["precision"][layer["precision"]] = by_source[src]["precision"].get(layer["precision"], 0) + 1

    return {
        "ok": True,
        "generated_at": time.time(),
        "checkpoint": {
            "title": getattr(checkpoint, "title", None),
            "filename": getattr(checkpoint, "filename", None),
            "hash": getattr(sd_model, "sd_model_hash", None),
            "sha256": getattr(checkpoint, "sha256", None),
        },
        "vae": {"filename": vae_filename},
        "devices": {
            "dtype": str(getattr(devices, "dtype", None)).replace("torch.", ""),
            "dtype_unet": str(getattr(devices, "dtype_unet", None)).replace("torch.", ""),
            "dtype_vae": str(getattr(devices, "dtype_vae", None)).replace("torch.", ""),
            "fp8": bool(getattr(devices, "fp8", False)),
            "mxfp8": bool(getattr(devices, "mxfp8", False)),
            "nvfp4": bool(getattr(devices, "nvfp4", False)),
        },
        "options": {
            "mxfp8_storage": getattr(shared.opts, "mxfp8_storage", None),
            "mxfp8_linear_coverage": list(_precision_selected_coverage("mxfp8")),
            "nvfp4_storage": getattr(shared.opts, "nvfp4_storage", None),
            "nvfp4_linear_coverage": list(_precision_selected_coverage("nvfp4")),
        },
        "quantization_stats": {
            "mxfp8": getattr(sd_model, "mxfp8_quantization_stats", None),
            "nvfp4": getattr(sd_model, "nvfp4_quantization_stats", None),
            "mxfp8_lora_prepare": getattr(sd_model, "network_mxfp8_prepare_stats", None),
            "nvfp4_lora_prepare": getattr(sd_model, "network_nvfp4_prepare_stats", None),
        },
        "summary": {
            "layer_count": len(layers),
            "precision": counts,
            "by_source": by_source,
            "lora_count": len(loras),
            "lora_targeted_layer_count": sum(1 for layer in layers if layer.get("lora_targets") or layer.get("mha_lora_targets")),
            "mxfp8_mha_lora_skipped_count": sum(1 for layer in layers if layer.get("mxfp8_mha_lora_skipped")),
            "nvfp4_mha_lora_skipped_count": sum(1 for layer in layers if layer.get("nvfp4_mha_lora_skipped")),
        },
        "warnings": _precision_option_mismatch_warnings(sd_model, counts),
        "loras": loras,
        "layers": layers,
        "cache": {"hit": False},
    }


def _set_script_arg(script_args, index, value):
    """Set a script arg, extending sparse API arg vectors when needed."""
    if index >= len(script_args):
        script_args.extend([None] * (index + 1 - len(script_args)))
    script_args[index] = value


def _assign_script_args(script_args, ranges, script, values, *, exact=False):
    """Keep fixed extension slots intact; isolate variable-length API arguments at the end of script_args and record
    their (start, end) in ranges by id(script) (p.openclaw_script_arg_ranges, read through scripts.script_arg_range)."""
    capacity = script.args_to - script.args_from
    for index, value in enumerate(values[:capacity]):
        _set_script_arg(script_args, script.args_from + index, value)
    if len(values) > capacity or (exact and len(values) != capacity):
        start = len(script_args)
        script_args.extend(values)
        ranges[id(script)] = (start, len(script_args))


def api_field_value_type(annotation):
    """Scalar type an infotext value is coerced to for a pydantic field annotation.

    Optional[X] and X | None yield X. Containers, Literal, Any and other unions yield NoneType,
    which makes api_infotext_value_for_field keep the parsed value's own type.
    """
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        args = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        return api_field_value_type(args[0]) if len(args) == 1 else type(None)
    if annotation is typing.Any or origin is not None or not isinstance(annotation, type):
        return type(None)
    return annotation


def api_infotext_value_for_field(field, params, target_type):
    value = field.function(params) if field.function else params.get(field.label)
    if value is None:
        return None

    if isinstance(value, dict) and value.get('__type__') == 'generic_update':
        value = value.get('value')

    if value is None:
        return None

    if target_type == type(None):
        target_type = type(value)

    # A value that does not convert is a malformed request (422), not a server error, and never a guess:
    # bool("garbage") is True.
    try:
        if target_type is bool and isinstance(value, str):
            return openclaw_env.parse_bool(value, field.label)

        if not isinstance(value, target_type):
            value = target_type(value)
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=422, detail=f"infotext field {field.label!r}: {e}") from e

    return value


def script_name_to_index(name, scripts):
    try:
        return [script.title().lower() for script in scripts].index(name.lower())
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Script '{name}' not found") from e


def _request_bool(req, key, default):
    """A boolean request field (openclaw_env.json_bool); a value that is not a boolean answers 422."""
    try:
        return openclaw_env.json_bool(req, key, default)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


def validate_sampler_name(name):
    config = sd_samplers.all_samplers_map.get(name, None)
    if config is None:
        raise HTTPException(status_code=400, detail="Sampler not found")

    return name


def setUpscalers(req: dict):
    reqDict = vars(req)
    reqDict['extras_upscaler_1'] = reqDict.pop('upscaler_1', None)
    reqDict['extras_upscaler_2'] = reqDict.pop('upscaler_2', None)

    # A request field kept for schema compatibility: the API has no directory mode, so results are always returned.
    reqDict.pop('show_extras_results', None)
    return reqDict


def verify_url(url):
    """The addresses the url's host resolves to when every one of them is global, else [] (also for a url without a
    usable host). The request must then connect to one of these addresses: resolving the host again could answer
    with a local one (DNS rebinding)."""

    import socket
    from urllib.parse import urlparse
    try:
        parsed_url = urlparse(url)
        # hostname, not netloc: netloc keeps a port or userinfo, which made the lookup fail. getaddrinfo, not
        # gethostbyname_ex: that saw only IPv4 addresses, while requests also connects to the host's IPv6 ones.
        if not parsed_url.hostname:
            return []
        addresses = list(dict.fromkeys(sockaddr[0] for *_, sockaddr in socket.getaddrinfo(parsed_url.hostname, parsed_url.port, type=socket.SOCK_STREAM)))
        if not addresses or not all(ipaddress.ip_address(address).is_global for address in addresses):
            return []
    except Exception:
        return []

    return addresses


class _PinnedAddressAdapter(requests.adapters.HTTPAdapter):
    """Connects to `address` (one verify_url returned) instead of resolving the url's host again. The request still
    names the url's host: in the Host header and, for https, as the TLS server name (SNI) that the certificate is
    verified against."""

    address = None

    def build_connection_pool_key_attributes(self, request, verify, cert=None):
        host_params, pool_kwargs = super().build_connection_pool_key_attributes(request, verify, cert)
        if host_params["scheme"] == "https":
            pool_kwargs["server_hostname"] = host_params["host"]
        host_params["host"] = self.address
        return host_params, pool_kwargs

    def send(self, request, *args, **kwargs):
        from urllib3.util import parse_url
        url = parse_url(request.url)
        request.headers["Host"] = url.host if url.port in (None, {"http": 80, "https": 443}[url.scheme]) else f"{url.host}:{url.port}"
        return super().send(request, *args, **kwargs)


class _ImageUrlSession(requests.Session):
    def resolve_redirects(self, *args, **kwargs):
        """Follows no redirect: _get_image_url follows them itself, hop by hop. requests' resolver reads the whole
        body of a redirect response, without a size limit and even for a streamed request, before it yields the next hop."""
        return iter(())


def _get_image_url(url, headers, max_bytes):
    """GET an image URL into a BytesIO, following redirects like requests does. With api_forbid_local_requests every
    hop must pass verify_url (requests' own redirect handling let a global URL redirect to a local one) and connects to
    an address verify_url checked, trying them in order as urllib3 does. A body longer than max_bytes answers 413: a
    declared Content-Length is checked before reading, and the body is counted as it is read (decoded), since a
    chunked or compressed body declares nothing useful."""
    from urllib.parse import urljoin
    with _ImageUrlSession() as session:
        pinned = _PinnedAddressAdapter()
        if opts.api_forbid_local_requests:
            session.mount("http://", pinned)
            session.mount("https://", pinned)

        for _ in range(requests.models.DEFAULT_REDIRECT_LIMIT + 1):
            addresses = [None]
            if opts.api_forbid_local_requests:
                addresses = verify_url(url)
                if not addresses:
                    raise HTTPException(status_code=500, detail="Request to local resource not allowed")

            for i, address in enumerate(addresses):
                pinned.address = address
                try:
                    response = session.get(url, timeout=30, headers=headers, allow_redirects=False, stream=True)
                    break
                except requests.exceptions.ConnectionError:
                    if i == len(addresses) - 1:
                        raise

            with response:
                location = session.get_redirect_target(response)
                if location is None:
                    declared = response.headers.get("Content-Length", "")
                    if declared.isdigit() and int(declared) > max_bytes:
                        raise HTTPException(status_code=413, detail=f"Image url response is larger than {max_bytes} bytes")
                    body = BytesIO()
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        body.write(chunk)
                        if body.tell() > max_bytes:
                            raise HTTPException(status_code=413, detail=f"Image url response is larger than {max_bytes} bytes")
                    body.seek(0)
                    return body

            url = urljoin(response.url, location)

    raise HTTPException(status_code=500, detail="Invalid image url")


# Inline images decoded so far in the current generation request: {(encoded text, pixel budget): private copy of the
# decoded image}; None outside a decode_inline_images_once call.
_request_inline_images: contextvars.ContextVar[dict | None] = contextvars.ContextVar("request_inline_images", default=None)


def decode_inline_images_once(endpoint):
    """Endpoint decorator: within one call, decode_base64_to_image decodes each distinct inline image text once.
    One request often carries the same image several times (an img2img init image that is also the ControlNet unit
    image, which ControlNet decodes again through decode_base64_to_image: ~28 ms per 1280x1280 PNG). The memo is
    request-scoped: a context variable set for the call (processing runs synchronously in the endpoint's thread) and
    dropped when it returns, so nothing is retained or shared across requests."""
    @functools.wraps(endpoint)
    def wrapper(*args, **kwargs):
        token = _request_inline_images.set({})
        try:
            return endpoint(*args, **kwargs)
        finally:
            _request_inline_images.reset(token)

    return wrapper


def decode_base64_to_image(encoding):
    """Decodes an API input image: an http(s) URL (if api_enable_requests), an RFC 2397 data URL or plain base64.
    An image of more than img_max_size_mp megapixels answers 413 once its header is read, before its pixels are
    decoded. A URL download may be as long as an image of that many pixels stored uncompressed as 8-bit RGBA (4 bytes
    per pixel): the byte budget follows the pixel budget instead of adding an unrelated limit. A decoded image
    images.read cannot map to 8-bit sRGB (images.UnsupportedImageError) answers 422.
    Inside decode_inline_images_once, inline data decoded earlier in the request returns a new copy of that decode
    (URLs are always fetched: the resource may change)."""
    max_pixels = int(opts.img_max_size_mp * 1_000_000)

    if encoding.startswith(("http://", "https://")):
        if not opts.api_enable_requests:
            raise HTTPException(status_code=500, detail="Requests not allowed")

        headers = {'user-agent': opts.api_useragent} if opts.api_useragent else {}
        body = _get_image_url(encoding, headers, max_bytes=4 * max_pixels)
        try:
            image = images.read(body, max_pixels=max_pixels)
            return image
        except Image.DecompressionBombError as e:
            raise HTTPException(status_code=413, detail=str(e)) from e
        except images.UnsupportedImageError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail="Invalid image url") from e

    memo = _request_inline_images.get()
    memo_key = (encoding, max_pixels)
    if memo is not None and memo_key in memo:
        return memo[memo_key].copy()

    if encoding.startswith("data:image/"):
        # RFC 2397 data:image/<subtype>[;<parameter>]...;base64,<data>; split(";")[1] failed on parameters
        header, separator, encoding = encoding.partition(",")
        if not separator or not header.lower().endswith(";base64"):
            raise HTTPException(status_code=500, detail="Invalid encoded image")
    try:
        image = images.read(BytesIO(base64.b64decode(encoding)), max_pixels=max_pixels)
    except Image.DecompressionBombError as e:
        raise HTTPException(status_code=413, detail=str(e)) from e
    except images.UnsupportedImageError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail="Invalid encoded image") from e

    if memo is not None and type(image) is Image.Image:
        # A private copy (~0.2 ms at 1280x1280): callers own what they get and may modify it. The copy of a plain Image
        # (what images.read returns after fix_image) equals a fresh decode; an ImageFile's would drop its file state.
        memo[memo_key] = image.copy()
    return image


def decode_extras_batch_images(image_list):
    decoded_images = []

    for item in image_list:
        try:
            decoded_images.append(decode_base64_to_image(item.data))
        except HTTPException as e:
            if e.detail not in ("Invalid encoded image", "Invalid image url"):
                raise

            continue

    return decoded_images


def processed_js_with_image_paths(processed, extra: dict | None = None):
    data = json.loads(processed.js())
    data["image_paths"] = [getattr(image, "already_saved_as", None) for image in processed.images]
    data["openclaw_cond_cache_stats"] = getattr(processed, "openclaw_cond_cache_stats", None)
    data["openclaw_script_timings"] = getattr(processed, "openclaw_script_timings", None)
    data["openclaw_extension_timings"] = getattr(processed, "openclaw_extension_timings", None)
    if extra:
        data.update(extra)
    return json.dumps(data, default=lambda o: None)


def encode_pil_to_base64(image, *, samples_format=None):
    with io.BytesIO() as output_bytes:
        if isinstance(image, str):
            return image
        image_format = (samples_format or opts.samples_format).lower()
        if image_format == 'png':
            use_metadata = False
            metadata = PngImagePlugin.PngInfo()
            for key, value in image.info.items():
                if isinstance(key, str) and isinstance(value, str):
                    metadata.add_text(key, value)
                    use_metadata = True
            # PNG ignores jpeg_quality.
            image.save(output_bytes, format="PNG", pnginfo=(metadata if use_metadata else None), compress_level=generation_last.API_PNG_COMPRESS_LEVEL)

        elif image_format in ("jpg", "jpeg", "webp"):
            if image.mode in ("RGBA", "P"):
                image = image.convert("RGB")
            parameters = image.info.get('parameters', None)
            exif_bytes = images.geninfo_to_exif_bytes(parameters)
            if image_format in ("jpg", "jpeg"):
                image.save(output_bytes, format="JPEG", exif = exif_bytes, quality=opts.jpeg_quality)
            else:
                image.save(output_bytes, format="WEBP", exif = exif_bytes, quality=opts.jpeg_quality, lossless=opts.webp_lossless)

        else:
            raise HTTPException(status_code=500, detail="Invalid image format")

        bytes_data = output_bytes.getvalue()

    return base64.b64encode(bytes_data)


# One extra PNG stream per process. An encoder is joined before moving to the next
# pair, bounding temporary compression state at one additional image across requests.
_batch_png_slot = Lock()
_native_image_encoder = encode_pil_to_base64
_pillow_save = Image.Image.save
_pillow_load = Image.Image.load


def _ordinary_batch_png(image):
    if (type(image) is not Image.Image or not vars(image).keys().isdisjoint(vars(Image.Image))
            or image.mode != "RGB" or image.size != (1024, 1024)):
        return False
    # Lazy decoders, encoder overrides and custom metadata can run user code. Keep
    # that work on its original request thread and in the original image order.
    info = image.info
    encoderinfo = vars(image).get("encoderinfo", {})
    return (vars(image).get("_im") is not None and type(encoderinfo) is dict and not encoderinfo
            and type(info) is dict and all(type(k) is str and k == "parameters" and type(v) is str
                                           for k, v in info.items()))


def _has_png_worker_capacity(generation_lock):
    try:
        if png_writer.available_threads() <= 1:
            return False
    except (AttributeError, OSError):
        # This runtime cannot establish multiple CPUs in the request worker's affinity.
        return False
    # FIFO release hands the generation lock directly to a waiting request. Avoid
    # competing with that denoiser; never hold its lock while encoding a response.
    if not generation_lock.acquire(blocking=False):
        return False
    generation_lock.release()
    return True


def _encode_generation_images(images, generation_lock):
    if (type(images) not in (list, tuple) or len(images) != 4 or opts.samples_format.lower() != "png" or encode_pil_to_base64 is not _native_image_encoder
            or Image.Image.save is not _pillow_save or Image.Image.load is not _pillow_load
            or Image.SAVE.get("PNG") is not PngImagePlugin._save or not _has_png_worker_capacity(generation_lock)
            or not all(_ordinary_batch_png(image) for image in images)
            or len({id(image) for image in images}) != len(images) or not _batch_png_slot.acquire(blocking=False)):
        return list(map(encode_pil_to_base64, images))
    try:
        encode = functools.partial(encode_pil_to_base64, samples_format="png")
        encoded = []
        with ThreadPoolExecutor(max_workers=1) as worker:
            # Start the thread before submitting image work. A thread limit can
            # reject worker admission while the ordinary serial encoder remains usable.
            try:
                worker.submit(lambda: None).result()
            except RuntimeError:
                return list(map(encode, images))
            for index in range(0, len(images) - 1, 2):
                second = worker.submit(encode, images[index + 1])
                try:
                    first = encode(images[index])
                except BaseException as first_error:
                    try:
                        second.result()
                    except BaseException as second_error:
                        raise first_error from second_error
                    raise
                encoded.extend((first, second.result()))
        return encoded
    finally:
        _batch_png_slot.release()


def api_middleware(app: FastAPI):
    rich_available = False
    try:
        if os.environ.get('WEBUI_RICH_EXCEPTIONS', None) is not None:
            import anyio  # importing just so it can be placed on silent list
            import starlette  # importing just so it can be placed on silent list
            from rich.console import Console
            console = Console()
            rich_available = True
    except Exception:
        pass

    @app.middleware("http")
    async def log_and_time(req: Request, call_next):
        ts = time.time()
        res: Response = await call_next(req)
        duration = str(round(time.time() - ts, 4))
        res.headers["X-Process-Time"] = duration
        endpoint = req.scope.get('path', 'err')
        if shared.cmd_opts.api_log and endpoint.startswith('/sdapi'):
            print('API {t} {code} {prot}/{ver} {method} {endpoint} {cli} {duration}'.format(
                t=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                code=res.status_code,
                ver=req.scope.get('http_version', '0.0'),
                cli=req.scope.get('client', ('0:0.0.0', 0))[0],
                prot=req.scope.get('scheme', 'err'),
                method=req.scope.get('method', 'err'),
                endpoint=endpoint,
                duration=duration,
            ))
        return res

    def handle_exception(request: Request, e: Exception):
        err = {
            "error": type(e).__name__,
            "detail": vars(e).get('detail', ''),
            "body": vars(e).get('body', ''),
            "errors": str(e),
        }
        if not isinstance(e, HTTPException):  # do not print backtrace on known httpexceptions
            message = f"API error: {request.method}: {request.url} {err}"
            if rich_available:
                print(message)
                console.print_exception(show_locals=True, max_frames=2, extra_lines=1, suppress=[anyio, starlette], word_wrap=False, width=min([console.width, 200]))
            else:
                errors.report(message, exc_info=True)
        return JSONResponse(status_code=vars(e).get('status_code', 500), content=jsonable_encoder(err))

    @app.middleware("http")
    async def exception_handling(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as e:
            return handle_exception(request, e)

    @app.exception_handler(HTTPException)
    @app.exception_handler(Exception)
    async def api_exception_handler(request: Request, e: Exception):
        return handle_exception(request, e)


class Api:
    def __init__(self, app: FastAPI, queue_lock: Lock):
        if shared.cmd_opts.api_auth:
            self.credentials = {}
            for auth in shared.cmd_opts.api_auth.split(","):
                user, password = auth.split(":")
                self.credentials[user] = password

        self.app = app
        self.queue_lock = queue_lock
        self._precision_map_cache = None
        api_middleware(self.app)
        self.add_api_route("/sdapi/v1/txt2img", self.text2imgapi, methods=["POST"], response_model=models.TextToImageResponse)
        self.add_api_route("/sdapi/v1/img2img", self.img2imgapi, methods=["POST"], response_model=models.ImageToImageResponse)
        self.add_api_route("/sdapi/v1/extra-single-image", self.extras_single_image_api, methods=["POST"], response_model=models.ExtrasSingleImageResponse)
        self.add_api_route("/sdapi/v1/extra-batch-images", self.extras_batch_images_api, methods=["POST"], response_model=models.ExtrasBatchImagesResponse)
        self.add_api_route("/sdapi/v1/png-info", self.pnginfoapi, methods=["POST"], response_model=models.PNGInfoResponse)
        self.add_api_route("/sdapi/v1/progress", self.progressapi, methods=["GET"], response_model=models.ProgressResponse)
        self.add_api_route("/sdapi/v1/generation/last", self.get_last_generation, methods=["GET"])
        self.add_api_route("/sdapi/v1/interrogate", self.interrogateapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/interrupt", self.interruptapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/skip", self.skip, methods=["POST"])
        # Options can be registered dynamically by extensions during startup.
        # A static response_model built at import time drops those later keys,
        # which hides settings such as built-in Hypertile from API/headless use.
        self.add_api_route("/sdapi/v1/options", self.get_config, methods=["GET"])
        self.add_api_route("/sdapi/v1/options", self.set_config, methods=["POST"])
        self.add_api_route("/sdapi/v1/openclaw/sdpa-backend", self.get_sdpa_backend, methods=["GET"])
        self.add_api_route("/sdapi/v1/openclaw/sdpa-backend", self.set_sdpa_backend, methods=["POST"])
        self.add_api_route("/sdapi/v1/openclaw/cuda-graphs", self.get_cuda_graphs, methods=["GET"])
        self.add_api_route("/sdapi/v1/openclaw/cuda-graphs", self.set_cuda_graphs, methods=["POST"])
        self.add_api_route("/sdapi/v1/openclaw/vae-decode-graphs", self.get_vae_decode_graphs, methods=["GET"])
        self.add_api_route("/sdapi/v1/openclaw/vae-decode-graphs", self.set_vae_decode_graphs, methods=["POST"])
        self.add_api_route("/sdapi/v1/openclaw/nhwc-groupnorm", self.get_nhwc_groupnorm, methods=["GET"])
        self.add_api_route("/sdapi/v1/openclaw/nhwc-groupnorm", self.set_nhwc_groupnorm, methods=["POST"])
        self.add_api_route("/sdapi/v1/openclaw/generation-diagnostics", self.get_openclaw_generation_diagnostics, methods=["GET"])
        self.add_api_route("/sdapi/v1/openclaw/cache-telemetry", self.get_openclaw_cache_telemetry, methods=["GET"])
        self.add_api_route("/sdapi/v1/openclaw/precision-map", self.get_precision_map, methods=["GET"])
        self.add_api_route("/sdapi/v1/precision-map", self.get_precision_map, methods=["GET"])
        self.add_api_route("/sdapi/v1/cmd-flags", self.get_cmd_flags, methods=["GET"], response_model=models.FlagsModel)
        self.add_api_route("/sdapi/v1/samplers", self.get_samplers, methods=["GET"], response_model=list[models.SamplerItem])
        self.add_api_route("/sdapi/v1/schedulers", self.get_schedulers, methods=["GET"], response_model=list[models.SchedulerItem])
        self.add_api_route("/sdapi/v1/upscalers", self.get_upscalers, methods=["GET"], response_model=list[models.UpscalerItem])
        self.add_api_route("/sdapi/v1/latent-upscale-modes", self.get_latent_upscale_modes, methods=["GET"], response_model=list[models.LatentUpscalerModeItem])
        self.add_api_route("/sdapi/v1/sd-models", self.get_sd_models, methods=["GET"], response_model=list[models.SDModelItem])
        self.add_api_route("/sdapi/v1/sd-vae", self.get_sd_vaes, methods=["GET"], response_model=list[models.SDVaeItem])
        self.add_api_route("/sdapi/v1/hypernetworks", self.get_hypernetworks, methods=["GET"], response_model=list[models.HypernetworkItem])
        self.add_api_route("/sdapi/v1/face-restorers", self.get_face_restorers, methods=["GET"], response_model=list[models.FaceRestorerItem])
        self.add_api_route("/sdapi/v1/realesrgan-models", self.get_realesrgan_models, methods=["GET"], response_model=list[models.RealesrganItem])
        self.add_api_route("/sdapi/v1/prompt-styles", self.get_prompt_styles, methods=["GET"], response_model=list[models.PromptStyleItem])
        self.add_api_route("/sdapi/v1/embeddings", self.get_embeddings, methods=["GET"], response_model=models.EmbeddingsResponse)
        self.add_api_route("/sdapi/v1/refresh-embeddings", self.refresh_embeddings, methods=["POST"])
        self.add_api_route("/sdapi/v1/refresh-checkpoints", self.refresh_checkpoints, methods=["POST"])
        self.add_api_route("/sdapi/v1/refresh-vae", self.refresh_vae, methods=["POST"])
        self.add_api_route("/sdapi/v1/create/embedding", self.create_embedding, methods=["POST"], response_model=models.CreateResponse)
        self.add_api_route("/sdapi/v1/create/hypernetwork", self.create_hypernetwork, methods=["POST"], response_model=models.CreateResponse)
        self.add_api_route("/sdapi/v1/train/embedding", self.train_embedding, methods=["POST"], response_model=models.TrainResponse)
        self.add_api_route("/sdapi/v1/train/hypernetwork", self.train_hypernetwork, methods=["POST"], response_model=models.TrainResponse)
        self.add_api_route("/sdapi/v1/memory", self.get_memory, methods=["GET"], response_model=models.MemoryResponse)
        self.add_api_route("/sdapi/v1/unload-checkpoint", self.unloadapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/reload-checkpoint", self.reloadapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/scripts", self.get_scripts_list, methods=["GET"], response_model=models.ScriptsList)
        self.add_api_route("/sdapi/v1/script-info", self.get_script_info, methods=["GET"], response_model=list[models.ScriptInfo])
        self.add_api_route("/sdapi/v1/extensions", self.get_extensions_list, methods=["GET"], response_model=list[models.ExtensionItem])

        if shared.cmd_opts.api_server_stop:
            self.add_api_route("/sdapi/v1/server-kill", self.kill_webui, methods=["POST"])
            self.add_api_route("/sdapi/v1/server-restart", self.restart_webui, methods=["POST"])
            self.add_api_route("/sdapi/v1/server-stop", self.stop_webui, methods=["POST"])

        # The Api is built once at startup, before anything else set up the script runners.
        headless_setup.initialize_script_ui_state()
        self.default_script_arg_txt2img = self.init_default_script_args(scripts.scripts_txt2img)
        self.default_script_arg_img2img = self.init_default_script_args(scripts.scripts_img2img)

        self.apply_openclaw_runtime_defaults()


    def apply_openclaw_runtime_defaults(self):
        sdpa_backend = os.environ.get("OPENCLAW_SDPA_BACKEND")
        if sdpa_backend:
            try:
                sd_hijack_optimizations.set_sdpa_backend(sdpa_backend)
            except Exception:
                errors.report("Failed to apply OpenClaw SDPA backend default from environment", exc_info=True)

    def add_api_route(self, path: str, endpoint, **kwargs):
        if shared.cmd_opts.api_auth:
            return self.app.add_api_route(path, endpoint, dependencies=[Depends(self.auth)], **kwargs)
        return self.app.add_api_route(path, endpoint, **kwargs)

    def get_openclaw_cache_telemetry(self):
        """Return a read-only, bounded and sanitized cache contract snapshot."""
        snapshot = openclaw_cache_epochs.snapshot()
        lora_networks = sys.modules.get("networks")
        if lora_networks is not None:
            snapshot["lora_steady_state"] = lora_networks.lora_steady_state_telemetry()
        return snapshot

    def get_sdpa_backend(self):
        return sd_hijack_optimizations.sdpa_backend_status()

    # Runtime switches below change how the next generation computes (attention backend, graph capture/replay), so
    # they take queue_lock like a generation: a request never runs half on the old setting and half on the new one.
    def set_sdpa_backend(self, req: dict[str, Any]):
        sdpa_backend = req.get("sdpa_backend") if isinstance(req, dict) else None
        with self.queue_lock:
            try:
                return sd_hijack_optimizations.set_sdpa_backend(sdpa_backend)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    def get_cuda_graphs(self):
        return openclaw_cuda_graphs.status()

    def set_cuda_graphs(self, req: dict[str, Any]):
        enabled = _request_bool(req, "enabled", False)
        clear = _request_bool(req, "clear", False)
        with self.queue_lock:
            return openclaw_cuda_graphs.set_enabled(enabled, clear=clear)

    def get_vae_decode_graphs(self):
        return openclaw_vae_decode_graphs.status()

    def set_vae_decode_graphs(self, req: dict[str, Any]):
        enabled = _request_bool(req, "enabled", None)
        clear = _request_bool(req, "clear", False)
        with self.queue_lock:
            return openclaw_vae_decode_graphs.set_enabled(enabled, clear_cache=clear)

    def get_nhwc_groupnorm(self):
        return openclaw_nhwc_groupnorm.status()

    def set_nhwc_groupnorm(self, req: dict[str, Any]):
        """{"scopes": "all" | "" | "unet,silu,vae,controlnet" | [...], "reset_counters": bool}, each optional (missing
        scopes: unchanged); see modules/openclaw_nhwc_groupnorm.py. Applied between generations (queue_lock)."""
        if not isinstance(req, dict):
            raise HTTPException(status_code=422, detail="expected a JSON object")
        reset = _request_bool(req, "reset_counters", False)
        with self.queue_lock:
            if "scopes" in req:
                try:
                    openclaw_nhwc_groupnorm.set_scopes(req["scopes"])
                except ValueError as exc:  # unknown scope
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                except RuntimeError as exc:  # the Triton kernels cannot be imported here
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            if reset:
                openclaw_nhwc_groupnorm.reset_counters()
            return openclaw_nhwc_groupnorm.status()

    def get_precision_map(self):
        # The precision map walks shared.sd_model. Keep it out of the model
        # reload/generation window, which is also guarded by queue_lock.
        with self.queue_lock:
            sd_model = shared.sd_model
            if sd_model is None:
                self._precision_map_cache = None
                return {"ok": False, "error": "No model loaded", "layers": [], "loras": [], "cache": {"hit": False}}

            try:
                import networks as lora_networks
            except Exception:
                lora_networks = None

            cache_key = _precision_model_signature(sd_model, lora_networks)
            if self._precision_map_cache is not None:
                model_ref, cached_key, result = self._precision_map_cache
                if model_ref() is sd_model and cached_key == cache_key:
                    return {**result, "cache": {"hit": True, "cached_at": result["generated_at"]}}

            result = _build_precision_map(sd_model, lora_networks)
            self._precision_map_cache = ref(sd_model), cache_key, result
            return result

    def get_openclaw_generation_diagnostics(self):
        return openclaw_generation_diagnostics.last_generation_diagnostics() or {}

    def get_last_generation(self, settings_only: bool = False):
        snapshot = generation_last.get_last_snapshot()
        if snapshot is None:
            raise HTTPException(status_code=404, detail="No successfully completed generation snapshot is available")
        if settings_only:
            # Do not transfer the previous task's potentially large image assets
            # to a caller that only needs tuning for a new operation.
            fields = ("schema_version", "completed_at", "settings_parameters",
                      "settings_replayable", "settings_limitations", "lora_tags")
            return {key: snapshot[key] for key in fields if key in snapshot}
        return snapshot

    def _call_with_queue_lock(self, func, *args, **kwargs):
        with self.queue_lock:
            return func(*args, **kwargs)

    # Creating/training embeddings and hypernetworks uses the live model, shared.state and (training) swaps the
    # attention optimizations process-wide, so these tasks take queue_lock like a generation.
    def _run_create_task(self, job, create_fn, args, success_prefix, error_prefix, after_create=None):
        with self.queue_lock:
            try:
                shared.state.begin(job=job)
                filename = create_fn(**args)
                if after_create is not None:
                    after_create()
                return models.CreateResponse(info=f"{success_prefix}{filename}")
            except AssertionError as e:
                return models.CreateResponse(info=f"{error_prefix}{e}")
            finally:
                shared.state.end()

    def _run_training_task(self, job, train_fn, args, success_prefix, error_prefix, before_train=None, after_train=None):
        with self.queue_lock:
            try:
                shared.state.begin(job=job)
                if before_train is not None:
                    before_train()
                apply_optimizations = shared.opts.training_xattention_optimizations
                error = None
                filename = ''
                if not apply_optimizations:
                    sd_hijack.undo_optimizations()
                try:
                    _, filename = train_fn(**args)
                except Exception as e:
                    error = e
                finally:
                    if after_train is not None:
                        after_train()
                    if not apply_optimizations:
                        sd_hijack.apply_optimizations()
                return models.TrainResponse(info=f"{success_prefix}{filename} error: {error}")
            except Exception as exc:
                return models.TrainResponse(info=f"{error_prefix}{exc}")
            finally:
                shared.state.end()

    def auth(self, credentials: HTTPBasicCredentials = Depends(HTTPBasic())):
        if credentials.username in self.credentials:
            if compare_digest(credentials.password, self.credentials[credentials.username]):
                return True

        raise HTTPException(status_code=401, detail="Incorrect username or password", headers={"WWW-Authenticate": "Basic"})

    def get_selectable_script(self, script_name, script_runner):
        if script_name is None or script_name == "":
            return None, None

        script_idx = script_name_to_index(script_name, script_runner.selectable_scripts)
        script = script_runner.selectable_scripts[script_idx]
        return script, script_idx

    @staticmethod
    def _script_lists():
        return scripts.scripts_txt2img.scripts, scripts.scripts_img2img.scripts

    def get_scripts_list(self):
        txt2img_scripts, img2img_scripts = self._script_lists()
        t2ilist = [script.name for script in txt2img_scripts if script.name is not None]
        i2ilist = [script.name for script in img2img_scripts if script.name is not None]

        return models.ScriptsList(txt2img=t2ilist, img2img=i2ilist)

    def get_script_info(self):
        res = []

        for script_list in self._script_lists():
            res += [script.api_info for script in script_list if script.api_info is not None]

        return res

    def get_script(self, script_name, script_runner):
        if script_name is None or script_name == "":
            return None

        script_idx = script_name_to_index(script_name, script_runner.scripts)
        return script_runner.scripts[script_idx]

    def init_default_script_args(self, script_runner):
        #find max idx from the scripts in runner and generate a none array to init script_args
        last_arg_index = 1
        for script in script_runner.scripts:
            if last_arg_index < script.args_to:
                last_arg_index = script.args_to
        # None everywhere except position 0 to initialize script args
        script_args = [None]*last_arg_index
        script_args[0] = 0

        # get default values
        for script in script_runner.scripts:
            ui_default_values = scripts.script_controls_default_values(script)
            if ui_default_values:
                script_args[script.args_from:script.args_to] = ui_default_values
        return script_args

    def init_script_args(self, request, default_script_args, selectable_scripts, selectable_idx, script_runner, *, input_script_args=None):
        """(script_args, ranges): the request's script argument vector and the isolated ranges of variable-length
        arguments (see _assign_script_args)."""
        script_args = default_script_args.copy()
        ranges = {}

        if input_script_args is not None:
            for index, value in input_script_args.items():
                _set_script_arg(script_args, index, value)

        # position 0 in script_arg is the idx+1 of the selectable script that is going to be run when using scripts.scripts_*2img.run()
        if selectable_scripts:
            _assign_script_args(script_args, ranges, selectable_scripts, request.script_args, exact=True)
            script_args[0] = selectable_idx + 1

        # Now check for always on scripts
        if request.alwayson_scripts:
            for alwayson_script_name in request.alwayson_scripts.keys():
                alwayson_script = self.get_script(alwayson_script_name, script_runner)
                if alwayson_script is None:
                    raise HTTPException(status_code=422, detail=f"always on script {alwayson_script_name} not found")
                # Selectable script in always on script param check
                if alwayson_script.alwayson is False:
                    raise HTTPException(status_code=422, detail="Cannot have a selectable script in the always on scripts params")
                # always on script with no arg should always run so you don't really need to add them to the requests
                if "args" in request.alwayson_scripts[alwayson_script_name]:
                    requested_args = request.alwayson_scripts[alwayson_script_name]["args"]
                    if not isinstance(requested_args, list):
                        raise HTTPException(status_code=422, detail=f"always on script {alwayson_script_name} args must be a list")

                    _assign_script_args(script_args, ranges, alwayson_script, requested_args)
        return script_args, ranges

    def apply_infotext(self, request, tabname, *, script_runner=None, mentioned_script_args=None):
        """Processes `infotext` field from the `request`, and sets other fields of the `request` according to what's in infotext.

        If request already has a field set, and that field is encountered in infotext too, the value from infotext is ignored.

        Additionally, fills `mentioned_script_args` dict with index: value pairs for script arguments read from infotext.
        """

        if not request.infotext:
            return {}

        possible_fields = infotext_utils.paste_fields[tabname]["fields"]
        set_fields = request.model_dump(exclude_unset=True)
        params = infotext_utils.parse_generation_parameters(request.infotext)
        model_fields = type(request).model_fields

        def get_field_value(field, params):
            if field.api in model_fields:
                target_type = api_field_value_type(model_fields[field.api].annotation)
            else:
                target_type = type(field.component.value)

            return api_infotext_value_for_field(field, params, target_type)

        for field in possible_fields:
            if not field.api:
                continue

            if field.api in set_fields:
                continue

            value = get_field_value(field, params)
            if value is not None:
                setattr(request, field.api, value)

        if request.override_settings is None:
            request.override_settings = {}

        overridden_settings = infotext_utils.get_override_settings(params)
        for _, setting_name, value in overridden_settings:
            if setting_name not in request.override_settings:
                request.override_settings[setting_name] = value

        if script_runner is not None and mentioned_script_args is not None:
            indexes = {v: i for i, v in enumerate(script_runner.inputs)}
            # Built-in fields carry no component; script_runner.inputs[0] is None, so they must not match it.
            script_fields = ((field, indexes[field.component]) for field in possible_fields if field.component is not None and field.component in indexes)

            for field, index in script_fields:
                value = get_field_value(field, params)

                if value is None:
                    continue

                mentioned_script_args[index] = value

        return params

    def _prepare_generation_api_request(self, request, tabname, script_runner, default_script_args, update=None, extra_pop_fields=()):
        infotext_script_args = {}
        self.apply_infotext(request, tabname, script_runner=script_runner, mentioned_script_args=infotext_script_args)
        _validate_override_settings(request.override_settings, shared.opts)

        selectable_scripts, selectable_script_idx = self.get_selectable_script(request.script_name, script_runner)
        hires = {}
        try:
            sampler, scheduler = sd_samplers.get_sampler_and_scheduler(request.sampler_name or request.sampler_index, request.scheduler, strict=True)
            if getattr(request, "enable_hr", False) and (request.hr_sampler_name or request.hr_scheduler):
                # Unresolvable names would only fail, or silently run another schedule, after the whole first pass.
                hr_sampler, hr_scheduler = sd_samplers.get_sampler_and_scheduler(request.hr_sampler_name or sampler, request.hr_scheduler, strict=True)
                if request.hr_sampler_name:
                    hires["hr_sampler_name"] = hr_sampler
                if not request.hr_scheduler and hr_scheduler != "Automatic":
                    hires["hr_scheduler"] = hr_scheduler
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        populate_update = {
            **hires,
            "sampler_name": validate_sampler_name(sampler),
            "do_not_save_samples": not request.save_images,
            "do_not_save_grid": not request.save_images,
        }
        if update:
            populate_update.update(update)

        populate = request.model_copy(update=populate_update)
        if populate.sampler_name:
            populate.sampler_index = None  # prevent a warning later on

        if not populate.scheduler and scheduler != "Automatic":
            populate.scheduler = scheduler

        args = vars(populate)
        for field in (*extra_pop_fields, 'script_name', 'script_args', 'alwayson_scripts', 'infotext'):
            args.pop(field, None)
        _normalize_controlnet_remote_aliases(args)

        script_args, script_arg_ranges = self.init_script_args(request, default_script_args, selectable_scripts, selectable_script_idx, script_runner, input_script_args=infotext_script_args)

        send_images = args.pop('send_images', True)
        args.pop('save_images', None)

        return args, send_images, selectable_scripts, script_args, script_arg_ranges

    def _run_generation_task(self, task_id, tabname, args, script_runner, selectable_scripts, script_args, script_arg_ranges, *, configure=None):
        """Run one "txt2img" or "img2img" API generation as progress task task_id and return its Processed.

        Under queue_lock (one generation at a time: models, shared.state and process-wide script state such as
        TeaCache's) and the opaque cache owner, builds p from args, lets configure(p) add request state, then runs the
        selected script or process_images. Both capture the last-generation snapshot of a successful run."""
        img2img = tabname == "img2img"
        processing_class = StableDiffusionProcessingImg2Img if img2img else StableDiffusionProcessingTxt2Img
        controlnet_remote_args = _pop_controlnet_remote_args(args)
        with self.queue_lock:
            with openclaw_cache_epochs.generation_owner():
                with closing(processing_class(sd_model=shared.sd_model, **args)) as p:
                    _attach_controlnet_remote_args(p, controlnet_remote_args)
                    if configure is not None:
                        configure(p)
                    p.is_api = True
                    p.scripts = script_runner
                    p.openclaw_script_arg_ranges = script_arg_ranges
                    p.outpath_grids = opts.outdir_img2img_grids if img2img else opts.outdir_txt2img_grids
                    p.outpath_samples = opts.outdir_img2img_samples if img2img else opts.outdir_txt2img_samples

                    try:
                        shared.state.begin(job=f"scripts_{tabname}")
                        start_task(task_id)
                        if selectable_scripts is not None:
                            p.script_args = script_args
                            return script_runner.run(p, *p.script_args)  # Need to pass args as list here
                        p.script_args = tuple(script_args)  # Need to pass args as tuple here
                        return process_images(p)
                    finally:
                        finish_task(task_id)
                        shared.state.end()
                        shared.total_tqdm.clear()

    @decode_inline_images_once
    def text2imgapi(self, txt2imgreq: models.StableDiffusionTxt2ImgProcessingAPI):
        task_id = txt2imgreq.force_task_id or create_task_id("txt2img")

        script_runner = scripts.scripts_txt2img

        args, send_images, selectable_scripts, script_args, script_arg_ranges = self._prepare_generation_api_request(
            txt2imgreq,
            "txt2img",
            script_runner,
            self.default_script_arg_txt2img,
        )

        processed = self._run_generation_task(task_id, "txt2img", args, script_runner, selectable_scripts, script_args, script_arg_ranges)

        b64images = _encode_generation_images(processed.images, self.queue_lock) if send_images else []

        return models.TextToImageResponse(images=b64images, parameters=_response_parameters(txt2imgreq, include_images=False), info=processed_js_with_image_paths(processed))

    @decode_inline_images_once
    def img2imgapi(self, img2imgreq: models.StableDiffusionImg2ImgProcessingAPI):
        task_id = img2imgreq.force_task_id or create_task_id("img2img")

        init_images = img2imgreq.init_images
        if init_images is None:
            raise HTTPException(status_code=404, detail="Init image not found")
        if not init_images:
            raise HTTPException(status_code=422, detail="init_images must contain at least one image")

        mask = img2imgreq.mask
        if mask:
            mask = decode_base64_to_image(mask)

        script_runner = scripts.scripts_img2img

        args, send_images, selectable_scripts, script_args, script_arg_ranges = self._prepare_generation_api_request(
            img2imgreq,
            "img2img",
            script_runner,
            self.default_script_arg_img2img,
            update={"mask": mask},
            extra_pop_fields=('include_init_images',),  # pydantic exclude is not enough for processing construction here.
        )

        api_timing_start = time.perf_counter()
        decoded_init_images = [decode_base64_to_image(x) for x in init_images]
        api_after_decode = time.perf_counter()

        def configure(p):
            p.init_images = decoded_init_images
            # generation_last can retain these inline PNGs instead of re-encoding (never URLs).
            p.openclaw_api_init_image_sources = [
                (image, source) for image, source in zip(decoded_init_images, init_images)
                if not source.startswith(("http://", "https://"))
            ]

        processed = self._run_generation_task(task_id, "img2img", args, script_runner, selectable_scripts, script_args, script_arg_ranges, configure=configure)

        api_after_process = time.perf_counter()
        b64images = _encode_generation_images(processed.images, self.queue_lock) if send_images else []
        api_after_encode = time.perf_counter()
        openclaw_api_timings = {
            "openclaw_api_decode_init_seconds": round(api_after_decode - api_timing_start, 3),
            "openclaw_api_process_seconds": round(api_after_process - api_after_decode, 3),
            "openclaw_api_encode_response_seconds": round(api_after_encode - api_after_process, 3),
            "openclaw_api_total_seconds": round(api_after_encode - api_timing_start, 3),
            "openclaw_api_send_images": send_images,
            "openclaw_api_save_images": img2imgreq.save_images,
        }

        if not img2imgreq.include_init_images:
            img2imgreq.init_images = None
            img2imgreq.mask = None

        return models.ImageToImageResponse(images=b64images, parameters=_response_parameters(img2imgreq, include_images=bool(img2imgreq.include_init_images)), info=processed_js_with_image_paths(processed, {"openclaw_api_timings": openclaw_api_timings}))

    def _run_extras(self, *, extras_mode, image, image_folder, reqDict):
        return self._call_with_queue_lock(postprocessing.run_extras, extras_mode=extras_mode, image=image, image_folder=image_folder, **reqDict)

    def extras_single_image_api(self, req: models.ExtrasSingleImageRequest):
        reqDict = setUpscalers(req)

        image = decode_base64_to_image(reqDict.pop('image'))

        result = self._run_extras(extras_mode=0, image=image, image_folder="", reqDict=reqDict)

        image = encode_pil_to_base64(result[0][0]) if result[0] else None
        return models.ExtrasSingleImageResponse(image=image, html_info=result[1])

    def extras_batch_images_api(self, req: models.ExtrasBatchImagesRequest):
        reqDict = setUpscalers(req)

        image_list = reqDict.pop('imageList', [])
        image_folder = decode_extras_batch_images(image_list)

        result = self._run_extras(extras_mode=1, image="", image_folder=image_folder, reqDict=reqDict)

        return models.ExtrasBatchImagesResponse(images=list(map(encode_pil_to_base64, result[0])), html_info=result[1])

    def pnginfoapi(self, req: models.PNGInfoRequest):
        image = decode_base64_to_image(req.image.strip())
        geninfo, items = images.read_info_from_image(image)
        if geninfo is None:
            geninfo = ""

        params = infotext_utils.parse_generation_parameters(geninfo)
        script_callbacks.infotext_pasted_callback(geninfo, params)

        return models.PNGInfoResponse(info=geninfo, items=items, parameters=params)

    def progressapi(self, req: models.ProgressRequest = Depends()):
        if shared.state.job_count == 0:
            return models.ProgressResponse(progress=0, eta_relative=0, state=shared.state.dict(), textinfo=shared.state.textinfo)

        progress, eta_relative = progress_module.calculate_progress_and_eta(
            shared.state.job_count,
            shared.state.job_no,
            shared.state.sampling_steps,
            shared.state.sampling_step,
            shared.state.time_start,
            base_progress=0.01,
        )

        # The preview is decoded on the sampler thread (State.current_latent); this returns the one it produced last.
        current_image = None
        if not req.skip_current_image:
            shared.state.request_current_image()
            if shared.state.current_image:
                current_image = encode_pil_to_base64(shared.state.current_image)

        return models.ProgressResponse(progress=progress, eta_relative=eta_relative, state=shared.state.dict(), current_image=current_image, textinfo=shared.state.textinfo, current_task=progress_module.current_task)

    def interrogateapi(self, interrogatereq: models.InterrogateRequest):
        image_b64 = interrogatereq.image
        if image_b64 is None:
            raise HTTPException(status_code=404, detail="Image not found")

        img = decode_base64_to_image(image_b64)
        img = img.convert('RGB')

        def interrogate_image():
            if interrogatereq.model == "clip":
                return shared.interrogator.interrogate(img)
            elif interrogatereq.model == "deepdanbooru":
                return deepbooru.model.tag(img)

            raise HTTPException(status_code=404, detail="Model not found")

        processed = self._call_with_queue_lock(interrogate_image)

        return models.InterrogateResponse(caption=processed)

    def interruptapi(self):
        shared.state.interrupt()

        return {}

    # Moving or unloading the weights under a running generation would pull its model away mid-sampling.
    def unloadapi(self):
        with self.queue_lock:
            sd_models.unload_model_weights()

        return {}

    def reloadapi(self):
        with self.queue_lock:
            sd_models.send_model_to_device(shared.sd_model)

        return {}

    def skip(self):
        shared.state.skip()

    def get_config(self):
        # One copy of the stored options (every key read its own stored value before, too): a generation thread
        # setting override_settings may insert a key, and iterating the live dict then raised "dictionary changed
        # size during iteration". dict() copies a dict without running Python code, so no other thread interleaves.
        return dict(shared.opts.data)

    def set_config(self, req: dict[str, Any]):
        """Apply settings between generations (queue_lock): a concurrent POST used to change shared.opts while a
        generation was running. Unknown keys are rejected before anything is applied. A setting whose onchange
        failed (reverted) answers 500 and one the API may not set (restricted, hidden, runtime-only) answers 422,
        naming the keys already applied; those, like every applied key, are saved so config.json matches memory."""
        unknown = [key for key in req if key not in shared.opts.data_labels]
        if unknown:
            raise HTTPException(status_code=422, detail=f"unknown option(s): {', '.join(map(repr, unknown))}")

        checkpoint_name = req.get("sd_model_checkpoint", None)
        if checkpoint_name is not None and checkpoint_name not in sd_models.checkpoint_aliases:
            raise RuntimeError(f"model {checkpoint_name!r} not found")

        with self.queue_lock:
            applied, changed, refused, failure = [], False, [], None
            for key, value in req.items():
                try:
                    if shared.opts.set(key, value, is_api=True):
                        changed = True
                    elif shared.opts.data.get(key) != value:
                        refused.append(key)
                        continue
                except options.OptionChangeFailed as e:
                    errors.report(f"Setting {key!r} through the API failed", exc_info=True)
                    failure = HTTPException(status_code=500, detail=f"{e}; applied before it: {applied}")
                    failure.__cause__ = e
                    break
                except ValueError as e:  # value of the wrong type for the option
                    failure = HTTPException(status_code=422, detail=f"option {key!r}: {e}; applied before it: {applied}")
                    failure.__cause__ = e
                    break
                applied.append(key)

            if changed:
                shared.opts.save(shared.config_filename)

        if failure is not None:
            raise failure
        if refused:
            raise HTTPException(status_code=422, detail=f"option(s) {', '.join(map(repr, refused))} cannot be set through the API; applied: {applied}")
        return

    def get_cmd_flags(self):
        return vars(shared.cmd_opts)

    def get_samplers(self):
        return [{"name": sampler[0], "aliases":sampler[2], "options":sampler[3]} for sampler in sd_samplers.all_samplers]

    def get_schedulers(self):
        return [
            {
                "name": scheduler.name,
                "label": scheduler.label,
                "aliases": scheduler.aliases,
                "default_rho": scheduler.default_rho,
                "need_inner_model": scheduler.need_inner_model,
            }
            for scheduler in sd_schedulers.schedulers]

    def get_upscalers(self):
        return [
            {
                "name": upscaler.name,
                "model_name": upscaler.scaler.model_name,
                "model_path": upscaler.data_path,
                "model_url": None,
                "scale": upscaler.scale,
            }
            for upscaler in shared.sd_upscalers
        ]

    def get_latent_upscale_modes(self):
        return [
            {
                "name": upscale_mode,
            }
            for upscale_mode in (shared.latent_upscale_modes or {})
        ]

    @staticmethod
    def _items_from_mapping(mapping, item_factory):
        return [item_factory(name, value) for name, value in mapping.items()]

    @staticmethod
    def _embedding_item(embedding):
        return {
            "step": embedding.step,
            "sd_checkpoint": embedding.sd_checkpoint,
            "sd_checkpoint_name": embedding.sd_checkpoint_name,
            "shape": embedding.shape,
            "vectors": embedding.vectors,
        }

    @classmethod
    def _embedding_items(cls, embeddings):
        return {embedding.name: cls._embedding_item(embedding) for embedding in embeddings.values()}

    @staticmethod
    def _memory_counter_pair(stats, key):
        return {"current": stats[f"{key}.current"], "peak": stats[f"{key}.peak"]}

    def get_sd_models(self):
        import modules.sd_models as sd_models
        return [{"title": x.title, "model_name": x.model_name, "hash": x.shorthash, "sha256": x.sha256, "filename": x.filename, "config": find_checkpoint_config_near_filename(x)} for x in sd_models.checkpoints_list.values()]

    def get_sd_vaes(self):
        import modules.sd_vae as sd_vae
        return self._items_from_mapping(sd_vae.vae_dict, lambda name, filename: {"model_name": name, "filename": filename})

    def get_hypernetworks(self):
        return self._items_from_mapping(shared.hypernetworks, lambda name, path: {"name": name, "path": path})

    def get_face_restorers(self):
        return [{"name":x.name(), "cmd_dir": getattr(x, "cmd_dir", None)} for x in shared.face_restorers]

    def get_realesrgan_models(self):
        return [{"name":x.name,"path":x.data_path, "scale":x.scale} for x in get_realesrgan_models(None)]

    def get_prompt_styles(self):
        return self._items_from_mapping(
            shared.prompt_styles.styles,
            lambda _name, style: {"name": style[0], "prompt": style[1], "negative_prompt": style[2]},
        )

    def get_embeddings(self):
        db = sd_hijack.model_hijack.embedding_db
        return {
            "loaded": self._embedding_items(db.word_embeddings),
            "skipped": self._embedding_items(db.skipped_embeddings),
        }

    def refresh_embeddings(self):
        self._call_with_queue_lock(sd_hijack.model_hijack.embedding_db.load_textual_inversion_embeddings, force_reload=True)

    def refresh_checkpoints(self):
        self._call_with_queue_lock(shared.refresh_checkpoints)

    def refresh_vae(self):
        self._call_with_queue_lock(shared_items.refresh_vae_list)

    def create_embedding(self, args: dict):
        return self._run_create_task(
            "create_embedding",
            create_embedding,
            args,
            "create embedding filename: ",
            "create embedding error: ",
            after_create=sd_hijack.model_hijack.embedding_db.load_textual_inversion_embeddings,
        )

    def create_hypernetwork(self, args: dict):
        return self._run_create_task(
            "create_hypernetwork",
            create_hypernetwork,
            args,
            "create hypernetwork filename: ",
            "create hypernetwork error: ",
        )

    @staticmethod
    def _prepare_hypernetwork_training():
        shared.loaded_hypernetworks = []

    @staticmethod
    def _restore_hypernetwork_training_devices():
        shared.sd_model.cond_stage_model.to(devices.device)
        shared.sd_model.first_stage_model.to(devices.device)

    def train_embedding(self, args: dict):
        return self._run_training_task(
            "train_embedding",
            train_embedding,
            args,
            "train embedding complete: filename: ",
            "train embedding error: ",
        )

    def train_hypernetwork(self, args: dict):
        return self._run_training_task(
            "train_hypernetwork",
            train_hypernetwork,
            args,
            "train hypernetwork complete: filename: ",
            "train hypernetwork error: ",
            before_train=self._prepare_hypernetwork_training,
            after_train=self._restore_hypernetwork_training_devices,
        )

    def get_memory(self):
        try:
            import os
            import psutil
            process = psutil.Process(os.getpid())
            res = process.memory_info() # only rss is cross-platform guaranteed so we dont rely on other values
            ram_total = 100 * res.rss / process.memory_percent() # and total memory is calculated as actual value is not cross-platform safe
            ram = { 'free': ram_total - res.rss, 'used': res.rss, 'total': ram_total }
        except Exception as err:
            ram = { 'error': f'{err}' }
        try:
            import torch
            if torch.cuda.is_available():
                s = torch.cuda.mem_get_info()
                system = { 'free': s[0], 'used': s[1] - s[0], 'total': s[1] }
                s = dict(torch.cuda.memory_stats(shared.device))
                allocated = self._memory_counter_pair(s, 'allocated_bytes.all')
                reserved = self._memory_counter_pair(s, 'reserved_bytes.all')
                active = self._memory_counter_pair(s, 'active_bytes.all')
                inactive = self._memory_counter_pair(s, 'inactive_split_bytes.all')
                warnings = { 'retries': s['num_alloc_retries'], 'oom': s['num_ooms'] }
                cuda = {
                    'system': system,
                    'active': active,
                    'allocated': allocated,
                    'reserved': reserved,
                    'inactive': inactive,
                    'events': warnings,
                }
            else:
                cuda = {'error': 'unavailable'}
        except Exception as err:
            cuda = {'error': f'{err}'}
        return models.MemoryResponse(ram=ram, cuda=cuda)

    def get_extensions_list(self):
        from modules import extensions
        extensions.list_extensions()
        ext_list = []
        for ext in extensions.extensions:
            ext: extensions.Extension
            ext.read_info_from_repo()
            if ext.remote is not None:
                ext_list.append({
                    "name": ext.name,
                    "remote": ext.remote,
                    "branch": ext.branch,
                    "commit_hash":ext.commit_hash,
                    "commit_date":ext.commit_date,
                    "version":ext.version,
                    "enabled":ext.enabled
                })
        return ext_list

    def launch(self, server_name, port, root_path):
        uvicorn.run(
            self.app,
            host=server_name,
            port=port,
            timeout_keep_alive=shared.cmd_opts.timeout_keep_alive,
            root_path=root_path,
            ssl_keyfile=shared.cmd_opts.tls_keyfile,
            ssl_certfile=shared.cmd_opts.tls_certfile
        )

    def kill_webui(self):
        restart.stop_program()

    def restart_webui(self):
        if restart.is_restartable():
            restart.restart_program()
        return Response(status_code=501)

    def stop_webui(self, background_tasks: BackgroundTasks):
        # API-only runtime has no main loop to hand a stop command to: exit once the response is sent.
        background_tasks.add_task(restart.stop_program)
        return Response("Stopping.")
