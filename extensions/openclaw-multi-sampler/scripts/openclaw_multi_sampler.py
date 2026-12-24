from __future__ import annotations

import inspect
import logging
import json
import math
import re
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from modules import headless_ui as gr
from PIL import Image
import torch
from fastapi import FastAPI, Request

import k_diffusion.sampling
from modules import script_callbacks, script_loading, scripts, sd_samplers, sd_samplers_common, sd_samplers_kdiffusion, sd_schedulers, shared
from modules.shared import state

EXT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = EXT_ROOT / "data"
CUSTOM_FILE = DATA_DIR / "custom_samplers.json"
SNAPSHOT_ROOT = DATA_DIR / "snapshots"
CUSTOM_PREFIX = "Multi: "
PREVIEW_NAME = f"{CUSTOM_PREFIX}Controller Preview"
_LOCK = threading.RLock()
_REGISTERED_NAMES: set[str] = set()
_TRANSIENT_DEFS: dict[str, dict[str, Any]] = {}
_DENOISE_RAMP_FUNC = None
_DENOISE_RAMP_FUNC_LOADED = False
_SIGNATURE_PARAM_CACHE: dict[int, set[str]] = {}
_SAMPLER_FUNC_CACHE: dict[str, tuple[Any, str]] = {}
# The schedule labels the core get_sigmas records; a scheduler chain records its stage schedulers itself.
_SCHEDULE_LABEL_KEYS = ("Schedule type", "Hires schedule type")
# The infotext a chain run records. A hires pass whose chain differs records it under "Hires sampler chain..." keys.
_CHAIN_INFOTEXT_KEYS = ("Sampler chain", "Sampler chain schedulers", "Sampler chain scheduler")
logger = logging.getLogger(__name__)


def _load_denoise_ramp_func():
    global _DENOISE_RAMP_FUNC, _DENOISE_RAMP_FUNC_LOADED
    if _DENOISE_RAMP_FUNC_LOADED:
        return _DENOISE_RAMP_FUNC

    target = (EXT_ROOT.parent / "openclaw-denoise-ramp" / "scripts" / "openclaw_denoise_ramp.py").resolve()
    for path, module in getattr(script_loading, "loaded_scripts", {}).items():
        if Path(path).resolve() == target:
            _DENOISE_RAMP_FUNC = getattr(module, "ramp_sigmas_for_img2img", None)
            _DENOISE_RAMP_FUNC_LOADED = True
            return _DENOISE_RAMP_FUNC

    # Importing denoise-ramp has global sampler monkeypatch side effects.
    # Respect A1111's extension load/disable boundary and only share the
    # helper when that extension was actually loaded by the script loader.
    _DENOISE_RAMP_FUNC_LOADED = True
    return None


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text or "").strip()).strip("-._")
    return slug[:80] or "multi-sampler"


def _confined_snapshot_dir(value: Any) -> Path:
    """The snapshot directory a request names, resolved inside SNAPSHOT_ROOT.

    Requests (API alwayson script args) choose it, and snapshots create it and write PNGs into it, so it must not
    reach anywhere else: a relative path is taken under SNAPSHOT_ROOT, and a path that resolves outside it (through
    "..", an absolute path elsewhere or a symlink) is rejected."""
    root = SNAPSHOT_ROOT.resolve()
    path = Path(str(value))
    resolved = (path if path.is_absolute() else root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Multi-sampler snapshot directory must be inside {root}: {value}")
    return resolved


def _k_sampler_names() -> list[str]:
    return [item[0] for item in sd_samplers_kdiffusion.samplers_k_diffusion]


def _k_sampler_config(name: str):
    config = sd_samplers_kdiffusion.k_diffusion_samplers_map.get(name)
    if config is None:
        raise ValueError(f"Unsupported k-diffusion sampler: {name}")
    return config


def _chain_sampler_names(definition: dict[str, Any]) -> list[str]:
    raw = definition.get("samplers")
    if isinstance(raw, (list, tuple)):
        names = [str(item).strip() for item in raw if str(item).strip()]
    else:
        names = []
        for index in range(1, 4):
            value = definition.get(f"sampler_{index}")
            if value is None:
                value = definition.get(f"sampler{index}")
            if value is None:
                continue
            value = str(value).strip()
            if value:
                names.append(value)
    if len(names) < 2:
        raise ValueError("At least two sampler stages are required")
    for name in names:
        _k_sampler_config(name)
    return names


def _chain_switch_points(definition: dict[str, Any], stage_count: int) -> list[int]:
    raw = definition.get("switch_ats")
    if isinstance(raw, (list, tuple)):
        points = [_safe_int(item, 0) for item in raw]
    else:
        points = []
        for index in range(1, stage_count):
            if index == 1:
                value = definition.get("switch_at")
                if value is None:
                    value = 10
            else:
                value = definition.get(f"switch_at_{index}")
                if value is None:
                    value = definition.get(f"switch_at{index}")
            if value is None:
                raise ValueError(f"Switch point {index} is required for a {stage_count}-stage sampler chain")
            points.append(_safe_int(value, 0))
    if len(points) != stage_count - 1:
        raise ValueError(f"Expected {stage_count - 1} switch point(s) for a {stage_count}-stage sampler chain")
    prev = 0
    for point in points:
        if point < prev:
            raise ValueError("Switch points must be in nondecreasing order")
        prev = point
    return points


def _has_scheduler_chain(definition: dict[str, Any]) -> bool:
    return "schedulers" in definition or any(
        key in definition
        for index in range(1, 4)
        for key in (f"scheduler_{index}", f"scheduler{index}")
    )


def _normalize_scheduler_name(value: Any) -> str:
    scheduler = str(value or "Automatic").strip() or "Automatic"
    if scheduler not in sd_schedulers.schedulers_map:
        raise ValueError(f"Unsupported scheduler: {scheduler}")
    return scheduler


def _chain_scheduler_names(definition: dict[str, Any], sampler_names: list[str]) -> list[str]:
    if not _has_scheduler_chain(definition):
        return []
    raw = definition.get("schedulers")
    if isinstance(raw, (list, tuple)):
        schedulers = [_normalize_scheduler_name(item) for item in raw]
    else:
        schedulers = []
        for index in range(1, len(sampler_names) + 1):
            value = definition.get(f"scheduler_{index}")
            if value is None:
                value = definition.get(f"scheduler{index}")
            schedulers.append(_normalize_scheduler_name(value))
    if len(schedulers) != len(sampler_names):
        raise ValueError(f"Expected {len(sampler_names)} scheduler value(s) for the sampler chain")
    return schedulers


def _validate_stage_spans(boundaries: list[int], steps: int) -> None:
    if steps <= 0:
        raise ValueError("Sampler chains require at least one sampling step")
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1):
        if end <= start:
            raise ValueError(f"Sampler stage {index} has no sampling steps; adjust switch points")


def _validate_stage_sigmas(sigmas: Any, start: int, end: int, sampler_name: str, scheduler_name: str | None) -> None:
    expected = end - start + 1
    label = f"{sampler_name}[{scheduler_name}]" if scheduler_name else sampler_name
    if len(sigmas) != expected:
        raise ValueError(f"Sampler stage {label}@{start}-{end} expected {expected} sigma value(s), got {len(sigmas)}")
    # Stage sigmas live on the CPU (get_sigmas returns CPU float32), so reading them never synchronizes the GPU. A rising
    # or non-finite sigma makes the k-diffusion step math take sqrt/log of negative values and poisons the latent with NaN.
    values = [float(sigma) for sigma in sigmas]
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError(f"Sampler stage {label}@{start}-{end} has non-finite or negative sigmas")
    if any(later > earlier for earlier, later in zip(values, values[1:])):
        raise ValueError(f"Sampler stage {label}@{start}-{end} sigmas rise; adjust the switch points or schedulers")


def _near_flat_first_step(sigmas: torch.Tensor) -> bool:
    """Whether the first step is under 3% of the second one's log-sigma length. The multistep SDE samplers scale the
    change between their first two denoised images by the inverse of that ratio, and the change includes the noise the
    first step added: the shorter the first step, the more noise they amplify into the latent (a flat one is 0 / 0)."""
    if len(sigmas) < 3 or not bool((sigmas[:3] > 0).all()):
        return bool(len(sigmas) >= 2 and sigmas[0] > 0 and sigmas[0] == sigmas[1])
    first, second = (sigmas[:2] / sigmas[1:3]).log()
    return bool(first < 0.03 * second)


def _splice_handoff_sigma(stage_sigmas: torch.Tensor, handoff: torch.Tensor) -> torch.Tensor:
    """Start a later chain stage at the previous stage's final sigma without making sigma rise or stand still.

    Overwriting only the first sigma is kept whenever that leaves a real first step, so chains that already
    worked stay bit-identical. Otherwise the stage's own spacing is rebased in log-sigma so that it starts at the handoff
    sigma: it keeps its own final positive sigma when the handoff is above it, and otherwise is scaled down as a whole.
    """
    spliced = stage_sigmas.clone()
    spliced[0] = handoff
    if not bool((spliced[1:] > spliced[:-1]).any() or _near_flat_first_step(spliced)) or not bool(handoff > 0):
        return spliced
    source = stage_sigmas[stage_sigmas > 0]
    log_source = source.log()
    log_handoff, log_first, log_last = handoff.log(), log_source[0], log_source[-1]
    if log_handoff > log_last and log_first > log_last:
        rebased = log_last + (log_source - log_last) * ((log_handoff - log_last) / (log_first - log_last))
        rebased[-1] = log_last
    else:
        rebased = log_source + (log_handoff - log_first)
    rebased[0] = log_handoff
    spliced[: source.numel()] = rebased.exp()
    spliced[0] = handoff
    return spliced


def _chain_boundaries(definition: dict[str, Any], steps: int) -> tuple[list[str], list[int]]:
    samplers = _chain_sampler_names(definition)
    switch_ats = _chain_switch_points(definition, len(samplers))
    boundaries = [0]
    for point in switch_ats:
        boundaries.append(max(boundaries[-1], min(point, steps)))
    boundaries.append(steps)
    _validate_stage_spans(boundaries, steps)
    return samplers, boundaries


def _sigma_transition_count(sigmas: torch.Tensor) -> int:
    return max(0, len(sigmas) - 1)


def _format_stage_scheduler_metadata(stages: list[tuple[str, str | None, torch.Tensor, int, int]]) -> str:
    parts = []
    for sampler_name, scheduler_name, _stage_sigmas, start, end in stages:
        if scheduler_name:
            parts.append(f"{sampler_name}[{scheduler_name}]@{start}-{end}")
        else:
            parts.append(f"{sampler_name}@{start}-{end}")
    return " -> ".join(parts)


def _normalize_definition(data: dict[str, Any], *, require_name: bool = True) -> dict[str, Any]:
    name = str(data.get("name") or "").strip()
    if require_name and not name:
        raise ValueError("Custom sampler name is required")
    if name and not name.startswith(CUSTOM_PREFIX):
        name = f"{CUSTOM_PREFIX}{name}"
    sampler_names = _chain_sampler_names(data)
    switch_ats = _chain_switch_points(data, len(sampler_names))
    scheduler_names = _chain_scheduler_names(data, sampler_names)
    definition = {
        "name": name,
        "samplers": sampler_names,
        "switch_ats": switch_ats,
        "created_at": float(data.get("created_at") or time.time()),
        "updated_at": time.time(),
    }
    for index, sampler_name in enumerate(sampler_names, start=1):
        definition[f"sampler_{index}"] = sampler_name
    if scheduler_names:
        definition["schedulers"] = scheduler_names
        for index, scheduler_name in enumerate(scheduler_names, start=1):
            definition[f"scheduler_{index}"] = scheduler_name
    for index, switch_at in enumerate(switch_ats, start=1):
        key = "switch_at" if index == 1 else f"switch_at_{index}"
        definition[key] = switch_at
    return definition


def _load_custom_defs() -> list[dict[str, Any]]:
    if not CUSTOM_FILE.exists():
        return []
    try:
        raw = json.loads(CUSTOM_FILE.read_text(encoding="utf-8"))
        items = raw.get("samplers") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []
        normalized = []
        for item in items:
            if isinstance(item, dict):
                try:
                    normalized.append(_normalize_definition(item))
                except Exception as exc:
                    logger.warning("Ignoring invalid sampler definition: %s", exc)
        return normalized
    except Exception as exc:
        logger.warning("Failed to read %s: %s", CUSTOM_FILE, exc)
        return []


def _save_custom_defs(defs: list[dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CUSTOM_FILE.write_text(json.dumps({"samplers": defs}, indent=2, sort_keys=True), encoding="utf-8")


def _stage_extra_params(funcname: str) -> list[str]:
    return sd_samplers_kdiffusion.sampler_extra_params.get(funcname, [])


def _signature_param_names(func) -> set[str]:
    cache_key = id(func)
    params = _SIGNATURE_PARAM_CACHE.get(cache_key)
    if params is None:
        params = set(inspect.signature(func).parameters)
        _SIGNATURE_PARAM_CACHE[cache_key] = params
    return params


def _sampler_func_for(sampler_name: str) -> tuple[Any, str]:
    cached = _SAMPLER_FUNC_CACHE.get(sampler_name)
    if cached is not None:
        return cached
    # SamplerData constructors are lambdas, so map via the source table instead.
    funcname = next(item[1] for item in sd_samplers_kdiffusion.samplers_k_diffusion if item[0] == sampler_name)
    func = funcname if callable(funcname) else getattr(k_diffusion.sampling, funcname)
    stage_funcname = funcname if isinstance(funcname, str) else getattr(funcname, "__name__", "")
    cached = (func, stage_funcname)
    _SAMPLER_FUNC_CACHE[sampler_name] = cached
    return cached


class MultiKDiffusionSampler(sd_samplers_kdiffusion.KDiffusionSampler):
    """Run a multi-stage k-diffusion sampler chain over one continuous sigma schedule."""

    def __init__(self, sd_model, definition: dict[str, Any]):
        # Use Euler as a harmless base function; sample/sample_img2img are overridden.
        super().__init__("sample_euler", sd_model)
        self.definition = dict(definition)
        self.extra_params = []

    def _bind_request_chain(self, p) -> None:
        """Run the chain this request first resolved for the chain name, not the registry's current one.

        The chain routes re-register chains from API calls that do not wait for queue_lock, and a sampler is created
        again for every batch, the hires pass and by scripts (Dynamic Thresholding): a chain saved mid-request would
        otherwise run from the next batch or the hires pass on. The first sampler created for a chain records its
        definition and the sampler options derived from it on p; later ones for that chain take them over.

        The key is the chain's own name: Dynamic Thresholding registers a renamed copy of the sampler per batch
        ("<chain>_dynthres<N>"), so config.name differs between batches of one request. The current config keeps its
        name and constructor (the renamed sampler's); only its chain-derived options are replaced."""
        chains = p.__dict__.setdefault("openclaw_multi_sampler_chains", {})
        definition, options = chains.setdefault(self.definition["name"], (self.definition, self.config.options))
        self.definition = dict(definition)
        if self.config.options is not options:
            self.config = self.config._replace(options=options)

    def _sigmas_for_scheduler(self, p, steps: int, sampler_name: str, scheduler_name: str) -> torch.Tensor:
        """The full schedule of one stage's scheduler, from the core get_sigmas.

        get_sigmas reads the scheduler from p.hr_scheduler in the hires pass and from p.scheduler otherwise; the stage
        scheduler goes into that field for the call. Its infotext stays, except the schedule label: "Schedule type" /
        "Hires schedule type" would name whichever stage ran last, while "Sampler chain schedulers" records them all,
        so those two keys keep the values they had before the call."""
        scheduler_field = "hr_scheduler" if getattr(p, "is_hr_pass", False) else "scheduler"
        old_config = self.config
        old_scheduler = getattr(p, scheduler_field, None)
        params = getattr(p, "extra_generation_params", None)
        old_labels = {key: params[key] for key in _SCHEDULE_LABEL_KEYS if key in params} if params is not None else {}
        try:
            self.config = _k_sampler_config(sampler_name)
            setattr(p, scheduler_field, _normalize_scheduler_name(scheduler_name))
            return super().get_sigmas(p, steps)
        finally:
            self.config = old_config
            setattr(p, scheduler_field, old_scheduler)
            if params is not None:
                for key in _SCHEDULE_LABEL_KEYS:
                    if key in old_labels:
                        params[key] = old_labels[key]
                    else:
                        params.pop(key, None)

    def _base_sigmas(self, p, steps: int) -> torch.Tensor:
        sampler_names = _chain_sampler_names(self.definition)
        scheduler_names = _chain_scheduler_names(self.definition, sampler_names)
        if scheduler_names:
            return self._sigmas_for_scheduler(p, steps, sampler_names[0], scheduler_names[0])
        return self.get_sigmas(p, steps)

    def _build_stages(
        self,
        p,
        sigmas: torch.Tensor,
        steps: int,
        *,
        scheduler_steps: int | None = None,
        scheduler_slice_start: int = 0,
        sigma_transform=None,
    ) -> list[tuple[str, str | None, torch.Tensor, int, int]]:
        samplers, boundaries = _chain_boundaries(self.definition, steps)
        scheduler_names = _chain_scheduler_names(self.definition, samplers)
        source_steps = scheduler_steps if scheduler_steps is not None else steps
        stages: list[tuple[str, str | None, torch.Tensor, int, int]] = []
        for index, sampler_name in enumerate(samplers):
            scheduler_name = scheduler_names[index] if scheduler_names else None
            # The caller already used this first schedule to scale or noise x, including any img2img ramp/slice.
            stage_source = sigmas
            if index and scheduler_names:
                stage_source = self._sigmas_for_scheduler(p, source_steps, sampler_name, scheduler_name)
                if sigma_transform is not None:
                    stage_source = sigma_transform(stage_source)
                stage_source = stage_source[scheduler_slice_start:].to(device=sigmas.device, dtype=sigmas.dtype)
            start, end = boundaries[index], boundaries[index + 1]
            if index == len(samplers) - 1 and len(stage_source) and stage_source[-1] == 0:
                # Table-stride schedulers (DDIM) can return a different count from the slider.
                # Switches are absolute indices; the final stage consumes its own remaining transitions.
                end = len(stage_source) - 1
                if end <= start:
                    raise ValueError(f"Sampler stage {index + 1} has no sampling steps; adjust switch points")
            stage_sigmas = stage_source[start : end + 1]
            if scheduler_names and len(stage_sigmas):
                stage_sigmas = _splice_handoff_sigma(stage_sigmas, stages[-1][2][-1]) if index else stage_sigmas.clone()
            _validate_stage_sigmas(stage_sigmas, start, end, sampler_name, scheduler_name)
            stages.append((sampler_name, scheduler_name, stage_sigmas, start, end))
        return stages

    def _build_stage_kwargs(self, *, p, func, funcname: str, config, sigmas: torch.Tensor, stage_steps: int, noise_sampler=None) -> dict[str, Any]:
        params = _signature_param_names(func)
        # The request's s_* over the settings', passed and recorded like a single sampler's (Sampler.initialize).
        kwargs: dict[str, Any] = sd_samplers_common.sigma_params_kwargs(p, [name for name in _stage_extra_params(funcname) if name in params])
        if "eta" in params:
            kwargs["eta"] = self.eta
        if "n" in params:
            kwargs["n"] = stage_steps
        if "sigmas" in params:
            kwargs["sigmas"] = sigmas
        if config.options.get("brownian_noise", False):
            kwargs["noise_sampler"] = noise_sampler
        if config.options.get("solver_type", None) == "heun":
            kwargs["solver_type"] = "heun"
        return kwargs

    def _chain_noise_sampler(self, x, stages, p):
        """The Brownian noise sampler shared by every Brownian stage of the chain, over the union of their sigmas.

        A Brownian tree's noise for (sigma, sigma_next) is fixed by its seeds and its interval: separate trees with the
        same seeds over different stage intervals draw correlated noise, so a later Brownian stage partly replayed the
        earlier one's. One tree over the union gives every stage step its own increment of the same Brownian path,
        and the interval holds every sigma the stages query. With one Brownian stage the union is that stage's
        schedule, so it gets the sampler it always got."""
        brownian_sigmas = [
            stage_sigmas
            for sampler_name, _scheduler_name, stage_sigmas, start, end in stages
            if end > start and _k_sampler_config(sampler_name).options.get("brownian_noise", False)
        ]
        return self.create_noise_sampler(x, torch.cat(brownian_sigmas), p)

    def _snapshot_config(self, p) -> dict[str, Any]:
        raw = getattr(p, "openclaw_multi_sampler_snapshots", None)
        return raw if isinstance(raw, dict) and raw.get("enabled") else {}

    def _save_snapshot(self, p, latent: torch.Tensor, *, step: int, final: bool = False) -> None:
        cfg = self._snapshot_config(p)
        if not cfg:
            return
        every = max(1, _safe_int(cfg.get("every"), 1))
        max_count = max(0, _safe_int(cfg.get("max_count"), 0))
        if not final and step % every != 0:
            return
        if max_count and not final and step // every > max_count:
            return
        out_dir_value = str(cfg.get("dir") or "").strip()
        if not out_dir_value:
            return
        out_dir = _confined_snapshot_dir(out_dir_value)
        out_dir.mkdir(parents=True, exist_ok=True)
        approximation = cfg.get("approximation")
        if approximation in ("Full", "full", 0, "0"):
            approx = 0
        elif approximation in ("Approx NN", "approx", 1, "1"):
            approx = 1
        elif approximation in ("Approx cheap", "cheap", 2, "2", None, ""):
            approx = 2
        elif approximation in ("TAESD", "taesd", 3, "3"):
            approx = 3
        else:
            approx = 2
        try:
            tensor = sd_samplers_common.samples_to_images_tensor(latent.detach().float(), approximation=approx)[0]
            # Same rounded quantization as the generated images (sd_samplers_common.float_images_to_uint8).
            tensor = tensor.float().add(1.0).mul(0.5).clamp_(0.0, 1.0)
            image = Image.fromarray(sd_samplers_common.float_images_to_uint8(tensor).cpu().numpy())
            name = "final.png" if final else f"step-{step:03d}.png"
            image.save(out_dir / name)
        except Exception:
            logger.exception("Snapshot save failed")

    def _callback(self, p, *, offset: int):
        def inner(d: dict[str, Any]):
            local_step = _safe_int(d.get("i"), 0)
            global_step = offset + local_step
            if self.stop_at is not None and global_step > self.stop_at:
                raise sd_samplers_common.InterruptedException
            state.sampling_step = global_step
            shared.total_tqdm.update()
            denoised = d.get("denoised")
            if denoised is not None:
                self._save_snapshot(p, denoised, step=global_step + 1)
        return inner

    def _stage_total_steps(self, sampler_name: str, stage_steps: int) -> int:
        return _k_sampler_config(sampler_name).total_steps(stage_steps)

    def _run_chain(
        self,
        p,
        x,
        conditioning,
        unconditional_conditioning,
        sigmas: torch.Tensor,
        steps: int,
        *,
        image_conditioning=None,
        scheduler_steps: int | None = None,
        scheduler_slice_start: int = 0,
        sigma_transform=None,
    ):
        # extra_params is empty and the base func is sample_euler, so this only binds p to
        # the sampler/denoiser state and returns no kwargs; per-stage kwargs come from
        # _build_stage_kwargs.
        self.initialize(p)
        stages = self._build_stages(
            p,
            sigmas,
            steps,
            scheduler_steps=scheduler_steps,
            scheduler_slice_start=scheduler_slice_start,
            sigma_transform=sigma_transform,
        )
        steps = stages[-1][4]
        self.model_wrap_cfg.steps = steps
        self.model_wrap_cfg.total_steps = sum(self._stage_total_steps(name, max(0, end - start)) for name, _scheduler_name, _stage_sigmas, start, end in stages)
        state.sampling_steps = steps
        state.sampling_step = 0
        self.last_latent = x
        self.set_sampler_extra_args(p, conditioning, unconditional_conditioning, image_conditioning)
        chain_params = {"Sampler chain": _format_stage_scheduler_metadata(stages)}
        scheduler_names = [scheduler_name for _sampler_name, scheduler_name, _stage_sigmas, _start, _end in stages if scheduler_name]
        if scheduler_names:
            chain_params["Sampler chain schedulers"] = " -> ".join(scheduler_names)
        else:
            scheduler = _sampler_data_for(self.definition).options.get("scheduler")
            if scheduler:
                chain_params["Sampler chain scheduler"] = scheduler
        _record_chain_infotext(p, chain_params)
        noise_sampler = None
        noise_sampler_created = False
        try:
            for sampler_name, _scheduler_name, stage_sigmas, offset, end in stages:
                stage_steps = max(0, end - offset)
                if stage_steps <= 0:
                    continue
                config = _k_sampler_config(sampler_name)
                if config.options.get("brownian_noise", False) and not noise_sampler_created:
                    # Created where the first Brownian stage starts, as the per-stage sampler was.
                    noise_sampler = self._chain_noise_sampler(x, stages, p)
                    noise_sampler_created = True
                func, stage_funcname = _sampler_func_for(sampler_name)
                self.model_wrap_cfg.chain_stage = (self.model_wrap_cfg.step, offset, stage_steps, self._stage_total_steps(sampler_name, stage_steps))
                kwargs = self._build_stage_kwargs(p=p, func=func, funcname=stage_funcname, config=config, sigmas=stage_sigmas, stage_steps=stage_steps, noise_sampler=noise_sampler)
                # A one-step final stage [sigma, 0] is valid for every sampler: modules/sd_samplers_extra.py makes the
                # DPM++ 2M/3M SDE functions run it as their denoising step.
                x = func(self.model_wrap_cfg, x, extra_args=self.sampler_extra_args, disable=shared.cmd_opts.disable_console_progressbars, callback=self._callback(p, offset=offset), **kwargs)
                self.last_latent = x
            self._save_snapshot(p, x, step=steps, final=True)
            return x
        except sd_samplers_common.InterruptedException:
            return self.last_latent

    def sample(self, p, x, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        self._bind_request_chain(p)
        steps = steps or p.steps
        sigmas = self._base_sigmas(p, steps)
        x = self.scale_initial_noise(p, x, sigmas[0])
        samples = self._run_chain(p, x, conditioning, unconditional_conditioning, sigmas, steps, image_conditioning=image_conditioning)
        self.add_infotext(p)
        return samples

    def sample_img2img(self, p, x, noise, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        self._bind_request_chain(p)
        if p.denoising_strength == 0:
            return self.skip_img2img_denoising(x)

        steps, t_enc = sd_samplers_common.setup_img2img_steps(p, steps)
        sigmas = self._base_sigmas(p, steps)
        ramp_sigmas_for_img2img = _load_denoise_ramp_func()
        if ramp_sigmas_for_img2img is not None:
            sigmas = ramp_sigmas_for_img2img(p, sigmas, steps, t_enc)
        sigma_sched_start = steps - t_enc - 1
        sigma_sched = sigmas[sigma_sched_start:]
        sampling_steps = _sigma_transition_count(sigma_sched)
        xi = self.noised_img2img_latent(p, x, noise, sigma_sched[0])

        self.model_wrap_cfg.init_latent = x
        self.last_latent = x
        sigma_transform = None
        if ramp_sigmas_for_img2img is not None:
            def sigma_transform(stage_sigmas):
                return ramp_sigmas_for_img2img(p, stage_sigmas, steps, t_enc)
        samples = self._run_chain(
            p,
            xi,
            conditioning,
            unconditional_conditioning,
            sigma_sched,
            sampling_steps,
            image_conditioning=image_conditioning,
            scheduler_steps=steps,
            scheduler_slice_start=sigma_sched_start,
            sigma_transform=sigma_transform,
        )
        self.add_infotext(p)
        return samples


def _record_chain_infotext(p, chain_params: dict[str, str]) -> None:
    """The first pass records its chain under _CHAIN_INFOTEXT_KEYS. A hires pass running another chain (or the first
    pass ran none) records its own under "Hires sampler chain..." keys; it used to overwrite the first pass's."""
    params = p.extra_generation_params
    if not getattr(p, "is_hr_pass", False):
        params.update(chain_params)
    elif any(params.get(key) != chain_params.get(key) for key in _CHAIN_INFOTEXT_KEYS):
        params.update({f"Hires s{key[1:]}": value for key, value in chain_params.items()})


class MultiSamplerData(sd_samplers_common.SamplerData):
    def total_steps(self, steps):
        chain = self.options.get("openclaw_chain") or {}
        if isinstance(chain, str):
            chain = json.loads(chain)
        samplers, boundaries = _chain_boundaries(chain, steps)
        total = 0
        for index, sampler_name in enumerate(samplers):
            total += _k_sampler_config(sampler_name).total_steps(max(0, boundaries[index + 1] - boundaries[index]))
        return total


def _sampler_data_for(definition: dict[str, Any]) -> sd_samplers_common.SamplerData:
    name = definition["name"]
    chain = dict(definition)
    configs = [_k_sampler_config(sampler_name) for sampler_name in _chain_sampler_names(chain)]
    scheduler = next((config.options.get("scheduler") for config in configs if config.options.get("scheduler")), "karras")
    opts_union = {"scheduler": scheduler, "openclaw_chain": json.dumps(chain, sort_keys=True, separators=(",", ":"))}
    if any(config.options.get("uses_ensd") for config in configs):
        opts_union["uses_ensd"] = True
    if any(config.options.get("brownian_noise") for config in configs):
        opts_union["brownian_noise"] = True
    if any(config.options.get("discard_next_to_last_sigma") for config in configs):
        opts_union["discard_next_to_last_sigma"] = True
    return MultiSamplerData(name, lambda model, chain=chain: MultiKDiffusionSampler(model, chain), [], opts_union)


def _register_definitions() -> None:
    """(Re)publish the custom and preview chain samplers in the core sampler registry.

    Runs from API calls that do not wait for queue_lock (they would otherwise queue behind whole generations), while
    requests resolve and create samplers: a chain that stays registered is replaced in place and never absent, the
    sampler list is replaced by a new list (readers iterating the old one are unaffected), and only chains that are
    gone are removed afterwards."""
    with _LOCK:
        _SAMPLER_FUNC_CACHE.clear()
        _SIGNATURE_PARAM_CACHE.clear()
        defs = _load_custom_defs() + list(_TRANSIENT_DEFS.values())
        registered = {}
        for definition in defs:
            data = _sampler_data_for(definition)
            registered[data.name] = data
        sd_samplers.all_samplers_map.update(registered)
        sd_samplers.all_samplers = [s for s in sd_samplers.all_samplers if s.name not in _REGISTERED_NAMES and s.name not in registered] + list(registered.values())
        for name in _REGISTERED_NAMES - registered.keys():
            sd_samplers.all_samplers_map.pop(name, None)
        _REGISTERED_NAMES.clear()
        _REGISTERED_NAMES.update(registered)
        sd_samplers.set_samplers()


def _upsert_custom(definition: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        normalized = _normalize_definition(definition)
        defs = _load_custom_defs()
        defs = [item for item in defs if item.get("name") != normalized["name"]]
        defs.append(normalized)
        defs.sort(key=lambda item: item.get("name", ""))
        _save_custom_defs(defs)
        _register_definitions()
        return normalized


class OpenClawMultiSamplerScript(scripts.Script):
    def title(self):
        return "OpenClaw Multi-Sampler"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        enabled = gr.Checkbox(value=False, visible=False, label="Enable Multi-Sampler snapshots")
        snapshot_dir = gr.Textbox(value="", visible=False, label="Snapshot directory")
        every = gr.Number(value=1, visible=False, precision=0, label="Snapshot every N steps")
        max_count = gr.Number(value=0, visible=False, precision=0, label="Max snapshots")
        approximation = gr.Dropdown(choices=["Approx cheap", "Approx NN", "TAESD", "Full"], value="Approx cheap", visible=False, label="Snapshot decoder")
        return [enabled, snapshot_dir, every, max_count, approximation]

    def process(self, p, enabled=False, snapshot_dir="", every=1, max_count=0, approximation="Approx cheap"):
        if enabled and snapshot_dir:
            p.openclaw_multi_sampler_snapshots = {
                "enabled": True,
                # Fails the request before sampling when the directory is outside SNAPSHOT_ROOT.
                "dir": str(_confined_snapshot_dir(snapshot_dir)),
                "every": _safe_int(every, 1) or 1,
                "max_count": _safe_int(max_count, 0),
                "approximation": approximation or "Approx cheap",
            }
        else:
            p.openclaw_multi_sampler_snapshots = {"enabled": False}


def on_app_started(_: object, app: FastAPI) -> None:
    _register_definitions()

    @app.get("/sdapi/v1/openclaw/multi-sampler")
    async def list_multi_samplers():
        return {
            "ok": True,
            "k_samplers": _k_sampler_names(),
            "schedulers": [scheduler.label for scheduler in sd_schedulers.schedulers],
            "custom_samplers": _load_custom_defs(),
            "snapshot_root": str(SNAPSHOT_ROOT),
        }

    @app.post("/sdapi/v1/openclaw/multi-sampler/custom")
    async def save_multi_sampler(request: Request):
        try:
            data = await request.json()
            definition = _upsert_custom(data)
            return {"ok": True, "sampler": definition}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}

    @app.delete("/sdapi/v1/openclaw/multi-sampler/custom/{name:path}")
    async def delete_multi_sampler(name: str):
        full_name = name if name.startswith(CUSTOM_PREFIX) else f"{CUSTOM_PREFIX}{name}"
        with _LOCK:
            defs = [item for item in _load_custom_defs() if item.get("name") != full_name]
            _save_custom_defs(defs)
            _register_definitions()
        return {"ok": True, "deleted": full_name}

    @app.post("/sdapi/v1/openclaw/multi-sampler/preview")
    async def preview_multi_sampler(request: Request):
        try:
            data = await request.json()
            definition = _normalize_definition({**data, "name": PREVIEW_NAME})
            run_id = _slug(str(data.get("run_id") or f"run-{int(time.time())}"))
            snapshot_dir = SNAPSHOT_ROOT / run_id
            with _LOCK:
                _TRANSIENT_DEFS[PREVIEW_NAME] = definition
                _register_definitions()
                snapshot_dir.mkdir(parents=True, exist_ok=True)
            return {"ok": True, "sampler": definition, "snapshot_dir": str(snapshot_dir), "sampler_name": PREVIEW_NAME}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}


_register_definitions()
script_callbacks.on_app_started(on_app_started)
