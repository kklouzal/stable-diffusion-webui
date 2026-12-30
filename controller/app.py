from __future__ import annotations

import base64
import contextlib
import dataclasses
from concurrent.futures import ThreadPoolExecutor
import csv
import difflib
import functools
import hashlib
import itertools
import json
import math
import sqlite3
import stat
import struct
import os
import random
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from decimal import Decimal
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, BinaryIO
from collections.abc import Callable

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from flask import Flask, Request, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException

APP_ROOT = Path(__file__).resolve().parent
WEBUI_ROOT = APP_ROOT.parent
STATE_DIR = APP_ROOT / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)

STATE_FILE = STATE_DIR / "controller_state.json"
PRESETS_FILE = STATE_DIR / "presets.json"
SETTINGS_SCHEMA_FILE = APP_ROOT / "a1111_settings_schema.json"
GALLERY_INDEX_CACHE_FILE = STATE_DIR / "gallery_index_cache.json"
LAST_RESULT_FILE = STATE_DIR / "last_result.png"  # img2img and multi-sampler: they share a pane
LAST_TXT2IMG_FILE = STATE_DIR / "last_txt2img.png"
PREPROCESS_CACHE_DIR = STATE_DIR / "preprocess_cache"
PREPROCESS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
LAST_UPSCALE_FILE = STATE_DIR / "last_upscale.png"
LAST_TILED_FILE = STATE_DIR / "last_tiled.png"
MODEL_CONVERTER_STATE_FILE = STATE_DIR / "model_converter_state.json"
LORA_NORMALIZATION_INDEX_FILE = STATE_DIR / "lora_normalization_index.json"
LORA_NORMALIZATION_STATE_FILE = STATE_DIR / "lora_normalization_state.json"
TRAINING_STATE_FILE = STATE_DIR / "training_state.json"
DATASET_PREP_STATE_FILE = STATE_DIR / "dataset_prep_state.json"
MODEL_CONVERTER_LOCK = threading.RLock()
LORA_NORMALIZATION_LOCK = threading.RLock()
TRAINING_LOCK = threading.RLock()
DATASET_PREP_LOCK = threading.RLock()
_A1111_RUNTIME_LOCK = threading.RLock()

A1111_URL = os.environ.get("A1111_URL", "http://127.0.0.1:7860").rstrip("/")
# Runtime config, extensions and outputs (gb10/run.sh); models are stored separately, see A1111_MODEL_STORE.
A1111_HOST_ROOT = Path(os.environ.get("A1111_HOST_ROOT", "/opt/gb10/stable-diffusion")).expanduser()
OUTPUT_ROOT = Path(os.environ.get("A1111_OUTPUT_ROOT", str(A1111_HOST_ROOT / "Outputs/img2img-images"))).expanduser()
A1111_CONTAINER_OUTPUT_ROOT = Path(os.environ.get("A1111_CONTAINER_OUTPUT_ROOT", "/opt/stable-diffusion-webui/outputs/img2img-images"))
TXT2IMG_OUTPUT_ROOT = Path(os.environ.get("A1111_TXT2IMG_OUTPUT_ROOT", str(A1111_HOST_ROOT / "Outputs/txt2img-images"))).expanduser()
A1111_CONTAINER_TXT2IMG_OUTPUT_ROOT = Path(os.environ.get("A1111_CONTAINER_TXT2IMG_OUTPUT_ROOT", "/opt/stable-diffusion-webui/outputs/txt2img-images"))
VIDEO_OUTPUT_ROOT = Path(os.environ.get("A1111_VIDEO_OUTPUT_ROOT", str(A1111_HOST_ROOT / "Outputs/img2vid-videos"))).expanduser()
PORT = int(os.environ.get("A1111_CONTROLLER_PORT", "8871"))
HOST = os.environ.get("A1111_CONTROLLER_HOST", "0.0.0.0")
RESTART_LOG = Path(os.environ.get("A1111_RESTART_LOG", "/tmp/a1111-controller-reset.log"))
A1111_CONTAINER_NAME = os.environ.get("A1111_CONTAINER_NAME", "gb10-a1111-latest")
# Recovery restarts the deployed container as it is (same image, arguments and extensions); 120 s is gb10/run.sh's stop
# timeout. Naming an image here would redeploy it, or fail once that tag is gone.
RESTART_CMD = os.environ.get(
    "A1111_RESTART_CMD",
    f"docker restart -t 120 {shlex.quote(A1111_CONTAINER_NAME)} >{shlex.quote(str(RESTART_LOG))} 2>&1",
)
A1111_WEDGE_SECONDS = int(os.environ.get("A1111_WEDGE_SECONDS", "240"))
A1111_RESTART_COOLDOWN_SECONDS = int(os.environ.get("A1111_RESTART_COOLDOWN_SECONDS", "600"))
A1111_PROGRESS_EPSILON = float(os.environ.get("A1111_PROGRESS_EPSILON", "0.0001"))
A1111_MODEL_STORE = Path(os.environ.get("A1111_MODEL_STORE", "/models/local/stable-diffusion")).expanduser()
A1111_LORA_ROOT = Path(os.environ.get("A1111_LORA_ROOT", str(A1111_MODEL_STORE / "Lora"))).expanduser()
A1111_CONTAINER_LORA_ROOT = Path(os.environ.get("A1111_CONTAINER_LORA_ROOT", "/opt/stable-diffusion-webui/models/Lora")).expanduser()
A1111_MODEL_ROOT = Path(os.environ.get("A1111_MODEL_ROOT", str(A1111_MODEL_STORE / "Models"))).expanduser()
A1111_VAE_ROOT = Path(os.environ.get("A1111_VAE_ROOT", str(A1111_MODEL_STORE / "VAE"))).expanduser()
MODEL_MANAGEMENT_EXTENSIONS = {".ckpt", ".pt", ".safetensors"}
MODEL_REFRESH_ENDPOINTS = {"checkpoint": "refresh-checkpoints", "lora": "refresh-loras", "vae": "refresh-vae"}
MODEL_MANAGEMENT_DIRS = {
    "checkpoint": A1111_MODEL_ROOT,
    "lora": A1111_LORA_ROOT,
    "vae": A1111_VAE_ROOT,
}
A1111_EXTENSIONS_ROOT = Path(os.environ.get("A1111_EXTENSIONS_ROOT", str(A1111_HOST_ROOT / "Extensions"))).expanduser()
MULTI_SAMPLER_SNAPSHOT_ROOT = A1111_EXTENSIONS_ROOT / "openclaw-multi-sampler" / "data" / "snapshots"
CONTROLNET_DEPTH_MODULE = os.environ.get("A1111_CONTROLNET_DEPTH_MODULE", "depth_zoe")
CONTROLNET_DEPTH_MODEL = os.environ.get("A1111_CONTROLNET_DEPTH_MODEL", "xinsir-controlnet-depth-sdxl-1.0 [e590f04c]")
_A1111_PROGRESS_WATCH: dict[str, Any] = {"signature": None, "since": 0.0, "last_restart": 0.0, "restarts": 0, "restarting": False}
_A1111_WATCH_LOCK = threading.Lock()
_A1111_RESTART_LOCK = threading.Lock()
_A1111_RESTART_STATE: dict[str, float] = {"completed_at": 0.0}
A1111_RESTART_TIMEOUT_SECONDS = int(os.environ.get("A1111_RESTART_TIMEOUT_SECONDS", "900"))
A1111_GENERATION_TIMEOUT_SECONDS = int(os.environ.get("A1111_GENERATION_TIMEOUT_SECONDS", "1800"))
A1111_READY_TIMEOUT_SECONDS = int(os.environ.get("A1111_READY_TIMEOUT_SECONDS", "600"))
_STATE_LOCK = threading.RLock()
_PRESETS_LOCK = threading.RLock()
_PROGRESS_CACHE_LOCK = threading.Lock()
_PROGRESS_FETCH_LOCK = threading.Lock()
_PROGRESS_CACHE_TTL_SECONDS = float(os.environ.get("A1111_PROGRESS_CACHE_TTL_SECONDS", "0.75"))
_PROGRESS_CACHE: dict[str, Any] = {"updated_at": 0.0, "data": None, "error": None}
_EXTRA_NETWORK_NAME_CACHE_LOCK = threading.Lock()
_EXTRA_NETWORK_NAME_CACHE_TTL_SECONDS = float(os.environ.get("A1111_EXTRA_NETWORK_NAME_CACHE_TTL_SECONDS", "300"))
_EXTRA_NETWORK_NAME_CACHE: dict[str, Any] = {"expires_at": 0.0, "embeddings": None}
_A1111_FETCH_FAILURE_TTL_SECONDS = 15.0
_CONTROLLER_ACTIVITY_LOCK = threading.Lock()
_CONTROLLER_ACTIVITY_STACK: list[dict[str, Any]] = []
_CONTROLLER_ACTIVITY_TOKEN = 0

GALLERY_ROOT = WEBUI_ROOT / "gallery/pictures"
GALLERY_THUMB_ROOT = WEBUI_ROOT / "gallery/thumbnails"
GALLERY_THUMB_SIZE = int(os.environ.get("A1111_GALLERY_THUMB_SIZE", "320"))
# Include the rendering recipe in each thumbnail and its browser cache key.
_GALLERY_THUMB_RECIPE = f"v3-{GALLERY_THUMB_SIZE}"
GALLERY_INDEX_TTL_SECONDS = int(os.environ.get("A1111_GALLERY_INDEX_TTL_SECONDS", "60"))
GALLERY_THUMB_WORKERS = int(os.environ.get("A1111_GALLERY_THUMB_WORKERS", "4"))
GALLERY_PREFETCH_THUMBS = int(os.environ.get("A1111_GALLERY_PREFETCH_THUMBS", "80"))
GALLERY_INDEX_PROGRESS_BATCH = int(os.environ.get("A1111_GALLERY_INDEX_PROGRESS_BATCH", "64"))
GALLERY_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
GALLERY_PERMISSIONS_REPAIR_CMD = os.environ.get("A1111_GALLERY_PERMISSIONS_REPAIR_CMD", "/usr/bin/sudo -n /usr/local/sbin/a1111-gallery-perms-fix")
GALLERY_PERMISSIONS_REPAIR_COOLDOWN_SECONDS = float(os.environ.get("A1111_GALLERY_PERMISSIONS_REPAIR_COOLDOWN_SECONDS", "10"))
_GALLERY_INDEX: dict[str, Any] = {"loaded_at": 0.0, "failed_at": 0.0, "root": None, "items": [], "complete": False}
_GALLERY_INDEX_REFRESHING = False
_GALLERY_SORT_CACHE: dict[str, dict[str, Any]] = {}
_GALLERY_LOCK = threading.Lock()
_GALLERY_REPAIR_LOCK = threading.Lock()
_GALLERY_REPAIR_STATE: dict[str, float] = {"started_at": 0.0, "completed_at": 0.0}
_GALLERY_THUMB_EXECUTOR = ThreadPoolExecutor(max_workers=max(1, GALLERY_THUMB_WORKERS))
# Striped per-thumbnail locks: bounded memory, and two requests for one thumbnail share a stripe.
_GALLERY_THUMB_LOCKS = tuple(threading.Lock() for _ in range(64))
# image id -> versioned thumbnail URL already prefetched (skips NFS stats on the request path).
_GALLERY_THUMB_FRESH: dict[str, str] = {}
GALLERY_SORTS = ("newest", "oldest", "name", "folder")
_GALLERY_THUMB_PREFETCH_LOCK = threading.Lock()
_GALLERY_THUMB_PREFETCH_INFLIGHT: set[str] = set()

BOORU_TAG_DB_FILE = STATE_DIR / "booru_tags.sqlite3"
BOORU_TAG_SOURCE_INDEX_URL = os.environ.get("A1111_BOORU_TAG_SOURCE_INDEX_URL", "https://api.github.com/repos/DraconicDragon/dbr-e621-lists-archive/contents/tag-lists/danbooru")
BOORU_TAG_SOURCE_RAW_BASE = os.environ.get("A1111_BOORU_TAG_SOURCE_RAW_BASE", "https://raw.githubusercontent.com/DraconicDragon/dbr-e621-lists-archive/main/tag-lists/danbooru")
BOORU_TAG_FETCH_TIMEOUT_SECONDS = int(os.environ.get("A1111_BOORU_TAG_FETCH_TIMEOUT_SECONDS", "45"))
BOORU_TAG_FILE_RE = re.compile(r"^danbooru_(\d{4}-\d{2}-\d{2})_pt(\d+)-ia-dd\.csv$")
_BOORU_TAG_UPDATE_LOCK = threading.Lock()
# Lowest score of a suggestion that shares no whole word with the tag it would replace.
BOORU_SUGGESTION_TYPO_FLOOR = 0.55
BOORU_SUGGESTION_CLOSE_MATCH = 0.70
BOORU_SUGGESTION_STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "from", "by", "and", "or"}
BOORU_SEED_ALLOWED_CATEGORIES = {0, 5}  # Danbooru general + meta. Artist/copyright/character stay out of broad prompt seeding.
SDXL_ILLUSTRIOUS_POSITIVE_SEED_TAGS = [
    # Illustrious / WAI-Illustrious / common SDXL anime quality tags. No Pony score/source tags.
    "masterpiece", "best quality", "amazing quality", "great quality", "high quality", "good quality", "perfect quality",
    "very aesthetic", "aesthetic", "beautiful color", "vivid color", "rich color", "clean lineart", "clean lines",
    "absurdres", "highres", "high resolution", "ultra high resolution", "ultra-detailed", "hyper-detailed",
    "highly detailed", "finely detailed", "extremely detailed", "intricate details", "detailed", "detailed background",
    "extremely detailed background", "detailed foreground", "extremely detailed foreground", "sharp focus", "crisp details",
    "clear composition", "professional lighting", "cinematic lighting", "ambient occlusion", "raytracing", "newest",
    # NAI/anime quality/control conventions that transfer well to Illustrious-like anime models. Rating tags are intentionally excluded from seeding.
    "no text", "textless", "official art", "key visual", "concept art", "production art",
]
SDXL_ILLUSTRIOUS_MEDIUM_SEED_TAGS = [
    "painting", "watercolor", "oil painting", "acrylic painting", "colored pencil", "graphite", "marker",
    "pen drawing", "ink drawing", "pastel", "digital painting", "clip studio paint", "painttool sai",
    "procreate", "krita", "photoshop", "gimp", "mixed media", "traditional media", "vector art", "vector trace",
]
SDXL_ILLUSTRIOUS_TECH_QUALITY_SEED_TAGS = [
    "antialiased", "anti-aliased", "pbr", "physically based rendering", "depth of field", "shallow depth of field",
    "bokeh", "cinematic lighting", "dramatic lighting", "rim lighting", "backlighting", "soft lighting",
    "volumetric lighting", "god rays", "global illumination", "indirect lighting", "ambient occlusion",
    "raytracing", "path tracing", "screen space reflections", "subsurface scattering", "specular highlights",
    "glossy highlights", "caustics", "bloom", "lens flare", "film grain", "tone mapping", "color grading",
    "high dynamic range", "hdr", "sharp focus", "crisp details", "fine details", "micro details", "high contrast",
    "balanced contrast", "natural colors", "vivid colors", "rich colors", "smooth shading", "soft shadows",
    "contact shadows", "detailed shadows", "beautiful lighting", "professional lighting", "studio lighting",
    "cinematic composition", "dynamic composition", "perfect composition", "rule of thirds", "atmospheric perspective",
    "photorealistic rendering", "stylized rendering",
]
SDXL_ILLUSTRIOUS_SEED_TAG_REWRITES = {
    "hard-translated_(non-english)": "hard-translated",
}
SDXL_ILLUSTRIOUS_NEGATIVE_SEED_TAGS = [
    "lowres", "low resolution", "bad quality", "worst quality", "low quality", "normal quality", "worst detail",
    "bad detail", "very displeasing", "displeasing", "ugly", "bad", "bad anatomy", "bad hands", "bad feet",
    "bad proportions", "bad perspective", "bad reflection", "artistic error", "anatomical error", "deformed",
    "malformed", "mutated", "mutation", "disfigured", "long body", "long neck", "extra digits", "fewer digits",
    "extra fingers", "missing fingers", "bad fingers", "fused fingers", "extra limbs", "missing limbs", "extra arms",
    "missing arms", "extra legs", "missing legs", "multiple views", "cropped", "unfinished", "oldest", "old", "early",
    "jpeg artifacts", "scan artifacts", "artifact", "artifacts", "chromatic aberration", "blurry", "blur", "out of focus",
    "motion blur", "text", "error", "signature", "watermark", "username", "artist name", "request", "logo", "speech bubble",
    "thought bubble", "scan", "censor", "censored", "mosaic censoring", "bar censor", "sketch", "monochrome",
    "greyscale", "grayscale", "simple background", "transparent background",
]
BOORU_SEED_POSITIVE_TAG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("resolution", re.compile(r"^(?:highres|absurdres|incredibly_absurdres)$", re.IGNORECASE)),
    ("clean_source", re.compile(r"^(?:textless_version|detexted|cleaned|noise_reduction)$", re.IGNORECASE)),
    ("anti_censor", re.compile(r"^(?:uncensored|decensored)$", re.IGNORECASE)),
    ("quality_general", re.compile(r"^(?:quality|clean|absurdly_detailed_composition)$", re.IGNORECASE)),
    ("curated_source", re.compile(r"^(?:official_art|game_cg|promotional_art|official_wallpaper|novel_illustration|concept_art|key_visual|production_art|artbook|contest_winner)$", re.IGNORECASE)),
]
BOORU_SEED_QUALITY_ADJACENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("official_curated", re.compile(r"^(?:gift_art|guest_art|fan_art|commission|skeb_commission|pixiv_commission|mihuashi_commission|vgen_commission|ych_commission|self-upload|commissioner_upload)$", re.IGNORECASE)),
    ("finish_format", re.compile(r"^(?:mixed_media|traditional_media|vector_trace)$", re.IGNORECASE)),
    ("format_quality", re.compile(r"^(?:tall_image|wide_image|alpha_transparency|transparent_background|colorized|upscaled|stitched|redrawn|screenshot_redraw|comic_panel_redraw|album_cover_redraw|source_larger|psd_available|pdf_available|making-of_available|making-of|multi-source_commentary|archived_source)$", re.IGNORECASE)),
]
BOORU_SEED_NEGATIVE_TAG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("low_resolution", re.compile(r"^(?:lowres|resolution_mismatch|source_smaller|has_downscaled_revision)$", re.IGNORECASE)),
    ("compression_artifacts", re.compile(r"^(?:jpeg_artifacts|scan_artifacts|gif_artifacts|ringing_artifacts|vhs_artifacts|adversarial_noise|has_artifacted_revision|has_adversarial_noise_revision|intentional_jpeg_artifacts)$", re.IGNORECASE)),
    ("blur_focus", re.compile(r"^(?:blurry|motion_blur|blur_censor|blurry_edges|blurry_text|blurry_eyes|out_of_focus)$", re.IGNORECASE)),
    ("watermark_signature", re.compile(r"(?:^|_)(?:watermark|signature|username|logo)$|^(?:watermark|signature|username|logo)$", re.IGNORECASE)),
    ("text_translation", re.compile(r"(?:^|_)text$|^(?:english|chinese|japanese|korean|russian|spanish|french|german|thai|italian|latin|greek|arabic|vietnamese|portuguese|ukrainian|finnish|indonesian|traditional_chinese|simplified_chinese|mixed-language|romaji|engrish|bilingual|multilingual)_text$|^(?:translation_request|check_translation|partially_translated|hard-translated|hard-translated_\(non-english\)|translated|text_focus|wall_of_text|text-only_page|mirrored_text|foreground_text|background_text|censored_text|speech_bubble|thought_bubble|sound_effects)$", re.IGNORECASE)),
    ("censoring", re.compile(r"censor|censored|censoring|removable_censorship", re.IGNORECASE)),
    ("bad_rendering", re.compile(r"^(?:bad_anatomy|bad_hands|bad_feet|bad_proportions|bad_perspective|bad_leg|bad_arm|bad_neck|bad_face|bad_reflection|bad_multiple_views|bad_vehicle_anatomy|bad_gun_anatomy|deformed|malformed|artistic_error)$", re.IGNORECASE)),
    ("limb_digit_errors", re.compile(r"^(?:extra_arms|extra_hands|extra_legs|extra_digits|extra_faces|extra_mouth|missing_finger|missing_eye|too_many_hands|too_many_arms|too_many_eyes|too_many_watermarks)$", re.IGNORECASE)),
]

PROMPT_CORPUS_EXTRA_TAG_GROUPS: dict[str, list[str]] = {
    "Illustrious/SDXL quality": SDXL_ILLUSTRIOUS_POSITIVE_SEED_TAGS + SDXL_ILLUSTRIOUS_MEDIUM_SEED_TAGS + SDXL_ILLUSTRIOUS_TECH_QUALITY_SEED_TAGS + SDXL_ILLUSTRIOUS_NEGATIVE_SEED_TAGS,
    "NAI/anime quality": [
        "masterpiece", "best quality", "amazing quality", "great quality", "normal quality", "bad quality", "worst quality",
        "very aesthetic", "aesthetic", "displeasing", "very displeasing", "no text",
    ],
    "Quality-adjacent curated": [
        "official art", "official wallpaper", "promotional art", "production art", "concept art", "key visual",
        "novel illustration", "artbook", "contest winner", "commission", "skeb commission", "pixiv commission", "game cg",
        "textless version", "detexted", "cleaned", "noise reduction",
    ],
}


@functools.cache
def _prompt_corpus_table() -> dict[str, tuple[str, str]]:
    table: dict[str, tuple[str, str]] = {}
    for group, tags in PROMPT_CORPUS_EXTRA_TAG_GROUPS.items():
        for tag in tags:
            lookup = booru_normalize_lookup(tag)
            if lookup:
                table.setdefault(lookup, (group, tag))
    return table


def prompt_corpus_lookup(lookup: str | None) -> dict[str, Any] | None:
    """Curated quality/NAI tags that are valid prompt vocabulary even when absent from Danbooru."""
    match = _prompt_corpus_table().get(lookup or "")
    if match is None:
        return None
    group, tag = match
    return {"status": "corpus", "recognized": True, "canonical_name": tag, "matched_name": tag, "corpus": group}


MAX_REQUEST_BYTES = 256 * 1024 * 1024


class ControllerRequest(Request):
    # Werkzeug's own limit per text field (500 kB) rejects the brush mask of a large image, a PNG data URL.
    max_form_memory_size = MAX_REQUEST_BYTES


app = Flask(__name__)
app.request_class = ControllerRequest
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES


class ApiError(Exception):
    """An expected request failure, rendered as ``{ok: false, error, detail?, ...extra}`` with ``status``."""

    def __init__(self, status: int, error: str, detail: str | None = None, **extra: Any):
        super().__init__(error if not detail else f"{error}: {detail}")
        self.status = status
        self.error = error
        self.detail = detail
        self.extra = extra


def json_object_body() -> dict[str, Any]:
    """An omitted body uses route defaults. Supplied data must be a JSON object."""
    if not request.get_data():
        return {}
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError(400, "Expected a JSON object")
    return body


@app.errorhandler(ApiError)
def handle_api_error(exc: ApiError):
    body: dict[str, Any] = {"ok": False, "error": exc.error, **exc.extra}
    if exc.detail:
        body["detail"] = exc.detail
    return jsonify(body), exc.status


@app.errorhandler(Exception)
def handle_unexpected_error(exc: Exception):
    """Keep /api/* failures machine-readable: the UI parses {ok: false, error} JSON."""
    is_api = request.path.startswith("/api/")
    if isinstance(exc, HTTPException):
        if not is_api:
            return exc
        return jsonify({"ok": False, "error": exc.description or exc.name}), exc.code or 500
    app.logger.exception("Unhandled error on %s %s", request.method, request.path)
    if not is_api:
        return "Internal Server Error", 500
    status = 502 if isinstance(exc, requests.RequestException) else 500
    return jsonify({"ok": False, "error": str(exc) or type(exc).__name__}), status


# While a long job holds _A1111_RUNTIME_LOCK, interactive serialized routes answer 409 instead of blocking.
_LONG_RUNTIME_JOB: dict[str, str | None] = {"label": None}


@contextlib.contextmanager
def long_runtime_job(label: str, *, detail: Any = None):
    """Hold the A1111 runtime lock for a long-running job, advertising label to waiting routes and the status card."""
    with _A1111_RUNTIME_LOCK, controller_activity("long_job", label, detail=detail):
        previous = _LONG_RUNTIME_JOB["label"]
        _LONG_RUNTIME_JOB["label"] = label
        try:
            yield
        finally:
            _LONG_RUNTIME_JOB["label"] = previous


def serialized_a1111_runtime(func):
    """Serialize a route with all other work that drives or mutates the A1111 runtime.

    Routes normally wait their turn. During a long-running job they return its label and a 409 response.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Poll so a request that queued behind short work still notices a long job
        # (such as training or conversion) that wins the lock first.
        while not _A1111_RUNTIME_LOCK.acquire(timeout=0.25):
            label = _LONG_RUNTIME_JOB["label"]
            if label:
                return jsonify({"ok": False, "error": f"Busy: {label} is running. Abort it or wait for it to finish.", "busy": label}), 409
        try:
            return func(*args, **kwargs)
        finally:
            _A1111_RUNTIME_LOCK.release()

    return wrapper


# Identity of this controller process. Job-state files record it while a job is
# active so a later process can tell that the job died with its owner.
_CONTROLLER_BOOT_ID = f"{os.getpid()}-{time.time_ns()}"


@contextlib.contextmanager
def _atomic_replace(path: Path):
    """Yield a temporary path beside ``path``: it replaces ``path`` when the block succeeds and is removed otherwise."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        yield tmp
        tmp.replace(path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as exc:  # the block's own failure is the one to report
            app.logger.warning("Could not remove the temporary file %s: %s", tmp, exc)
        raise


def _atomic_write_json(path: Path, data: Any, *, compact: bool = False) -> None:
    """Durably replace ``path`` with ``data`` as JSON (temp file, fsync, rename, fsync dir)."""
    with _atomic_replace(path) as tmp, tmp.open("w", encoding="utf-8") as handle:
        if compact:
            json.dump(data, handle, separators=(",", ":"))
        else:
            json.dump(data, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _quarantine_corrupt_file(path: Path, exc: Exception) -> None:
    target = path.with_name(f"{path.name}.corrupt-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}")
    try:
        path.replace(target)
    except FileNotFoundError:
        return
    app.logger.error("Moved unreadable %s aside to %s: %s", path, target, exc)


def _load_json_file(path: Path, default: Callable[[], Any], *, expected_type: type = dict) -> Any:
    """Read a controller JSON file.

    A missing file yields ``default()``. An unparseable file (or one with the wrong
    top-level type) is moved aside to ``<name>.corrupt-<timestamp>`` so the next
    save cannot silently destroy it, and ``default()`` is returned. Other OS errors
    propagate.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default()
    except ValueError as exc:
        _quarantine_corrupt_file(path, exc)
        return default()
    if not isinstance(data, expected_type):
        _quarantine_corrupt_file(path, TypeError(f"top-level {type(data).__name__}, expected {expected_type.__name__}"))
        return default()
    return data


def _save_job_state(path: Path, state: dict[str, Any], *, history_limit: int | None = None) -> None:
    if state.get("active"):
        state = {**state, "owner": _CONTROLLER_BOOT_ID}
    history = state.get("history")
    if history_limit is not None and isinstance(history, list) and len(history) > history_limit:
        state = {**state, "history": history[-history_limit:]}
    _atomic_write_json(path, state)


def _load_job_state(path: Path, default: Callable[[], dict[str, Any]], *, interrupted_error: str = "Interrupted: the controller restarted while this job was running.") -> dict[str, Any]:
    """Load a background-job state file, retiring jobs whose owning process is gone.

    Job threads die with the controller process, so an ``active`` state written by
    another process can never finish; left alone it would block new jobs (409) and
    keep the UI polling forever.
    """
    state = _load_json_file(path, default)
    if state.get("active") and state.get("owner") != _CONTROLLER_BOOT_ID:
        state.update({
            "active": False,
            "queued": False,
            "error": state.get("error") or interrupted_error,
            "finished_at": state.get("finished_at") or time.time(),
        })
        _atomic_write_json(path, state)
    return state


def _start_background_job(lock: contextlib.AbstractContextManager, load: Callable[[], dict[str, Any]],
                          save: Callable[[dict[str, Any]], None], worker: threading.Thread, *,
                          busy: str, request_data: dict[str, Any], **fields: Any):
    """Publish and launch under the same per-job lock used by status reads and worker state updates."""
    with lock:
        previous = load()
        if previous.get("active"):
            raise ApiError(409, busy, state=previous)
        started = {"active": True, "started_at": time.time(), "finished_at": None, "error": None,
                   "request": request_data, "result": None, **fields}
        if "history" in fields and isinstance(previous.get("history"), list):
            started["history"] = previous["history"]
        save(started)
        try:
            worker.start()
        except (RuntimeError, OSError) as exc:
            # A worker that could not start cannot retire its own active state.
            try:
                save(previous)
            except OSError as rollback_exc:
                raise ApiError(500, "Background worker could not start and its prior state could not be restored",
                               f"{exc}; state restoration: {rollback_exc}") from exc
            raise ApiError(503, "Could not start the background worker", str(exc)) from exc
        return jsonify({"ok": True, "started": True, "state": load()})


def _default_state() -> dict[str, Any]:
    return {
        "parameters": {},
        "controller_settings": {"lora_fix_mode": "fixed"},
        "last_generation": None,
    }


def load_state() -> dict[str, Any]:
    with _STATE_LOCK:
        return _load_json_file(STATE_FILE, _default_state)


LORA_FIX_MODES = ("fixed", "originals")


def normalize_lora_fix_mode(value: Any) -> str | None:
    mode = str(value or "").strip().lower()
    return mode if mode in LORA_FIX_MODES else None


def controller_settings(state: dict[str, Any] | None = None) -> dict[str, Any]:
    state = state if isinstance(state, dict) else load_state()
    raw = state.get("controller_settings") if isinstance(state.get("controller_settings"), dict) else {}
    return {"lora_fix_mode": normalize_lora_fix_mode(raw.get("lora_fix_mode")) or "fixed"}


def persist_lora_fix_mode(mode: str) -> dict[str, Any]:
    with locked_state() as state:
        settings = state.get("controller_settings")
        if not isinstance(settings, dict):
            settings = state["controller_settings"] = {}
        settings["lora_fix_mode"] = mode
    return controller_settings(state)


def save_state(state: dict[str, Any]) -> None:
    with _STATE_LOCK:
        _atomic_write_json(STATE_FILE, state)


@contextlib.contextmanager
def locked_state():
    """Read-modify-write controller_state.json atomically with respect to other writers.

    Yields the freshly loaded state; it is saved when the block exits normally and
    discarded if the block raises. Keep the block short (no A1111 calls inside).
    """
    with _STATE_LOCK:
        state = load_state()
        yield state
        save_state(state)


def controller_activity_payload() -> dict[str, Any]:
    with _CONTROLLER_ACTIVITY_LOCK:
        if _CONTROLLER_ACTIVITY_STACK:
            current = dict(_CONTROLLER_ACTIVITY_STACK[-1])
            current.pop("token", None)
            return {"ok": True, **current}
    return {
        "ok": True,
        "active": False,
        "phase": None,
        "label": None,
        "detail": None,
        "progress": None,
        "current": None,
        "total": None,
        "started_at": None,
        "updated_at": None,
        "source": "controller",
    }


@contextlib.contextmanager
def controller_activity(phase: str, label: str, *, detail: Any = None):
    global _CONTROLLER_ACTIVITY_TOKEN
    now = time.time()
    with _CONTROLLER_ACTIVITY_LOCK:
        _CONTROLLER_ACTIVITY_TOKEN += 1
        token = _CONTROLLER_ACTIVITY_TOKEN
        _CONTROLLER_ACTIVITY_STACK.append({
            "token": token,
            "active": True,
            "phase": phase,
            "label": label,
            "detail": None if detail in (None, "") else str(detail),
            "progress": None,
            "current": None,
            "total": None,
            "started_at": now,
            "updated_at": now,
            "source": "controller",
        })
    try:
        yield
    finally:
        with _CONTROLLER_ACTIVITY_LOCK:
            for idx in range(len(_CONTROLLER_ACTIVITY_STACK) - 1, -1, -1):
                if _CONTROLLER_ACTIVITY_STACK[idx].get("token") == token:
                    _CONTROLLER_ACTIVITY_STACK.pop(idx)
                    break


def current_activity_status(a1111_backend: dict[str, Any]) -> dict[str, Any]:
    # A1111-side phases are more precise once the request has entered the
    # backend (LoRA load/prep, quantization, checkpoint work, native sampling).
    # Controller phases fill the gaps before/after A1111 is active.
    if a1111_backend.get("active"):
        backend = dict(a1111_backend)
        backend.setdefault("source", "a1111")
        return backend
    return controller_activity_payload()


# Shared pool for independent read-only A1111 fetches. Fetchers must not call
# _parallel_fetch themselves (nested submission could exhaust the pool).
_FETCH_EXECUTOR = ThreadPoolExecutor(max_workers=16, thread_name_prefix="a1111-fetch")
# Dedicated so progress polls never queue behind slow listing fetches.
_PROGRESS_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="a1111-progress")


def _parallel_fetch(fetchers: dict[str, tuple[Callable[[], Any], Any]]) -> tuple[dict[str, Any], dict[str, str]]:
    """Run independent fetchers concurrently.

    ``fetchers`` maps key -> (fetcher, default). A failing fetcher contributes its
    typed default to the results and its message to the returned errors map.
    """
    futures = {key: _FETCH_EXECUTOR.submit(fetcher) for key, (fetcher, _default) in fetchers.items()}
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for key, future in futures.items():
        try:
            results[key] = future.result()
        except Exception as exc:
            results[key] = fetchers[key][1]
            errors[key] = str(exc) or type(exc).__name__
    return results, errors


def lora_signature(loras: Any) -> str:
    normalized = normalize_loras(loras)
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def parse_a1111_info(info: Any) -> dict[str, Any]:
    if isinstance(info, dict):
        return info
    if not isinstance(info, str) or not info.strip():
        return {}
    try:
        parsed = json.loads(info)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


_BOORU_SCHEMA_LOCK = threading.Lock()
_BOORU_SCHEMA_READY: dict[str, Path | None] = {"path": None}


def ensure_booru_tag_db_schema() -> None:
    with _BOORU_SCHEMA_LOCK:
        if _BOORU_SCHEMA_READY["path"] == BOORU_TAG_DB_FILE:
            return
        with sqlite3.connect(BOORU_TAG_DB_FILE) as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tags (
                    name TEXT PRIMARY KEY,
                    lookup TEXT NOT NULL UNIQUE,
                    compact_lookup TEXT,
                    category INTEGER,
                    post_count INTEGER
                );
                CREATE TABLE IF NOT EXISTS aliases (
                    alias_name TEXT PRIMARY KEY,
                    lookup TEXT NOT NULL UNIQUE,
                    compact_lookup TEXT,
                    canonical_name TEXT NOT NULL,
                    FOREIGN KEY (canonical_name) REFERENCES tags(name)
                );
                DROP INDEX IF EXISTS idx_tags_lookup;
                DROP INDEX IF EXISTS idx_aliases_lookup;
                CREATE INDEX IF NOT EXISTS idx_aliases_canonical_name ON aliases(canonical_name);
                """
            )
            # Schema v1 databases lacked compact_lookup; they are re-imported by
            # ensure_booru_tag_db_ready, which needs the column to exist.
            for table in ("tags", "aliases"):
                if "compact_lookup" not in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN compact_lookup TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tags_compact_lookup ON tags(compact_lookup)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_aliases_compact_lookup ON aliases(compact_lookup)")
            conn.commit()
            # Trigram indexes for substring suggestion probes (external content: rebuilt by every import). Created
            # and filled in one explicit transaction: sqlite3 would autocommit the CREATE, and an interrupted
            # rebuild would then leave an empty index that is never rebuilt.
            existing = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            missing = [table for table in ("tags", "aliases") if f"{table}_trigram" not in existing]
            if missing:
                conn.execute("BEGIN IMMEDIATE")
                for table in missing:
                    conn.execute(f"CREATE VIRTUAL TABLE {table}_trigram USING fts5(lookup, content='{table}', content_rowid='rowid', tokenize='trigram')")
                    conn.execute(f"INSERT INTO {table}_trigram({table}_trigram) VALUES ('rebuild')")
                conn.commit()
        _BOORU_SCHEMA_READY["path"] = BOORU_TAG_DB_FILE


def booru_compact_lookup(value: str | None) -> str | None:
    text = booru_normalize_lookup(value)
    if not text:
        return None
    return re.sub(r"[^a-z0-9]+", "", text) or None


def booru_lookup_tokens(value: str | None) -> list[str]:
    lookup = booru_normalize_lookup(value)
    if not lookup:
        return []
    return [token for token in re.split(r"[_-]+", lookup) if token]


def booru_meaningful_tokens(value: str | None) -> list[str]:
    return [token for token in booru_lookup_tokens(value) if len(token) > 1 and token not in BOORU_SUGGESTION_STOPWORDS]


def booru_token_key(token: str) -> str:
    token = str(token or "").strip().lower()
    if len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    return token


def booru_normalize_lookup(value: str | None) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    text = re.sub(r"[‐‑‒–—―]", "-", text)
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or None


def _wrapped_by(text: str, opener: str, closer: str) -> bool:
    if not (text.startswith(opener) and text.endswith(closer)):
        return False
    depth = 0
    escaped = False
    for index, ch in enumerate(text):
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return index == len(text) - 1
    return False


# A1111's group weight: a number after ":" right before a round group's ")". Elsewhere (":3", "reverse:1999") it is text.
_PROMPT_GROUP_WEIGHT_RE = re.compile(r":\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*$")


def normalize_prompt_chunk_for_booru(raw: str | None) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if re.fullmatch(r"<[^>]+>", text):
        return None
    if text.upper() in {"AND", "OR", "BREAK"}:
        return None
    changed = True
    while changed and text:
        changed = False
        for opener, closer in (("(", ")"), ("[", "]"), ("{", "}")):
            if _wrapped_by(text, opener, closer):
                text = text[1:-1].strip()
                if opener == "(":
                    text = _PROMPT_GROUP_WEIGHT_RE.sub("", text).strip()
                changed = True
    text = re.sub(r"\\([()\[\]{}])", r"\1", text)
    if not text or re.fullmatch(r"<[^>]+>", text):
        return None
    if text.upper() in {"AND", "OR", "BREAK"}:
        return None
    return booru_normalize_lookup(text)


def fetch_latest_booru_tag_source() -> dict[str, Any]:
    response = requests.get(BOORU_TAG_SOURCE_INDEX_URL, timeout=BOORU_TAG_FETCH_TIMEOUT_SECONDS, headers={"User-Agent": "a1111-controller"})
    response.raise_for_status()
    items = response.json()
    candidates: list[dict[str, Any]] = []
    for item in items if isinstance(items, list) else []:
        name = str(item.get("name") or "")
        match = BOORU_TAG_FILE_RE.match(name)
        if not match:
            continue
        candidates.append({
            "name": name,
            "date": match.group(1),
            "threshold": int(match.group(2)),
            "download_url": item.get("download_url") or f"{BOORU_TAG_SOURCE_RAW_BASE.rstrip('/')}/{name}",
            "html_url": item.get("html_url"),
        })
    if not candidates:
        raise RuntimeError("No compatible Danbooru tag CSV found in the configured source index")
    candidates.sort(key=lambda item: (item["date"], -int(item["threshold"])))
    return candidates[-1]


def import_booru_tag_csv(csv_text: str, source: dict[str, Any]) -> dict[str, Any]:
    ensure_booru_tag_db_schema()
    reader = csv.reader(StringIO(csv_text))
    tags: list[tuple[str, str, str, int, int]] = []
    aliases_map: dict[str, tuple[str, str, str]] = {}
    seen_tags: set[str] = set()
    for row in reader:
        if not row:
            continue
        name = str(row[0] or "").strip()
        if not name:
            continue
        lookup = booru_normalize_lookup(name)
        if not lookup or lookup in seen_tags:
            continue
        seen_tags.add(lookup)
        try:
            category = int(float(row[1])) if len(row) > 1 and row[1] not in (None, "") else 0
        except ValueError:
            category = 0
        try:
            post_count = int(float(row[2])) if len(row) > 2 and row[2] not in (None, "") else 0
        except ValueError:
            post_count = 0
        compact_lookup = booru_compact_lookup(lookup) or ""
        tags.append((name, lookup, compact_lookup, category, post_count))
        alias_blob = str(row[3] or "").strip() if len(row) > 3 else ""
        if not alias_blob:
            continue
        for alias in alias_blob.split(','):
            alias_name = alias.strip()
            alias_lookup = booru_normalize_lookup(alias_name)
            if not alias_lookup or alias_lookup == lookup or alias_lookup in aliases_map or alias_lookup in seen_tags:
                continue
            aliases_map[alias_lookup] = (alias_name, name, booru_compact_lookup(alias_lookup) or "")
    if not tags:
        raise ValueError("The tag CSV contains no usable tags")
    imported_at = time.time()
    with sqlite3.connect(BOORU_TAG_DB_FILE) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM tags")
        conn.execute("DELETE FROM aliases")
        conn.execute("DELETE FROM meta")
        conn.executemany("INSERT INTO tags(name, lookup, compact_lookup, category, post_count) VALUES (?, ?, ?, ?, ?)", tags)
        conn.executemany("INSERT INTO aliases(alias_name, lookup, compact_lookup, canonical_name) VALUES (?, ?, ?, ?)", [(alias_name, lookup, compact, canonical) for lookup, (alias_name, canonical, compact) in aliases_map.items()])
        for table in ("tags", "aliases"):
            conn.execute(f"INSERT INTO {table}_trigram({table}_trigram) VALUES ('rebuild')")
        meta = {
            "source_name": str(source.get("name") or ""),
            "source_url": str(source.get("download_url") or ""),
            "source_html_url": str(source.get("html_url") or ""),
            "source_date": str(source.get("date") or ""),
            "threshold": str(source.get("threshold") or ""),
            "imported_at": str(imported_at),
            "tag_count": str(len(tags)),
            "alias_count": str(len(aliases_map)),
            "schema_version": "2",
        }
        conn.executemany("INSERT INTO meta(key, value) VALUES (?, ?)", list(meta.items()))
        conn.commit()
    return booru_tag_db_status()


def booru_tag_db_status() -> dict[str, Any]:
    ensure_booru_tag_db_schema()
    status: dict[str, Any] = {
        "ready": False,
        "tag_count": 0,
        "alias_count": 0,
        "source_name": None,
        "source_url": None,
        "source_html_url": None,
        "source_date": None,
        "threshold": None,
        "imported_at": None,
        "schema_version": None,
    }
    with sqlite3.connect(BOORU_TAG_DB_FILE) as conn:
        meta = {row[0]: row[1] for row in conn.execute("SELECT key, value FROM meta")}
        status.update({
            "source_name": meta.get("source_name"),
            "source_url": meta.get("source_url"),
            "source_html_url": meta.get("source_html_url"),
            "source_date": meta.get("source_date"),
            "threshold": int(meta["threshold"]) if meta.get("threshold") not in (None, "") else None,
            "imported_at": float(meta["imported_at"]) if meta.get("imported_at") not in (None, "") else None,
            "tag_count": int(meta["tag_count"]) if meta.get("tag_count") not in (None, "") else conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0],
            "alias_count": int(meta["alias_count"]) if meta.get("alias_count") not in (None, "") else conn.execute("SELECT COUNT(*) FROM aliases").fetchone()[0],
            "schema_version": int(meta["schema_version"]) if meta.get("schema_version") not in (None, "") else 1,
        })
    status["ready"] = bool(status["tag_count"])
    return status


BOORU_TAG_REFRESH_RETRY_SECONDS = float(os.environ.get("A1111_BOORU_TAG_REFRESH_RETRY_SECONDS", "600"))
_BOORU_TAG_REFRESH_FAILURE: dict[str, Any] = {"at": 0.0, "error": None}


def _booru_tag_db_current(status: dict[str, Any]) -> bool:
    return bool(status.get("ready")) and int(status.get("schema_version") or 1) >= 2


def ensure_booru_tag_db_ready() -> dict[str, Any]:
    """The tag DB status, downloading/importing it first when missing or outdated (schema v1).

    A failed download is retried only after BOORU_TAG_REFRESH_RETRY_SECONDS; until
    then the status carries the failure in ``error``.
    """
    status = booru_tag_db_status()
    if _booru_tag_db_current(status):
        return status
    try:
        return import_latest_booru_tag_db()
    except (requests.RequestException, RuntimeError, ValueError, csv.Error, sqlite3.Error) as exc:
        return {**status, "error": str(exc)}


def import_latest_booru_tag_db() -> dict[str, Any]:
    """Download and import the tag DB unless it is current; the result is decided under the update lock, so
    callers queued behind an import (or a failure inside the retry window) never repeat the download."""
    with _BOORU_TAG_UPDATE_LOCK:
        current = booru_tag_db_status()
        if _booru_tag_db_current(current):
            return current  # imported while this caller waited
        if time.time() - _BOORU_TAG_REFRESH_FAILURE["at"] < BOORU_TAG_REFRESH_RETRY_SECONDS:
            raise RuntimeError(_BOORU_TAG_REFRESH_FAILURE["error"])
        try:
            latest = fetch_latest_booru_tag_source()
            response = requests.get(latest["download_url"], timeout=BOORU_TAG_FETCH_TIMEOUT_SECONDS, headers={"User-Agent": "a1111-controller"})
            response.raise_for_status()
            status = import_booru_tag_csv(response.text, latest)
        except (requests.RequestException, RuntimeError, ValueError, csv.Error, sqlite3.Error) as exc:
            _BOORU_TAG_REFRESH_FAILURE.update({"at": time.time(), "error": str(exc) or type(exc).__name__})
            raise
        _BOORU_TAG_REFRESH_FAILURE.update({"at": 0.0, "error": None})
        return status


def _best_ratio(pairs: list[tuple[str, str]]) -> float:
    """max(SequenceMatcher ratio) over distinct pairs; a pair whose cheap upper bounds can't beat the best is skipped."""
    best = 0.0
    for a, b in dict.fromkeys(pairs):
        matcher = difflib.SequenceMatcher(None, a, b)
        if matcher.real_quick_ratio() > best and matcher.quick_ratio() > best:
            best = max(best, matcher.ratio())
    return best


def booru_suggestion_score(lookup: str, compact_lookup: str, meaningful_tokens: list[str], candidate: dict[str, Any]) -> float:
    canonical_lookup = candidate.get("canonical_lookup") or candidate.get("canonical_name") or ""
    matched_lookup = candidate.get("matched_lookup") or canonical_lookup
    canonical_compact = candidate.get("canonical_compact") or booru_compact_lookup(canonical_lookup) or ""
    matched_compact = candidate.get("matched_compact") or booru_compact_lookup(matched_lookup) or canonical_compact
    pairs = [(lookup, canonical_lookup), (lookup, matched_lookup)]
    if compact_lookup:
        pairs += [(compact_lookup, compact) for compact in (canonical_compact, matched_compact) if compact]
    seq_score = _best_ratio(pairs)
    canonical_tokens_ordered = [booru_token_key(token) for token in (booru_meaningful_tokens(canonical_lookup) or booru_lookup_tokens(canonical_lookup)) if booru_token_key(token)]
    candidate_tokens = set(canonical_tokens_ordered)
    token_set = {booru_token_key(token) for token in meaningful_tokens if booru_token_key(token)}
    overlap = (len(token_set & candidate_tokens) / max(1, len(token_set | candidate_tokens))) if token_set or candidate_tokens else 0.0
    prefix_bonus = 0.0
    if compact_lookup and canonical_compact and (canonical_compact.startswith(compact_lookup[: min(6, len(compact_lookup))]) or compact_lookup.startswith(canonical_compact[: min(6, len(canonical_compact))])):
        prefix_bonus += 0.10
    first_probe = booru_token_key(meaningful_tokens[0] if meaningful_tokens else "")
    if token_set and canonical_tokens_ordered and canonical_tokens_ordered[0] == first_probe:
        prefix_bonus += 0.06
    alias_bonus = 0.04 if candidate.get("matched_kind") == "alias" else 0.0
    popularity = min(0.22, math.log10((candidate.get("post_count") or 0) + 10) / 40.0)
    mismatch_penalty = 0.06 if candidate.get("matched_kind") == "alias" and overlap < 0.34 and seq_score < 0.82 else 0.0
    score = (seq_score * 0.54) + (overlap * 0.28) + popularity + prefix_bonus + alias_bonus - mismatch_penalty
    return round(score, 6)


def _prefix_range(prefix: str) -> tuple[str, str]:
    """[low, high) bounds matching every string that starts with ``prefix`` under BINARY collation."""
    return prefix, prefix[:-1] + chr(ord(prefix[-1]) + 1)


def suggest_booru_replacements(conn: sqlite3.Connection, lookup: str, limit: int = 5) -> list[dict[str, Any]]:
    compact_lookup = booru_compact_lookup(lookup) or ""
    meaningful_tokens = booru_meaningful_tokens(lookup)
    probe_tokens = meaningful_tokens or booru_lookup_tokens(lookup)
    candidate_map: dict[str, dict[str, Any]] = {}

    def record_candidate(row: sqlite3.Row) -> None:
        canonical_name = row["canonical_name"]
        existing = candidate_map.get(canonical_name)
        item = {
            "canonical_name": canonical_name,
            "canonical_lookup": row["canonical_lookup"],
            "canonical_compact": row["canonical_compact"],
            "matched_name": row["matched_name"],
            "matched_lookup": row["matched_lookup"],
            "matched_compact": row["matched_compact"],
            "matched_kind": row["matched_kind"],
            "category": row["category"],
            "post_count": row["post_count"],
        }
        if existing is None or (item["matched_kind"] == "canonical" and existing.get("matched_kind") != "canonical"):
            candidate_map[canonical_name] = item

    canonical_sql = "SELECT name AS canonical_name, name AS matched_name, lookup AS canonical_lookup, compact_lookup AS canonical_compact, lookup AS matched_lookup, compact_lookup AS matched_compact, 'canonical' AS matched_kind, category, post_count FROM tags WHERE {} LIMIT ?"
    alias_sql = "SELECT t.name AS canonical_name, a.alias_name AS matched_name, t.lookup AS canonical_lookup, t.compact_lookup AS canonical_compact, a.lookup AS matched_lookup, a.compact_lookup AS matched_compact, 'alias' AS matched_kind, t.category AS category, t.post_count AS post_count FROM aliases a JOIN tags t ON t.name = a.canonical_name WHERE {} LIMIT ?"

    def collect(probes: list[tuple[str, str, tuple[Any, ...]]]) -> None:
        for canonical_where_sql, alias_where_sql, params in probes:
            for sql, where in ((canonical_sql, canonical_where_sql), (alias_sql, alias_where_sql)):
                for row in conn.execute(sql.format(where), params):
                    record_candidate(row)

    clauses: list[tuple[str, str, tuple[Any, ...]]] = []
    if compact_lookup:
        prefix = compact_lookup[: max(3, min(6, len(compact_lookup)))]
        clauses.append(("compact_lookup >= ? AND compact_lookup < ?", "a.compact_lookup >= ? AND a.compact_lookup < ?", (*_prefix_range(prefix), 60)))
    first_token = (probe_tokens[0] if probe_tokens else lookup.split('_', 1)[0])[: max(2, min(8, len(lookup)))]
    if first_token:
        clauses.append(("lookup >= ? AND lookup < ?", "a.lookup >= ? AND a.lookup < ?", (*_prefix_range(first_token), 50)))
    # Substring probes go through the trigram indexes (which need >= 3 characters); the four longest tokens
    # keep typo recall while bounding the candidates (and scoring cost) of long natural-language chunks.
    for token in sorted(dict.fromkeys(token for token in probe_tokens if len(token) >= 3), key=len, reverse=True)[:4]:
        clauses.append(("rowid IN (SELECT rowid FROM tags_trigram WHERE lookup LIKE ?)", "a.rowid IN (SELECT rowid FROM aliases_trigram WHERE lookup LIKE ?)", (f"%{token}%", 60)))
    probe_token_keys = {booru_token_key(token) for token in probe_tokens if booru_token_key(token)}

    def scored_candidates() -> list[dict[str, Any]]:
        scored = []
        for candidate in candidate_map.values():
            if "score" not in candidate:
                candidate["score"] = booru_suggestion_score(lookup, compact_lookup, probe_tokens, candidate)
                token_keys = {booru_token_key(token) for token in booru_lookup_tokens(candidate["canonical_lookup"])}
                candidate["floor"] = 0.40 if len(probe_token_keys) > 1 and probe_token_keys & token_keys else BOORU_SUGGESTION_TYPO_FLOOR
            if candidate["score"] >= candidate["floor"]:
                scored.append(candidate)
        return sorted(scored, key=lambda item: (item["score"], item.get("post_count") or 0, item["matched_kind"] == "canonical"), reverse=True)

    collect(clauses)
    scored = scored_candidates()
    # Those probes need an intact token or beginning, which a typo in a short tag destroys. The tags sharing the most
    # (and rarest) trigrams need neither, but cost several times as much: only without a close match, and not for long
    # chunks, which have intact tokens and many trigrams.
    if len(probe_tokens) <= 3 and len(lookup) >= 3 and (not scored or scored[0]["score"] < BOORU_SUGGESTION_CLOSE_MATCH):
        trigrams = dict.fromkeys(lookup[i:i + 3] for i in range(len(lookup) - 2))
        match = " OR ".join('"' + trigram.replace('"', '""') + '"' for trigram in trigrams)
        collect([("rowid IN (SELECT rowid FROM tags_trigram WHERE tags_trigram MATCH ? ORDER BY rank LIMIT 60)", "a.rowid IN (SELECT rowid FROM aliases_trigram WHERE aliases_trigram MATCH ? ORDER BY rank LIMIT 60)", (match, 60))])
        scored = scored_candidates()
    suggestions = []
    for item in scored[:limit]:
        suggestions.append({
            "canonical_name": item["canonical_name"],
            "matched_name": item["matched_name"],
            "matched_kind": item["matched_kind"],
            "category": item.get("category"),
            "post_count": item.get("post_count") or 0,
            "score": round(float(item["score"]), 3),
        })
    return suggestions


def lookup_booru_tags(raw_chunks: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    status = ensure_booru_tag_db_ready()
    if not status.get("ready"):
        raise RuntimeError(f"Booru tag database is not available yet: {status.get('error') or 'not imported'}")
    results: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    unique_lookups = []
    for raw in raw_chunks:
        cache_key = str(raw or "").strip()
        lookup = normalize_prompt_chunk_for_booru(raw)
        item = {
            "cache_key": cache_key,
            "raw": raw,
            "lookup": lookup,
            "status": "ignored" if not lookup else "pending",
            "recognized": False,
            "suggestions": [],
        }
        results.append(item)
        if lookup and lookup not in seen:
            seen[lookup] = item
            unique_lookups.append(lookup)
    canonical_rows: dict[str, sqlite3.Row] = {}
    alias_rows: dict[str, sqlite3.Row] = {}
    with sqlite3.connect(BOORU_TAG_DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        if unique_lookups:
            placeholders = ",".join("?" for _ in unique_lookups)
            for row in conn.execute(f"SELECT name, lookup, category, post_count FROM tags WHERE lookup IN ({placeholders})", unique_lookups):
                canonical_rows[row["lookup"]] = row
            for row in conn.execute(f"SELECT alias_name, lookup, canonical_name FROM aliases WHERE lookup IN ({placeholders})", unique_lookups):
                alias_rows[row["lookup"]] = row
        suggestions: dict[str, list[dict[str, Any]]] = {}
        for item in results:
            lookup = item.get("lookup")
            if not lookup:
                continue
            canonical = canonical_rows.get(lookup)
            alias = alias_rows.get(lookup)
            normalized_changed = lookup != booru_normalize_lookup(str(item.get("raw") or "").strip())
            corpus = None if canonical is not None else prompt_corpus_lookup(lookup)
            if canonical is not None:
                item.update({
                    "status": "canonical",
                    "recognized": True,
                    "canonical_name": canonical["name"],
                    "matched_name": canonical["name"],
                    "category": canonical["category"],
                    "post_count": canonical["post_count"],
                    "normalized_changed": normalized_changed,
                })
            elif corpus is not None:
                item.update({**corpus, "normalized_changed": normalized_changed})
            elif alias is not None:
                item.update({
                    "status": "alias",
                    "recognized": True,
                    "canonical_name": alias["canonical_name"],
                    "matched_name": alias["alias_name"],
                    "normalized_changed": True,
                })
            else:
                if lookup not in suggestions:  # chunks differing only in weight/brackets/case share a lookup
                    suggestions[lookup] = suggest_booru_replacements(conn, lookup, limit=5)
                item.update({
                    "status": "unknown",
                    "recognized": False,
                    "normalized_changed": True,
                    "suggestions": suggestions[lookup],
                })
    return results, status



def load_presets() -> dict[str, Any]:
    # Even a reader can move a corrupt file aside. Hold the writer lock until that move completes.
    with _PRESETS_LOCK:
        return _load_json_file(PRESETS_FILE, dict)


def save_presets(presets: dict[str, Any]) -> None:
    with _PRESETS_LOCK:
        _atomic_write_json(PRESETS_FILE, presets)


def preset_choices() -> list[dict[str, Any]]:
    presets = load_presets()
    return [
        {"name": name, "updated_at": (preset or {}).get("updated_at")}
        for name, preset in sorted(presets.items(), key=lambda item: item[0].lower())
    ]


def b64_of_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("utf-8")


def slugify_name(value: str) -> str:
    cleaned = ''.join(ch.lower() if ch.isalnum() else '-' for ch in value).strip('-')
    while '--' in cleaned:
        cleaned = cleaned.replace('--', '-')
    return cleaned or 'item'


def _param_int(params: dict[str, Any], key: str, default: int | None = None) -> int | None:
    value = params.get(key)
    if value in (None, ""):
        return default
    return int(float(value))


def _param_float(params: dict[str, Any], key: str, default: float) -> float:
    value = params.get(key)
    if value in (None, ""):
        return default
    return float(value)


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _coerce_int(value: Any, default: int, *, minimum: int | None = None, maximum: int | None = None) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    result = int(number) if math.isfinite(number) else default
    if minimum is not None:
        result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result


def _coerce_float(value: Any, default: float, *, minimum: float | None = None, maximum: float | None = None) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        result = default
    if not math.isfinite(result):
        result = default
    if minimum is not None:
        result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result


@dataclasses.dataclass(frozen=True)
class SettingField:
    """One persisted/form setting: its default and how untrusted values are coerced.

    The default's type selects the coercion (bool/int/float with optional range);
    text settings may restrict ``choices`` after an optional ``transform``;
    ``normalizer`` replaces all of that for settings with bespoke rules.
    """

    key: str
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    choices: frozenset[str] | None = None
    transform: Callable[[str], str] | None = None
    normalizer: Callable[[Any], Any] | None = None

    def coerce(self, value: Any) -> Any:
        if self.normalizer is not None:
            return self.normalizer(value)
        if isinstance(self.default, bool):
            return _coerce_bool(value, self.default)
        if isinstance(self.default, int):
            return _coerce_int(value, self.default, minimum=self.minimum, maximum=self.maximum)
        if isinstance(self.default, float):
            return _coerce_float(value, self.default, minimum=self.minimum, maximum=self.maximum)
        text = str(value or self.default).strip()
        if self.transform is not None:
            text = self.transform(text)
        return text if self.choices is None or text in self.choices else self.default


class SettingsGroup:
    """A family of settings persisted as one dict and posted as ``<form_prefix><key>`` form fields."""

    def __init__(self, form_prefix: str, fields: tuple[SettingField, ...], finalize: Callable[[dict[str, Any]], dict[str, Any]] | None = None):
        self.form_prefix = form_prefix
        self.fields = fields
        self.finalize = finalize

    def defaults(self) -> dict[str, Any]:
        return {field.key: field.default for field in self.fields}

    def normalize(self, settings: dict[str, Any] | None = None) -> dict[str, Any]:
        source = settings if isinstance(settings, dict) else {}
        result = {field.key: field.coerce(source[field.key]) if field.key in source else field.default for field in self.fields}
        return self.finalize(result) if self.finalize else result

    def parse_form(self, form: Any, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
        """Form fields override ``fallback`` (the persisted settings) field by field."""
        base = self.normalize(fallback)
        return self.normalize({field.key: form.get(f"{self.form_prefix}{field.key}", base[field.key]) for field in self.fields})


INCANTATIONS_SETTINGS = SettingsGroup("inc_", (
    SettingField("seg_active", False),
    SettingField("seg_blur_sigma", 11.0, 0.0, 11.0),
    SettingField("seg_start_step", 0, 0, 150),
    SettingField("seg_end_step", 150, 0, 150),
    SettingField("pag_active", False),
    SettingField("pag_scale", 0.0, 0.0, 20.0),
    SettingField("pag_start_step", 0, 0, 150),
    SettingField("pag_end_step", 150, 0, 150),
    SettingField("pag_sanf", False),
))
default_incantations_settings = INCANTATIONS_SETTINGS.defaults
normalize_incantations_settings = INCANTATIONS_SETTINGS.normalize
parse_incantations_form = INCANTATIONS_SETTINGS.parse_form


def incantations_script_args(settings: dict[str, Any]) -> list[Any]:
    inc = normalize_incantations_settings(settings)
    # Incantations GB10-local script order: SEG(4), PAG(9), CFGCombiner(0).
    # PAG still has internal CFG-scheduler slots; keep them disabled/defaulted.
    return [
        inc["seg_active"],
        inc["seg_blur_sigma"],
        inc["seg_start_step"],
        inc["seg_end_step"],
        inc["pag_active"],
        inc["pag_scale"],
        inc["pag_start_step"],
        inc["pag_end_step"],
        False,        # cfg_interval_enable
        "Constant",   # cfg_interval_schedule
        0.0,          # cfg_interval_low
        100.0,        # cfg_interval_high
        inc["pag_sanf"],
    ]


def apply_incantations_payload(payload: dict[str, Any], settings: dict[str, Any]) -> None:
    payload.setdefault("alwayson_scripts", {})["incantations"] = {"args": incantations_script_args(settings)}


DETAIL_DAEMON_SETTINGS = SettingsGroup("dd_", (
    SettingField("enabled", False),
    SettingField("mode", "both", choices=frozenset({"both", "cond", "uncond"}), transform=str.lower),
    SettingField("amount", 0.10, -1.0, 1.0),
    SettingField("start", 0.20, 0.0, 1.0),
    SettingField("end", 0.80, 0.0, 1.0),
    SettingField("bias", 0.50, 0.0, 1.0),
    SettingField("exponent", 1.00, 0.0, 10.0),
    SettingField("start_offset", 0.00, -1.0, 1.0),
    SettingField("end_offset", 0.00, -1.0, 1.0),
    SettingField("fade", 0.00, 0.0, 1.0),
    SettingField("smooth", True),
))
default_detail_daemon_settings = DETAIL_DAEMON_SETTINGS.defaults
normalize_detail_daemon_settings = DETAIL_DAEMON_SETTINGS.normalize
parse_detail_daemon_form = DETAIL_DAEMON_SETTINGS.parse_form
# Per-unit positional order after the unit's "active" and "hires" flags (sd-webui-detail-daemon). "hires" is always
# off: a hires-only unit skips every non-hires pass, and the controller never runs a hires pass.
DETAIL_DAEMON_UNIT_FIELDS = ("mode", "start", "end", "bias", "amount", "exponent", "start_offset", "end_offset", "fade", "smooth")


def detail_daemon_unit_count() -> int:
    """How many daemon units the extension's script takes (A1111 option detail_daemon_count, default 6)."""
    options = _RUNTIME_PERFORMANCE_CACHE.get("options") or {}
    return _coerce_int(options.get("detail_daemon_count"), 6, minimum=1, maximum=10)


def detail_daemon_script_args(settings: dict[str, Any]) -> list[Any]:
    dd = normalize_detail_daemon_settings(settings)
    idle = default_detail_daemon_settings()
    first = dd if dd["enabled"] else idle
    args = [dd["enabled"], dd["enabled"], False, *(first[key] for key in DETAIL_DAEMON_UNIT_FIELDS)]
    for _ in range(detail_daemon_unit_count() - 1):
        args.extend([False, False, *(idle[key] for key in DETAIL_DAEMON_UNIT_FIELDS)])
    return args


def apply_detail_daemon_payload(payload: dict[str, Any], settings: dict[str, Any]) -> None:
    payload.setdefault("alwayson_scripts", {})["Detail Daemon"] = {"args": detail_daemon_script_args(settings)}


DYNTHRES_MODES = frozenset({"Constant", "Linear Down", "Cosine Down", "Half Cosine Down", "Linear Up", "Cosine Up", "Half Cosine Up", "Power Up", "Power Down", "Linear Repeating", "Cosine Repeating", "Sawtooth"})
DYNTHRES_SETTINGS = SettingsGroup("dt_", (
    SettingField("enabled", False),
    SettingField("mimic_scale", 7.0, 1.0, 30.0),
    SettingField("threshold_percentile", 100.0, 90.0, 100.0),
    SettingField("mimic_mode", "Constant", choices=DYNTHRES_MODES),
    SettingField("mimic_scale_min", 0.0, 0.0, 30.0),
    SettingField("cfg_mode", "Constant", choices=DYNTHRES_MODES),
    SettingField("cfg_scale_min", 0.0, 0.0, 30.0),
    SettingField("scheduler_value", 4.0, 0.0, 40.0),
    SettingField("separate_feature_channels", True),
    SettingField("scaling_startpoint", "MEAN", choices=frozenset({"ZERO", "MEAN"}), transform=str.upper),
    SettingField("variability_measure", "AD", choices=frozenset({"STD", "AD"}), transform=str.upper),
    SettingField("interpolate_phi", 1.0, 0.0, 1.0),
))
default_dynthres_settings = DYNTHRES_SETTINGS.defaults
normalize_dynthres_settings = DYNTHRES_SETTINGS.normalize
parse_dynthres_form = DYNTHRES_SETTINGS.parse_form


def dynthres_script_args(settings: dict[str, Any]) -> list[Any]:
    dt = normalize_dynthres_settings(settings)
    return [dt[field.key] for field in DYNTHRES_SETTINGS.fields]


def apply_dynthres_payload(payload: dict[str, Any], settings: dict[str, Any]) -> None:
    payload.setdefault("alwayson_scripts", {})["Dynamic Thresholding (CFG Scale Fix)"] = {"args": dynthres_script_args(settings)}


def _order_teacache_window(settings: dict[str, Any]) -> dict[str, Any]:
    if settings["end"] < settings["start"]:
        settings["start"], settings["end"] = settings["end"], settings["start"]
    return settings


TEACACHE_SETTINGS = SettingsGroup("teacache_", (
    SettingField("enabled", False),
    SettingField("threshold", 0.25, 0.0, 1.0),
    SettingField("max_consecutive", 4, 0, 150),
    SettingField("start", 0.35, 0.0, 1.0),
    SettingField("end", 0.90, 0.0, 1.0),
), finalize=_order_teacache_window)
default_teacache_settings = TEACACHE_SETTINGS.defaults
normalize_teacache_settings = TEACACHE_SETTINGS.normalize
parse_teacache_form = TEACACHE_SETTINGS.parse_form


def teacache_script_args(settings: dict[str, Any]) -> list[Any]:
    tc = normalize_teacache_settings(settings)
    return [tc[field.key] for field in TEACACHE_SETTINGS.fields]


def apply_teacache_payload(payload: dict[str, Any], settings: dict[str, Any]) -> None:
    payload.setdefault("alwayson_scripts", {})["teacache"] = {"args": teacache_script_args(settings)}


# "mxfp8_storage"/"mxfp8_*" name the quantization toggles for whichever backend is selected. Hires-pass-only A1111
# options (token_merging_ratio_hr, hypertile_enable_unet_secondpass) are not offered: the controller never runs one.
# Neither is hypertile_max_depth_vae: the VAE's only Hypertile layer is at depth 0, so every value behaves the same.
PERFORMANCE_SETTINGS = SettingsGroup("perf_", (
    SettingField("token_merging_ratio", 0.0, 0.0, 1.0),
    SettingField("token_merging_ratio_img2img", 0.0, 0.0, 1.0),
    SettingField("s_min_uncond", 0.0, 0.0, 50.0),
    SettingField("s_min_uncond_all", False),
    SettingField("hypertile_enable_unet", False),
    SettingField("hypertile_enable_vae", False),
    SettingField("hypertile_max_depth_unet", 3, 0, 3),
    SettingField("hypertile_max_tile_unet", 256, 128, 2048),  # Hypertile tiles at least 128 px
    SettingField("hypertile_swap_size_unet", 3, 1, 64),
    SettingField("hypertile_max_tile_vae", 128, 128, 2048),
    SettingField("hypertile_swap_size_vae", 3, 1, 64),
    SettingField("cudnn_benchmark", False),
    SettingField("cuda_graphs", False),
    SettingField("sdpa_backend", "auto", normalizer=lambda value: normalize_sdpa_backend(value)),
    SettingField("quantization_backend", "mxfp8", normalizer=lambda value: normalize_quantization_backend(value)),
    SettingField("mxfp8_storage", False),
    SettingField("mxfp8_unet_other", False),
    SettingField("mxfp8_self_attention", False),
    SettingField("mxfp8_cross_attention", False),
    SettingField("mxfp8_conditioner", False),
))
default_performance_settings = PERFORMANCE_SETTINGS.defaults
normalize_performance_settings = PERFORMANCE_SETTINGS.normalize
parse_performance_form = PERFORMANCE_SETTINGS.parse_form


@dataclasses.dataclass
class GenerationExtras:
    """Always-on extension script settings and runtime performance for one generation."""

    incantations: dict[str, Any]
    detail_daemon: dict[str, Any]
    dynthres: dict[str, Any]
    teacache: dict[str, Any]
    performance: dict[str, Any]
    denoise_step_delta: float = 0.0
    controlnet_enabled: bool = True

    @classmethod
    def defaults(cls, **overrides: Any) -> GenerationExtras:
        return dataclasses.replace(cls(
            incantations=default_incantations_settings(),
            detail_daemon=default_detail_daemon_settings(),
            dynthres=default_dynthres_settings(),
            teacache=default_teacache_settings(),
            performance=default_performance_settings(),
        ), **overrides)

    @classmethod
    def from_form(cls, form: Any, last_settings: dict[str, Any] | None) -> GenerationExtras:
        """Form fields override the persisted settings, field by field."""
        last = last_settings if isinstance(last_settings, dict) else {}
        return cls(
            incantations=parse_incantations_form(form, last.get("incantations")),
            detail_daemon=parse_detail_daemon_form(form, last.get("detail_daemon")),
            dynthres=parse_dynthres_form(form, last.get("dynthres")),
            teacache=parse_teacache_form(form, last.get("teacache")),
            performance=parse_performance_form(form, last.get("performance")),
            denoise_step_delta=parse_denoise_step_delta(form, last.get("denoise_step_delta")),
            controlnet_enabled=_coerce_bool(form.get("controlnet_enabled"), _coerce_bool(last.get("controlnet_enabled"), True)),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "denoise_step_delta": normalize_denoise_step_delta(self.denoise_step_delta),
            "incantations": normalize_incantations_settings(self.incantations),
            "detail_daemon": normalize_detail_daemon_settings(self.detail_daemon),
            "dynthres": normalize_dynthres_settings(self.dynthres),
            "teacache": normalize_teacache_settings(self.teacache),
            "performance": normalize_performance_settings(self.performance),
            "controlnet_enabled": self.controlnet_enabled,
        }


QUANTIZATION_BACKENDS = {"mxfp8", "nvfp4"}
SDPA_BACKENDS = {"auto", "flash", "efficient", "math", "cudnn", "flash,math", "efficient,math", "cudnn,flash,efficient,math"}


MXFP8_COVERAGE_KEYS = {
    "unet_other": "mxfp8_unet_other",
    "self_attention": "mxfp8_self_attention",
    "cross_attention": "mxfp8_cross_attention",
    "conditioner": "mxfp8_conditioner",
}


def normalize_quantization_backend(value: Any) -> str:
    value = str(value or "mxfp8").strip().lower()
    return value if value in QUANTIZATION_BACKENDS else "mxfp8"


def normalize_sdpa_backend(value: Any) -> str:
    value = str(value or "auto").strip().lower().replace("+", ",").replace(" ", ",")
    return value if value in SDPA_BACKENDS else "auto"


def quantization_coverage_from_performance(perf: dict[str, Any]) -> list[str]:
    return [coverage for coverage, key in MXFP8_COVERAGE_KEYS.items() if perf.get(key)]


# Controller-side runtime toggles applied through openclaw endpoints; they are not
# A1111 options, so they can never be read back from /sdapi/v1/options.
CONTROLLER_RUNTIME_PERFORMANCE_KEYS = ("cudnn_benchmark", "cuda_graphs", "sdpa_backend")


def performance_from_options(options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Performance settings implied by A1111's own options (controller-only toggles stay at defaults)."""
    if options is None:
        try:
            options = fetch_a1111_options(timeout=5)  # /api/status waits on this when nothing is persisted yet
        except requests.RequestException:
            options = {}
    mxfp8_active = _quantization_storage_enabled(options.get("mxfp8_storage"))
    nvfp4_active = _quantization_storage_enabled(options.get("nvfp4_storage"))
    backend = "nvfp4" if nvfp4_active else "mxfp8"
    coverage = set(options.get(f"{backend}_linear_coverage") or [])
    raw = {key: options.get(key) for key in default_performance_settings() if key not in CONTROLLER_RUNTIME_PERFORMANCE_KEYS}
    raw.update({
        "quantization_backend": backend,
        "mxfp8_storage": mxfp8_active or nvfp4_active,
        **{key: coverage_name in coverage for coverage_name, key in MXFP8_COVERAGE_KEYS.items()},
    })
    return normalize_performance_settings(raw)


def current_performance_settings(state: dict[str, Any] | None = None) -> dict[str, Any]:
    """The controller's live runtime choice: the persisted settings, else what A1111 reports."""
    state = state if isinstance(state, dict) else load_state()
    persisted = (state.get("last_settings") or {}).get("performance")
    if isinstance(persisted, dict) and persisted:
        return normalize_performance_settings(persisted)
    return performance_from_options()


def img2img_performance_settings(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    perf = normalize_performance_settings(settings)
    # Hypertile is never applied to img2img/inpaint: it rewrites spatial
    # self-attention/VAE paths and can mutate local high-detail regions.
    perf["hypertile_enable_unet"] = False
    perf["hypertile_enable_vae"] = False
    return perf


def apply_performance_payload(payload: dict[str, Any], settings: dict[str, Any]) -> None:
    perf = normalize_performance_settings(settings)
    payload.setdefault("override_settings", {}).update({
        "token_merging_ratio": perf["token_merging_ratio"],
        "token_merging_ratio_img2img": perf["token_merging_ratio_img2img"],
        "s_min_uncond": perf["s_min_uncond"],
        "s_min_uncond_all": perf["s_min_uncond_all"],
        "hypertile_enable_unet": perf["hypertile_enable_unet"],
        "hypertile_enable_vae": perf["hypertile_enable_vae"],
        "hypertile_max_depth_unet": perf["hypertile_max_depth_unet"],
        "hypertile_max_tile_unet": perf["hypertile_max_tile_unet"],
        "hypertile_swap_size_unet": perf["hypertile_swap_size_unet"],
        "hypertile_max_tile_vae": perf["hypertile_max_tile_vae"],
        "hypertile_swap_size_vae": perf["hypertile_swap_size_vae"],
    })


QUANTIZATION_STORAGE_ENABLED_VALUES = ("Enable for SDXL", "Enable")


def _quantization_storage_enabled(value: Any) -> bool:
    return value in QUANTIZATION_STORAGE_ENABLED_VALUES


def _active_quantization_from_options(options: dict[str, Any]) -> dict[str, Any]:
    return {
        "quantization_backend": "nvfp4" if _quantization_storage_enabled(options.get("nvfp4_storage")) else "mxfp8",
        "mxfp8_storage": options.get("mxfp8_storage"),
        "mxfp8_linear_coverage": options.get("mxfp8_linear_coverage") or [],
        "nvfp4_storage": options.get("nvfp4_storage"),
        "nvfp4_linear_coverage": options.get("nvfp4_linear_coverage") or [],
    }


def _requested_quantization_options(perf: dict[str, Any]) -> dict[str, Any]:
    """A1111 option values that realize ``perf``.

    Only the enabled backend's coverage is requested: every one of these four A1111
    options forces a full model reload on change, so coverage of a disabled backend
    is left untouched rather than rewritten.
    """
    requested: dict[str, Any] = {}
    backend = perf["quantization_backend"]
    if perf["mxfp8_storage"]:
        # Insertion order is application order: coverage first, so enabling quantizes once.
        requested[f"{backend}_linear_coverage"] = quantization_coverage_from_performance(perf)
    requested["mxfp8_storage"] = "Enable for SDXL" if perf["mxfp8_storage"] and backend == "mxfp8" else "Disable"
    requested["nvfp4_storage"] = "Enable for SDXL" if perf["mxfp8_storage"] and backend == "nvfp4" else "Disable"
    return requested


def _quantization_option_changes(active: dict[str, Any], requested: dict[str, Any]) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    for key, value in requested.items():
        current = active.get(key)
        if key.endswith("_linear_coverage"):
            if sorted(current or []) != sorted(value):
                changes[key] = value
        elif _quantization_storage_enabled(current) != _quantization_storage_enabled(value):
            # "Enable" (all models) already satisfies "Enable for SDXL"; don't force a requantize.
            changes[key] = value
    return changes


def _apply_openclaw_toggle(path: str, label: str, desired: bool, current_of: Callable[[dict[str, Any]], Any], body: dict[str, Any], *, post_timeout: float, force: bool = False) -> dict[str, Any]:
    """GET the openclaw toggle state and POST ``body`` only when it differs from ``desired`` (or ``force``)."""
    url = f"{A1111_URL}/sdapi/v1/openclaw/{path}"
    try:
        status_response = requests.get(url, timeout=10)
        if status_response.ok and not force:
            status = status_response.json()
            current = current_of(status)
            if status.get("ok") is not False and isinstance(current, bool) and current == desired:
                return {**status, "skipped": True, "reason": "already_active"}
        response = requests.post(url, json=body, timeout=post_timeout)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"{label} endpoint unavailable: {exc}") from exc
    if data.get("ok") is False:
        raise RuntimeError(data.get("error") or f"{label} endpoint failed")
    return {**data, "skipped": False}


def apply_cudnn_benchmark_settings(settings: dict[str, Any]) -> dict[str, Any]:
    desired = bool(normalize_performance_settings(settings)["cudnn_benchmark"])
    return _apply_openclaw_toggle("cudnn-benchmark", "cuDNN benchmark", desired, lambda status: status.get("cudnn_benchmark"), {"enabled": desired}, post_timeout=30)


def apply_cuda_graph_settings(settings: dict[str, Any], *, clear: bool = False) -> dict[str, Any]:
    desired = bool(normalize_performance_settings(settings)["cuda_graphs"])
    return _apply_openclaw_toggle("cuda-graphs", "CUDA graph", desired, lambda status: status.get("enabled"), {"enabled": desired, "clear": clear}, post_timeout=30, force=clear)


# Snapshot of the last applied runtime performance settings. "options" is the A1111
# option dump taken while applying (also used to skip redundant model overrides);
# anything that changes A1111 outside the apply path must call
# invalidate_runtime_caches() so the next generation re-verifies.
_RUNTIME_PERFORMANCE_CACHE: dict[str, Any] = {"settings": None, "signature": None, "graph_signature": None, "status": None, "options": None, "updated_at": 0.0}
_RUNTIME_PERFORMANCE_CACHE_TTL_SECONDS = 30.0


def runtime_performance_signature(settings: dict[str, Any], *, exclude: tuple[str, ...] = ()) -> str:
    perf = normalize_performance_settings(settings)
    encoded = json.dumps({key: value for key, value in perf.items() if key not in exclude}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def invalidate_runtime_caches() -> None:
    """Force the next generation to re-verify runtime settings and refetch A1111 options."""
    _RUNTIME_PERFORMANCE_CACHE.update({"status": None, "options": None, "updated_at": 0.0})
    _IMG2IMG_BACKGROUND_COLOR["expires_at"] = 0.0


def record_model_override_sent(model: Any) -> None:
    """Keep the cached option snapshot in step after a generation switched the checkpoint."""
    options = _RUNTIME_PERFORMANCE_CACHE.get("options")
    if isinstance(options, dict) and model:
        options["sd_model_checkpoint"] = str(model)


def apply_quantization_settings(settings: dict[str, Any]) -> dict[str, Any]:
    requested = _requested_quantization_options(normalize_performance_settings(settings))
    try:
        options = fetch_a1111_options()
        active = _active_quantization_from_options(options)
        changes = _quantization_option_changes(active, requested)
        if not changes:
            return {"requested": requested, "active": active, "skipped": True, "reason": "already_active", "options": options}
        stages: list[dict[str, Any]] = []
        # MXFP8 and NVFP4 storage are mutually exclusive: turn the old backend off first.
        for key in ("mxfp8_storage", "nvfp4_storage"):
            if changes.get(key) == "Disable" and _quantization_storage_enabled(active.get(key)) and any(_quantization_storage_enabled(value) for other, value in changes.items() if other.endswith("_storage")):
                stages.append({key: changes.pop(key)})
        stages.append(changes)
        for stage in stages:
            set_a1111_options(stage)
        options = fetch_a1111_options()
        rejected = _quantization_option_changes(_active_quantization_from_options(options), requested)
        if rejected:
            raise RuntimeError(f"A1111 rejected or reverted the quantization options {', '.join(rejected)} (see the A1111 log)")
    except requests.RequestException as exc:
        raise RuntimeError(f"A1111 did not apply the quantization options: {exc}") from exc
    return {
        "requested": requested,
        "active": _active_quantization_from_options(options),
        "skipped": False,
        "staged": len(stages) > 1,
        "stages": stages,
        "reload": "a1111_options_onchange_forced_reload",
        "options": options,
    }


def apply_runtime_performance_settings(settings: dict[str, Any]) -> dict[str, Any]:
    timings = {}
    started = time.perf_counter()
    signature = runtime_performance_signature(settings)
    # cuDNN benchmark only changes algorithm selection; captured CUDA graphs stay valid.
    graph_signature = runtime_performance_signature(settings, exclude=("cudnn_benchmark",))
    cached_at = float(_RUNTIME_PERFORMANCE_CACHE.get("updated_at") or 0.0)
    if (
        _RUNTIME_PERFORMANCE_CACHE.get("signature") == signature
        and _RUNTIME_PERFORMANCE_CACHE.get("status")
        and time.time() - cached_at <= _RUNTIME_PERFORMANCE_CACHE_TTL_SECONDS
    ):
        cached_status = dict(_RUNTIME_PERFORMANCE_CACHE["status"])
        cached_status["cached"] = True
        cached_status["timings"] = {"total_seconds": round(time.perf_counter() - started, 3)}
        return cached_status

    # Until this apply completes, A1111 may be in a mixed state: drop the cached status.
    _RUNTIME_PERFORMANCE_CACHE.update({"status": None, "options": None, "updated_at": 0.0})
    quantization = apply_quantization_settings(settings)
    after_quantization = time.perf_counter()
    cudnn_benchmark = apply_cudnn_benchmark_settings(settings)
    after_cudnn = time.perf_counter()
    cuda_graphs = apply_cuda_graph_settings(settings, clear=_RUNTIME_PERFORMANCE_CACHE.get("graph_signature") != graph_signature)
    after_cuda_graphs = time.perf_counter()
    timings["quantization_seconds"] = round(after_quantization - started, 3)
    timings["cudnn_benchmark_seconds"] = round(after_cudnn - after_quantization, 3)
    timings["cuda_graphs_seconds"] = round(after_cuda_graphs - after_cudnn, 3)
    timings["total_seconds"] = round(after_cuda_graphs - started, 3)
    options = quantization.get("options") if isinstance(quantization, dict) else None
    if isinstance(quantization, dict):
        quantization = dict(quantization)
        quantization.pop("options", None)
    status = {
        "quantization": quantization,
        "cudnn_benchmark": cudnn_benchmark,
        "cuda_graphs": cuda_graphs,
        "timings": timings,
        "cached": False,
    }
    _RUNTIME_PERFORMANCE_CACHE.update({
        "settings": normalize_performance_settings(settings),
        "signature": signature,
        "graph_signature": graph_signature,
        "status": status,
        "options": options,
        "updated_at": time.time(),
    })
    return status


# A1111 extra-network tags: <lora:name[:te[:unet]]> with optional te=/unet= named args,
# and <hypernet:name[:multiplier]>. Tags using other arguments (e.g. LoRA dyn=) are
# left in the prompt text untouched for A1111 to interpret.
LORA_TAG_RE = re.compile(r"<lora:([^:>]+)((?::[^:>]*)*)>", re.IGNORECASE)
HYPERNET_TAG_RE = re.compile(r"<hypernet:([^:>]+)((?::[^:>]*)*)>", re.IGNORECASE)


def _extra_network_args(args_text: str) -> tuple[list[float], dict[str, float]] | None:
    positional: list[float] = []
    named: dict[str, float] = {}
    for raw in args_text.split(":")[1:]:
        key, sep, value = raw.partition("=")
        try:
            number = float(value if sep else raw)
        except ValueError:
            return None
        if not math.isfinite(number):
            return None
        if sep:
            named[key.strip().lower()] = number
        else:
            positional.append(number)
    return positional, named


def _clean_prompt_after_tag_removal(prompt: str) -> str:
    cleaned = re.sub(r"\s*,(?:\s*,)+", ", ", prompt or "")
    cleaned = re.sub(r"^[\s,]+|[\s,]+$", "", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned)


def parse_lora_tags(prompt: str, only_names: set[str] | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Remove parseable LoRA tags (only those naming ``only_names`` when given) and return them."""
    loras: list[dict[str, Any]] = []

    def repl(match: re.Match[str]) -> str:
        if only_names is not None and match.group(1) not in only_names:
            return match.group(0)
        args = _extra_network_args(match.group(2))
        if args is None:
            return match.group(0)
        positional, named = args
        if len(positional) > 2 or set(named) - {"te", "unet"}:
            return match.group(0)
        te = named.get("te", positional[0] if positional else 1.0)
        unet = named.get("unet", positional[1] if len(positional) > 1 else te)
        loras.append({"name": match.group(1), "te": te, "unet": unet})
        return ""

    return _clean_prompt_after_tag_removal(LORA_TAG_RE.sub(repl, prompt or "")), loras


def parse_hypernet_tags(prompt: str, only_names: set[str] | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Remove parseable hypernet tags (only those naming ``only_names`` when given) and return them."""
    hypernetworks: list[dict[str, Any]] = []
    seen: set[str] = set()

    def repl(match: re.Match[str]) -> str:
        if only_names is not None and match.group(1).strip() not in only_names:
            return match.group(0)
        args = _extra_network_args(match.group(2))
        if args is None or len(args[0]) > 1 or args[1]:
            return match.group(0)
        name = match.group(1).strip()
        if name and name not in seen:
            hypernetworks.append({"name": name, "strength": args[0][0] if args[0] else 1.0})
            seen.add(name)
        return ""

    return _clean_prompt_after_tag_removal(HYPERNET_TAG_RE.sub(repl, prompt or "")), hypernetworks

def normalize_loras(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            value = []
    if not isinstance(value, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name or name in seen:
            continue
        te = _coerce_float(item.get("te"), 1.0, minimum=-10.0, maximum=10.0)
        out.append({"name": name, "te": te, "unet": _coerce_float(item.get("unet"), te, minimum=-10.0, maximum=10.0)})
        seen.add(name)
    return out


def normalize_prompt_for_generation(prompt: str | None, *, space_after_commas: bool = False) -> str:
    chunks = [chunk.strip() for chunk in str(prompt or "").split(",")]
    separator = ", " if space_after_commas else ","
    return separator.join(chunk for chunk in chunks if chunk)



def normalize_embeddings(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else []
        except ValueError:
            value = []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    if isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                item = {"name": item}
            name = str(item.get("name") or "").strip()
            side = str(item.get("side") or "positive").strip().lower()
            if side not in {"positive", "negative"}:
                side = "positive"
            key = f"{side}:{name}"
            if name and key not in seen:
                out.append({"name": name, "side": side})
                seen.add(key)
    return out


def normalize_hypernetworks(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else []
        except ValueError:
            value = []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    if isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                item = {"name": item}
            name = str(item.get("name") or "").strip()
            if not name or name in seen:
                continue
            strength = _coerce_float(item.get("strength"), 1.0, minimum=-10.0, maximum=10.0)
            out.append({"name": name, "strength": strength})
            seen.add(name)
    return out


def prepend_prompt_tokens(prompt: str, tokens: list[str], *, space_after_commas: bool = False) -> str:
    base = normalize_prompt_for_generation(prompt or "", space_after_commas=space_after_commas)
    tokens = [str(token).strip() for token in tokens if str(token).strip()]
    if not tokens:
        return base
    sep = ", " if space_after_commas else ","
    return sep.join([*tokens, base]) if base else sep.join(tokens)


# A1111's extra-network tag syntax (modules/extra_networks.py re_extra_net); tags are removed before the prompt is read.
_EXTRA_NETWORK_TAG_RE = re.compile(r"<\w+:[^>]+>")
_ATTENTION_TOKEN_RE = re.compile(r"\\.|[()\[\]]")  # scanned after the tags are removed, as A1111 does
_PROMPT_SEPARATOR_RE = re.compile(r"<\w+:[^>]+>|,")  # tags match whole, so a comma inside one doesn't split


def _prompt_chunks(prompt: str | None) -> list[tuple[str, bool]]:
    """``prompt`` split at commas, each chunk with whether it starts outside every ( ) / [ ] attention group.

    Like A1111 (extra-network tags removed first, then parse_prompt_attention), each bracket kind is matched on its
    own (an unmatched closer is text), and escaped brackets and brackets inside tags don't count.
    """
    text = str(prompt or "")
    pieces, start = [], 0
    for match in _PROMPT_SEPARATOR_RE.finditer(text):
        if match.group() == ",":
            pieces.append(text[start:match.start()])
            start = match.end()
    pieces.append(text[start:])
    chunks: list[tuple[str, bool]] = []
    depth = {"(": 0, "[": 0}
    for chunk in pieces:
        chunks.append((chunk, not any(depth.values())))
        for token in _ATTENTION_TOKEN_RE.findall(_EXTRA_NETWORK_TAG_RE.sub("", chunk)):
            if token in depth:
                depth[token] += 1
            elif token in (")", "]"):
                kind = "(" if token == ")" else "["
                depth[kind] = max(0, depth[kind] - 1)
    return chunks


def _chunk_words(chunk: str) -> str:
    """A chunk's text as A1111 reads it: extra-network tags are removed before the prompt is tokenized."""
    return _EXTRA_NETWORK_TAG_RE.sub("", chunk).strip()


def place_embedding_tokens(prompt: str | None, managed: Any, selected: list[str]) -> tuple[str, list[str]]:
    """Reconcile ``prompt``'s embedding tokens with ``selected`` (the embeddings selected for this prompt, in order).

    Embeddings are activated by bare prompt tokens and the controller UI owns the selection, so every whole
    top-level comma chunk naming a ``managed`` embedding (known or selected on either side) is the UI's to place.
    Position matters to the conditioning (CLIP context, BREAK/AND segment), so a selected name keeps its first such
    chunk where the user put it, except in the prompt's leading run of embedding chunks: that is the controller's
    own prefix (generation writes the selection first), so PNGs it made reproduce exactly. Every other such chunk
    (unselected, other side, repeats) is removed; its <extra network> tags lead the next chunk. A name inside a
    longer chunk or an attention group is ordinary text and stays (A1111 applies it there).
    Returns the text and the selected names to prepend.
    """
    names = {str(name).strip() for name in (managed or []) if str(name).strip()} | set(selected)
    kept: list[str] = []
    carried = ""
    placed: set[str] = set()
    leading = True
    for chunk, top_level in _prompt_chunks(prompt):
        words = _chunk_words(chunk)
        managed_chunk = top_level and words in names
        if managed_chunk and (leading or words not in selected or words in placed):
            carried = " ".join([carried, *_EXTRA_NETWORK_TAG_RE.findall(chunk)]).strip()
            continue
        if managed_chunk:
            placed.add(words)
        elif words:
            leading = False
        if carried:
            chunk, carried = f"{carried} {chunk.lstrip()}", ""
        kept.append(chunk)
    text = _clean_prompt_after_tag_removal(",".join([*kept, carried] if carried else kept))
    return text, [name for name in selected if name not in placed]


def compose_prompt_with_extra_networks(prompt: str, embeddings: Any = None, hypernetworks: Any = None, *, space_after_commas: bool = False, known_embeddings: Any = None) -> str:
    requested = normalize_hypernetworks(hypernetworks) if hypernetworks is not None else None
    # With an explicit selection, only its tags are replaced; other typed hypernet tags stay.
    base_prompt, existing_hypernetworks = parse_hypernet_tags(prompt or "", None if requested is None else {item["name"] for item in requested})
    normalized_embeddings = normalize_embeddings(embeddings)
    positive = [item["name"] for item in normalized_embeddings if item.get("side") == "positive"]
    base_prompt, missing = place_embedding_tokens(base_prompt, {*(known_embeddings or []), *(item["name"] for item in normalized_embeddings)}, positive)
    hypernetwork_tags = [f"<hypernet:{item['name']}:{item['strength']:g}>" for item in (requested if requested is not None else existing_hypernetworks)]
    return prepend_prompt_tokens(base_prompt, [*missing, *hypernetwork_tags], space_after_commas=space_after_commas)

def compose_negative_prompt_with_embeddings(prompt: str, embeddings: Any = None, *, space_after_commas: bool = False, known_embeddings: Any = None) -> str:
    normalized_embeddings = normalize_embeddings(embeddings)
    negative = [item["name"] for item in normalized_embeddings if item.get("side") == "negative"]
    base_prompt, missing = place_embedding_tokens(prompt, {*(known_embeddings or []), *(item["name"] for item in normalized_embeddings)}, negative)
    return prepend_prompt_tokens(base_prompt, missing, space_after_commas=space_after_commas)

def lora_tags(loras: Any, *, commas_after_lora: bool = False) -> str:
    parts = []
    for item in normalize_loras(loras):
        parts.append(f"<lora:{item['name']}:{item['te']:g}:{item['unet']:g}>")
    return ("," if commas_after_lora else " ").join(parts)


def compose_prompt_with_loras(prompt: str, loras: Any, *, space_after_commas: bool = False, commas_after_lora: bool = False) -> str:
    """Prepend ``loras`` as tags, first removing tags for the same LoRAs.

    Tags for other LoRAs typed into the prompt are left for A1111 to interpret.
    """
    normalized = normalize_loras(loras)
    base_prompt, _ = parse_lora_tags(prompt or "", {item["name"] for item in normalized})
    base_prompt = normalize_prompt_for_generation(base_prompt, space_after_commas=space_after_commas)
    tags = lora_tags(normalized, commas_after_lora=commas_after_lora)
    if tags and base_prompt:
        return f"{tags}{',' if commas_after_lora else ' '}{base_prompt}"
    return tags or base_prompt


PREPROCESS_ALGORITHM_VERSION = 4  # bump whenever preprocess_upload_image's decoded pixels change
PREPROCESS_CACHE_MAX_BYTES = int(os.environ.get("A1111_PREPROCESS_CACHE_MAX_BYTES", str(2 * 1024**3)))
_PREPROCESS_CACHE_PRUNE_INTERVAL_SECONDS = 60.0
_PREPROCESS_CACHE_PRUNE_STATE: dict[str, float] = {"last": 0.0}
_PREPROCESS_CACHE_PRUNE_LOCK = threading.Lock()


def _resize_and_fill(img: Image.Image, width: int, height: int) -> Image.Image:
    """A1111 resize mode 2: fit inside the target, then stretch the edge rows/columns into the bars."""
    ratio = width / height
    src_ratio = img.width / img.height
    src_w = width if ratio < src_ratio else max(1, math.floor(img.width * height / img.height))
    src_h = height if ratio >= src_ratio else max(1, math.floor(img.height * width / img.width))
    resized = img.resize((src_w, src_h), Image.Resampling.LANCZOS)
    result = Image.new("RGB", (width, height))
    left = width // 2 - src_w // 2
    top = height // 2 - src_h // 2
    right, bottom = left + src_w, top + src_h
    result.paste(resized, (left, top))
    # An odd amount of padding leaves different extents on opposite sides.
    if top > 0:
        result.paste(resized.resize((width, top), box=(0, 0, width, 0)), (0, 0))
    if bottom < height:
        result.paste(resized.resize((width, height - bottom), box=(0, src_h, width, src_h)), (0, bottom))
    if left > 0:
        result.paste(resized.resize((left, height), box=(0, 0, 0, height)), (0, 0))
    if right < width:
        result.paste(resized.resize((width - right, height), box=(src_w, 0, src_w, height)), (right, 0))
    return result


_IMG2IMG_BACKGROUND_COLOR: dict[str, Any] = {"value": None, "expires_at": 0.0}


def img2img_background_color() -> str:
    """A1111's img2img_background_color (cached 60s, reset with the runtime caches; while A1111 is unreachable
    the last value, else "#ffffff" (A1111's default), is retried after a short TTL)."""
    if time.time() >= _IMG2IMG_BACKGROUND_COLOR["expires_at"]:
        try:
            value, ttl = str(fetch_a1111_options().get("img2img_background_color") or "#ffffff"), 60.0
        except (requests.RequestException, ValueError):
            value, ttl = _IMG2IMG_BACKGROUND_COLOR["value"] or "#ffffff", _A1111_FETCH_FAILURE_TTL_SECONDS
        _IMG2IMG_BACKGROUND_COLOR.update({"value": value, "expires_at": time.time() + ttl})
    return _IMG2IMG_BACKGROUND_COLOR["value"]


def _oriented_rgb_source(source: Image.Image) -> Image.Image:
    """Prepare the source for RGB output, retaining alpha until it is composited."""
    img = ImageOps.exif_transpose(source)
    if img.mode not in ("RGB", "RGBA", "RGBa", "P", "PA"):
        # The source's grayscale/CMYK profile cannot describe the eventual RGB pixels.
        img.info.pop("icc_profile", None)
    if img.mode not in ("I;16", "I;16B", "I;16L", "I;16N"):
        return img

    # Pillow's direct RGB conversion clips 16-bit grays above 255. Match A1111's
    # round(value / 257), comparing the PNG transparency key at the original precision.
    import numpy as np
    values = np.asarray(img, dtype=np.uint32)
    key = img.info.pop("transparency", None)
    alpha = Image.fromarray((values != key).astype(np.uint8) * 255) if isinstance(key, int) else None
    values += 128
    values //= 257
    gray = Image.fromarray(values.astype(np.uint8))
    if alpha is not None:
        gray.putalpha(alpha)
    gray.info.update(img.info)
    return gray


def _flatten_to_rgb(img: Image.Image, background_color: str) -> Image.Image:
    """Composite transparency onto A1111's img2img background color, like A1111 does for uploads."""
    if img.has_transparency_data:
        background = Image.new("RGB", img.size, background_color)
        rgba = img.convert("RGBA")
        background.paste(rgba, mask=rgba)
        if "icc_profile" in img.info:
            background.info["icc_profile"] = img.info["icc_profile"]
        return background
    return img if img.mode == "RGB" else img.convert("RGB")


# Side order matches Pillow's expand border: left, top, right, bottom.
_CANVAS_SIDES = ("left", "top", "right", "bottom")
_NO_PADDING = (100.0, 100.0, 100.0, 100.0)


@dataclasses.dataclass(frozen=True)
class InputEdit:
    rotation: float = 0.0
    canvas_percent: tuple[float, ...] = _NO_PADDING

    def pixel_borders(self, width: int, height: int) -> tuple[int, ...]:
        # Decimal arithmetic makes half-pixel boundaries round up (e.g. 100.1% of 500 adds 1).
        return tuple(int((Decimal(str(percent)) - 100) * extent / 100 + Decimal("0.5"))
                     for percent, extent in zip(self.canvas_percent, (width, height, width, height), strict=True))


_NO_INPUT_EDIT = InputEdit()


def request_input_edit() -> InputEdit:
    angle = _checked_number(request.form.get("input_rotation"), "Input rotation") or 0.0
    percentages = []
    for side in _CANVAS_SIDES:
        raw = request.form.get(f"canvas_{side}", "100")
        value = _checked_number(raw, f"Canvas {side}")
        if value is None or not 100 <= value <= 150:
            raise ApiError(400, f"Canvas {side} must be between 100 and 150 percent")
        percentages.append(value)
    return InputEdit(angle % 360.0, tuple(percentages))


def _edited_source(source: Image.Image, edit: InputEdit, background: str) -> Image.Image:
    # Percentages refer to original display dimensions, even when a quarter turn swaps the axes.
    width, height = source.size
    if source.getexif().get(_EXIF_ORIENTATION_TAG) in _EXIF_TRANSPOSED_ORIENTATIONS:
        width, height = height, width
    borders = edit.pixel_borders(width, height) if edit.canvas_percent != _NO_PADDING else (0, 0, 0, 0)

    if edit != _NO_INPUT_EDIT and Image.MAX_IMAGE_PIXELS is not None:
        # A thin valid source may expand to billions of pixels at an oblique angle. Centered
        # rotation can add a pixel from rounding each axis, and the borders extend this grid.
        if edit.rotation % 90:
            radians = math.radians(edit.rotation)
            c, s = abs(math.cos(radians)), abs(math.sin(radians))
            bound_w = math.ceil(width * c + height * s) + 1
            bound_h = math.ceil(width * s + height * c) + 1
        elif edit.rotation in (90, 270):
            bound_w, bound_h = height, width
        else:
            bound_w, bound_h = width, height
        left, top, right, bottom = borders
        if (bound_w + left + right) * (bound_h + top + bottom) > 2 * Image.MAX_IMAGE_PIXELS:
            raise ApiError(400, "Expanded input canvas exceeds the image size limit")

    img = _flatten_to_rgb(_oriented_rgb_source(source), background)
    if edit == _NO_INPUT_EDIT:
        return img
    if edit.rotation:
        # Pillow uses lossless transposes at quarter turns and interpolates only oblique rotations.
        img = img.rotate(-edit.rotation, Image.Resampling.BICUBIC, expand=True, fillcolor="white")
    if any(borders):
        expanded = ImageOps.expand(img, border=borders, fill="white")
        expanded.info.update(img.info)
        return expanded
    return img


def _png_bytes(image: Image.Image) -> bytes:
    bio = BytesIO()
    # Level 1 keeps input edits lossless while reducing encode time.
    image.save(bio, format="PNG", compress_level=1)
    return bio.getvalue()


def edited_input_bytes(raw_bytes: bytes, edit: InputEdit) -> bytes:
    try:
        with Image.open(BytesIO(raw_bytes)) as source:
            background = img2img_background_color() if source.has_transparency_data else "#ffffff"
            return _png_bytes(_edited_source(source, edit, background))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ApiError(400, "The input is not a readable image", str(exc)) from exc


def preprocess_upload_image(payload_bytes: bytes, params: dict[str, Any]) -> tuple[bytes, str]:
    """Crop/resize an input exactly as A1111 would for the requested size and resize mode.

    The controller pre-sizes inputs so the browser crop overlay matches what A1111
    receives: EXIF orientation is applied (browsers display oriented images) and
    transparency is flattened onto A1111's img2img background color. Enlargement
    always uses Lanczos (A1111's behavior when upscaler_for_img2img is None).
    """
    width = _param_int(params, "Size-1")
    height = _param_int(params, "Size-2")
    resize_mode = (params.get("Resize mode") or "Crop and resize").strip()
    edit = params.get("_input_edit", _NO_INPUT_EDIT)
    with Image.open(BytesIO(payload_bytes)) as source:
        if (not width or not height) and edit == _NO_INPUT_EDIT:
            source.verify()
            return payload_bytes, _image_suffix(source.format)
        img = _edited_source(source, edit, str(params.get("_background_color") or "#ffffff"))
    if not width or not height:
        return _png_bytes(img), ".png"
    target = (width, height)
    if resize_mode == "Crop and resize":
        crop_x = max(0.0, min(1.0, _param_float(params, "Crop center X", 0.5)))
        crop_y = max(0.0, min(1.0, _param_float(params, "Crop center Y", 0.5)))
        crop_scale = max(0.2, min(1.0, _param_float(params, "Crop scale", 1.0)))
        src_w, src_h = img.size
        target_aspect = width / height
        if src_w / src_h > target_aspect:
            max_crop_h = src_h
            max_crop_w = int(round(src_h * target_aspect))
        else:
            max_crop_w = src_w
            max_crop_h = int(round(src_w / target_aspect))
        crop_w = max(1, min(src_w, int(round(max_crop_w * crop_scale))))
        crop_h = max(1, min(src_h, int(round(max_crop_h * crop_scale))))
        left = int(round(max(0, src_w - crop_w) * crop_x))
        top = int(round(max(0, src_h - crop_h) * crop_y))
        img = img.crop((left, top, left + crop_w, top + crop_h)).resize(target, Image.Resampling.LANCZOS)
    elif resize_mode == "Resize and fill":
        img = _resize_and_fill(img, width, height)
    else:
        img = img.resize(target, Image.Resampling.LANCZOS)
    return _png_bytes(img), ".png"


def _image_suffix(pil_format: str | None) -> str:
    return {"JPEG": ".jpg", "WEBP": ".webp", "GIF": ".gif", "BMP": ".bmp"}.get(str(pil_format or "").upper(), ".png")


def preprocess_cache_signature(payload_bytes: bytes, params: dict[str, Any]) -> str:
    relevant = {
        "algorithm": PREPROCESS_ALGORITHM_VERSION,
        "source_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "width": _param_int(params, "Size-1"),
        "height": _param_int(params, "Size-2"),
        "resize_mode": (params.get("Resize mode") or "Crop and resize").strip(),
        "crop_center_x": _param_float(params, "Crop center X", 0.5),
        "crop_center_y": _param_float(params, "Crop center Y", 0.5),
        "crop_scale": _param_float(params, "Crop scale", 1.0),
        "background_color": params.get("_background_color"),
    }
    edit = params.get("_input_edit", _NO_INPUT_EDIT)
    if edit.rotation:
        relevant["input_rotation"] = edit.rotation
    if edit.canvas_percent != _NO_PADDING:
        relevant["canvas_percent"] = edit.canvas_percent
    encoded = json.dumps(relevant, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def preprocess_upload_image_cached(payload_bytes: bytes, params: dict[str, Any]) -> tuple[bytes, str, bool, str]:
    params = {**params, "_background_color": img2img_background_color()}
    signature = preprocess_cache_signature(payload_bytes, params)
    # All transformed outputs are PNG. Raw passthroughs keep their original format and are never cached.
    passthrough = params.get("_input_edit", _NO_INPUT_EDIT) == _NO_INPUT_EDIT and not (
        _param_int(params, "Size-1") and _param_int(params, "Size-2")
    )
    if passthrough or PREPROCESS_CACHE_MAX_BYTES <= 0:
        output_bytes, ext = preprocess_upload_image(payload_bytes, params)
        return output_bytes, ext, False, signature

    path = PREPROCESS_CACHE_DIR / f"{signature}.png"
    try:
        cached = path.read_bytes()
    except FileNotFoundError:
        pass
    except OSError as exc:
        app.logger.warning("Preprocess cache read failed: %s", exc)
    else:
        with contextlib.suppress(OSError):  # best-effort LRU touch; a concurrent prune may remove it
            os.utime(path)
        return cached, ".png", True, signature

    output_bytes, ext = preprocess_upload_image(payload_bytes, params)
    try:
        with _atomic_replace(path) as tmp:
            tmp.write_bytes(output_bytes)
        prune_preprocess_cache()
    except OSError as exc:
        # The result is already computed; a disk failure only costs the cache entry.
        app.logger.warning("Preprocess cache write failed: %s", exc)
    return output_bytes, ext, False, signature


def prune_preprocess_cache(*, force: bool = False) -> None:
    """Keep the preprocess cache under PREPROCESS_CACHE_MAX_BYTES, evicting least recently used entries."""
    now = time.monotonic()
    if not _PREPROCESS_CACHE_PRUNE_LOCK.acquire(blocking=force):
        return  # another prune is running
    try:
        if not force and now - _PREPROCESS_CACHE_PRUNE_STATE["last"] < _PREPROCESS_CACHE_PRUNE_INTERVAL_SECONDS:
            return
        _PREPROCESS_CACHE_PRUNE_STATE["last"] = now
        entries = []
        with os.scandir(PREPROCESS_CACHE_DIR) as it:
            for entry in it:
                if entry.name.startswith(".") or not entry.is_file(follow_symlinks=False):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                entries.append((st.st_mtime_ns, st.st_size, entry.path))
        total = sum(size for _used, size, _path in entries)
        for _used, size, path in sorted(entries):
            if total <= PREPROCESS_CACHE_MAX_BYTES:
                break
            Path(path).unlink(missing_ok=True)
            total -= size
    finally:
        _PREPROCESS_CACHE_PRUNE_LOCK.release()


def output_roots() -> list[tuple[Path, Path, tuple[str, ...]]]:
    return [
        (OUTPUT_ROOT, A1111_CONTAINER_OUTPUT_ROOT, ("outputs/img2img-images", "img2img-images")),
        (TXT2IMG_OUTPUT_ROOT, A1111_CONTAINER_TXT2IMG_OUTPUT_ROOT, ("outputs/txt2img-images", "txt2img-images")),
    ]


def map_a1111_output_path(path_value: Any) -> Path | None:
    if not path_value:
        return None
    raw = Path(str(path_value))
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
        for host_root, container_root, _prefixes in output_roots():
            try:
                rel = raw.relative_to(container_root)
                candidates.append(host_root / rel)
            except ValueError:
                pass
    else:
        for host_root, container_root, prefixes in output_roots():
            candidates.append(host_root / raw)
            try:
                rel = raw.relative_to(container_root.relative_to(container_root.anchor))
                candidates.append(host_root / rel)
            except ValueError:
                pass
            for prefix in prefixes:
                try:
                    rel = raw.relative_to(prefix)
                    candidates.append(host_root / rel)
                except ValueError:
                    pass
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def saved_result_format(options: dict[str, Any] | None = None) -> str | None:
    """A1111's samples_format when its saved files can serve as the results (requests then use send_images=False),
    or None when the response must carry the image.

    With "export for 4chan" firing, the fork reports the downscaled JPG it writes after the saved image; that image
    is then exactly the same name with the samples_format extension, provided names never collide (numbered, or
    replaced in place) and the format isn't jpg itself (the export would take its name). With saving off, or no
    ``options`` (default: the snapshot the last runtime apply fetched), the response carries the image.
    """
    options = _RUNTIME_PERFORMANCE_CACHE.get("options") if options is None else options
    if not isinstance(options, dict) or not options.get("samples_save", True):
        return None
    fmt = str(options.get("samples_format") or "png").lower()
    if not options.get("export_for_4chan"):
        return fmt
    unique_names = options.get("save_images_replace_action") == "Replace" or options.get("save_images_add_number", True)
    return fmt if fmt != "jpg" and unique_names else None


def _result_item(items: list[Any], info: dict[str, Any], last: bool) -> Any:
    """The result among a response's images or image_paths: the final one (``last``, e.g. USDU's last pass), else the
    first generated image (A1111 puts a grid first when it returns one; ControlNet maps and masks follow)."""
    index = -1 if last else _coerce_int(info.get("index_of_first_image"), 0, minimum=0)
    return items[index] if items and index < len(items) else None


def saved_result_file(data: dict[str, Any], saved_format: str, *, last: bool = False) -> Path:
    """The file A1111 saved for the response's result image (see _result_item), for a request made with
    ``saved_format`` from saved_result_format; ApiError(502) when there is none the controller can read."""
    info = parse_a1111_info(data.get("info"))
    image_paths = info.get("image_paths") or []
    item = _result_item([image_paths] if isinstance(image_paths, str) else list(image_paths), info, last)
    if not item:
        raise ApiError(502, "A1111 did not save the result (interrupted, or saving images is turned off)")
    mapped = map_a1111_output_path(item)
    saved = trusted_output_path(mapped.with_suffix(f".{saved_format}")) if mapped is not None else None
    if saved is None:
        raise ApiError(502, "A1111 saved the result where the controller cannot read it", f"{item} (outputs are read from {OUTPUT_ROOT} and {TXT2IMG_OUTPUT_ROOT})")
    return saved


def _checked_number(raw: Any, label: str, *, minimum: float | None = None, maximum: float | None = None) -> float | None:
    """``raw`` as a clamped finite number (None when absent or empty); ApiError(400) when it is not a number."""
    text = "" if raw is None else str(raw).strip()
    if not text:
        return None
    try:
        value = float(text)
    except (ValueError, OverflowError):
        value = math.nan
    if not math.isfinite(value):
        raise ApiError(400, f"{label} must be a number", f"got {text!r}")
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _form_number(form: Any, key: str, label: str, *, integer: bool = False, minimum: float | None = None, maximum: float | None = None) -> str:
    """A numeric form field as a clamped string ("" when absent); 400 when it is not a finite number."""
    value = _checked_number(form.get(key), label, minimum=minimum, maximum=maximum)
    if value is None:
        return ""
    return str(int(value)) if integer else f"{value:g}"


def apply_generation_overrides(parameters: dict[str, Any], form: Any) -> dict[str, Any]:
    updated = dict(parameters)

    prompt = form.get("prompt")
    negative_prompt = form.get("negative_prompt")
    loras = normalize_loras(form.get("loras_json", []))
    embeddings = normalize_embeddings(form.get("embeddings_json", []))
    hypernetworks = normalize_hypernetworks(form.get("hypernetworks_json", []))
    space_after_commas = str(form.get("prompt_space_after_commas") or "").lower() == "true"
    commas_after_lora = str(form.get("prompt_commas_after_lora") or "").lower() == "true"
    steps = _form_number(form, "steps", "Steps", integer=True, minimum=1, maximum=1000)
    sampler = (form.get("sampler") or "").strip()
    scheduler = (form.get("scheduler") or "").strip()
    cfg_scale = _form_number(form, "cfg_scale", "CFG scale", minimum=0.0, maximum=100.0)
    denoise = _form_number(form, "denoising_strength", "Denoising strength", minimum=0.0, maximum=1.0)
    resize_mode = (form.get("resize_mode") or "Crop and resize").strip()
    image_width = _form_number(form, "image_width", "Width", integer=True, minimum=64, maximum=8192)
    image_height = _form_number(form, "image_height", "Height", integer=True, minimum=64, maximum=8192)
    crop_x = _form_number(form, "crop_center_x", "Crop center X", minimum=0.0, maximum=1.0) or "0.5"
    crop_y = _form_number(form, "crop_center_y", "Crop center Y", minimum=0.0, maximum=1.0) or "0.5"
    crop_scale = _form_number(form, "crop_scale", "Crop scale", minimum=0.2, maximum=1.0) or "1.0"
    seed = _form_number(form, "seed", "Seed", integer=True, minimum=-1) or "-1"
    model = (form.get("model") or "").strip()
    vae = (form.get("vae") or "").strip()

    if model:
        updated["Model"] = model
    if vae:
        updated["VAE"] = vae
    known_embedding_names = fetch_known_embedding_names()
    if prompt is not None:
        lora_prompt = compose_prompt_with_loras(prompt, loras, space_after_commas=space_after_commas, commas_after_lora=commas_after_lora)
        updated["Prompt"] = compose_prompt_with_extra_networks(lora_prompt, embeddings, hypernetworks, space_after_commas=space_after_commas, known_embeddings=known_embedding_names)
    if negative_prompt is not None:
        updated["Negative prompt"] = compose_negative_prompt_with_embeddings(negative_prompt, embeddings, space_after_commas=space_after_commas, known_embeddings=known_embedding_names)
    if steps:
        updated["Steps"] = steps
    if sampler:
        updated["Sampler"] = sampler
    if scheduler:
        updated["Schedule type"] = scheduler
    if cfg_scale:
        updated["CFG scale"] = cfg_scale
    if denoise:
        updated["Denoising strength"] = denoise
    if image_width:
        updated["Size-1"] = image_width
    if image_height:
        updated["Size-2"] = image_height
    updated["Resize mode"] = resize_mode or "Crop and resize"
    updated["Crop center X"] = crop_x
    updated["Crop center Y"] = crop_y
    updated["Crop scale"] = crop_scale
    updated["Seed"] = seed

    return updated


def resize_mode_value(parameters: dict[str, Any]) -> int:
    resize_mode = (parameters.get("Resize mode") or "Crop and resize").strip()
    return {
        "Just resize": 0,
        "Crop and resize": 1,
        "Resize and fill": 2,
        "Just resize (latent upscale)": 3,
    }.get(resize_mode, 1)


def should_send_model_override(parameters: dict[str, Any], options: dict[str, Any] | None = None) -> bool:
    selected_model = str(parameters.get("Model") or "").strip()
    if not selected_model:
        return False
    current_model = None
    if options is not None:
        current_model = options.get("sd_model_checkpoint")
    if current_model is None:
        current_model = fetch_current_model()
    return not current_model or current_model != selected_model


def normalize_denoise_step_delta(value: Any) -> float:
    return _coerce_float(value, 0.0, minimum=-0.1, maximum=0.1)


def parse_denoise_step_delta(form: Any, fallback: Any = 0.0) -> float:
    return normalize_denoise_step_delta(form.get("denoise_step_delta", fallback))


def denoise_step_delta_from_parameters(parameters: dict[str, Any]) -> float:
    return normalize_denoise_step_delta(parameters.get("Denoise step delta"))


def apply_denoise_ramp_payload(payload: dict[str, Any], denoise_step_delta: float) -> None:
    value = normalize_denoise_step_delta(denoise_step_delta)
    if abs(value) < 1e-9:
        return
    payload.setdefault("alwayson_scripts", {})["openclaw denoise ramp"] = {"args": [value]}

def _generation_payload_base(parameters: dict[str, Any], extras: GenerationExtras, *, save_images: bool, send_images: bool, include_model_override: bool) -> dict[str, Any]:
    """Fields shared by txt2img and img2img payloads.

    ``parameters["Prompt"]`` is sent as composed by apply_generation_overrides
    (LoRA/embedding/hypernetwork tokens and comma spacing already applied).
    """
    override_settings: dict[str, Any] = {}
    if clip_skip := _param_int(parameters, "Clip skip"):
        override_settings["CLIP_stop_at_last_layers"] = clip_skip
    if include_model_override and parameters.get("Model"):
        override_settings["sd_model_checkpoint"] = parameters.get("Model")
    if parameters.get("VAE"):
        override_settings["sd_vae"] = parameters.get("VAE")
    payload = {
        "prompt": parameters.get("Prompt", ""),
        "negative_prompt": parameters.get("Negative prompt", ""),
        "steps": _param_int(parameters, "Steps", 20) or 20,
        "sampler_name": parameters.get("Sampler"),
        "scheduler": parameters.get("Schedule type"),
        "cfg_scale": _param_float(parameters, "CFG scale", 7.0),
        "seed": _param_int(parameters, "Seed", -1),
        "width": _param_int(parameters, "Size-1", 512) or 512,
        "height": _param_int(parameters, "Size-2", 512) or 512,
        "batch_size": 1,
        "n_iter": 1,
        "send_images": send_images,
        "save_images": save_images,
        # Keep A1111 from restoring/reloading model/VAE state after every API call.
        # The controller owns this single-user workflow, so persistent settings are faster.
        "override_settings_restore_afterwards": False,
        "override_settings": override_settings,
    }
    apply_incantations_payload(payload, extras.incantations)
    apply_detail_daemon_payload(payload, extras.detail_daemon)
    apply_dynthres_payload(payload, extras.dynthres)
    apply_teacache_payload(payload, extras.teacache)
    return payload


def build_core_payload(parameters: dict[str, Any], image_b64: str, extras: GenerationExtras | None = None, *, save_images: bool, send_images: bool, include_model_override: bool = True) -> dict[str, Any]:
    extras = extras or GenerationExtras.defaults()
    payload = _generation_payload_base(parameters, extras, save_images=save_images, send_images=send_images, include_model_override=include_model_override)
    # A1111 otherwise scales img2img sampler steps by denoising strength.
    payload["override_settings"]["img2img_fix_steps"] = True
    payload.update({
        "init_images": [image_b64],
        "denoising_strength": _param_float(parameters, "Denoising strength", 0.75),
        "resize_mode": resize_mode_value(parameters),
        "include_init_images": False,
    })
    apply_performance_payload(payload, img2img_performance_settings(extras.performance))
    apply_denoise_ramp_payload(payload, extras.denoise_step_delta)
    if extras.controlnet_enabled:
        apply_controlnet_payload(payload, image_b64)
    return payload


def build_txt2img_payload(parameters: dict[str, Any], extras: GenerationExtras | None = None, *, save_images: bool, send_images: bool, include_model_override: bool = True) -> dict[str, Any]:
    extras = extras or GenerationExtras.defaults()
    payload = _generation_payload_base(parameters, extras, save_images=save_images, send_images=send_images, include_model_override=include_model_override)
    apply_performance_payload(payload, extras.performance)
    return payload


def apply_controlnet_payload(payload: dict[str, Any], image_b64: str) -> None:
    """Hold an image-based run to the depth map of its input, as strongly as the denoising may change the image."""
    # This GB10 A1111 runtime exposes ControlNet itself as a legacy remote-call
    # hook, not as an always-on API script. Avoid alwayson_scripts here: the
    # only API-visible ControlNet entry is the selectable movie-to-movie helper.
    # The extension still reads the control_net_* fields directly from the
    # generation payload during processing.
    payload.update({
        "control_net_enabled": True,
        "control_net_module": CONTROLNET_DEPTH_MODULE,
        "control_net_model": CONTROLNET_DEPTH_MODEL,
        "control_net_weight": payload["denoising_strength"],
        "control_net_image": image_b64,
        "control_net_resize_mode": "Crop and Resize",
        "control_net_lowvram": False,
        "control_net_pres": 512,
        "control_net_pthr_a": 0.0,
        "control_net_pthr_b": 0.0,
        "control_net_guidance_start": 0.0,
        "control_net_guidance_end": 1.0,
        "control_net_control_mode": "Balanced",
        "control_net_pixel_perfect": True,
    })


def standalone_prompt_tokens(prompt: str | None, names: Any) -> list[str]:
    """Names that form a whole top-level chunk of ``prompt``, in order of first appearance (the chunks
    place_embedding_tokens manages)."""
    wanted = {str(name).strip() for name in (names or []) if str(name).strip()}
    return list(dict.fromkeys(words for chunk, top_level in _prompt_chunks(prompt) if top_level and (words := _chunk_words(chunk)) in wanted))


def split_prompt_networks(parameters: dict[str, Any], known_embeddings: Any = None) -> dict[str, Any]:
    """Separate UI-managed networks (LoRA/hypernetwork tags, embedding tokens) from the prompt text.

    Inverse of apply_generation_overrides' composition: the controller UI owns
    these selections, so summaries report them as lists. LoRA/hypernetwork tags,
    the leading embedding prefix and repeats leave the editable prompt text; the
    first later placement of each embedding stays where it is (see
    place_embedding_tokens).
    """
    known = fetch_known_embedding_names() if known_embeddings is None else known_embeddings
    base, hypernetworks = parse_hypernet_tags(parameters.get("Prompt", ""))
    base, loras = parse_lora_tags(base)
    negative = str(parameters.get("Negative prompt", "") or "")
    networks: dict[str, Any] = {"prompt": base, "negative_prompt": negative, "loras": loras, "hypernetworks": hypernetworks}
    if known is None:
        return networks  # embedding names unknown: no "embeddings" key means "leave the selection as is"
    positive_embeddings = standalone_prompt_tokens(base, known)
    negative_embeddings = standalone_prompt_tokens(negative, known)
    networks.update({
        "prompt": place_embedding_tokens(base, positive_embeddings, positive_embeddings)[0] if positive_embeddings else base,
        "negative_prompt": place_embedding_tokens(negative, negative_embeddings, negative_embeddings)[0] if negative_embeddings else negative,
        "embeddings": [{"name": name, "side": "positive"} for name in positive_embeddings] + [{"name": name, "side": "negative"} for name in negative_embeddings],
    })
    return networks


def summarize_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": parameters.get("Model"),
        "vae": parameters.get("VAE"),
        **split_prompt_networks(parameters),
        "sampler": parameters.get("Sampler"),
        "scheduler": parameters.get("Schedule type"),
        "steps": _param_int(parameters, "Steps", 20),
        "cfg_scale": parameters.get("CFG scale"),
        "denoising_strength": parameters.get("Denoising strength"),
        "denoise_step_delta": denoise_step_delta_from_parameters(parameters),
        "width": _param_int(parameters, "Size-1", 512),
        "height": _param_int(parameters, "Size-2", 512),
        "resize_mode": parameters.get("Resize mode") or "Crop and resize",
        "crop_center_x": _param_float(parameters, "Crop center X", 0.5),
        "crop_center_y": _param_float(parameters, "Crop center Y", 0.5),
        "crop_scale": _param_float(parameters, "Crop scale", 1.0),
        "seed": _param_int(parameters, "Seed", -1),
        "clip_skip": _param_int(parameters, "Clip skip"),
    }


def incantations_from_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    return normalize_incantations_settings({
        "seg_active": parameters.get("SEG Active"),
        "seg_blur_sigma": parameters.get("SEG Blur Sigma"),
        "seg_start_step": parameters.get("SEG Start Step"),
        "seg_end_step": parameters.get("SEG End Step"),
        "pag_active": parameters.get("PAG Active"),
        "pag_scale": parameters.get("PAG Scale"),
        "pag_start_step": parameters.get("PAG Start Step"),
        "pag_end_step": parameters.get("PAG End Step"),
        "pag_sanf": parameters.get("PAG SANF"),
    })


DETAIL_DAEMON_INFOTEXT_FIELDS = ("enabled", "hires", "mode", "amount", "start", "end", "bias", "exponent", "start_offset", "end_offset", "fade", "smooth")


def detail_daemon_from_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    """First daemon's settings from PNG infotext.

    The extension writes ``Detail Daemon: "D1:active,hires,mode,amount,start,end,bias,exponent,start_offset,end_offset,fade,smooth;D2:..."``;
    A1111's png-info API runs the extension's paste callback, which turns it into a
    dict keyed active/hr/mode/amount/st/ed/bias/exp/st_offset/ed_offset/fade/smooth.
    A dict without ``active`` is the older single-daemon text, written only by an active daemon; still older images
    used top-level ``DD_*`` keys.
    """
    raw = parameters.get("Detail Daemon")
    values: dict[str, Any] = {}
    if isinstance(raw, dict):
        keys = ("active", "hr", "mode", "amount", "st", "ed", "bias", "exp", "st_offset", "ed_offset", "fade", "smooth")
        values = {field: raw.get(key) for field, key in zip(DETAIL_DAEMON_INFOTEXT_FIELDS, keys, strict=True)}
        values["enabled"] = raw.get("active", True)
    elif isinstance(raw, str) and raw.startswith("D"):
        fields = raw.split(";", 1)[0].partition(":")[2].split(",")
        if len(fields) == len(DETAIL_DAEMON_INFOTEXT_FIELDS):
            values = dict(zip(DETAIL_DAEMON_INFOTEXT_FIELDS, fields, strict=True))
    elif "DD_enabled" in parameters:
        values = {field: parameters.get(f"DD_{field}") for field in DETAIL_DAEMON_INFOTEXT_FIELDS}
    return normalize_detail_daemon_settings({key: value for key, value in values.items() if value is not None})


def dynthres_from_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    return normalize_dynthres_settings({
        "enabled": parameters.get("Dynamic thresholding enabled"),
        "mimic_scale": parameters.get("Mimic scale"),
        "threshold_percentile": parameters.get("Threshold percentile"),
        "mimic_mode": parameters.get("Mimic mode"),
        "mimic_scale_min": parameters.get("Mimic scale minimum"),
        "cfg_mode": parameters.get("CFG mode"),
        "cfg_scale_min": parameters.get("CFG scale minimum"),
        "scheduler_value": parameters.get("Scheduler value"),
        "separate_feature_channels": parameters.get("Separate Feature Channels"),
        "scaling_startpoint": parameters.get("Scaling Startpoint"),
        "variability_measure": parameters.get("Variability Measure"),
        "interpolate_phi": parameters.get("Interpolate Phi"),
    })


def teacache_from_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    # The extension always writes the threshold when enabled but omits the other
    # fields at their bounds (max consecutive 0, start 0.0, end 1.0).
    if "TeaCache threshold" not in parameters:
        return normalize_teacache_settings({"enabled": False})
    return normalize_teacache_settings({
        "enabled": True,
        "threshold": parameters.get("TeaCache threshold"),
        "max_consecutive": parameters.get("TeaCache max consecutive", 0),
        "start": parameters.get("TeaCache start", 0.0),
        "end": parameters.get("TeaCache end", 1.0),
    })


def settings_from_image_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    """Settings summary for PNG infotext; runtime performance and the ControlNet switch stay the controller's choice."""
    return summarize_generation_settings(parameters, GenerationExtras(
        incantations=incantations_from_parameters(parameters),
        detail_daemon=detail_daemon_from_parameters(parameters),
        dynthres=dynthres_from_parameters(parameters),
        teacache=teacache_from_parameters(parameters),
        performance=current_performance_settings(),
        denoise_step_delta=denoise_step_delta_from_parameters(parameters),
        controlnet_enabled=_coerce_bool((load_state().get("last_settings") or {}).get("controlnet_enabled"), True),
    ))


def summarize_generation_settings(parameters: dict[str, Any], extras: GenerationExtras) -> dict[str, Any]:
    return {**summarize_parameters(parameters), **extras.summary()}


# Numeric settings-summary fields: (label, integer, minimum, maximum), the generation form's limits.
SETTINGS_SUMMARY_NUMBERS = {
    "steps": ("Steps", True, 1, 1000),
    "cfg_scale": ("CFG scale", False, 0.0, 100.0),
    "denoising_strength": ("Denoising strength", False, 0.0, 1.0),
    "width": ("Width", True, 64, 8192),
    "height": ("Height", True, 64, 8192),
    "crop_center_x": ("Crop center X", False, 0.0, 1.0),
    "crop_center_y": ("Crop center Y", False, 0.0, 1.0),
    "crop_scale": ("Crop scale", False, 0.2, 1.0),
    "seed": ("Seed", True, -1, None),
    "clip_skip": ("Clip skip", True, 1, 12),
    "denoise_step_delta": ("Denoise step delta", False, -0.1, 0.1),
}
SETTINGS_SUMMARY_TEXT = ("prompt", "negative_prompt", "model", "vae", "sampler", "scheduler", "resize_mode")


def validated_settings_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """A copy of a settings summary (preset or PNG infotext) with numeric fields finite and clamped, empty ones
    dropped, text fields text, and retired keys removed; ApiError(400) otherwise, so a bad summary never reaches
    the persisted parameters."""
    out = dict(summary)
    for key, (label, integer, minimum, maximum) in SETTINGS_SUMMARY_NUMBERS.items():
        value = _checked_number(summary.get(key), label, minimum=minimum, maximum=maximum)
        if value is None:
            out.pop(key, None)
        else:
            out[key] = int(value) if integer else value
    for key in SETTINGS_SUMMARY_TEXT:
        if out.get(key) is not None and not isinstance(out[key], str):
            raise ApiError(400, f"Settings field {key!r} must be text")
    for retired in ("agent_attention", "attention_backend"):
        out.pop(retired, None)
    return out


def parameters_from_settings_summary(summary: dict[str, Any], fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generation parameters for a summary that passed validated_settings_summary."""
    params = dict(fallback or {})
    params["Prompt"] = compose_prompt_with_loras(summary.get("prompt", params.get("Prompt", "")), summary.get("loras") or [])
    params["Negative prompt"] = summary.get("negative_prompt", params.get("Negative prompt", ""))
    if summary.get("model") is not None:
        params["Model"] = summary.get("model")
    if summary.get("vae") is not None:
        params["VAE"] = summary.get("vae")
    if summary.get("sampler") is not None:
        params["Sampler"] = summary.get("sampler")
    if summary.get("scheduler") is not None:
        params["Schedule type"] = summary.get("scheduler")
    if summary.get("steps") is not None:
        params["Steps"] = str(summary.get("steps"))
    if summary.get("cfg_scale") is not None:
        params["CFG scale"] = str(summary.get("cfg_scale"))
    if summary.get("denoising_strength") is not None:
        params["Denoising strength"] = str(summary.get("denoising_strength"))
    if summary.get("denoise_step_delta") is not None:
        params["Denoise step delta"] = str(normalize_denoise_step_delta(summary.get("denoise_step_delta")))
    if summary.get("teacache") is not None:
        teacache = normalize_teacache_settings(summary.get("teacache"))
        # Presence of the threshold denotes enabled in infotext. A disabled preset must
        # also clear the previous preset's fields; enabled presets keep their exact zeroes.
        for field, key in (("threshold", "TeaCache threshold"), ("max_consecutive", "TeaCache max consecutive"),
                           ("start", "TeaCache start"), ("end", "TeaCache end")):
            if teacache["enabled"]:
                params[key] = str(teacache[field])
            else:
                params.pop(key, None)
    if summary.get("width") is not None:
        params["Size-1"] = str(summary.get("width"))
    if summary.get("height") is not None:
        params["Size-2"] = str(summary.get("height"))
    params["Resize mode"] = summary.get("resize_mode") or params.get("Resize mode") or "Crop and resize"
    params["Crop center X"] = str(summary.get("crop_center_x", params.get("Crop center X", 0.5)))
    params["Crop center Y"] = str(summary.get("crop_center_y", params.get("Crop center Y", 0.5)))
    params["Crop scale"] = str(summary.get("crop_scale", params.get("Crop scale", 1.0)))
    if summary.get("seed") is not None:
        params["Seed"] = str(summary.get("seed"))
    # The page has no clip skip field and its presets do not name one: then A1111's own setting (Settings tab) applies,
    # not a value left over from the previous settings, which would stay unseen.
    params.pop("Clip skip", None)
    if summary.get("clip_skip"):
        params["Clip skip"] = str(summary["clip_skip"])
    return params


def preferred_settings_summary(state: dict[str, Any]) -> dict[str, Any]:
    parameters = state.get("parameters") or {}
    last_settings = state.get("last_settings")
    if not (isinstance(last_settings, dict) and last_settings):
        return summarize_generation_settings(parameters, GenerationExtras.defaults(performance=performance_from_options()))
    networks = summarize_parameters(parameters)
    summary = {**networks, **last_settings}
    # Prompt text always comes from the persisted parameters; selections recorded in
    # last_settings (e.g. a preset snapshot) win over ones re-derived from the prompt.
    summary["prompt"] = networks["prompt"]
    summary["negative_prompt"] = networks["negative_prompt"]
    summary["loras"] = normalize_loras(summary.get("loras") or networks["loras"])
    summary["hypernetworks"] = normalize_hypernetworks(summary.get("hypernetworks") or networks["hypernetworks"])
    if summary.get("embeddings") or "embeddings" in networks:
        summary["embeddings"] = normalize_embeddings(summary.get("embeddings") or networks.get("embeddings"))
    summary["incantations"] = normalize_incantations_settings(summary.get("incantations"))
    summary["detail_daemon"] = normalize_detail_daemon_settings(summary.get("detail_daemon"))
    summary["dynthres"] = normalize_dynthres_settings(summary.get("dynthres"))
    summary["teacache"] = normalize_teacache_settings(summary.get("teacache"))
    summary["performance"] = current_performance_settings(state)
    summary["controlnet_enabled"] = _coerce_bool(summary.get("controlnet_enabled"), True)
    return summary


# last_settings entries for the other workflows' controls. Every run submits them, so they survive a page reload.
WORKFLOW_SETTINGS_KEYS = ("multi_sampler", "upscale", "tiled")
WORKFLOW_SETTINGS_MAX_BYTES = 64 * 1024


def parse_workflow_settings(form: Any) -> dict[str, dict[str, Any]]:
    """The form's ``workflow_settings_json``: any of WORKFLOW_SETTINGS_KEYS, each an object; {} when absent."""
    raw = form.get("workflow_settings_json")
    if not raw:
        return {}
    if len(raw.encode("utf-8")) > WORKFLOW_SETTINGS_MAX_BYTES:
        raise ApiError(400, "Workflow settings are too large")
    try:
        settings = json.loads(raw)
        json.dumps(settings, allow_nan=False)  # NaN/Infinity would make the state unreadable for the page
    except (ValueError, RecursionError) as exc:
        raise ApiError(400, "Workflow settings are not valid JSON", str(exc)) from exc
    if not isinstance(settings, dict) or not all(key in WORKFLOW_SETTINGS_KEYS and isinstance(value, dict) for key, value in settings.items()):
        raise ApiError(400, f"Workflow settings must be an object with only {', '.join(WORKFLOW_SETTINGS_KEYS)}, each an object")
    return settings


def save_last_settings(prepared: PreparedGeneration, **run_settings: Any) -> dict[str, Any]:
    """Persist the effective parameters and settings of a controller-initiated run; returns the settings.

    Controller state is authoritative after a manual sync, so generation never
    silently re-imports newer A1111 PNG infotext.
    """
    settings = {**summarize_generation_settings(prepared.effective, prepared.extras), **prepared.workflow_settings, **run_settings}
    with locked_state() as state:
        previous = state.get("last_settings") or {}
        settings = {**{key: previous[key] for key in WORKFLOW_SETTINGS_KEYS if key in previous}, **settings}
        state["parameters"] = dict(prepared.effective)
        state["last_settings"] = settings
    return settings


def store_loaded_settings(state: dict[str, Any], parameters: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Make a preset's or PNG's settings the baseline and return the summary for the page.

    Stored settings of the other workflows that ``settings`` does not mention stay stored, for the next page load. The
    returned summary leaves them out: the page keeps what its fields show, which may be newer than the last run.
    """
    previous = state.get("last_settings") or {}
    kept = {key: previous[key] for key in WORKFLOW_SETTINGS_KEYS if key in previous}
    if str(settings.get("sampler") or "").startswith("Multi:"):
        kept.pop("multi_sampler", None)  # the page then loads that sampler's own chain
    state["parameters"] = parameters
    state["last_settings"] = {**kept, **settings}
    return preferred_settings_summary({**state, "last_settings": settings})


def restart_a1111(*, unless_restarted_since: float) -> bool:
    """Run RESTART_CMD, deduplicated across concurrent callers.

    Returns True when A1111 was restarted (and answers again) after
    ``unless_restarted_since`` — by this call, or by a concurrent caller that
    finished first, e.g. the watchdog — and False when the restart failed.
    """
    with _A1111_RESTART_LOCK:
        if _A1111_RESTART_STATE["completed_at"] >= unless_restarted_since:
            return True
        try:
            RESTART_LOG.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            ok = subprocess.run(["bash", "-lc", RESTART_CMD], check=False, timeout=A1111_RESTART_TIMEOUT_SECONDS).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        invalidate_runtime_caches()
        # RESTART_CMD returns once the container is started; A1111 is back only when it answers.
        # Waiting here (under the lock) keeps concurrent failures from restarting it mid-boot.
        if ok and wait_for_a1111_ready(A1111_READY_TIMEOUT_SECONDS):
            _A1111_RESTART_STATE["completed_at"] = time.time()
            return True
        return False


def _a1111_progress_signature(progress: float, state: dict[str, Any]) -> tuple[Any, ...]:
    return (
        state.get("job_timestamp") or "",
        state.get("job") or "",
        state.get("job_no"),
        int(state.get("sampling_step") or 0),
        int(state.get("sampling_steps") or 0),
        state.get("textinfo") or "",
        round(progress / A1111_PROGRESS_EPSILON) if A1111_PROGRESS_EPSILON > 0 else round(progress, 4),
    )


def _watchdog_restart(observed_at: float) -> None:
    try:
        restart_a1111(unless_restarted_since=observed_at)
    finally:
        with _A1111_WATCH_LOCK:
            _A1111_PROGRESS_WATCH["restarting"] = False


def maybe_restart_wedged_a1111(progress: float, eta_relative: Any, state: dict[str, Any], active: bool) -> dict[str, Any]:
    """Restart A1111 (in the background) when native sampling progress stops advancing.

    ``active`` must only be true while A1111 is sampling: long backend phases
    (model load, quantization, compile) and training legitimately stall progress.
    """
    now = time.time()
    watch = _A1111_PROGRESS_WATCH
    with _A1111_WATCH_LOCK:
        status = {"wedged": False, "stagnant_seconds": 0.0, "restarted": False, "restart_count": int(watch["restarts"]), "reason": ""}
        if not active or state.get("interrupted") or state.get("skipped"):
            watch.update({"signature": None, "since": 0.0})
            return status
        signature = _a1111_progress_signature(progress, state)
        if signature != watch["signature"]:
            watch.update({"signature": signature, "since": now})
            return status
        stagnant_seconds = max(0.0, now - float(watch["since"] or now))
        status["stagnant_seconds"] = round(stagnant_seconds, 1)
        if stagnant_seconds < A1111_WEDGE_SECONDS:
            return status
        status["wedged"] = True
        status["reason"] = (
            f"A1111 progress has not advanced for {stagnant_seconds:.0f}s "
            f"(job={state.get('job') or 'unknown'}, step={state.get('sampling_step') or 0}/"
            f"{state.get('sampling_steps') or 0}, eta={eta_relative})"
        )
        if watch["restarting"]:
            status["reason"] += "; restart in progress"
            return status
        if now - float(watch["last_restart"] or 0.0) < A1111_RESTART_COOLDOWN_SECONDS:
            status["reason"] += "; restart cooldown active"
            return status
        watch.update({"last_restart": now, "restarting": True, "restarts": int(watch["restarts"]) + 1, "signature": None, "since": 0.0})
        status["restarted"] = True
        status["restart_count"] = int(watch["restarts"])
    threading.Thread(target=_watchdog_restart, args=(now,), daemon=True, name="a1111-watchdog-restart").start()
    return status


def fetch_sampler_choices() -> list[str]:
    return [item["name"] for item in fetch_sampler_metadata() if item.get("name")]


def fetch_sampler_metadata() -> list[dict[str, Any]]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/samplers", timeout=20)
    response.raise_for_status()
    data = response.json()
    return [item for item in data if isinstance(item, dict)]


MULTI_SAMPLER_PREVIEW_NAME = "Multi: Controller Preview"


def _iter_nested_values(data: Any):
    if isinstance(data, dict):
        yield data
        for value in data.values():
            yield from _iter_nested_values(value)
    elif isinstance(data, list):
        for value in data:
            yield from _iter_nested_values(value)


def _parse_infotext_field(text: str, key: str) -> str | None:
    match = re.search(rf'(?:^|, ){re.escape(key)}: ("[^"]+"|[^,]+)', text)
    if not match:
        return None
    return match.group(1).strip().strip('"')


def _definition_from_sampler_chain(name: str, chain_text: str, scheduler: str | None = None) -> dict[str, Any] | None:
    """Rebuild a multi-sampler preset from its "Sampler chain" infotext.

    Current extension format: ``Sampler[scheduler]@start-end -> ...`` (switch points
    are the later stages' start steps). Legacy format: ``Sampler@switch -> ...``.
    """
    samplers: list[str] = []
    positions: list[int] = []
    schedulers: list[str] = []
    ranged = False
    for part in str(chain_text or "").split(" -> "):
        match = re.match(r"(.+?)(?:\[([^\]]+)\])?@(\d+)(?:-(\d+))?\s*$", part.strip())
        if not match:
            return None
        samplers.append(match.group(1).strip())
        if match.group(2):
            schedulers.append(match.group(2).strip() or "Automatic")
        positions.append(int(match.group(3)))
        ranged = ranged or match.group(4) is not None
    if len(samplers) < 2:
        return None
    if not schedulers:
        schedulers = [scheduler or "Automatic"] * len(samplers)
    elif len(schedulers) != len(samplers):
        return None
    switch_ats = positions[1:] if ranged else positions[:-1]
    return multi_sampler_compat_payload(samplers, switch_ats, schedulers, name=name, source="controller_state")


_MULTI_SAMPLER_RECOVERY_CACHE: dict[str, Any] = {"key": None, "presets": []}


def controller_multi_sampler_presets() -> list[dict[str, Any]]:
    """Multi-sampler chains recoverable from the controller state (cached by file identity)."""
    try:
        st = STATE_FILE.stat()
        key = (str(STATE_FILE), st.st_mtime_ns, st.st_size)
        if _MULTI_SAMPLER_RECOVERY_CACHE["key"] == key:
            return list(_MULTI_SAMPLER_RECOVERY_CACHE["presets"])
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    found: dict[str, dict[str, Any]] = {}
    for value in _iter_nested_values(data):
        sampler_name = value.get("Sampler")
        chain_text = value.get("Sampler chain")
        if isinstance(sampler_name, str) and sampler_name.startswith("Multi:") and sampler_name != MULTI_SAMPLER_PREVIEW_NAME and isinstance(chain_text, str) and chain_text:
            scheduler = value.get("Sampler chain scheduler") or value.get("Schedule type")
            definition = _definition_from_sampler_chain(sampler_name, chain_text, scheduler if isinstance(scheduler, str) else None)
            if definition:
                found[sampler_name] = definition

        infotext = value.get("infotext")
        if not isinstance(infotext, str) or "Sampler chain:" not in infotext:
            continue
        sampler_name = _parse_infotext_field(infotext, "Sampler")
        chain_text = _parse_infotext_field(infotext, "Sampler chain")
        if not sampler_name or not sampler_name.startswith("Multi:") or sampler_name == MULTI_SAMPLER_PREVIEW_NAME or not chain_text:
            continue
        scheduler = _parse_infotext_field(infotext, "Sampler chain scheduler") or _parse_infotext_field(infotext, "Schedule type")
        definition = _definition_from_sampler_chain(sampler_name, chain_text, scheduler)
        if definition:
            found[sampler_name] = definition
    presets = [found[name] for name in sorted(found, key=str.lower)]
    _MULTI_SAMPLER_RECOVERY_CACHE.update({"key": key, "presets": presets})
    return list(presets)


def merge_multi_sampler_presets(data: dict[str, Any]) -> dict[str, Any]:
    """``data`` (the extension's answer) with the chains only the controller state still knows added."""
    custom = data.get("custom_samplers")
    presets = [item for item in custom if isinstance(item, dict)] if isinstance(custom, list) else []
    seen = {str(item.get("name") or "").strip() for item in presets}
    presets += [preset for preset in controller_multi_sampler_presets() if preset["name"] not in seen]
    presets.sort(key=lambda item: str(item.get("name") or "").lower())
    data["custom_samplers"] = presets
    return data


def fetch_multi_sampler_extension() -> dict[str, Any]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/openclaw/multi-sampler", timeout=20)
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("error") or "multi-sampler extension returned an error")
    return data


def multi_sampler_options(extension: dict[str, Any] | None, error: str | None = None) -> dict[str, Any]:
    if extension is None:
        return {"ok": False, "error": error or "multi-sampler extension unavailable", "k_samplers": [], "custom_samplers": []}
    return merge_multi_sampler_presets(extension)


def _json_list_value(data: Any, key: str) -> Any:
    raw = data.get(key) if hasattr(data, "get") else None
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return []
    return raw


def normalize_multi_sampler_chain(data: Any) -> tuple[list[str], list[int], list[str]]:
    samplers_raw = _json_list_value(data, "samplers")
    if isinstance(samplers_raw, (list, tuple)):
        samplers = [str(item).strip() for item in samplers_raw if str(item).strip()]
    else:
        samplers = []
        for index in range(1, 4):
            value = str((data.get(f"sampler_{index}") if hasattr(data, "get") else None) or "").strip()
            if value:
                samplers.append(value)

    switch_raw = _json_list_value(data, "switch_ats")
    if isinstance(switch_raw, (list, tuple)):
        switch_ats = [_coerce_int(item, 0, minimum=0) for item in switch_raw if str(item).strip() != ""]
    else:
        switch_ats = []
        for index in range(1, len(samplers)):
            key = "switch_at" if index == 1 else f"switch_at_{index}"
            switch_ats.append(_coerce_int(data.get(key) if hasattr(data, "get") else None, 0, minimum=0))

    if len(samplers) < 2:
        raise ValueError("At least two sampler stages are required")
    if len(samplers) > 3:
        raise ValueError("At most three sampler stages are supported by the controller")
    if len(switch_ats) != len(samplers) - 1:
        raise ValueError(f"Expected {len(samplers) - 1} switch point(s) for {len(samplers)} sampler stages")
    if any(right < left for left, right in itertools.pairwise(switch_ats)):
        raise ValueError("Switch points must be in nondecreasing order")

    scheduler_raw = _json_list_value(data, "schedulers")
    if isinstance(scheduler_raw, (list, tuple)):
        schedulers = [str(item or "Automatic").strip() or "Automatic" for item in scheduler_raw]
    else:
        schedulers = []
        for index in range(1, len(samplers) + 1):
            value = data.get(f"scheduler_{index}") if hasattr(data, "get") else None
            schedulers.append(str(value or "Automatic").strip() or "Automatic")
    if len(schedulers) != len(samplers):
        raise ValueError(f"Expected {len(samplers)} scheduler value(s) for {len(samplers)} sampler stages")
    return samplers, switch_ats, schedulers


def multi_sampler_compat_payload(samplers: list[str], switch_ats: list[int], schedulers: list[str] | None = None, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"samplers": samplers, "switch_ats": switch_ats, **extra}
    for index, sampler in enumerate(samplers, start=1):
        payload[f"sampler_{index}"] = sampler
    if schedulers:
        payload["schedulers"] = schedulers
        for index, scheduler in enumerate(schedulers, start=1):
            payload[f"scheduler_{index}"] = scheduler
    for index, switch_at in enumerate(switch_ats, start=1):
        payload["switch_at" if index == 1 else f"switch_at_{index}"] = switch_at
    return payload


def prepare_multi_sampler_preview(*, samplers: list[str], switch_ats: list[int], schedulers: list[str]) -> dict[str, Any]:
    response = requests.post(
        f"{A1111_URL}/sdapi/v1/openclaw/multi-sampler/preview",
        json=multi_sampler_compat_payload(samplers, switch_ats, schedulers, run_id=f"controller-{int(time.time())}"),
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("error") or "failed to prepare multi-sampler preview")
    return data


def multi_sampler_snapshot_host_dir(snapshot_dir: str) -> Path:
    path = Path(str(snapshot_dir or ""))
    container_prefix = Path("/opt/stable-diffusion-webui/extensions")
    try:
        rel = path.relative_to(container_prefix)
        candidate = A1111_EXTENSIONS_ROOT / rel
    except ValueError:
        candidate = path

    try:
        root = MULTI_SAMPLER_SNAPSHOT_ROOT.resolve()
        resolved = candidate.resolve()
        if resolved == root or root in resolved.parents:
            return resolved
    except OSError:
        pass

    run_id = slugify_name(path.name or "multi-sampler")[:80]
    return MULTI_SAMPLER_SNAPSHOT_ROOT / run_id


def save_multi_sampler_custom(*, name: str, samplers: list[str], switch_ats: list[int], schedulers: list[str]) -> dict[str, Any]:
    response = requests.post(
        f"{A1111_URL}/sdapi/v1/openclaw/multi-sampler/custom",
        json=multi_sampler_compat_payload(samplers, switch_ats, schedulers, name=name),
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("error") or "failed to save custom multi-sampler")
    return data


def fetch_scheduler_choices() -> list[str]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/schedulers", timeout=20)
    response.raise_for_status()
    data = response.json()
    return [item.get("label") or item.get("name") for item in data if item.get("label") or item.get("name")]


def fetch_model_choices() -> list[str]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/sd-models", timeout=30)
    response.raise_for_status()
    return [item.get("title") or item.get("model_name") for item in response.json() if item.get("title") or item.get("model_name")]


def model_management_roots() -> dict[str, Path]:
    return {kind: path.expanduser() for kind, path in MODEL_MANAGEMENT_DIRS.items()}


def safe_model_management_file(kind: str, relative_path: Any) -> tuple[str, Path, Path]:
    model_kind = str(kind or "").strip().lower()
    roots = model_management_roots()
    if model_kind not in roots:
        raise ValueError("Unknown model kind")
    rel_text = str(relative_path or "").strip().replace("\\", "/")
    if not rel_text:
        raise ValueError("Model path is required")
    rel = Path(rel_text)
    if rel.is_absolute() or any(part in {"", ".", ".."} for part in rel.parts):
        raise ValueError("Model path must stay inside a managed model directory")
    if rel.suffix.lower() not in MODEL_MANAGEMENT_EXTENSIONS:
        raise ValueError("Only checkpoint, LoRA, and VAE model files may be deleted")
    root = roots[model_kind].resolve(strict=False)
    target = root / rel
    resolved_target = target.resolve(strict=False)
    try:
        resolved_target.relative_to(root)
    except ValueError as exc:
        raise ValueError("Model path escapes the managed model directory") from exc
    return model_kind, root, target


def list_managed_model_files(kinds: set[str] | None = None) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for kind, root in model_management_roots().items():
        if kinds is not None and kind not in kinds:
            continue
        root_resolved = root.resolve(strict=False)
        if not root.exists():
            continue
        for path in root.rglob("*"):
            try:
                path_stat = path.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(path_stat.st_mode) or path.suffix.lower() not in MODEL_MANAGEMENT_EXTENSIONS:
                continue
            resolved = path.resolve(strict=False)
            try:
                relative = resolved.relative_to(root_resolved).as_posix()
            except ValueError:
                continue
            files.append({
                "kind": kind,
                "relative_path": relative,
                "name": path.name,
                "size_bytes": path_stat.st_size,
                "modified_at": path_stat.st_mtime,
            })
    return sorted(files, key=lambda item: (str(item["kind"]), str(item["relative_path"]).lower()))


def delete_managed_model_file(kind: str, relative_path: Any) -> dict[str, Any]:
    model_kind, root, target = safe_model_management_file(kind, relative_path)
    try:
        stat_result = target.lstat()
    except FileNotFoundError as exc:
        raise FileNotFoundError("Managed model file not found") from exc
    if not stat.S_ISREG(stat_result.st_mode):
        raise ValueError("Managed model path is not a regular file")
    target.unlink()
    return {
        "kind": model_kind,
        "relative_path": target.relative_to(root).as_posix(),
        "size_bytes": stat_result.st_size,
    }


def fetch_current_model() -> str | None:
    try:
        return fetch_a1111_options().get("sd_model_checkpoint")
    except (requests.RequestException, ValueError):
        return None


def fetch_current_vae() -> str | None:
    try:
        return fetch_a1111_options().get("sd_vae")
    except (requests.RequestException, ValueError):
        return None


def fetch_current_checkpoints() -> dict[str, Any]:
    options = fetch_a1111_options()
    return {"current_model": options.get("sd_model_checkpoint"), "current_vae": options.get("sd_vae")}


def fetch_vae_choices() -> list[str]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/sd-vae", timeout=30)
    response.raise_for_status()
    choices = ["Automatic", "None"]
    for item in response.json():
        name = item.get("model_name")
        if name and name not in choices:
            choices.append(name)
    return choices



def model_merge_config_source_value(value: Any) -> str:
    choices = ["A, B or C", "B", "C", "Don't"]
    if isinstance(value, int) and 0 <= value < len(choices):
        return choices[value]
    text = str(value or "A, B or C").strip()
    return text if text in choices else "A, B or C"


def run_a1111_model_merge(payload: dict[str, Any]) -> dict[str, Any]:
    method = str(payload.get("interp_method") or "Weighted sum").strip()
    if method not in {"No interpolation", "Weighted sum", "Add difference"}:
        raise ValueError(f"Unsupported interpolation method: {method}")

    primary = str(payload.get("primary_model_name") or "").strip()
    secondary = str(payload.get("secondary_model_name") or "").strip()
    tertiary = str(payload.get("tertiary_model_name") or "").strip()
    if not primary:
        raise ValueError("Primary model A is required")
    if method in {"Weighted sum", "Add difference"} and not secondary:
        raise ValueError("Secondary model B is required for this merge method")
    if method == "Add difference" and not tertiary:
        raise ValueError("Tertiary model C is required for Add difference")

    available = set(fetch_model_choices())
    for label, model in (("primary", primary), ("secondary", secondary), ("tertiary", tertiary)):
        if model and model not in available:
            raise ValueError(f"Unknown {label} model: {model}")

    vae = str(payload.get("bake_in_vae") or "None").strip() or "None"
    if vae != "None" and vae not in set(fetch_vae_choices()):
        raise ValueError(f"Unknown VAE: {vae}")

    multiplier = _coerce_float(payload.get("multiplier"), math.nan)
    if payload.get("multiplier") is None:
        multiplier = 0.3
    if not math.isfinite(multiplier):
        raise ValueError("Multiplier must be a number")

    checkpoint_format = str(payload.get("checkpoint_format") or "safetensors").strip()
    if checkpoint_format not in {"ckpt", "safetensors"}:
        raise ValueError("Checkpoint format must be ckpt or safetensors")

    metadata_json = str(payload.get("metadata_json") or "{}").strip() or "{}"
    try:
        json.loads(metadata_json)
    except Exception as exc:
        raise ValueError(f"Metadata JSON is invalid: {exc}") from exc

    request_payload = {
        "primary_model_name": primary,
        "secondary_model_name": secondary,
        "tertiary_model_name": tertiary,
        "interp_method": method,
        "multiplier": multiplier,
        "save_as_half": _coerce_bool(payload.get("save_as_half"), False),
        "custom_name": str(payload.get("custom_name") or "").strip(),
        "checkpoint_format": checkpoint_format,
        "config_source": model_merge_config_source_value(payload.get("config_source")),
        "bake_in_vae": vae,
        "discard_weights": str(payload.get("discard_weights") or ""),
        "save_metadata": _coerce_bool(payload.get("save_metadata"), True),
        "add_merge_recipe": _coerce_bool(payload.get("add_merge_recipe"), True),
        "copy_metadata_fields": _coerce_bool(payload.get("copy_metadata_fields"), True),
        "metadata_json": metadata_json,
    }
    response = requests.post(
        f"{A1111_URL}/sdapi/v1/openclaw/model-merge",
        json=request_payload,
        timeout=_coerce_int(payload.get("timeout_seconds"), 3600, minimum=60, maximum=6 * 3600),
    )
    response.raise_for_status()
    result = response.json()
    if not result.get("ok"):
        raise RuntimeError(str(result.get("error") or "Model merge failed"))
    # A1111's merger reports its outcome as an HTML snippet; callers get plain text.
    message = re.sub(r"<[^>]+>", "", str(result.get("message") or "")).strip()
    if message.lower().startswith(("failed:", "error")):
        raise RuntimeError(message)
    return message


def fetch_model_info(model_name: str) -> dict[str, Any]:
    name = str(model_name or "").strip()
    if not name:
        raise ValueError("Primary model A is required")
    response = requests.get(f"{A1111_URL}/sdapi/v1/sd-models", timeout=45)
    response.raise_for_status()
    models = response.json()
    if not isinstance(models, list):
        raise RuntimeError("A1111 model list endpoint returned an unexpected response")
    for item in models:
        if not isinstance(item, dict):
            continue
        candidates = {
            str(item.get("title") or "").strip(),
            str(item.get("model_name") or "").strip(),
            str(item.get("filename") or "").strip(),
            Path(str(item.get("filename") or "")).name,
        }
        if name in candidates:
            return {
                "title": item.get("title"),
                "model_name": item.get("model_name"),
                "hash": item.get("hash"),
                "sha256": item.get("sha256"),
                "filename": item.get("filename"),
                "config": item.get("config"),
            }
    raise ValueError(f"Model info unavailable for: {name}")

def fetch_upscaler_choices() -> list[str]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/upscalers", timeout=30)
    response.raise_for_status()
    return [item.get("name") for item in response.json() if item.get("name")]


def installed_upscaler_index(name: str) -> int:
    """Position of ``name`` in A1111's upscaler list (scripts address upscalers by position; "None" is listed);
    ApiError when it is not installed, so a missing upscaler is never silently replaced."""
    try:
        choices = fetch_upscaler_choices()
    except (requests.RequestException, ValueError) as exc:
        raise ApiError(502, "A1111 upscaler list unavailable", str(exc)) from exc
    if name not in choices:
        raise ApiError(400, f"Upscaler not installed: {name}", f"A1111 lists: {', '.join(choices)}")
    return choices.index(name)


def normalize_ultimate_upscale_settings(form: Any) -> dict[str, Any]:
    redraw_modes = {"linear": 0, "chess": 1, "none": 2}
    seams_modes = {"none": 0, "band-pass": 1, "half-tile": 2, "half-tile-plus-intersections": 3}
    redraw_mode = str(form.get("upscale_redraw_mode") or "linear").strip().lower()
    seams_mode = str(form.get("upscale_seams_fix_type") or "none").strip().lower()
    return {
        "target_width": _coerce_int(form.get("upscale_target_width"), 4096, minimum=64, maximum=8192),
        "target_height": _coerce_int(form.get("upscale_target_height"), 4096, minimum=64, maximum=8192),
        "upscaler": (form.get("upscale_upscaler") or "Lanczos").strip() or "Lanczos",
        "tile_width": _coerce_int(form.get("upscale_tile_width"), 512, minimum=0, maximum=2048),
        "tile_height": _coerce_int(form.get("upscale_tile_height"), 0, minimum=0, maximum=2048),
        "mask_blur": _coerce_int(form.get("upscale_mask_blur"), 8, minimum=0, maximum=64),
        "padding": _coerce_int(form.get("upscale_padding"), 32, minimum=0, maximum=512),
        "denoising_strength": _coerce_float(form.get("upscale_denoising_strength"), 0.35, minimum=0.0, maximum=1.0),
        "redraw_mode": redraw_modes.get(redraw_mode, 0),
        "redraw_mode_name": redraw_mode if redraw_mode in redraw_modes else "linear",
        "seams_fix_type": seams_modes.get(seams_mode, 0),
        "seams_fix_type_name": seams_mode if seams_mode in seams_modes else "none",
        "seams_fix_denoise": _coerce_float(form.get("upscale_seams_fix_denoise"), 0.35, minimum=0.0, maximum=1.0),
        "seams_fix_width": _coerce_int(form.get("upscale_seams_fix_width"), 64, minimum=0, maximum=128),
        "seams_fix_mask_blur": _coerce_int(form.get("upscale_seams_fix_mask_blur"), 4, minimum=0, maximum=64),
        "seams_fix_padding": _coerce_int(form.get("upscale_seams_fix_padding"), 16, minimum=0, maximum=128),
        "save_upscaled": _coerce_bool(form.get("upscale_save_upscaled"), True),
    }


def apply_ultimate_upscale_payload(payload: dict[str, Any], settings: dict[str, Any]) -> None:
    """``settings`` from normalize_ultimate_upscale_settings plus ``upscaler_index`` (installed_upscaler_index)."""
    payload["script_name"] = "Ultimate SD upscale"
    payload["script_args"] = [
        None,
        settings["tile_width"],
        settings["tile_height"],
        settings["mask_blur"],
        settings["padding"],
        settings["seams_fix_width"],
        settings["seams_fix_denoise"],
        settings["seams_fix_padding"],
        settings["upscaler_index"],
        # The final pass is always saved (the controller publishes it); save_upscaled adds the redraw before a seams fix.
        settings["save_upscaled"] or settings["seams_fix_type"] == 0,
        settings["redraw_mode"],
        settings["seams_fix_type"] != 0,
        settings["seams_fix_mask_blur"],
        settings["seams_fix_type"],
        1,
        settings["target_width"],
        settings["target_height"],
        2.0,
    ]


def normalize_tiled_settings(form: Any) -> dict[str, Any]:
    method = str(form.get("tiled_method") or "Mixture of Diffusers").strip()
    if method not in {"Mixture of Diffusers", "MultiDiffusion"}:
        method = "Mixture of Diffusers"
    return {
        "target_width": _coerce_int(form.get("tiled_target_width"), 2048, minimum=256, maximum=8192),
        "target_height": _coerce_int(form.get("tiled_target_height"), 2048, minimum=256, maximum=8192),
        "method": method,
        "latent_tile_width": _coerce_int(form.get("tiled_latent_tile_width"), 96, minimum=16, maximum=256),
        "latent_tile_height": _coerce_int(form.get("tiled_latent_tile_height"), 96, minimum=16, maximum=256),
        "latent_tile_overlap": _coerce_int(form.get("tiled_latent_tile_overlap"), 32, minimum=0, maximum=256),
        "tile_batch_size": _coerce_int(form.get("tiled_tile_batch_size"), 4, minimum=1, maximum=8),
        "denoising_strength": _coerce_float(form.get("tiled_denoising_strength"), 0.35, minimum=0.0, maximum=1.0),
        "upscaler": (form.get("tiled_upscaler") or "None").strip() or "None",
        "scale_factor": _coerce_float(form.get("tiled_scale_factor"), 2.0, minimum=1.0, maximum=8.0),
        "noise_inverse": _coerce_bool(form.get("tiled_noise_inverse"), False),
        "noise_inverse_steps": _coerce_int(form.get("tiled_noise_inverse_steps"), 10, minimum=1, maximum=200),
        "noise_inverse_retouch": _coerce_float(form.get("tiled_noise_inverse_retouch"), 1.0, minimum=1.0, maximum=100.0),
        "noise_inverse_renoise_strength": _coerce_float(form.get("tiled_noise_inverse_renoise_strength"), 1.0, minimum=0.0, maximum=2.0),
        "noise_inverse_renoise_kernel": _coerce_int(form.get("tiled_noise_inverse_renoise_kernel"), 64, minimum=2, maximum=512),
        "control_tensor_cpu": _coerce_bool(form.get("tiled_control_tensor_cpu"), False),
        "enable_bbox_control": False,
        "draw_background": False,
        "causal_layers": False,
        "tiled_vae": _coerce_bool(form.get("tiled_vae"), True),
        "vae_encoder_tile_size": _coerce_int(form.get("tiled_vae_encoder_tile_size"), 3072, minimum=256, maximum=4096),
        "vae_decoder_tile_size": _coerce_int(form.get("tiled_vae_decoder_tile_size"), 192, minimum=48, maximum=512),
        "vae_to_gpu": _coerce_bool(form.get("tiled_vae_to_gpu"), True),
        "vae_fast_decoder": _coerce_bool(form.get("tiled_vae_fast_decoder"), True),
        "vae_fast_encoder": _coerce_bool(form.get("tiled_vae_fast_encoder"), True),
        "vae_color_fix": _coerce_bool(form.get("tiled_vae_color_fix"), False),
    }


def tiled_diffusion_script_args(settings: dict[str, Any]) -> list[Any]:
    bbox_default = [False, 0.4, 0.4, 0.2, 0.2, "", "", "Background", 0.2, -1]
    bbox_controls = bbox_default * 8
    return [
        True,
        settings["method"],
        False,
        False,
        settings["target_width"],
        settings["target_height"],
        settings["latent_tile_width"],
        settings["latent_tile_height"],
        settings["latent_tile_overlap"],
        settings["tile_batch_size"],
        settings["upscaler"],
        settings["scale_factor"],
        settings["noise_inverse"],
        settings["noise_inverse_steps"],
        settings["noise_inverse_retouch"],
        settings["noise_inverse_renoise_strength"],
        settings["noise_inverse_renoise_kernel"],
        settings["control_tensor_cpu"],
        settings["enable_bbox_control"],
        settings["draw_background"],
        settings["causal_layers"],
        *bbox_controls,
    ]


def tiled_vae_script_args(settings: dict[str, Any]) -> list[Any]:
    return [
        settings["tiled_vae"],
        settings["vae_encoder_tile_size"],
        settings["vae_decoder_tile_size"],
        settings["vae_to_gpu"],
        settings["vae_fast_decoder"],
        settings["vae_fast_encoder"],
        settings["vae_color_fix"],
    ]


def apply_tiled_payload(payload: dict[str, Any], settings: dict[str, Any]) -> None:
    payload.setdefault("alwayson_scripts", {})["tiled diffusion"] = {"args": tiled_diffusion_script_args(settings)}
    payload.setdefault("alwayson_scripts", {})["tiled vae"] = {"args": tiled_vae_script_args(settings)}


def persist_selected_checkpoint_setting(parameter_key: str, summary_key: str, value: str) -> dict[str, Any]:
    """Record a model/VAE switch in both the infotext parameters and the settings summary."""
    with locked_state() as state:
        state.setdefault("parameters", {})[parameter_key] = value
        last_settings = state.setdefault("last_settings", {})
        if isinstance(last_settings, dict):
            last_settings[summary_key] = value
    return state



def summarize_lora_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        metadata = {}
    top_tags: list[dict[str, Any]] = []
    tag_frequency = metadata.get("ss_tag_frequency")
    if isinstance(tag_frequency, dict):
        counts: dict[str, int] = {}
        for group in tag_frequency.values():
            if isinstance(group, dict):
                for tag, count in group.items():
                    tag = str(tag).strip()
                    if not tag or len(tag) > 96:
                        continue
                    try:
                        counts[tag] = counts.get(tag, 0) + int(count)
                    except (TypeError, ValueError):
                        counts[tag] = counts.get(tag, 0) + 1
        top_tags = [{"tag": tag, "count": count} for tag, count in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:12]]
    keys = [
        "modelspec.title",
        "modelspec.resolution",
        "modelspec.architecture",
        "modelspec.date",
        "ss_base_model_version",
        "ss_network_dim",
        "ss_network_alpha",
        "ss_clip_skip",
        "ss_num_train_images",
        "sshs_legacy_hash",
        "sshs_model_hash",
        "ss_training_comment",
    ]
    fields = {key: metadata.get(key) for key in keys if metadata.get(key) not in (None, "", {}, [])}
    return {"fields": fields, "top_tags": top_tags, "metadata_key_count": len(metadata)}



@functools.cache
def load_settings_schema() -> tuple[dict[str, Any], ...]:
    """The bundled A1111 settings schema (static, shipped with the controller)."""
    data = json.loads(SETTINGS_SCHEMA_FILE.read_text(encoding="utf-8"))
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise RuntimeError(f"{SETTINGS_SCHEMA_FILE} has no settings list")
    return tuple(item for item in items if isinstance(item, dict) and item.get("key"))


def setting_label_from_key(key: str) -> str:
    return str(key).replace("_", " ").strip().capitalize()


def fetch_a1111_options(*, timeout: float = 45) -> dict[str, Any]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/options", timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, dict) else {}


def _fetch_named_items(path: str) -> list[str]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/{path}", timeout=20)
    response.raise_for_status()
    return [item.get("name") for item in response.json() if item.get("name")]


def fetch_settings_choice_overrides() -> tuple[dict[str, list[Any]], dict[str, str]]:
    """Live choice lists for settings whose valid values depend on installed models.

    A failed lookup leaves that setting without choices (free-form) and is reported in errors.
    """
    fetched, errors = _parallel_fetch({
        "sd_model_checkpoint": (fetch_model_choices, []),
        "sd_vae": (fetch_vae_choices, []),
        "upscalers": (fetch_upscaler_choices, []),
        "face_restoration_model": (lambda: _fetch_named_items("face-restorers"), []),
        "realesrgan_enabled_models": (lambda: _fetch_named_items("realesrgan-models"), []),
    })
    upscalers = fetched.pop("upscalers")
    fetched["upscaler_for_img2img"] = upscalers
    return {key: value for key, value in fetched.items() if value}, errors


def merged_settings_schema(options: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    schema = load_settings_schema()
    seen = {item.get("key") for item in schema}
    choice_overrides, errors = fetch_settings_choice_overrides()
    merged: list[dict[str, Any]] = []
    for item in schema:
        entry = dict(item)
        key = str(entry.get("key") or "")
        if key in choice_overrides:
            entry["choices"] = choice_overrides[key]
        if key in options:
            entry["value_type"] = type(options.get(key)).__name__
        merged.append(entry)
    for key, value in sorted(options.items(), key=lambda kv: kv[0].lower()):
        if key in seen or key.startswith("_"):
            continue
        merged.append({
            "key": key,
            "label": setting_label_from_key(key),
            "default": None,
            "section_id": "a1111-extra",
            "section": "Other live settings",
            "category_id": "other",
            "category": "Other",
            "component": None,
            "choices": None,
            "minimum": None,
            "maximum": None,
            "step": None,
            "visible": True,
            "comment": "Live A1111 setting not present in the bundled settings schema.",
            "restrict_api": False,
            "value_type": type(value).__name__,
        })
    return merged, errors


def _raise_for_a1111_status(response: requests.Response) -> None:
    """raise_for_status() with A1111's own reason (its JSON ``detail``, or ``errors`` for an unexpected exception)."""
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        try:
            body = response.json()
        except ValueError:
            body = None
        reason = (body.get("detail") or body.get("errors")) if isinstance(body, dict) else None
        if not reason:
            raise
        raise requests.HTTPError(f"A1111 answered {response.status_code}: {reason}", response=response) from exc


def set_a1111_options(changes: dict[str, Any]) -> None:
    """POST option changes. A1111 applies them in order: when one fails or is refused, the error names it and the ones
    already applied, which stay applied. The timeout covers a checkpoint load or a requantize."""
    _raise_for_a1111_status(requests.post(f"{A1111_URL}/sdapi/v1/options", json=changes, timeout=240))


def load_model_converter_state() -> dict[str, Any]:
    with MODEL_CONVERTER_LOCK:
        return _load_job_state(MODEL_CONVERTER_STATE_FILE, lambda: {"active": False, "started_at": None, "finished_at": None, "result": "", "error": None, "request": None})


def save_model_converter_state(state: dict[str, Any]) -> None:
    with MODEL_CONVERTER_LOCK:
        _save_job_state(MODEL_CONVERTER_STATE_FILE, state)


def fetch_model_converter_options() -> dict[str, Any]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/openclaw/model-converter/options", timeout=45)
    response.raise_for_status()
    data = response.json()
    if not data.get("ok", False):
        raise RuntimeError(data.get("error") or "A1111 model converter options endpoint failed")
    return {
        "models": data.get("models") or [],
        "loras": data.get("loras") or [],
        "vaes": data.get("vaes") or ["None"],
        "precisions": data.get("precisions") or list(CONVERTER_PRECISIONS),
        "lora_precisions": data.get("lora_precisions") or list(CONVERTER_LORA_PRECISIONS),
        "pruning_methods": data.get("pruning_methods") or list(CONVERTER_PRUNING_METHODS),
        "formats": data.get("formats") or list(CONVERTER_FORMATS),
        "part_actions": data.get("part_actions") or list(CONVERTER_PART_ACTIONS),
        "component_precisions": data.get("component_precisions") or list(CONVERTER_COMPONENT_PRECISIONS),
    }


CONVERTER_FORMATS = ("safetensors", "ckpt")
CONVERTER_PRECISIONS = ("fp32", "fp16", "bf16", "float8_e4m3fn", "float8_e5m2")
CONVERTER_LORA_PRECISIONS = ("fp32", "fp16", "bf16")
CONVERTER_PRUNING_METHODS = ("disabled", "no-ema", "ema-only")
CONVERTER_PART_ACTIONS = ("convert", "copy", "delete")
CONVERTER_COMPONENT_PRECISIONS = ("inherit", *CONVERTER_PRECISIONS)


def normalize_model_converter_payload(request_payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a conversion request; ValueError describes the first invalid field."""

    def choice(key: str, default: str, allowed: tuple[str, ...], label: str) -> str:
        value = str(request_payload.get(key) or default)
        if value not in allowed:
            raise ValueError(f"Unsupported {label}: {value}")
        return value

    formats = [fmt for fmt in (request_payload.get("formats") or ["safetensors"]) if fmt in CONVERTER_FORMATS]
    if not formats:
        raise ValueError("Choose at least one output format")
    mode = choice("mode", "checkpoint", ("checkpoint", "lora"), "converter mode")
    precision = choice("precision", "fp16", CONVERTER_PRECISIONS, "precision")
    lora_precision = choice("lora_precision", "bf16", CONVERTER_LORA_PRECISIONS, "LoRA precision")
    pruning = choice("pruning", "disabled", CONVERTER_PRUNING_METHODS, "pruning method")
    source_key = "lora" if mode == "lora" else "model"
    if not str(request_payload.get(source_key) or "").strip():
        raise ValueError(f"Choose a {'LoRA' if mode == 'lora' else 'model'} to convert")

    def part_action(key: str) -> str:
        return choice(key, "convert", CONVERTER_PART_ACTIONS, f"{key} action")

    def part_precision(key: str) -> str:
        return choice(key, "inherit", CONVERTER_COMPONENT_PRECISIONS, f"{key.replace('_', ' ')}")

    return {
        "mode": mode,
        "model": str(request_payload.get("model") or ""),
        "lora": str(request_payload.get("lora") or ""),
        "lora_precision": lora_precision,
        "formats": formats,
        "precision": precision,
        "pruning": pruning,
        "custom_name": str(request_payload.get("custom_name") or "").strip(),
        "bake_in_vae": str(request_payload.get("bake_in_vae") or "None"),
        "unet": part_action("unet"),
        "clip": part_action("clip"),
        "vae": part_action("vae"),
        "other": part_action("other"),
        "unet_precision": part_precision("unet_precision"),
        "clip_precision": part_precision("clip_precision"),
        "vae_precision": part_precision("vae_precision"),
        "other_precision": part_precision("other_precision"),
        "fix_clip": _coerce_bool(request_payload.get("fix_clip"), False),
        "force_position_id": _coerce_bool(request_payload.get("force_position_id"), True),
        "delete_known_junk_data": _coerce_bool(request_payload.get("delete_known_junk_data"), False),
    }


def run_model_converter_job(payload: dict[str, Any], request_payload: dict[str, Any]) -> None:
    """Background conversion of a validated payload; the route has already recorded the job as active."""
    started_at = float(load_model_converter_state().get("started_at") or time.time())
    try:
        with long_runtime_job("Model conversion"):
            response = requests.post(f"{A1111_URL}/sdapi/v1/openclaw/model-converter/convert", json=payload, timeout=7200)
            response.raise_for_status()
            data = response.json()
        if not data.get("ok", False):
            raise RuntimeError(data.get("error") or "A1111 model converter failed")
        # The converter refreshes A1111's checkpoint/LoRA/VAE lists itself.
        invalidate_runtime_caches()
        save_model_converter_state({
            "active": False,
            "started_at": started_at,
            "finished_at": time.time(),
            "duration_seconds": round(time.time() - started_at, 3),
            "result": str(data.get("result") or "").strip(),
            "error": None,
            "request": request_payload,
            "resolved": payload,
        })
    except Exception as exc:
        app.logger.exception("Model conversion failed")
        save_model_converter_state({"active": False, "started_at": started_at, "finished_at": time.time(), "duration_seconds": round(time.time() - started_at, 3), "result": "", "error": str(exc), "request": request_payload})


def fetch_lora_index() -> list[dict[str, Any]]:
    """Name/alias/path of every LoRA A1111 knows (no metadata summaries or notes)."""
    response = requests.get(f"{A1111_URL}/sdapi/v1/loras", timeout=30)
    response.raise_for_status()
    return [{"name": item["name"], "alias": item.get("alias") or item["name"], "path": item.get("path")} for item in response.json() if item.get("name")]


def collapse_lora_listing(items: list[dict[str, Any]], notes: dict[str, Any]) -> list[dict[str, Any]]:
    """The LoRA picker shows one entry per root name (see lora_root_name): X_FIX when installed, else X, else the
    fewest-suffix copy. The others are listed in the shown entry's ``hidden_names`` so the UI still resolves a
    reference to them (prompt tags, saved selections). The shown entry's ``notes`` merge every name's notes, the
    shown name's last, because notes are keyed by name and saved under whichever entry was shown at the time.
    Server-side resolution (lora_choice_map) keeps seeing every file."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        groups.setdefault(lora_root_name(item["name"]), []).append(item)
    out = []
    for root, group in groups.items():
        shown = min(group, key=lambda item: (item["name"] != lora_fix_name(root), lora_fix_suffix_count(item["name"]), item["name"]))
        hidden = [item["name"] for item in group if item is not shown]
        merged_notes: dict[str, Any] = {}
        for name in sorted(hidden, key=lambda name: (lora_fix_suffix_count(name), name)) + [shown["name"]]:
            if isinstance(notes.get(name), dict):
                merged_notes.update(notes[name])
        out.append({**shown, "notes": merged_notes, **({"hidden_names": hidden} if hidden else {})})
    return out


def fetch_lora_choices() -> list[dict[str, Any]]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/loras", timeout=30)
    response.raise_for_status()
    notes = load_state().get("lora_notes") or {}
    out: list[dict[str, Any]] = []
    for item in response.json():
        name = item.get("name")
        if not name:
            continue
        out.append({
            "name": name,
            "alias": item.get("alias") or name,
            "path": item.get("path"),
            # A1111's API metadata already carries the safetensors header metadata.
            "metadata": summarize_lora_metadata(item.get("metadata") or {}),
        })
    return collapse_lora_listing(out, notes)


LORA_NORMALIZATION_OPTIONS_VERSION = "2026-06-23.1"
LORA_FIX_SUFFIX = "_FIX"
LORA_FIX_TEMP_SUFFIX = "_FIX.__openclaw_tmp"
# The converter's LoRA mode reads only these fields (sd-webui-model-converter convert_lora).
LORA_NORMALIZATION_DEFAULTS = {
    "mode": "lora",
    "lora_precision": "bf16",
    "delete_known_junk_data": True,
}


def load_lora_normalization_index() -> dict[str, Any]:
    data = _load_json_file(LORA_NORMALIZATION_INDEX_FILE, dict)
    data.setdefault("version", 1)
    data.setdefault("options_version", LORA_NORMALIZATION_OPTIONS_VERSION)
    data.setdefault("entries", {})
    return data


def save_lora_normalization_index(index: dict[str, Any]) -> None:
    index["options_version"] = LORA_NORMALIZATION_OPTIONS_VERSION
    _atomic_write_json(LORA_NORMALIZATION_INDEX_FILE, index)


def load_lora_normalization_state() -> dict[str, Any]:
    with LORA_NORMALIZATION_LOCK:
        return _load_job_state(LORA_NORMALIZATION_STATE_FILE, lambda: {"active": False, "started_at": None, "finished_at": None, "result": None, "error": None})


def save_lora_normalization_state(state: dict[str, Any]) -> None:
    with LORA_NORMALIZATION_LOCK:
        _save_job_state(LORA_NORMALIZATION_STATE_FILE, state)


# Naming invariant: a normalized LoRA is named <root>_FIX with exactly one suffix, where <root> (the name with
# every trailing _FIX removed) is the original. X, X_FIX and X_FIX_FIX all denote root X; a file whose stem ends
# in _FIX is never a conversion source, so no output is ever named with more than one suffix.
def lora_root_name(name: str) -> str:
    name = str(name or "").strip().strip("/")
    # A file literally named "_FIX" (or "dir/_FIX") is its own root, so a root is never empty.
    while name.endswith(LORA_FIX_SUFFIX) and name[: -len(LORA_FIX_SUFFIX)].rstrip("/") == name[: -len(LORA_FIX_SUFFIX)] != "":
        name = name[: -len(LORA_FIX_SUFFIX)]
    return name


def lora_fix_suffix_count(name: str) -> int:
    name = str(name or "").strip().strip("/")
    return (len(name) - len(lora_root_name(name))) // len(LORA_FIX_SUFFIX)


def lora_fix_name(name: str) -> str:
    """The single-suffix fixed name of a LoRA in any form (X, X_FIX, X_FIX_FIX… all give X_FIX)."""
    root = lora_root_name(name)
    if not root:
        raise ValueError("LoRA name is required")
    return f"{root}{LORA_FIX_SUFFIX}"


def lora_file_stem(path: str | Path) -> str:
    """A LoRA file's A1111 name (its file name without the model extension)."""
    return re.sub(r"\.(safetensors|ckpt|pt)$", "", Path(str(path or "")).name, flags=re.IGNORECASE)


def lora_temp_name(name: str) -> str:
    return f"{str(name or '').strip().strip('/')}{LORA_FIX_TEMP_SUFFIX}-{int(time.time() * 1000)}"


def _fixed_name_from_temp(stem: str) -> str | None:
    root, marker, stamp = stem.rpartition(f"{LORA_FIX_TEMP_SUFFIX}-")
    if root and marker and stamp.isascii() and stamp.isdecimal():
        return f"{root}{LORA_FIX_SUFFIX}"
    return None


def lora_host_path(path: str | Path) -> Path:
    raw = Path(str(path or "")).expanduser()
    try:
        return A1111_LORA_ROOT / raw.relative_to(A1111_CONTAINER_LORA_ROOT)
    except ValueError:
        return raw


_FILE_DIGEST_CACHE: dict[tuple[Path, str], str] = {}
_FILE_DIGEST_CACHE_LOCK = threading.Lock()
_FILE_DIGEST_CACHE_MAX = 512


def lora_file_digest(path: str | Path) -> str:
    """Cache the hash only for the revision of the file actually read."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        return _lora_stream_digest(fh, file_path, _file_revision(os.fstat(fh.fileno())))


def _lora_stream_digest(fh: BinaryIO, path: Path, revision: str) -> str:
    key = (path, revision)
    with _FILE_DIGEST_CACHE_LOCK:
        cached = _FILE_DIGEST_CACHE.get(key)
    if cached is not None:
        return cached
    fh.seek(0)
    digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if _file_revision(os.fstat(fh.fileno())) != revision or _file_revision(path.stat()) != revision:
        raise OSError(f"LoRA changed while hashing: {path}")
    with _FILE_DIGEST_CACHE_LOCK:
        if len(_FILE_DIGEST_CACHE) >= _FILE_DIGEST_CACHE_MAX:
            _FILE_DIGEST_CACHE.pop(next(iter(_FILE_DIGEST_CACHE)))
        _FILE_DIGEST_CACHE[key] = digest
    return digest


# The LoRA share is NFSv3 from a NAS that stores whole-second times: a file's mtime reads with sub-second precision
# while the client still caches it after a write, and truncated once the server's value is read back. Index entries
# recorded at write time therefore compare within the server's one-second granularity.
LORA_MTIME_TOLERANCE_SECONDS = 1.0


def lora_mtime_matches(recorded: Any, current: float) -> bool:
    return abs(float(recorded or 0) - float(current)) < LORA_MTIME_TOLERANCE_SECONDS


def lora_stat(path: str | Path) -> dict[str, Any]:
    st = Path(path).stat()
    return {"size": st.st_size, "mtime": st.st_mtime}


def ensure_lora_artifact_readable(path: str | Path) -> None:
    """Make a converter-written LoRA readable; only files inside the LoRA root are ever chmod-ed."""
    file_path = Path(path)
    try:
        with file_path.open("rb") as fh:
            fh.read(1)
        return
    except PermissionError:
        pass
    resolved = file_path.resolve()
    root = A1111_LORA_ROOT.resolve()
    if root not in resolved.parents or resolved.suffix.lower() != ".safetensors":
        raise PermissionError(f"{file_path} is not readable and is outside {root}")
    subprocess.run(["sudo", "-n", "chmod", "a+r", str(resolved)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)


def lora_choice_map(choices: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in choices if choices is not None else fetch_lora_index():
        name = str(item.get("name") or "").strip()
        if name:
            out[name] = item
        alias = str(item.get("alias") or "").strip()
        if alias and alias not in out:
            out[alias] = item
    return out


# safetensors dtype -> (numpy dtype of the stored element, bytes per element)
SAFETENSORS_DTYPES = {"F32": ("<f4", 4), "F16": ("<f2", 2), "BF16": ("<u2", 2)}


def read_safetensors_header(path: str | Path) -> tuple[dict[str, Any], bytes]:
    with Path(path).open("rb") as fh:
        return _read_safetensors_header(fh)


def _read_safetensors_header(fh: BinaryIO) -> tuple[dict[str, Any], bytes]:
    raw_size = fh.read(8)
    if len(raw_size) != 8:
        raise ValueError("safetensors header is truncated")
    (header_size,) = struct.unpack("<Q", raw_size)
    if header_size <= 0 or header_size > 100 * 1024 * 1024:
        raise ValueError("safetensors header size is invalid")
    header_bytes = fh.read(header_size)
    if len(header_bytes) != header_size:
        raise ValueError("safetensors header is truncated")
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not an object")
    return header, header_bytes


def safetensors_tensor_entries(header: dict[str, Any]) -> dict[str, dict[str, Any]]:
    entries = {key: value for key, value in header.items() if key != "__metadata__"}
    if any(not isinstance(value, dict) for value in entries.values()):
        raise ValueError("safetensors tensor descriptor is not an object")
    return entries


def check_safetensors_extents(header: dict[str, Any], data_size: int) -> None:
    """Every tensor's byte range must lie inside the data section and match its dtype × shape."""
    ranges = []
    for key, spec in safetensors_tensor_entries(header).items():
        offsets = spec.get("data_offsets")
        shape = spec.get("shape")
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(type(value) is int for value in offsets)
                and isinstance(shape, list) and all(type(dim) is int and dim >= 0 for dim in shape)
                and isinstance(spec.get("dtype"), str) and spec["dtype"]):
            raise ValueError(f"tensor {key} has an invalid layout")
        start, end = offsets
        if not 0 <= start <= end <= data_size:
            raise ValueError(f"tensor {key} data lies outside the file")
        dtype = SAFETENSORS_DTYPES.get(str(spec.get("dtype")))
        if dtype is not None and end - start != math.prod(shape) * dtype[1]:
            raise ValueError(f"tensor {key} byte length does not match its dtype and shape")
        ranges.append((start, end))
    # Every payload byte is assigned exactly once. Sort equal starts by end so empty tensors are legal.
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError("safetensors tensor data has a gap or overlap")
        cursor = end
    if cursor != data_size:
        raise ValueError("safetensors file contains unassigned data")


def validate_lora_safetensors(path: str | Path, *, verify_digest: bool = True) -> dict[str, Any]:
    file_path = Path(path)
    if file_path.suffix.lower() != ".safetensors":
        raise ValueError("normalized LoRA output must be a safetensors file")
    ensure_lora_artifact_readable(file_path)
    header, header_bytes = read_safetensors_header(file_path)
    tensor_count = len(safetensors_tensor_entries(header))
    if tensor_count <= 0:
        raise ValueError("safetensors file has no tensors")
    file_info = lora_stat(file_path)
    check_safetensors_extents(header, file_info["size"] - 8 - len(header_bytes))
    result = {"tensor_count": tensor_count, **file_info}
    if verify_digest:
        result["sha256"] = lora_file_digest(file_path)
    return result


def _load_tensor_f32(fh: Any, data_start: int, spec: dict[str, Any]) -> Any:
    import numpy as np

    dtype = str(spec.get("dtype"))
    if dtype not in SAFETENSORS_DTYPES:
        raise ValueError(f"Unsupported LoRA tensor dtype: {dtype}")
    start, end = spec["data_offsets"]
    fh.seek(data_start + start)
    raw = fh.read(end - start)
    if len(raw) != end - start:
        raise ValueError("LoRA tensor data is truncated")
    array = np.frombuffer(raw, dtype=SAFETENSORS_DTYPES[dtype][0])
    if dtype == "BF16":
        array = (array.astype(np.uint32) << 16).view(np.float32)
    return array.astype(np.float32).reshape(spec["shape"])


def _encode_tensor(array: Any, dtype: str) -> bytes:
    import numpy as np

    values = np.ascontiguousarray(array, dtype=np.float32)
    if dtype == "F32":
        return values.astype("<f4").tobytes()
    if dtype == "F16":
        return values.astype("<f2").tobytes()
    if dtype == "BF16":
        # Round to nearest even (as torch does); NaNs stay quiet NaNs.
        bits = values.view(np.uint32)
        rounded = ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        rounded[np.isnan(values)] = 0x7FC0
        return rounded.astype("<u2").tobytes()
    raise ValueError(f"Unsupported LoRA tensor dtype: {dtype}")


def write_safetensors(path: Path, tensors: dict[str, tuple[dict[str, Any], bytes]], metadata: dict[str, str]) -> None:
    """Write a safetensors file the way the reference writer lays it out.

    The header is space-padded to a multiple of 8 bytes and tensors are ordered by
    element size (largest first), so every tensor starts suitably aligned.
    """
    order = sorted(tensors, key=lambda key: (-SAFETENSORS_DTYPES.get(str(tensors[key][0]["dtype"]), ("", 1))[1], key))
    header: dict[str, Any] = {"__metadata__": metadata}
    offset = 0
    for key in order:
        spec, raw = tensors[key]
        header[key] = {"dtype": spec["dtype"], "shape": spec["shape"], "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for key in order:
            fh.write(tensors[key][1])
        fh.flush()
        os.fsync(fh.fileno())


def sanitize_lora_output_stem(value: Any) -> str:
    name = str(value or "").strip().replace("\\", "/").split("/")[-1]
    name = re.sub(r"\.safetensors$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    if not name:
        raise ValueError("Output name is required")
    name = name[:160]
    if name.endswith(LORA_FIX_SUFFIX):
        raise ValueError("Output name should not end in _FIX")
    return name


def resolve_lora_choice_path(name: str, available: dict[str, dict[str, Any]]) -> Path:
    entry = available.get(str(name or "").strip())
    if not entry or not entry.get("path"):
        raise ValueError(f"Unknown LoRA: {name}")
    path = lora_host_path(str(entry["path"]))
    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"LoRA must be a safetensors file: {name}")
    if not path.exists():
        raise ValueError(f"LoRA file is missing: {name}")
    return path


# Metadata copied from source A that would misidentify the merged file: A1111 uses
# ss_output_name as the LoRA alias and the sshs hashes as its "Lora hashes".
LORA_MERGE_IDENTITY_KEYS = ("sshs_model_hash", "sshs_legacy_hash", "ss_output_name", "modelspec.title", "ss_network_dim", "ss_network_alpha")


def build_lora_merge_metadata(meta_a: dict[str, Any], payload: dict[str, Any], source_a: Path, source_b: Path, output_stem: str, ranks: set[int], source_hashes: list[str]) -> dict[str, str]:
    metadata: dict[str, Any] = dict(meta_a) if _coerce_bool(payload.get("copy_metadata"), True) else {}
    for key in list(metadata):
        if key in LORA_MERGE_IDENTITY_KEYS or key.startswith("openclaw.merge."):
            del metadata[key]
    metadata.update({"ss_output_name": output_stem, "modelspec.title": output_stem})
    if len(ranks) == 1:
        # Every merged module has rank == alpha (scales are baked into the factors).
        metadata["ss_network_dim"] = metadata["ss_network_alpha"] = str(next(iter(ranks)))
    if source_hashes:
        metadata.update({
            "openclaw.merge.type": "lora-weighted-sum",
            "openclaw.merge.method": "rank-concatenation",
            "openclaw.merge.source_a": source_a.name,
            "openclaw.merge.source_b": source_b.name,
            "openclaw.merge.ratio_b": str(_coerce_float(payload.get("ratio"), 0.5, minimum=0.0, maximum=1.0)),
            "openclaw.merge.source_a_sha256": source_hashes[0],
            "openclaw.merge.source_b_sha256": source_hashes[1],
            "openclaw.merge.created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
    if _coerce_bool(payload.get("delete_known_junk_data"), True):
        for key in list(metadata.keys()):
            if str(key).startswith(("ss_dataset_dirs", "ss_reg_dataset_dirs", "ss_tag_frequency")):
                metadata.pop(key, None)
    return {str(key): value if isinstance(value, str) else json.dumps(value, sort_keys=True) for key, value in metadata.items()}


_LORA_MODULE_ROLES = ((".lora_up.weight", "up"), (".lora_down.weight", "down"), (".alpha", "alpha"))


def _lora_modules(path: Path, header: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """module prefix -> {"up"/"down"/"alpha": tensor spec} for a standard (kohya lora_up/lora_down) LoRA."""
    modules: dict[str, dict[str, dict[str, Any]]] = {}
    for key, spec in safetensors_tensor_entries(header).items():
        for suffix, role in _LORA_MODULE_ROLES:
            if key.endswith(suffix):
                modules.setdefault(key[: -len(suffix)], {})[role] = spec
                break
        else:
            raise ValueError(f"{path.name}: tensor {key} is not a standard lora_up/lora_down/alpha weight; only standard LoRAs can be merged exactly")
    for prefix, roles in modules.items():
        if "up" not in roles or "down" not in roles:
            raise ValueError(f"{path.name}: LoRA module {prefix} is missing its up or down weight")
    return modules


def merge_lora_safetensors(payload: dict[str, Any]) -> dict[str, Any]:
    """Exact weighted sum of two LoRAs: ΔW = (1 - r)·ΔW_A + r·ΔW_B.

    Each module's factors are concatenated along the rank axis with the per-LoRA
    scale (weight × alpha / rank) split evenly between up and down, and alpha is
    set to the combined rank so A1111 applies the result with scale 1. The merged
    rank is rank_A + rank_B.
    """
    import numpy as np

    source_a_name = str(payload.get("source_a") or payload.get("lora_a") or "").strip()
    source_b_name = str(payload.get("source_b") or payload.get("lora_b") or "").strip()
    if not source_a_name:
        raise ValueError("Source LoRA A is required")
    if not source_b_name:
        raise ValueError("Source LoRA B is required")
    ratio_b = _coerce_float(payload.get("ratio"), 0.5, minimum=0.0, maximum=1.0)
    output_stem = sanitize_lora_output_stem(payload.get("custom_name"))
    available = lora_choice_map()
    source_a = resolve_lora_choice_path(source_a_name, available)
    source_b = resolve_lora_choice_path(source_b_name, available)
    if source_a.resolve() == source_b.resolve():
        raise ValueError("Choose two different source LoRAs")
    output_path = source_a.with_name(f"{output_stem}.safetensors")
    if output_path.resolve() in {source_a.resolve(), source_b.resolve()}:
        raise ValueError("The output name would overwrite a source LoRA")
    overwrite = _coerce_bool(payload.get("overwrite"), False)
    if output_path.exists() and not overwrite:
        raise ValueError(f"Output already exists: {output_path.name}")

    sources = []
    merged: dict[str, tuple[dict[str, Any], bytes]] = {}
    ranks: set[int] = set()
    with contextlib.ExitStack() as opened:
        for path, weight in ((source_a, 1.0 - ratio_b), (source_b, ratio_b)):
            fh = opened.enter_context(path.open("rb"))
            st = os.fstat(fh.fileno())
            header, header_bytes = _read_safetensors_header(fh)
            data_start = 8 + len(header_bytes)
            check_safetensors_extents(header, st.st_size - data_start)
            sources.append({"path": path, "fh": fh, "revision": _file_revision(st), "weight": weight,
                            "header": header, "data_start": data_start, "modules": _lora_modules(path, header)})

        for prefix in sorted(set(sources[0]["modules"]) | set(sources[1]["modules"])):
            ups, downs, dtypes = [], [], set()
            for source in sources:
                roles = source["modules"].get(prefix)
                if roles is None or source["weight"] == 0.0:
                    continue
                fh = source["fh"]
                up = _load_tensor_f32(fh, source["data_start"], roles["up"])
                down = _load_tensor_f32(fh, source["data_start"], roles["down"])
                if up.ndim < 2 or down.ndim < 2 or up.shape[1] != down.shape[0] or down.shape[0] == 0:
                    raise ValueError(f"LoRA module {prefix} has incompatible up/down ranks")
                rank = down.shape[0]
                alpha = _load_tensor_f32(fh, source["data_start"], roles["alpha"]).item() if "alpha" in roles else float(rank)
                if not math.isfinite(alpha):
                    raise ValueError(f"LoRA module {prefix} has a nonfinite alpha")
                scale = source["weight"] * alpha / rank
                root = math.sqrt(abs(scale))
                ups.append(up * (root if scale >= 0 else -root))
                downs.append(down * root)
                dtypes.update(str(roles[role]["dtype"]) for role in ("up", "down"))
            if not ups:
                continue
            try:
                up = np.concatenate(ups, axis=1)
                down = np.concatenate(downs, axis=0)
            except ValueError as exc:
                raise ValueError(f"LoRA module {prefix} has incompatible shapes between the two sources") from exc
            rank = down.shape[0]
            ranks.add(rank)
            # Mixed sources need a type that holds both exactly; the result must not depend on which LoRA is A.
            dtype = dtypes.pop() if len(dtypes) == 1 else "F32"
            merged[f"{prefix}.lora_up.weight"] = ({"dtype": dtype, "shape": list(up.shape)}, _encode_tensor(up, dtype))
            merged[f"{prefix}.lora_down.weight"] = ({"dtype": dtype, "shape": list(down.shape)}, _encode_tensor(down, dtype))
            merged[f"{prefix}.alpha"] = ({"dtype": "F32", "shape": []}, _encode_tensor(np.float32(rank), "F32"))
        if not merged:
            raise ValueError("The merge produced no LoRA modules")
        source_hashes = []
        for source in sources:
            fh, path, revision = source["fh"], source["path"], source["revision"]
            if _coerce_bool(payload.get("add_merge_recipe"), True):
                source_hashes.append(_lora_stream_digest(fh, path, revision))
            if _file_revision(os.fstat(fh.fileno())) != revision or _file_revision(path.stat()) != revision:
                raise OSError(f"LoRA changed during merge: {path}")
    metadata = build_lora_merge_metadata(sources[0]["header"].get("__metadata__") or {}, payload, source_a, source_b, output_stem, ranks, source_hashes)
    # The tempdir belongs exclusively to this operation and shares the destination filesystem.
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".controller-merge-") as temp_dir:
        temp_path = Path(temp_dir) / output_path.name
        write_safetensors(temp_path, merged, metadata)
        validation = validate_lora_safetensors(temp_path)
        if overwrite:
            os.replace(temp_path, output_path)
        else:
            try:
                os.link(temp_path, output_path)
            except FileExistsError as exc:
                raise ValueError(f"Output already exists: {output_path.name}") from exc
    refresh_error = None
    try:
        _refresh_a1111_loras()
    except requests.RequestException as exc:
        refresh_error = f"A1111 did not refresh its LoRA list: {exc}"
    return {
        "output_name": output_path.stem,
        "output_path": str(output_path),
        "tensor_count": validation["tensor_count"],
        "sha256": validation["sha256"],
        "source_a": source_a_name,
        "source_b": source_b_name,
        "ratio_b": ratio_b,
        "ranks": sorted(ranks),
        "metadata_keys": sorted(metadata.keys()),
        "refresh_error": refresh_error,
    }


def _same_lora_path(left: Any, right: str | Path) -> bool:
    return str(lora_host_path(str(left or ""))) == str(lora_host_path(right))


def lora_index_entry_valid(entry: dict[str, Any], source_path: str | Path, *, verify_source_hash: bool = True, verify_output_hash: bool = True) -> tuple[bool, str]:
    if not isinstance(entry, dict):
        return False, "missing index entry"
    if entry.get("status") != "valid":
        return False, str(entry.get("error") or "entry is not valid")
    if entry.get("options_version") != LORA_NORMALIZATION_OPTIONS_VERSION:
        return False, "converter options changed"
    source_path = lora_host_path(source_path)
    if not _same_lora_path(entry.get("source_path"), source_path):
        return False, "source path changed"
    if not source_path.exists():
        return False, "source missing"
    source_info = lora_stat(source_path)
    if int(entry.get("source_size") or -1) != int(source_info["size"]):
        return False, "source size changed"
    if not lora_mtime_matches(entry.get("source_mtime"), source_info["mtime"]):
        return False, "source mtime changed"
    if verify_source_hash:
        try:
            if entry.get("source_sha256") != lora_file_digest(source_path):
                return False, "source hash changed"
        except OSError as exc:
            return False, f"source hash failed: {exc}"
    output_path = lora_host_path(str(entry.get("output_path") or ""))
    if not output_path.exists():
        return False, "fixed output missing"
    output_info = lora_stat(output_path)
    if not verify_output_hash and ("output_size" not in entry or "output_mtime" not in entry):
        return False, "fixed output signature missing"
    if "output_size" in entry and int(entry.get("output_size") or -1) != int(output_info["size"]):
        return False, "fixed output size changed"
    if "output_mtime" in entry and not lora_mtime_matches(entry.get("output_mtime"), output_info["mtime"]):
        return False, "fixed output mtime changed"
    try:
        validation = validate_lora_safetensors(output_path, verify_digest=verify_output_hash)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return False, f"fixed output invalid: {exc}"
    if verify_output_hash and entry.get("output_sha256") != validation.get("sha256"):
        return False, "fixed output hash changed"
    return True, "valid"


def lora_is_fixed_name(name: str) -> bool:
    return lora_fix_suffix_count(name) > 0


def installed_lora_fix_artifact(root: str, available: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The installed fixed artifact of ``root`` listed under its own stem: <root>_FIX when present, otherwise the
    one with the fewest _FIX suffixes (a leftover multi-suffix copy is still the only usable fixed file)."""
    single = available.get(lora_fix_name(root))
    if single and single.get("path") and str(single.get("name") or "") == lora_fix_name(root):
        return single
    candidates = [
        choice for choice in available.values()
        if choice.get("path") and lora_fix_suffix_count(str(choice.get("name") or "")) and lora_root_name(str(choice.get("name") or "")) == root
    ]
    return min(candidates, key=lambda choice: (lora_fix_suffix_count(str(choice["name"])), str(choice["name"])), default=None)


def resolve_lora_normalization_source(item: dict[str, Any], available: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Map a requested LoRA in any form (X, X_FIX, X_FIX_FIX…, by name or alias) to its root X.

    With X installed, X is the conversion source and X_FIX the output. Without it, the installed fixed artifact
    (X_FIX, else the fewest-suffix copy) is used as-is (``standalone_fix``). A _FIX file is never a source.
    """
    name = item["name"]
    entry = available.get(name)
    # A1111 lists LoRAs by file stem; the converter and the index key on that, never on an alias.
    canonical = str(entry.get("name") or name) if entry else name
    root = lora_root_name(canonical)
    original = available.get(root)
    # A converted _FIX keeps the source's ss_output_name, so A1111 may alias "X_FIX" as "X"; only an
    # entry whose own stem is X is the installed original.
    if original and original.get("path") and str(original.get("name") or "") == root and not lora_fix_suffix_count(lora_file_stem(original["path"])):
        source, source_name, standalone_fix = original, root, False
        # The converter writes <source file stem>_FIX.
        fixed_name = lora_fix_name(lora_file_stem(original["path"]))
    else:
        # A requested X_FIX…, or an X that is no longer installed while a fixed copy is, is used as-is.
        artifact = installed_lora_fix_artifact(root, available)
        standalone_fix = bool(lora_fix_suffix_count(canonical) or artifact)
        source, source_name = (None if standalone_fix else entry), canonical
        fixed_name = str(artifact["name"]) if artifact else lora_fix_name(canonical)
    return {
        "name": name,
        "source_name": source_name,
        "fixed_name": fixed_name,
        "already_fixed": bool(lora_fix_suffix_count(canonical)) and not standalone_fix,
        "standalone_fix": standalone_fix,
        "source": source,
        "fixed_choice": available.get(fixed_name),
    }


def standalone_fix_result(resolved: dict[str, Any], *, fast_reuse: bool = False) -> dict[str, Any] | None:
    """For a requested *_FIX LoRA (by name or alias) whose original is not installed, the reuse result (usable
    as-is if the file is valid); None for any other ``resolve_lora_normalization_source`` result."""
    if not resolved["standalone_fix"]:
        return None
    name = resolved["name"]
    fixed_name = resolved["fixed_name"]
    source = resolved["fixed_choice"]
    if not source or not source.get("path"):
        return {"name": name, "fixed_name": fixed_name, "status": "source-missing", "error": "fixed LoRA not found"}
    output_path = lora_host_path(str(source["path"]))
    try:
        validation = validate_lora_safetensors(output_path, verify_digest=not fast_reuse)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"name": name, "fixed_name": fixed_name, "status": "failed", "error": f"fixed LoRA invalid: {exc}", "output_path": str(output_path)}
    return {"name": name, "fixed_name": fixed_name, "status": "reused", "reason": "already-fixed", "output_path": str(output_path), "output_sha256": validation.get("sha256")}


def lora_normalization_plan(loras: Any) -> dict[str, Any]:
    normalized = normalize_loras(loras)
    available = lora_choice_map()
    entries = load_lora_normalization_index().get("entries") or {}
    planned = []
    for item in normalized:
        resolved = resolve_lora_normalization_source(item, available)
        name = resolved["name"]
        source_name = resolved["source_name"]
        fixed_name = resolved["fixed_name"]
        source = resolved["source"]
        row = {"name": name, "fixed_name": fixed_name, "te": item["te"], "unet": item["unet"], "status": "missing", "warnings": []}
        standalone = standalone_fix_result(resolved)
        if standalone is not None:
            row.update({"status": "reuse" if standalone.get("status") == "reused" else standalone.get("status"), "reason": standalone.get("reason"), "output_name": fixed_name, "output_path": standalone.get("output_path")})
            if standalone.get("error"):
                row["warnings"].append(str(standalone.get("error")))
            planned.append(row)
            continue
        if not source or not source.get("path"):
            row["status"] = "source-missing"
            row["warnings"].append("source LoRA not found in A1111 choices")
            planned.append(row)
            continue
        source_path = lora_host_path(str(source["path"]))
        if source_name != name:
            row["source_name"] = source_name
        row["source_path"] = str(source_path)
        row["output_path"] = str(source_path.with_name(f"{fixed_name}.safetensors"))
        entry = entries.get(source_name) or {}
        valid, reason = lora_index_entry_valid(entry, source_path)
        if valid:
            row.update({"status": "reuse", "entry": entry, "output_name": entry.get("output_name") or fixed_name, "output_path": entry.get("output_path")})
        elif resolved["fixed_choice"] and resolved["fixed_choice"].get("path"):
            row.update({"status": "stale", "reason": reason, "fixed_choice_path": resolved["fixed_choice"].get("path")})
        else:
            row.update({"status": "needs-conversion", "reason": reason})
        planned.append(row)
    return {"options_version": LORA_NORMALIZATION_OPTIONS_VERSION, "loras": planned}


def converter_payload_for_lora(source: str, output_name: str) -> dict[str, Any]:
    """``source`` is the path A1111 reports for the LoRA: the converter resolves a bare name only for files at the
    top of models/Lora, but any existing path wherever the file sits.

    Fails closed (ValueError) on a _FIX source or an output not named with exactly one _FIX suffix."""
    if lora_is_fixed_name(lora_file_stem(source)):
        raise ValueError(f"Refusing to convert {lora_file_stem(source)}: a _FIX LoRA is never a conversion source")
    if lora_fix_suffix_count(_fixed_name_from_temp(output_name) or output_name) != 1:
        raise ValueError(f"Refusing LoRA conversion output {output_name}: a fixed LoRA has exactly one _FIX suffix")
    return {**LORA_NORMALIZATION_DEFAULTS, "lora": source, "custom_name": output_name}


def parse_converter_lora_saved_path(result: str) -> str | None:
    # The converter emits a full path on its own line, followed by its doctor report.
    for line in result.splitlines():
        if line.startswith("LoRA saved to "):
            path = line.removeprefix("LoRA saved to ").strip()
            return path if path.endswith(".safetensors") else None
    return None


def convert_lora_via_a1111(source: str, temp_name: str) -> str:
    payload = converter_payload_for_lora(source, temp_name)
    response = requests.post(f"{A1111_URL}/sdapi/v1/openclaw/model-converter/convert", json=payload, timeout=7200)
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("error") or "A1111 LoRA converter failed")
    path = parse_converter_lora_saved_path(str(data.get("result") or ""))
    if not path:
        raise RuntimeError("A1111 LoRA converter did not report an output path")
    return path


def normalize_one_lora_artifact(item: dict[str, Any], available: dict[str, dict[str, Any]], index: dict[str, Any], *, fast_reuse: bool = False) -> dict[str, Any]:
    """Ensure one LoRA has a valid _FIX artifact (reuse, or convert through A1111), updating ``index``.

    Callers hold the A1111 runtime lock: conversions drive A1111, and the index is
    read-modify-written.
    """
    resolved = resolve_lora_normalization_source(item, available)
    name = resolved["name"]
    source_name = resolved["source_name"]
    fixed_name = resolved["fixed_name"]
    standalone = standalone_fix_result(resolved, fast_reuse=fast_reuse)
    if standalone is not None:
        return standalone
    source = resolved["source"]
    if not source or not source.get("path"):
        return {"name": name, "fixed_name": fixed_name, "status": "source-missing", "error": "source LoRA not found"}
    source_path = lora_host_path(str(source["path"]))
    output_path = source_path.with_name(f"{fixed_name}.safetensors")
    if lora_is_fixed_name(source_name) or lora_is_fixed_name(lora_file_stem(source_path)) or lora_fix_suffix_count(fixed_name) != 1:
        # Converting a _FIX file would publish X_FIX_FIX; the resolver never chooses one, so this is a defect.
        return {"name": name, "source_name": source_name, "fixed_name": fixed_name, "status": "failed", "error": f"refusing to convert {source_path.name}: a _FIX LoRA is never a conversion source and outputs carry exactly one _FIX suffix", "output_path": str(output_path)}
    entries = index.setdefault("entries", {})
    valid, _reason = lora_index_entry_valid(entries.get(source_name) or {}, source_path, verify_source_hash=not fast_reuse, verify_output_hash=not fast_reuse)
    if valid:
        return {"name": name, "source_name": source_name, "fixed_name": fixed_name, "status": "reused", "output_path": entries[source_name].get("output_path")}
    temp_name = lora_temp_name(source_name)
    temp_path: Path | None = None
    try:
        source_revision = _file_revision(source_path.stat())
        with long_runtime_job(f"LoRA _FIX conversion ({source_name})"):
            reported = lora_host_path(convert_lora_via_a1111(str(source["path"]), temp_name))
        expected = source_path.with_name(f"{temp_name}.safetensors")
        if reported.name != expected.name or reported.parent.resolve() != expected.parent.resolve():
            raise ValueError(f"Converter reported an unexpected output path: {reported}")
        if not stat.S_ISREG(expected.lstat().st_mode):
            raise ValueError(f"Converter output is not a regular file: {expected}")
        # Only our own temporary file is eligible for publication or exception cleanup.
        temp_path = expected
        validation = validate_lora_safetensors(temp_path)
        source_info = lora_stat(source_path)
        source_sha256 = lora_file_digest(source_path)
        if _file_revision(source_path.stat()) != source_revision:
            raise OSError(f"{source_path.name} was replaced while A1111 converted it; run the conversion again")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            unchanged = output_path.exists() and lora_file_digest(output_path) == validation["sha256"]
        except OSError:
            unchanged = False  # an unreadable/corrupt old output is simply replaced
        if unchanged:
            temp_path.unlink(missing_ok=True)
        else:
            os.replace(temp_path, output_path)
        temp_path = None  # publication or removal relinquished ownership of this name
        published = lora_stat(output_path)
        entry = {
            "status": "valid",
            "source_name": source_name,
            "output_name": fixed_name,
            "source_path": str(source_path),
            "output_path": str(output_path),
            "source_sha256": source_sha256,
            "output_sha256": validation["sha256"],
            "source_mtime": source_info["mtime"],
            "source_size": source_info["size"],
            "output_mtime": published["mtime"],
            "output_size": published["size"],
            "options_version": LORA_NORMALIZATION_OPTIONS_VERSION,
            "converter_payload": converter_payload_for_lora(str(source["path"]), fixed_name),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tensor_count": validation["tensor_count"],
        }
        entries[source_name] = entry
        save_lora_normalization_index(index)
        return {"name": name, "fixed_name": fixed_name, "status": "converted", "output_path": str(output_path), "entry": entry}
    except Exception as exc:
        error = str(exc)
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                error += f"; failed to remove {temp_path}: {cleanup_exc}"
        entries[source_name] = {"status": "failed", "source_name": source_name, "output_name": fixed_name, "source_path": str(source_path), "output_path": str(output_path), "options_version": LORA_NORMALIZATION_OPTIONS_VERSION, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "error": error}
        save_lora_normalization_index(index)
        return {"name": name, "fixed_name": fixed_name, "status": "failed", "error": error, "output_path": str(output_path)}


def _refresh_a1111_loras() -> None:
    requests.post(f"{A1111_URL}/sdapi/v1/refresh-loras", timeout=60).raise_for_status()


LORA_FIX_TEMP_MAX_AGE_SECONDS = 3600
_TENSOR_COMPARE_CHUNK = 8 * 1024 * 1024


def safetensors_tensors_identical(left: Path, right: Path) -> tuple[bool, str]:
    """Whether two safetensors files hold the same tensors: names, dtypes, shapes and data bytes (``__metadata__``
    and the header layout are ignored). Raises OSError/ValueError on unreadable or malformed files."""
    layouts = []
    for path in (left, right):
        header, header_bytes = read_safetensors_header(path)
        check_safetensors_extents(header, path.stat().st_size - 8 - len(header_bytes))
        layouts.append((safetensors_tensor_entries(header), 8 + len(header_bytes)))
    (tensors_a, start_a), (tensors_b, start_b) = layouts
    if tensors_a.keys() != tensors_b.keys():
        return False, "tensor names differ"
    for key, spec in tensors_a.items():
        other = tensors_b[key]
        if spec.get("dtype") != other.get("dtype") or spec.get("shape") != other.get("shape"):
            return False, f"tensor {key} dtype or shape differs"
        if spec["data_offsets"][1] - spec["data_offsets"][0] != other["data_offsets"][1] - other["data_offsets"][0]:
            return False, f"tensor {key} byte length differs"
    with left.open("rb") as fa, right.open("rb") as fb:
        # File order of ``left`` keeps its reads sequential (both files normally share one layout).
        for key in sorted(tensors_a, key=lambda name: tensors_a[name]["data_offsets"][0]):
            (begin_a, end_a), begin_b = tensors_a[key]["data_offsets"], tensors_b[key]["data_offsets"][0]
            fa.seek(start_a + begin_a)
            fb.seek(start_b + begin_b)
            remaining = end_a - begin_a
            while remaining:
                size = min(remaining, _TENSOR_COMPARE_CHUNK)
                chunk_a, chunk_b = fa.read(size), fb.read(size)
                if len(chunk_a) != size or len(chunk_b) != size:
                    raise ValueError(f"tensor {key} data is truncated")
                if chunk_a != chunk_b:
                    return False, f"tensor {key} data differs"
                remaining -= size
    return True, "identical tensors"


def _redundant_lora_fix_keep_reason(path: Path) -> str | None:
    """None when the multi-suffix ``path`` is a removable copy of its single-suffix X_FIX, else why it stays."""
    single = path.with_name(f"{lora_fix_name(lora_file_stem(path))}.safetensors")
    if not single.is_file():
        return f"{single.name} is missing, so this may be the only copy of the weights"
    try:
        validate_lora_safetensors(single, verify_digest=False)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f"{single.name} is not a valid safetensors file: {exc}"
    try:
        identical, detail = safetensors_tensors_identical(path, single)
    except (OSError, ValueError) as exc:
        return f"could not compare with {single.name}: {exc}"
    return None if identical else f"tensors differ from {single.name}: {detail}"


def _canonical_lora_selection_prompt(prompt: Any) -> tuple[Any, int]:
    if not isinstance(prompt, str):
        return prompt, 0
    count = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal count
        if lora_fix_suffix_count(match.group(1)) < 2:
            return match.group(0)
        count += 1
        return f"<lora:{lora_fix_name(match.group(1))}{match.group(2)}>"

    return LORA_TAG_RE.sub(repl, prompt), count


def _canonicalize_lora_settings_summary(settings: Any) -> int:
    """Rewrite multi-suffix LoRA names in a settings summary (``loras`` list and ``prompt`` tags) in place to the
    single-suffix X_FIX the summaries otherwise store; a selection that collapses onto an earlier one is dropped."""
    if not isinstance(settings, dict):
        return 0
    count = 0
    if isinstance(settings.get("prompt"), str):
        settings["prompt"], count = _canonical_lora_selection_prompt(settings["prompt"])
    loras = settings.get("loras")
    if isinstance(loras, list):
        out, seen, rewritten = [], set(), set()
        for item in loras:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                if lora_fix_suffix_count(item["name"]) >= 2:
                    count += 1
                    item = {**item, "name": lora_fix_name(item["name"])}
                    rewritten.add(item["name"])
                    if item["name"] in seen:
                        continue
                elif item["name"] in rewritten:
                    continue  # an X_FIX after an X_FIX_FIX rewritten to it
                seen.add(item["name"])
            out.append(item)
        settings["loras"] = out
    return count


def canonicalize_persisted_lora_selections(*, dry_run: bool) -> int:
    """Rewrite X_FIX_FIX… selections persisted in the controller state (prompt tags, last settings) and the
    presets to X_FIX, under their locks; returns the number of names rewritten. Nothing else is changed, and the
    generation records (``last_generation``) stay as the history of what was sent."""
    total = 0
    with _STATE_LOCK:
        state = load_state()
        parameters = state.get("parameters")
        count = 0
        if isinstance(parameters, dict) and "Prompt" in parameters:
            parameters["Prompt"], count = _canonical_lora_selection_prompt(parameters["Prompt"])
        count += _canonicalize_lora_settings_summary(state.get("last_settings"))
        if count and not dry_run:
            save_state(state)
        total += count
    with _PRESETS_LOCK:
        presets = load_presets()
        count = sum(_canonicalize_lora_settings_summary(preset.get("settings")) for preset in presets.values() if isinstance(preset, dict))
        if count and not dry_run:
            save_presets(presets)
        total += count
    return total


def cleanup_redundant_lora_fixes(*, dry_run: bool = True, available: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Remove the redundant fixed LoRAs that violate the one-suffix invariant (X_FIX_FIX…) and stale converter temp
    files, then drop index entries describing conversions of _FIX files whose output is gone and canonicalize the
    persisted selections. A multi-suffix file is deleted only when X_FIX is a valid safetensors file with identical
    tensors; otherwise it is kept and the reason reported. ``dry_run`` reports the same plan without changing anything.

    Real runs hold the A1111 runtime lock (re-entrant: normalization and generation call this with it held), so a
    cleanup never races a conversion. Files are found from A1111's LoRA list plus a scan of the directories its
    files live in; only files inside A1111_LORA_ROOT are ever deleted. ``available`` is a lora_choice_map().
    """
    with contextlib.nullcontext() if dry_run else long_runtime_job("LoRA _FIX cleanup"):
        choices = available if available is not None else lora_choice_map()
        listed = {lora_host_path(str(choice["path"])) for choice in choices.values() if choice.get("path")}
        report: dict[str, Any] = {"dry_run": dry_run, "deleted": [], "kept": [], "index_entries_removed": [], "state_rewrites": 0, "refresh_error": None, "scan_errors": []}
        files: set[Path] = set()
        for directory in sorted({path.parent for path in listed}):
            try:
                files.update(child for child in directory.iterdir() if child.suffix.lower() == ".safetensors")
            except OSError as exc:
                report["scan_errors"].append(f"{directory}: {exc}")
        lora_root = A1111_LORA_ROOT.resolve()
        now = time.time()
        for path in sorted(files):
            stem = lora_file_stem(path)
            is_temp = _fixed_name_from_temp(stem) is not None
            if not is_temp and lora_fix_suffix_count(stem) < 2:
                continue
            try:
                if path.is_symlink() or not path.is_file():
                    reason = "not a regular file"
                elif lora_root not in path.resolve().parents:
                    reason = f"outside the LoRA root {lora_root}"
                elif is_temp:
                    age = now - path.stat().st_mtime
                    if age < LORA_FIX_TEMP_MAX_AGE_SECONDS:
                        continue  # a conversion may still be writing it
                    reason = None
                else:
                    reason = _redundant_lora_fix_keep_reason(path)
            except OSError as exc:
                reason = f"could not inspect: {exc}"
            if reason is None and not dry_run:
                try:
                    path.unlink()
                except OSError as exc:
                    reason = f"delete failed: {exc}"
            if reason is None:
                report["deleted"].append(str(path))
            else:
                report["kept"].append({"path": str(path), "reason": reason})
        deleted = set(report["deleted"])

        index = load_lora_normalization_index()
        entries = index.get("entries") or {}
        for key, entry in sorted(entries.items()):
            output = str((entry or {}).get("output_path") or "") if isinstance(entry, dict) else ""
            if not (lora_is_fixed_name(key) or lora_is_fixed_name(str((entry or {}).get("source_name") or ""))) or not output:
                continue
            output_path = lora_host_path(output)
            if str(output_path) in deleted or not output_path.exists():
                report["index_entries_removed"].append(key)
        if report["index_entries_removed"] and not dry_run:
            for key in report["index_entries_removed"]:
                entries.pop(key, None)
            save_lora_normalization_index(index)

        report["state_rewrites"] = canonicalize_persisted_lora_selections(dry_run=dry_run)
        if deleted and not dry_run:
            try:
                _refresh_a1111_loras()
            except requests.RequestException as exc:
                report["refresh_error"] = f"A1111 did not refresh its LoRA list: {exc}"
    if not dry_run and (deleted or report["index_entries_removed"] or report["state_rewrites"]):
        app.logger.info("LoRA _FIX cleanup: deleted %d file(s), kept %d, removed %d index entr(ies), rewrote %d selection(s)", len(deleted), len(report["kept"]), len(report["index_entries_removed"]), report["state_rewrites"])
    return report


def run_lora_normalization_job(loras: list[dict[str, Any]]) -> None:
    """Background normalization; the route has already recorded the job as active."""
    started_at = float(load_lora_normalization_state().get("started_at") or time.time())
    result, error = None, None
    try:
        refresh_errors = []
        with long_runtime_job("LoRA _FIX normalization"):
            available = lora_choice_map()
            index = load_lora_normalization_index()
            results = [normalize_one_lora_artifact(item, available, index) for item in normalize_loras(loras)]
            if any(row.get("status") == "converted" for row in results):
                try:
                    _refresh_a1111_loras()
                except requests.RequestException as exc:
                    refresh_errors.append(f"LoRA refresh failed: {exc}")
            # Every run also clears redundant X_FIX_FIX… copies; a failure is reported, not fatal.
            cleanup, cleanup_error = None, None
            try:
                cleanup = cleanup_redundant_lora_fixes(dry_run=False, available=available)
            except Exception as exc:
                app.logger.exception("LoRA _FIX cleanup after normalization failed")
                cleanup_error = f"duplicate _FIX cleanup failed: {exc}"
        failed = sum(row.get("status") not in {"reused", "converted"} for row in results)
        result = {"loras": results, "failed": failed, "refresh_errors": refresh_errors, "cleanup": cleanup, "cleanup_error": cleanup_error}
    except Exception as exc:
        app.logger.exception("LoRA normalization job failed")
        error = str(exc) or type(exc).__name__
    finished_at = time.time()
    save_lora_normalization_state({"active": False, "started_at": started_at, "finished_at": finished_at, "duration_seconds": round(finished_at - started_at, 3), "result": result, "error": error, "request": {"loras": loras}})


def ensure_loras_have_valid_fixes(loras: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generation path (runtime lock held): make every selected LoRA's _FIX valid, then swap names.

    LoRAs A1111 doesn't list (e.g. tags of uninstalled files) can't be fixed; they stay unchanged, in place,
    for A1111 to report. Returns (swapped selection in request order, one result row per LoRA).
    """
    normalized = normalize_loras(loras)
    if not normalized:
        return [], []
    available = lora_choice_map()
    index: dict[str, Any] | None = None
    results = []
    for item in normalized:
        resolved = resolve_lora_normalization_source(item, available)
        if not (resolved["source"] or {}).get("path") and not resolved["fixed_choice"]:
            results.append({"name": item["name"], "status": "unknown", "warning": "LoRA not found in A1111; left unchanged"})
            continue
        if index is None:
            index = load_lora_normalization_index()
        results.append(normalize_one_lora_artifact(item, available, index, fast_reuse=True))
    failures = [row for row in results if row.get("status") not in {"reused", "converted", "unknown"}]
    if failures:
        detail = "; ".join(f"{row.get('name') or 'unknown'}: {row.get('error') or row.get('reason') or row.get('status') or 'conversion failed'}" for row in failures)
        raise RuntimeError(f"LoRA _FIX normalization failed for generation: {detail}")
    fixed_names = {row["fixed_name"] for row in results if row["status"] != "unknown"}
    # A conversion publishes a new file; a reused _FIX can also be missing from A1111's list after an earlier failed refresh.
    if any(row["status"] == "converted" for row in results) or not fixed_names <= available.keys():
        try:
            _refresh_a1111_loras()
        except requests.RequestException as exc:
            raise RuntimeError(f"LoRA _FIX normalization succeeded but A1111 LoRA refresh failed: {exc}") from exc
        available = lora_choice_map()
        missing = sorted(fixed_names - available.keys())
        if missing:
            raise RuntimeError(f"LoRA _FIX normalization did not produce usable generation LoRAs: A1111 does not list {', '.join(missing)} after a refresh")
    converted = [row for row in results if row["status"] == "converted"]
    if converted:
        # Housekeeping only: a failed cleanup is logged and reported on the rows, never fails the generation.
        try:
            cleanup = cleanup_redundant_lora_fixes(dry_run=False, available=available)
            warning = f"duplicate _FIX cleanup: A1111 LoRA refresh failed: {cleanup['refresh_error']}" if cleanup["refresh_error"] else None
        except Exception as exc:
            app.logger.exception("LoRA _FIX cleanup after a generation conversion failed")
            warning = f"duplicate _FIX cleanup failed: {exc}"
        if warning:
            for row in converted:
                row["cleanup_warning"] = warning
    swapped = [item if row["status"] == "unknown" else {**item, "name": row["fixed_name"]} for item, row in zip(normalized, results, strict=True)]
    return swapped, results


def lora_fix_mode_from_form(form: Any) -> str:
    """Per-request LoRA fix mode; falls back to the persisted controller setting."""
    return normalize_lora_fix_mode(form.get("lora_fix_mode")) or controller_settings()["lora_fix_mode"]

def lora_original_selection(loras: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """"originals" mode: a selected fixed name (X_FIX, X_FIX_FIX…) maps back to the installed original X; without it,
    to the installed fixed artifact (X_FIX preferred). Other names, and fixed names nothing installed matches, stay."""
    if not any(lora_is_fixed_name(item["name"]) for item in loras):
        return loras
    available = lora_choice_map()
    out = []
    for item in loras:
        if lora_is_fixed_name(item["name"]):
            resolved = resolve_lora_normalization_source(item, available)
            if (resolved["source"] or {}).get("path"):
                item = {**item, "name": resolved["source_name"]}
            elif resolved["standalone_fix"] and (resolved["fixed_choice"] or {}).get("path"):
                item = {**item, "name": resolved["fixed_name"]}
        out.append(item)
    return out


def apply_lora_fix_mode_to_parameters(parameters: dict[str, Any], loras: list[dict[str, Any]], form: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mode = lora_fix_mode_from_form(form)
    if not loras:
        return loras, []
    if mode != "fixed":
        swapped, results = lora_original_selection(loras), []
        renames = {row["name"]: item["name"] for item, row in zip(swapped, loras, strict=True) if row["name"] != item["name"]}
    else:
        swapped, results = ensure_loras_have_valid_fixes(loras)
        renames = {row["name"]: item["name"] for item, row in zip(swapped, results, strict=True) if row["status"] != "unknown"}
    if not renames:
        return swapped, results
    # Tags are renamed where they stand, so the sent prompt differs from the user's only by the _FIX names;
    # tags of LoRAs A1111 doesn't list stay exactly as typed.
    parameters["Prompt"] = LORA_TAG_RE.sub(
        lambda match: f"<lora:{renames[match.group(1)]}{match.group(2)}>" if match.group(1) in renames else match.group(0),
        parameters.get("Prompt", ""),
    )
    return swapped, results


def fetch_embedding_choices() -> list[dict[str, Any]]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/embeddings", timeout=30)
    response.raise_for_status()
    data = response.json()
    out: list[dict[str, Any]] = []
    for status in ("loaded", "skipped"):
        entries = data.get(status) or {}
        if not isinstance(entries, dict):
            continue
        for name, meta in entries.items():
            if not name:
                continue
            meta = meta or {}
            out.append({
                "name": name,
                "status": status,
                "vectors": meta.get("vectors"),
                "shape": meta.get("shape"),
                "sd_checkpoint_name": meta.get("sd_checkpoint_name"),
            })
    return sorted(out, key=lambda item: (item.get("status") != "loaded", str(item.get("name") or "").lower()))


def fetch_known_embedding_names() -> list[str] | None:
    """Installed textual-inversion names, or None when A1111 can't be asked (cached; failures retried after a short backoff)."""
    with _EXTRA_NETWORK_NAME_CACHE_LOCK:
        if time.time() < _EXTRA_NETWORK_NAME_CACHE["expires_at"]:
            cached = _EXTRA_NETWORK_NAME_CACHE.get("embeddings")
            return list(cached) if cached is not None else None
    try:
        names = sorted({str(item.get("name") or "").strip() for item in fetch_embedding_choices() if str(item.get("name") or "").strip()}, key=len, reverse=True)
        ttl = _EXTRA_NETWORK_NAME_CACHE_TTL_SECONDS
    except (requests.RequestException, ValueError):
        names = None
        ttl = _A1111_FETCH_FAILURE_TTL_SECONDS
    with _EXTRA_NETWORK_NAME_CACHE_LOCK:
        _EXTRA_NETWORK_NAME_CACHE.update({"expires_at": time.time() + ttl, "embeddings": names})
    return list(names) if names is not None else None


def fetch_hypernetwork_choices() -> list[dict[str, Any]]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/hypernetworks", timeout=30)
    response.raise_for_status()
    data = response.json()
    out: list[dict[str, Any]] = []
    for item in data if isinstance(data, list) else []:
        name = str((item or {}).get("name") or "").strip()
        if not name:
            continue
        out.append({"name": name, "path": item.get("path")})
    return sorted(out, key=lambda item: str(item.get("name") or "").lower())


def load_training_state() -> dict[str, Any]:
    with TRAINING_LOCK:
        return _load_job_state(
            TRAINING_STATE_FILE,
            lambda: {"active": False, "started_at": None, "finished_at": None, "mode": None, "request": None, "result": None, "error": None, "history": []},
            interrupted_error="The controller restarted while training was running; A1111 may still be training. Check A1111 progress before starting another run.",
        )


def save_training_state(state: dict[str, Any]) -> None:
    with TRAINING_LOCK:
        _save_job_state(TRAINING_STATE_FILE, state, history_limit=20)


TRAINING_TEMPLATE_DEFAULTS = ["style_filewords.txt", "subject_filewords.txt", "style.txt", "subject.txt", "hypernetwork.txt", "none.txt"]


def fetch_training_template_choices() -> list[str]:
    response = requests.get(f"{A1111_URL}/sdapi/v1/openclaw/training-templates", timeout=30)
    response.raise_for_status()
    choices = response.json().get("templates") or []
    return [str(choice) for choice in choices if str(choice or "").strip()]


def fetch_training_options() -> dict[str, Any]:
    fetched, errors = _parallel_fetch({
        "embeddings": (fetch_embedding_choices, []),
        "hypernetworks": (fetch_hypernetwork_choices, []),
        # A1111's stock textual_inversion_templates when the listing endpoint is unavailable.
        "templates": (fetch_training_template_choices, TRAINING_TEMPLATE_DEFAULTS),
        "samplers": (fetch_sampler_choices, []),
    })
    return {**fetched, "errors": errors, "state": load_training_state()}


def validate_training_name(name: Any, label: str) -> str:
    text = str(name or "").strip()
    if not text:
        raise ValueError(f"{label} name is required")
    if any(token in text for token in ("/", "\\", "..")):
        raise ValueError(f"{label} name must not contain path separators")
    return text


def a1111_training_info_error(info: str) -> str | None:
    """The failure A1111 reports inside a 200 train/create response, or None on success.

    Formats (modules/api/api.py): "create embedding filename: X" / "create embedding error: E";
    "train embedding complete: filename: X error: None" (E instead of None on failure) /
    "train embedding error: E"; likewise for hypernetworks.
    """
    match = re.match(r"^(?:create|train) (?:embedding|hypernetwork) error: (.*)$", info, re.S)
    if match:
        return match.group(1).strip() or info
    match = re.match(r"^train (?:embedding|hypernetwork) complete: filename: .* error: (.*)$", info, re.S)
    if match and match.group(1).strip() != "None":
        return match.group(1).strip()
    return None


def a1111_post_json(path: str, payload: dict[str, Any], *, timeout: int = 300) -> dict[str, Any]:
    response = requests.post(f"{A1111_URL}{path}", json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        return {"response": data}
    error = a1111_training_info_error(str(data.get("info") or "").strip())
    if error:
        raise RuntimeError(error)
    return data


def create_a1111_embedding(payload: dict[str, Any]) -> dict[str, Any]:
    name = validate_training_name(payload.get("name"), "Embedding")
    request_payload = {
        "name": name,
        "num_vectors_per_token": _coerce_int(payload.get("num_vectors_per_token"), 1, minimum=1, maximum=75),
        "overwrite_old": _coerce_bool(payload.get("overwrite_old"), False),
        # A1111 starts from the init text's token vectors; an empty init text starts from zero vectors.
        "init_text": "*" if payload.get("init_text") is None else str(payload["init_text"]).strip(),
    }
    result = a1111_post_json("/sdapi/v1/create/embedding", request_payload, timeout=180)
    with _EXTRA_NETWORK_NAME_CACHE_LOCK:
        _EXTRA_NETWORK_NAME_CACHE.update({"expires_at": 0.0, "embeddings": None})
    return {"request": request_payload, "result": result}


def create_a1111_hypernetwork(payload: dict[str, Any]) -> dict[str, Any]:
    name = validate_training_name(payload.get("name"), "Hypernetwork")
    sizes = payload.get("enable_sizes") if "enable_sizes" in payload else ["768", "320", "640", "1280"]
    if not isinstance(sizes, list):
        sizes = [str(sizes)]
    valid_sizes = [str(size) for size in sizes if str(size) in {"320", "640", "768", "1024", "1280"}]
    if not valid_sizes:
        raise ValueError("Choose at least one hypernetwork module size")
    request_payload = {
        "name": name,
        "enable_sizes": valid_sizes,
        "overwrite_old": _coerce_bool(payload.get("overwrite_old"), False),
        "layer_structure": str(payload.get("layer_structure") or "1, 2, 1").strip() or "1, 2, 1",
        "activation_func": str(payload.get("activation_func") or "linear").strip() or "linear",
        "weight_init": str(payload.get("weight_init") or "Normal").strip() or "Normal",
        "add_layer_norm": _coerce_bool(payload.get("add_layer_norm"), False),
        "use_dropout": _coerce_bool(payload.get("use_dropout"), False),
        "dropout_structure": str(payload.get("dropout_structure") or "0, 0, 0").strip(),
    }
    result = a1111_post_json("/sdapi/v1/create/hypernetwork", request_payload, timeout=180)
    return {"request": request_payload, "result": result}


A1111_CONTAINER_ROOT = Path("/opt/stable-diffusion-webui")
# Host folders the A1111 container mounts (gb10/run.sh): host subdirectory -> container path.
A1111_CONTAINER_MOUNTS = (
    ("Outputs", "outputs"),
    ("Embeddings", "embeddings"),
    ("Hypernetworks", "models/hypernetworks"),
    ("Lora", "models/Lora"),
    ("Models", "models/Stable-diffusion"),
    ("Extensions", "extensions"),
)


def a1111_container_path(host_path: str | Path) -> str:
    """The path the A1111 container sees for ``host_path``; ValueError when the container cannot see it."""
    text = str(host_path).strip()
    if text.startswith(f"{A1111_CONTAINER_ROOT}/"):
        container = Path(os.path.normpath(text))  # ".." must not climb out of a mount
        if any(container == A1111_CONTAINER_ROOT / mount or (A1111_CONTAINER_ROOT / mount) in container.parents for _host, mount in A1111_CONTAINER_MOUNTS):
            return str(container)
        raise ValueError(f"{text} is not inside a folder the A1111 container mounts from the host")
    resolved = Path(text).expanduser().resolve()
    host_roots = {
        "Outputs": A1111_HOST_ROOT / "Outputs",
        "Embeddings": A1111_MODEL_STORE / "Embeddings",
        "Hypernetworks": A1111_MODEL_STORE / "Hypernetworks",
        "Lora": A1111_LORA_ROOT,
        "Models": A1111_MODEL_ROOT,
        "Extensions": A1111_EXTENSIONS_ROOT,
    }
    for host_dir, container_dir in A1111_CONTAINER_MOUNTS:
        root = host_roots[host_dir].resolve()
        if resolved == root or root in resolved.parents:
            return str(A1111_CONTAINER_ROOT / container_dir / resolved.relative_to(root))
    raise ValueError(f"{text} is not inside a folder the A1111 container mounts; put it under {A1111_HOST_ROOT / 'Outputs'}")


def normalize_training_payload(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    mode = str(payload.get("mode") or "embedding").strip().lower()
    if mode not in {"embedding", "hypernetwork"}:
        raise ValueError("Training mode must be embedding or hypernetwork")
    name_key = "embedding_name" if mode == "embedding" else "hypernetwork_name"
    name = validate_training_name(payload.get(name_key) or payload.get("name"), "Embedding" if mode == "embedding" else "Hypernetwork")
    dataset_directory = str(payload.get("data_root") or payload.get("dataset_directory") or "").strip()
    if not dataset_directory:
        raise ValueError("Dataset directory is required")
    request_payload = {
        "id_task": f"a1111-controller-{mode}-{int(time.time())}-{random.randint(1000, 9999)}",
        name_key: name,
        "learn_rate": str(payload.get("learn_rate") or ("0.005" if mode == "embedding" else "0.00001")).strip(),
        "batch_size": _coerce_int(payload.get("batch_size"), 1, minimum=1, maximum=128),
        "gradient_step": _coerce_int(payload.get("gradient_step"), 1, minimum=1, maximum=1024),
        "data_root": a1111_container_path(dataset_directory),
        # Relative log folders would land in the container's unmounted working tree and vanish on restart.
        # A relative log directory lives under the container's outputs mount.
        "log_directory": a1111_container_path(A1111_CONTAINER_ROOT / "outputs" / (str(payload.get("log_directory") or "").strip() or "textual_inversion")),
        "training_width": _coerce_int(payload.get("training_width"), 512, minimum=64, maximum=2048),
        "training_height": _coerce_int(payload.get("training_height"), 512, minimum=64, maximum=2048),
        "varsize": _coerce_bool(payload.get("varsize"), False),
        "steps": _coerce_int(payload.get("steps"), 5000, minimum=1, maximum=10_000_000),
        "clip_grad_mode": str(payload.get("clip_grad_mode") or "disabled").strip() or "disabled",
        "clip_grad_value": str(payload.get("clip_grad_value") or "0.1").strip() or "0.1",
        "shuffle_tags": _coerce_bool(payload.get("shuffle_tags"), False),
        "tag_drop_out": _coerce_float(payload.get("tag_drop_out"), 0.0, minimum=0.0, maximum=1.0),
        "latent_sampling_method": str(payload.get("latent_sampling_method") or "once").strip() or "once",
        "use_weight": _coerce_bool(payload.get("use_weight"), False),
        "create_image_every": _coerce_int(payload.get("create_image_every"), 500, minimum=0, maximum=10_000_000),
        "template_filename": str(payload.get("template_filename") or "style_filewords.txt").strip() or "style_filewords.txt",
        "preview_from_txt2img": _coerce_bool(payload.get("preview_from_txt2img"), False),
        "preview_prompt": str(payload.get("preview_prompt") or "").strip(),
        "preview_negative_prompt": str(payload.get("preview_negative_prompt") or "").strip(),
        "preview_steps": _coerce_int(payload.get("preview_steps"), 20, minimum=1, maximum=250),
        "preview_sampler_name": str(payload.get("preview_sampler_name") or "Euler a").strip() or "Euler a",
        "preview_cfg_scale": _coerce_float(payload.get("preview_cfg_scale"), 7.0, minimum=0.0, maximum=50.0),
        "preview_seed": _coerce_int(payload.get("preview_seed"), -1, minimum=-1),
        "preview_width": _coerce_int(payload.get("preview_width"), 512, minimum=64, maximum=2048),
        "preview_height": _coerce_int(payload.get("preview_height"), 512, minimum=64, maximum=2048),
    }
    if mode == "embedding":
        request_payload["save_embedding_every"] = _coerce_int(payload.get("save_every"), 500, minimum=0, maximum=10_000_000)
        request_payload["save_image_with_stored_embedding"] = _coerce_bool(payload.get("save_image_with_stored_embedding"), True)
    else:
        request_payload["save_hypernetwork_every"] = _coerce_int(payload.get("save_every"), 500, minimum=0, maximum=10_000_000)
    if request_payload["clip_grad_mode"] not in {"disabled", "value", "norm"}:
        raise ValueError("Gradient clipping must be disabled, value, or norm")
    if request_payload["latent_sampling_method"] not in {"once", "deterministic", "random"}:
        raise ValueError("Latent sampling method must be once, deterministic, or random")
    return mode, request_payload


def finished_job_record(record: dict[str, Any]) -> dict[str, Any]:
    finished = {"active": False, "queued": False, "finished_at": time.time(), **record}
    if finished.get("started_at"):
        finished["duration_seconds"] = round(finished["finished_at"] - float(finished["started_at"]), 3)
    return finished


def finished_training_state(state: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """The training state finished with ``record``, the outcome appended to its history (trimmed on save)."""
    history = state.get("history") if isinstance(state.get("history"), list) else []
    finished = finished_job_record(record)
    return {**finished, "history": [*history, finished]}


def run_a1111_training_job(mode: str, request_payload: dict[str, Any], job_id: str) -> None:
    """Train through A1111 (hours). Queued behind other runtime work until it holds the runtime lock."""
    endpoint = "/sdapi/v1/train/embedding" if mode == "embedding" else "/sdapi/v1/train/hypernetwork"
    label = "Training embedding" if mode == "embedding" else "Training hypernetwork"
    started = time.time()
    result, error = None, None
    try:
        with long_runtime_job(label, detail=request_payload.get("data_root")):
            with TRAINING_LOCK:
                state = load_training_state()
                if state.get("job_id") != job_id or not state.get("active"):
                    return  # cancelled while queued (the interrupt route already recorded it)
                started = time.time()
                save_training_state({**state, "queued": False, "started_at": started})
            result = a1111_post_json(endpoint, request_payload, timeout=60 * 60 * 24)
    except Exception as exc:
        app.logger.exception("%s failed", label)
        error = str(exc) or type(exc).__name__
    with TRAINING_LOCK:
        state = load_training_state()
        # A1111 reports an interrupted run as complete; the interrupt route recorded the request.
        interrupted = bool(state.get("interrupt_requested_at"))
        save_training_state(finished_training_state(state, {"started_at": started, "mode": mode, "request": request_payload, "result": result, "error": error, "interrupted": interrupted, "job_id": job_id}))


IMAGE_DATASET_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_dataset_prep_state() -> dict[str, Any]:
    with DATASET_PREP_LOCK:
        return _load_job_state(DATASET_PREP_STATE_FILE, lambda: {"active": False, "started_at": None, "finished_at": None, "request": None, "result": None, "error": None, "progress": 0.0, "current": 0, "total": 0})


def save_dataset_prep_state(state: dict[str, Any]) -> None:
    with DATASET_PREP_LOCK:
        _save_job_state(DATASET_PREP_STATE_FILE, state)


def filename_to_caption(path: Path) -> str:
    stem = re.sub(r"[_\-]+", " ", path.stem)
    stem = re.sub(r"\b\d{4,}\b", " ", stem)
    parts = [part.strip().lower() for part in re.split(r"[,;]+|\s{2,}", stem) if part.strip()]
    if len(parts) <= 1:
        parts = [part.strip().lower() for part in stem.split() if part.strip()]
    return ", ".join(dict.fromkeys(parts))


def caption_tags(text: str) -> list[str]:
    tags = []
    for raw in re.split(r",|\n", text or ""):
        tag = raw.strip().lower()
        if 1 <= len(tag) <= 80:
            tags.append(tag)
    return tags


def iter_dataset_images(path: Path) -> list[Path]:
    return sorted(child for child in path.rglob("*") if child.is_file() and child.suffix.lower() in IMAGE_DATASET_EXTS)


_EXIF_ORIENTATION_TAG = 0x0112
_EXIF_TRANSPOSED_ORIENTATIONS = {5, 6, 7, 8}  # rotated 90°/270°: displayed width/height swap


def inspect_training_dataset(path_value: Any, *, sample_limit: int = 40) -> dict[str, Any]:
    raw_path = str(path_value or "").strip()
    if not raw_path:
        raise ValueError("Dataset directory is required")
    path = Path(raw_path).expanduser()
    if not path.exists() or not path.is_dir():
        raise ValueError(f"Dataset directory is not visible to the controller host: {raw_path}")
    images = []
    missing_captions = []
    empty_captions = []
    corrupt_images = []
    duplicate_groups: dict[str, list[str]] = {}
    tag_counts: dict[str, int] = {}
    caption_lengths: list[int] = []
    sizes: dict[str, int] = {}
    aspect_buckets = {"square": 0, "portrait": 0, "landscape": 0, "wide/tall": 0}
    alpha_weight_candidates = 0
    too_small = 0
    scanned = 0
    top_level = 0
    captioned_total = 0
    for child in iter_dataset_images(path):
        scanned += 1
        top_level += child.parent == path
        include_sample = len(images) < sample_limit
        try:
            data = child.read_bytes()
            digest = hashlib.sha256(data).hexdigest()[:16]
            duplicate_groups.setdefault(digest, []).append(str(child.relative_to(path)))
            with Image.open(BytesIO(data)) as im:
                im.verify()
            with Image.open(BytesIO(data)) as im:
                w, h = im.size
                has_alpha = im.has_transparency_data
                if im.getexif().get(_EXIF_ORIENTATION_TAG) in _EXIF_TRANSPOSED_ORIENTATIONS:
                    w, h = h, w
            size_key = f"{w}×{h}"
            sizes[size_key] = sizes.get(size_key, 0) + 1
            ratio = w / h if h else 1.0
            if 0.95 <= ratio <= 1.05:
                aspect_buckets["square"] += 1
            elif ratio > 1.6 or ratio < 0.625:
                aspect_buckets["wide/tall"] += 1
            elif ratio > 1.05:
                aspect_buckets["landscape"] += 1
            else:
                aspect_buckets["portrait"] += 1
            if min(w, h) < 384:
                too_small += 1
            if has_alpha:
                alpha_weight_candidates += 1
            caption = child.with_suffix(".txt")
            caption_text = caption.read_text(errors="replace").strip() if caption.exists() else ""
            has_caption = bool(caption_text)
            if has_caption:
                captioned_total += 1
            if caption.exists() and not caption_text and len(empty_captions) < 30:
                empty_captions.append(str(caption.relative_to(path)))
            if not caption.exists() and len(missing_captions) < 30:
                missing_captions.append(str(child.relative_to(path)))
            if caption_text:
                tags = caption_tags(caption_text)
                caption_lengths.append(len(tags) if tags else len(caption_text.split()))
                for tag in tags:
                    tag_counts[tag] = tag_counts.get(tag, 0) + 1
            if include_sample:
                images.append({"file": str(child.relative_to(path)), "width": w, "height": h, "caption": has_caption, "caption_preview": caption_text[:180]})
        except Exception as exc:
            if len(corrupt_images) < 30:
                corrupt_images.append({"file": str(child.relative_to(path)), "error": str(exc)})
            if include_sample:
                images.append({"file": str(child.relative_to(path)), "error": str(exc)})
    real_duplicate_groups = [files for files in duplicate_groups.values() if len(files) > 1]
    top_sizes = sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
    top_tags = sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
    avg_caption_tags = round(sum(caption_lengths) / len(caption_lengths), 2) if caption_lengths else 0
    recommendations = []
    if scanned == 0:
        recommendations.append("No images found. Add PNG/JPG/WebP files before training.")
    if scanned > top_level:
        recommendations.append(f"{scanned - top_level} images are in subfolders, but A1111 trains only on the folder's top level; Dataset Studio's prepared copy flattens them.")
    if corrupt_images:
        recommendations.append("Some files could not be opened; remove or repair corrupt images before training.")
    if missing_captions:
        recommendations.append("Missing .txt sidecar captions found. Generate/copy captions before serious training; filename fallback is only a rough bootstrap.")
    if empty_captions:
        recommendations.append("Empty caption sidecars found. Either fill them or remove them so filename fallback can be used intentionally.")
    if real_duplicate_groups:
        recommendations.append("Duplicate image bytes found. Deduplicate unless repeated exposure is intentional.")
    if scanned and aspect_buckets["square"] < max(1, scanned // 2):
        recommendations.append("Dataset is not mostly square. Use Dataset Studio crop/split/fit prep or enable varsize only when you really want mixed resolutions.")
    if too_small:
        recommendations.append("Some images are below 384px on one side. Consider replacing them; upscaling weak sources rarely improves training signal.")
    if alpha_weight_candidates:
        recommendations.append("PNG alpha channels found; Use PNG alpha channel as loss weight is available for masked/weighted training.")
    if avg_caption_tags and avg_caption_tags < 3:
        recommendations.append("Captions look sparse. For style/concept learning, richer consistent tags usually beat one-word captions.")
    return {
        "path": raw_path,
        "total_images_seen": scanned,
        "top_level_images": top_level,
        "images_returned": len(images),
        "captioned_images": captioned_total,
        "missing_caption_count": max(0, scanned - captioned_total),
        "missing_caption_examples": missing_captions,
        "empty_caption_examples": empty_captions,
        "corrupt_images": corrupt_images,
        "duplicate_groups": real_duplicate_groups[:12],
        "duplicate_group_count": len(real_duplicate_groups),
        "top_sizes": [{"size": size, "count": count} for size, count in top_sizes],
        "aspect_buckets": aspect_buckets,
        "alpha_weight_candidates": alpha_weight_candidates,
        "too_small_count": too_small,
        "avg_caption_tags": avg_caption_tags,
        "top_tags": [{"tag": tag, "count": count} for tag, count in top_tags],
        "recommendations": recommendations,
        "sample": images,
    }


def prepared_image_variants(im: Image.Image, mode: str, width: int, height: int, *, split_oversized: bool, overlap: float) -> list[Image.Image]:
    """Training crops of an already EXIF-oriented image."""
    variants: list[Image.Image] = []
    if split_oversized and im.width and im.height:
        ratio = im.width / im.height
        if ratio > 1.35 or ratio < 0.74:
            long_axis = "x" if im.width > im.height else "y"
            crop_size = min(im.width, im.height)
            long_len = im.width if long_axis == "x" else im.height
            stride = max(1, int(crop_size * (1.0 - overlap)))
            last = long_len - crop_size
            if (last + stride - 1) // stride + 1 > 24:
                # Distribute the bounded set across the whole source, including its far edge.
                positions = [i * last // 23 for i in range(24)]
            else:
                positions = [*range(0, last, stride), last]
            for pos in positions:
                box = (pos, 0, pos + crop_size, crop_size) if long_axis == "x" else (0, pos, crop_size, pos + crop_size)
                variants.append(im.crop(box))
    if not variants:
        variants = [im]  # Every output operation below creates its own image.
    out: list[Image.Image] = []
    for item in variants:
        if mode == "crop":
            out.append(ImageOps.fit(item, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5)))
        elif mode == "fit":
            fitted = ImageOps.contain(item, (width, height), method=Image.Resampling.LANCZOS)
            canvas = Image.new(item.mode, (width, height))  # black; transparent (zero loss weight) for RGBA
            canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
            out.append(canvas)
        elif mode == "resize":
            out.append(item.resize((width, height), Image.Resampling.LANCZOS))
        else:
            out.append(item.copy())
    return out


DATASET_PREP_MODES = ("crop", "fit", "resize", "copy")
DATASET_CAPTION_MODES = ("copy_or_filename", "copy", "filename", "none")


def dataset_prep_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Validated dataset-prep settings (ValueError on bad input); numbers are clamped to their ranges."""
    source_raw = str(payload.get("source") or payload.get("path") or payload.get("dataset_directory") or "").strip()
    output_raw = str(payload.get("output") or payload.get("output_directory") or "").strip()
    if not source_raw or not output_raw:
        raise ValueError("Source and output dataset directories are required")
    source = Path(source_raw).expanduser()
    output = Path(output_raw).expanduser()
    if not source.is_dir():
        raise ValueError("Source dataset directory is not visible on the controller host")
    if source.resolve() == output.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError("Output directory must be outside the source; Dataset Studio writes a prepared copy.")
    if output.is_dir() and any(output.iterdir()):
        # A1111 trains on everything in the folder, so files from an earlier run would silently join this one.
        raise ValueError("Output directory is not empty; choose a new or empty folder for the prepared copy.")
    mode = str(payload.get("mode") or "crop").lower()
    caption_mode = str(payload.get("caption_mode") or "copy_or_filename").lower()
    if mode not in DATASET_PREP_MODES:
        raise ValueError(f"mode must be one of: {', '.join(DATASET_PREP_MODES)}")
    if caption_mode not in DATASET_CAPTION_MODES:
        raise ValueError(f"caption_mode must be one of: {', '.join(DATASET_CAPTION_MODES)}")
    return {
        "source": str(source),
        "output": str(output),
        "mode": mode,
        "width": _coerce_int(payload.get("width"), 512, minimum=64, maximum=2048),
        "height": _coerce_int(payload.get("height"), 512, minimum=64, maximum=2048),
        "caption_mode": caption_mode,
        "split_oversized": _coerce_bool(payload.get("split_oversized"), True),
        "create_flips": _coerce_bool(payload.get("create_flips"), False),
        "max_images": _coerce_int(payload.get("max_images"), 2000, minimum=1, maximum=100000),
        "split_overlap": _coerce_float(payload.get("split_overlap"), 0.2, minimum=0.0, maximum=0.9),
    }


def run_dataset_prep_job(request_payload: dict[str, Any]) -> None:
    """Background prep; ``request_payload`` comes from dataset_prep_request."""
    started = time.time()
    try:
        source, output = Path(request_payload["source"]), Path(request_payload["output"])
        output.mkdir(parents=True, exist_ok=True)
        mode, width, height, caption_mode = (request_payload[key] for key in ("mode", "width", "height", "caption_mode"))
        split_oversized, flip, overlap = request_payload["split_oversized"], request_payload["create_flips"], request_payload["split_overlap"]
        files = iter_dataset_images(source)[:request_payload["max_images"]]
        written_images = 0
        written_captions = 0
        skipped = []
        used_names: set[str] = set()

        def unique_output(name: str) -> Path:
            # a/b.png vs a_b.png, img.png vs img.jpg, or a real a_01.png next to a split a.png
            candidate, n = name, 2
            while candidate.lower() in used_names:
                candidate, n = f"{name}_{n}", n + 1
            used_names.add(candidate.lower())
            return output / f"{candidate}.png"

        with controller_activity("dataset_prep", "Preparing training dataset", detail=f"{source} → {output}"):
            for index, child in enumerate(files, start=1):
                try:
                    rel = child.relative_to(source)
                    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(rel.with_suffix(""))).strip("_") or f"image_{index:05d}"
                    with Image.open(child) as opened:
                        base = ImageOps.exif_transpose(opened)
                        # Alpha is kept: A1111 can train with it as the loss weight.
                        base = base.convert("RGBA" if base.has_transparency_data else "RGB")
                        variants = prepared_image_variants(base, mode, width, height, split_oversized=split_oversized, overlap=overlap)
                    caption_file = child.with_suffix(".txt")
                    caption_text = ""
                    if caption_mode in {"copy_or_filename", "copy"} and caption_file.exists():
                        caption_text = caption_file.read_text(errors="replace").strip()
                    if not caption_text and caption_mode in {"copy_or_filename", "filename"}:
                        caption_text = filename_to_caption(child)
                    for variant_index, variant in enumerate(variants, start=1):
                        suffix = f"_{variant_index:02d}" if len(variants) > 1 else ""
                        out_path = unique_output(f"{stem}{suffix}")
                        variant.save(out_path, "PNG")
                        written_images += 1
                        if caption_text:
                            out_path.with_suffix(".txt").write_text(caption_text + "\n")
                            written_captions += 1
                        if flip:
                            flip_path = unique_output(f"{stem}{suffix}_flip")
                            ImageOps.mirror(variant).save(flip_path, "PNG")
                            written_images += 1
                            if caption_text:
                                flip_path.with_suffix(".txt").write_text(caption_text + "\n")
                                written_captions += 1
                except Exception as exc:
                    if len(skipped) < 50:
                        skipped.append({"file": str(child.relative_to(source)), "error": str(exc)})
                if index % 5 == 0 or index == len(files):
                    with DATASET_PREP_LOCK:
                        state = load_dataset_prep_state()
                        state.update({"current": index, "total": len(files), "progress": round(index / max(1, len(files)), 4)})
                        save_dataset_prep_state(state)
        result = {"source": str(source), "output": str(output), "processed_source_images": len(files), "written_images": written_images, "written_captions": written_captions, "skipped": skipped, "audit": inspect_training_dataset(str(output))}
        save_dataset_prep_state(finished_job_record({"started_at": started, "request": request_payload, "result": result, "error": None, "progress": 1.0, "current": len(files), "total": len(files)}))
    except Exception as exc:
        app.logger.exception("Dataset prep failed")
        save_dataset_prep_state(finished_job_record({"started_at": started, "request": request_payload, "result": None, "error": str(exc), "progress": 0.0, "current": 0, "total": 0}))


def _a1111_failure_message(kind: str, status_code: int | str | None, detail: str, *, restarted: bool = False, recovered: bool = True) -> str:
    detail = detail.strip()
    if len(detail) > 1500:
        detail = detail[:1500] + "…"
    if restarted:
        try:
            with RESTART_LOG.open("rb") as log:
                end = log.seek(0, os.SEEK_END)
                log.seek(max(0, end - 6000))  # enough UTF-8 bytes for the 1500-character tail
                tail = log.read(6000).decode("utf-8", errors="replace").strip()
            if tail:
                if end > 6000 or len(tail) > 1500:
                    tail = "…" + tail[-1500:]
                detail += f"\n\n--- restart log ---\n{tail}"
        except FileNotFoundError:
            pass
        except OSError as exc:
            detail += f"\n\nCould not read restart log: {exc}"
    status_label = status_code if status_code is not None else "request error"
    error = f"A1111 {kind} failed ({status_label})"
    if not recovered:
        error += "; the automatic A1111 restart failed"
    return f"{error}\n{detail}".strip()


# Errors that leave the A1111 process unusable until restarted. Other HTTP 5xx
# responses (bad script args, NaN checks, OOM) are deterministic request failures.
_A1111_RUNTIME_FAULT_MARKERS = ("cuda error", "cublas_status", "cudnn_status", "device-side assert", "illegal memory access", "unspecified launch failure")


def _is_a1111_runtime_fault(detail: str) -> bool:
    text = detail.lower()
    return "out of memory" not in text and any(marker in text for marker in _A1111_RUNTIME_FAULT_MARKERS)


def a1111_probe() -> dict[str, Any] | None:
    """Cheap liveness probe: A1111's progress state, or None when it does not answer."""
    try:
        response = requests.get(f"{A1111_URL}/sdapi/v1/progress?skip_current_image=true", timeout=5)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return None
    return data if isinstance(data, dict) else None


def wait_for_a1111_ready(timeout_seconds: int = A1111_READY_TIMEOUT_SECONDS) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if a1111_probe() is not None:
            return True
        time.sleep(2)
    return False


def _reapply_runtime_after_restart() -> None:
    """A restart resets openclaw runtime toggles; re-apply the last applied settings."""
    settings = _RUNTIME_PERFORMANCE_CACHE.get("settings")
    if settings:
        apply_runtime_performance_settings(settings)
        set_sdpa_backend(settings.get("sdpa_backend"))


AfterRestart = Callable[[dict[str, Any]], None]


def _prepare_resubmit_after_restart(payload: dict[str, Any], model: str | None, after_restart: AfterRestart | None) -> None:
    """Make ``payload`` valid again after a restart, in place (callers record what was actually sent).

    Runtime settings are re-applied and the checkpoint pinned: a restart boots config.json's model, and an earlier
    override (only ``opts.set``, never saved) is gone. ``after_restart`` restores request-specific A1111 state
    (e.g. the multi-sampler's in-memory preview sampler); it raises RuntimeError when it cannot.
    """
    _reapply_runtime_after_restart()
    if model:
        payload.setdefault("override_settings", {})["sd_model_checkpoint"] = model
    if after_restart is not None:
        after_restart(payload)


def _post_a1111_generation(endpoint: str, payload: dict[str, Any], kind: str, model: str | None, after_restart: AfterRestart | None) -> requests.Response:
    """POST a generation, restarting A1111 and retrying once only when its runtime is broken.

    A lost connection or timeout restarts A1111 only if it no longer answers a
    probe; if it answers and is idle the request is resubmitted, if it is still
    busy nothing is resubmitted (the job may still be running). HTTP 5xx
    responses restart A1111 only for CUDA-level faults. A resubmit after any
    restart (ours or a concurrent one, e.g. the watchdog's) first goes through
    _prepare_resubmit_after_restart.
    """
    url = f"{A1111_URL}{endpoint}"
    started_at = time.time()
    try:
        response = requests.post(url, json=payload, timeout=A1111_GENERATION_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        failed_at = time.time()
        probe = a1111_probe()
        if probe is not None:
            state = probe.get("state") or {}
            if int(state.get("job_count") or 0) > 0 or float(probe.get("progress") or 0.0) > 0:
                raise RuntimeError(_a1111_failure_message(kind, None, f"{exc}\nA1111 is still busy, so the request was not resubmitted.")) from exc
            try:
                if _A1111_RESTART_STATE["completed_at"] >= started_at:
                    _prepare_resubmit_after_restart(payload, model, after_restart)
                return requests.post(url, json=payload, timeout=A1111_GENERATION_TIMEOUT_SECONDS)
            except RuntimeError as reapply_exc:
                raise RuntimeError(_a1111_failure_message(kind, None, f"{exc}\n\n--- runtime re-apply error ---\n{reapply_exc}", restarted=True)) from reapply_exc
            except requests.RequestException as retry_exc:
                raise RuntimeError(_a1111_failure_message(kind, None, f"{exc}\n\n--- retry error ---\n{retry_exc}")) from retry_exc
        failure, failed_status = str(exc), None
    else:
        if response.status_code < 500 or not _is_a1111_runtime_fault(response.text):
            return response
        failed_at = time.time()
        failure, failed_status = response.text, response.status_code
    with controller_activity("a1111_recovery", f"Restarting A1111 after {kind} failure"):
        # True only once A1111 answers again (restart_a1111 waits for readiness under its lock).
        restarted = restart_a1111(unless_restarted_since=failed_at)
        if restarted:
            try:
                _prepare_resubmit_after_restart(payload, model, after_restart)
            except RuntimeError as exc:
                raise RuntimeError(_a1111_failure_message(kind, None, f"{failure}\n\n--- runtime re-apply error ---\n{exc}", restarted=True)) from exc
    if not restarted:
        raise RuntimeError(_a1111_failure_message(kind, failed_status, failure, restarted=True, recovered=False))
    try:
        return requests.post(url, json=payload, timeout=A1111_GENERATION_TIMEOUT_SECONDS)
    except requests.RequestException as retry_exc:
        raise RuntimeError(_a1111_failure_message(kind, None, f"{failure}\n\n--- retry error ---\n{retry_exc}", restarted=True)) from retry_exc


_GENERATION_ENDPOINTS = {"img2img": "/sdapi/v1/img2img", "txt2img": "/sdapi/v1/txt2img"}
_WATCHDOG_TICK_SECONDS = 5.0


@contextlib.contextmanager
def watchdog_ticks() -> Any:
    """Feed the wedge watchdog while a controller request waits on A1111; otherwise it only runs when a browser polls
    /api/progress, and a generation can otherwise wait on a wedged A1111 until the request times out."""
    stop = threading.Event()

    def tick() -> None:
        while not stop.wait(_WATCHDOG_TICK_SECONDS):
            try:
                fetch_a1111_progress_cached()  # single-flight: shared with the UI's polls
            except (requests.RequestException, ValueError):
                pass  # an unreachable A1111 is reported by the waiting request itself

    threading.Thread(target=tick, daemon=True, name="a1111-watchdog-tick").start()
    try:
        yield
    finally:
        stop.set()


def run_a1111_generation(kind: str, payload: dict[str, Any], *, model: str | None, after_restart: AfterRestart | None = None) -> dict[str, Any]:
    """Run one txt2img/img2img request; ``model`` is the selected checkpoint (pinned on a retry after a restart)."""
    endpoint = _GENERATION_ENDPOINTS[kind]
    detail = f"{payload.get('steps')} steps · {payload.get('width')}x{payload.get('height')}"
    with controller_activity("a1111_request", f"Waiting for A1111 {kind} generation", detail=detail), watchdog_ticks():
        response = _post_a1111_generation(endpoint, payload, kind, model, after_restart)
    if not response.ok:
        raise RuntimeError(_a1111_failure_message(kind, response.status_code, response.text))
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError(f"A1111 {kind} returned a non-JSON response") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"A1111 {kind} returned an unexpected response")
    return data


def fetch_a1111_progress() -> dict[str, Any]:
    progress_future = _PROGRESS_EXECUTOR.submit(requests.get, f"{A1111_URL}/sdapi/v1/progress?skip_current_image=true", timeout=10)
    backend = fetch_backend_status()
    response = progress_future.result()
    response.raise_for_status()
    data = response.json()
    activity = current_activity_status(backend)
    progress = float(data.get("progress") or 0.0)
    eta_relative = data.get("eta_relative")
    state = data.get("state") or {}
    job_count = int(state.get("job_count") or 0)
    sampling_step = int(state.get("sampling_step") or 0)
    sampling_steps = int(state.get("sampling_steps") or 0)
    # A1111 is idle when job_count == 0 (State.end() resets it but leaves sampling_step stale).
    native_active = job_count > 0
    backend_active = bool(activity.get("active"))
    active = native_active or backend_active
    clamped_progress = max(0.0, min(1.0, progress))
    backend_progress = activity.get("progress")
    if not native_active and backend_active:
        if isinstance(backend_progress, (int, float)):
            clamped_progress = max(0.0, min(1.0, float(backend_progress)))
        elif clamped_progress <= 0.0:
            clamped_progress = 0.01
    # Judge only native sampling: A1111's own backend phases (model load, quantization,
    # compile) and training legitimately stall step progress.
    training = str(state.get("job") or "").startswith("train")
    # A failed phase probe also reports active=False, but cannot rule out legitimate background work.
    sampling = native_active and sampling_steps > 0 and not training and backend.get("ok") is True and backend.get("active") is False
    watchdog = maybe_restart_wedged_a1111(clamped_progress, eta_relative, state, sampling)
    return {
        "progress": clamped_progress,
        "eta_relative": eta_relative,
        "state": state,
        "active": active,
        "native_active": native_active,
        "backend_active": backend_active,
        "backend_phase": activity.get("phase"),
        # A picture whose turn has not come (job_count below 0) says what it waits for, e.g. a video.
        "backend_label": (job_count < 0 and data.get("textinfo")) or activity.get("label"),
        "backend_detail": activity.get("detail"),
        "backend_progress": backend_progress,
        "backend_current": activity.get("current"),
        "backend_total": activity.get("total"),
        "backend_started_at": activity.get("started_at"),
        "backend_updated_at": activity.get("updated_at"),
        "backend_source": activity.get("source"),
        "sampling_step": sampling_step,
        "sampling_steps": sampling_steps,
        "job": state.get("job") or "",
        "interrupted": bool(state.get("interrupted")),
        "a1111_watchdog": watchdog,
    }



def _shared_progress(oldest: float) -> dict[str, Any] | None:
    """The last poll's outcome when it finished at ``oldest`` or later: its data, or its failure raised again."""
    with _PROGRESS_CACHE_LOCK:
        updated_at, data, error = _PROGRESS_CACHE["updated_at"], _PROGRESS_CACHE["data"], _PROGRESS_CACHE["error"]
    if updated_at < oldest or (data is None and error is None):
        return None
    if error is not None:
        raise requests.RequestException(error)
    return {**data, "cached": True, "cache_age_seconds": round(max(0.0, time.time() - updated_at), 3)}


def fetch_a1111_progress_cached() -> dict[str, Any]:
    requested_at = time.time()
    shared = _shared_progress(requested_at - _PROGRESS_CACHE_TTL_SECONDS)
    if shared is not None:
        return shared

    def publish(data: dict[str, Any] | None, error: str | None) -> None:
        with _PROGRESS_CACHE_LOCK:
            _PROGRESS_CACHE.update({"updated_at": time.time(), "data": data, "error": error})

    # Single-flight: concurrent pollers share one A1111 round trip (and one watchdog check), also one that fails;
    # otherwise each of them would wait out A1111's timeouts in turn.
    with _PROGRESS_FETCH_LOCK:
        shared = _shared_progress(requested_at)
        if shared is not None:
            return shared
        try:
            data = fetch_a1111_progress()
        except (requests.RequestException, ValueError) as exc:
            publish(None, str(exc))
            raise
        publish(data, None)
    return {**data, "cached": False, "cache_age_seconds": 0.0}


def fetch_backend_status() -> dict[str, Any]:
    try:
        response = requests.get(f"{A1111_URL}/sdapi/v1/openclaw/backend-status", timeout=10)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict):
            return data
        raise RuntimeError("backend status endpoint returned non-object payload")
    except (requests.RequestException, ValueError, RuntimeError) as exc:
        return {
            "ok": False,
            "active": False,
            "phase": None,
            "label": None,
            "detail": None,
            "progress": None,
            "current": None,
            "total": None,
            "started_at": None,
            "updated_at": None,
            "error": str(exc),
        }


def _default_sdpa_backend_status(error: str | None = None) -> dict[str, Any]:
    status = {
        "active": "sdpa",
        "choices": ["sdpa"],
        "available": {"sdpa": True},
        "sdpa_backend": "auto",
        "sdpa_backend_choices": ["auto"],
        "sdpa_backend_available": {"auto": True},
    }
    if error:
        status["error"] = error
    return status


def fetch_sdpa_backend_status() -> dict[str, Any]:
    try:
        response = requests.get(f"{A1111_URL}/sdapi/v1/openclaw/sdpa-backend", timeout=10)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("the SDPA backend endpoint did not return an object")
        return {**_default_sdpa_backend_status(), **data}
    except (requests.RequestException, ValueError) as exc:
        return _default_sdpa_backend_status(str(exc))


def set_sdpa_backend(sdpa_backend: Any) -> dict[str, Any]:
    """Switch A1111's SDPA backend priority; raises RuntimeError when it cannot be applied."""
    sdpa_backend = normalize_sdpa_backend(sdpa_backend)
    status = fetch_sdpa_backend_status()
    if not status.get("error") and normalize_sdpa_backend(status.get("sdpa_backend")) == sdpa_backend:
        return {**status, "requested_sdpa_backend": sdpa_backend, "skipped": True, "reason": "already_active"}
    try:
        response = requests.post(f"{A1111_URL}/sdapi/v1/openclaw/sdpa-backend", json={"sdpa_backend": sdpa_backend}, timeout=30)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(f"SDPA backend {sdpa_backend!r} could not be applied: {exc}") from exc
    if not isinstance(data, dict) or data.get("ok") is False:
        raise RuntimeError(f"SDPA backend {sdpa_backend!r} could not be applied: {(data or {}).get('error') if isinstance(data, dict) else data}")
    return {"sdpa_backend": sdpa_backend, **data, "requested_sdpa_backend": sdpa_backend, "skipped": False}


def png_info_from_image_bytes(image_bytes: bytes, source_label: str = "uploaded image") -> dict[str, Any]:
    try:
        response = requests.post(f"{A1111_URL}/sdapi/v1/png-info", json={"image": b64_of_bytes(image_bytes)}, timeout=120)
        response.raise_for_status()
        png_info = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise ApiError(502, "A1111 PNG info request failed", str(exc)) from exc
    infotext = png_info.get("info") or ""
    parameters = png_info.get("parameters") or {}
    prompt_text = str(parameters.get("Prompt") or "").strip()
    if not parameters or not prompt_text or "Steps" not in parameters:
        raise ApiError(400, f"{Path(source_label).name} does not contain usable A1111 generation metadata")
    try:
        settings = validated_settings_summary(settings_from_image_parameters(parameters))
    except (ValueError, OverflowError) as exc:
        raise ApiError(400, f"{Path(source_label).name} has unreadable generation metadata", str(exc)) from exc
    core_keys = {"Prompt", "Negative prompt", "Steps", "Sampler", "Schedule type", "CFG scale", "Seed", "Size-1", "Size-2", "Model", "VAE", "Denoising strength", "Clip skip", "Resize mode"}
    sections = {
        "core": {key: parameters.get(key) for key in core_keys if parameters.get(key) not in (None, "")},
        "extensions": {key: value for key, value in parameters.items() if key not in core_keys and any(token in key.lower() for token in ("detail daemon", "dd_", "dynamic", "mimic", "threshold", "pag", "seg", "hypertile", "tome", "token merging", "incant", "teacache"))},
    }
    sections["other"] = {key: value for key, value in parameters.items() if key not in sections["core"] and key not in sections["extensions"]}
    return {"source_label": source_label, "info": infotext, "parameters": parameters, "settings_summary": settings, "sections": sections}


_STALE_INPUT_MESSAGE = "The cached input changed; select the image again"
_STALE_RESULT_MESSAGE = "The result image changed. Refresh the page."


def requested_cached_input_revision() -> str | None:
    return None if request.files.get("image") else request.form.get("input_revision")


def _cached_input_path() -> Path | None:
    return latest_state_file("last_input_original") or latest_state_file("last_input")


def request_image_bytes() -> tuple[bytes, str]:
    """The request's uploaded ``image``, else the current staged input (original first)."""
    upload = request.files.get("image")
    if upload and getattr(upload, "filename", ""):
        return upload.read(), upload.filename
    with _INPUT_FILES_LOCK:  # a concurrent stage may swap the file's suffix
        revision = requested_cached_input_revision()
        current = _cached_input_path()
        try:
            if current is not None:
                with current.open("rb") as f:
                    if revision is not None and revision != _file_revision(os.fstat(f.fileno())):
                        raise ApiError(409, _STALE_INPUT_MESSAGE)
                    return f.read(), current.name
        except FileNotFoundError:
            pass
        if revision is not None:
            raise ApiError(409, _STALE_INPUT_MESSAGE)
        raise ApiError(400, "No input image available")


def trusted_output_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    try:
        resolved = path.resolve()
        if resolved.is_file():
            for output_root in (OUTPUT_ROOT.resolve(), TXT2IMG_OUTPUT_ROOT.resolve()):
                if resolved == output_root or output_root in resolved.parents:
                    return resolved
    except OSError:
        return None
    return None


def contained_file_path(root: Path, *parts: str, suffix: str | None = None) -> Path | None:
    try:
        resolved_root = root.resolve()
        resolved = resolved_root.joinpath(*[str(part) for part in parts]).resolve()
        if resolved != resolved_root and resolved_root not in resolved.parents:
            return None
        if not resolved.is_file():
            return None
        if suffix is not None and resolved.suffix.lower() != suffix.lower():
            return None
        return resolved
    except OSError:
        return None


def current_last_result_path(state: dict[str, Any] | None = None) -> Path | None:
    value = (state or {}).get("last_result_path")
    if not value:
        return LAST_RESULT_FILE if LAST_RESULT_FILE.exists() else None
    path = Path(str(value))
    if path in (LAST_RESULT_FILE, LAST_TXT2IMG_FILE):
        return path if path.exists() else None
    return trusted_output_path(path)


def file_timestamp_url(route: str, path: Path | None) -> str | None:
    """``route`` with the file's revision: a cache-buster, and what ``require_revision=1`` pins."""
    if path is None:
        return None
    try:
        return f"{route}?t={_file_revision(path.stat())}"
    except OSError:
        return None


# Revision -> file of the results whose URLs were handed out, newest last. The txt2img and img2img panes write or name
# different files, so each can still show, save and reuse its own result after a run in the other became the last one.
_RESULT_FILES: dict[str, Path] = {}
_RESULT_FILES_MAX = 256
_RESULT_FILES_LOCK = threading.Lock()


def result_url_for_path(path: Path | None) -> str | None:
    url = file_timestamp_url("/files/last-result", path)
    if url is not None:
        revision = url.partition("?t=")[2]
        with _RESULT_FILES_LOCK:
            _RESULT_FILES.pop(revision, None)
            _RESULT_FILES[revision] = path
            if len(_RESULT_FILES) > _RESULT_FILES_MAX:
                del _RESULT_FILES[next(iter(_RESULT_FILES))]
    return url


def result_file_of_url(revision: str) -> Path | None:
    """The file a result URL was handed out for. A restart forgets the list, but the controller's own files are known."""
    with _RESULT_FILES_LOCK:
        named = _RESULT_FILES.get(revision)
    return named or next((path for path in (LAST_RESULT_FILE, LAST_TXT2IMG_FILE) if file_timestamp_url("", path) == f"?t={revision}"), None)


def latest_state_file(stem: str) -> Path | None:
    candidates = []
    for path in STATE_DIR.glob(f"{stem}.*"):
        try:
            candidates.append((path.stat().st_mtime_ns, path))
        except OSError:
            continue
    return max(candidates)[1] if candidates else None


def result_url(state: dict[str, Any]) -> str | None:
    return result_url_for_path(current_last_result_path(state))


def upscale_url() -> str | None:
    return file_timestamp_url("/files/last-upscale", LAST_UPSCALE_FILE)


def tiled_url() -> str | None:
    return file_timestamp_url("/files/last-tiled", LAST_TILED_FILE)


def input_url() -> str | None:
    return file_timestamp_url("/files/last-input", latest_state_file("last_input"))


def input_original_url() -> str | None:
    original = latest_state_file("last_input_original")
    return file_timestamp_url("/files/last-input-original", original) if original is not None else input_url()


def parse_inpaint_request(form: Any) -> dict[str, Any] | None:
    mask_image_raw = str(form.get("inpaint_mask_image") or "").strip()
    rect_raw = str(form.get("inpaint_rect") or "").strip()
    rect = None
    brush = None
    if mask_image_raw:
        if "," in mask_image_raw and mask_image_raw.startswith("data:"):
            mask_image_raw = mask_image_raw.split(",", 1)[1]
        try:
            with BytesIO(base64.b64decode(mask_image_raw, validate=True)) as data:
                with Image.open(data) as mask:
                    mask.verify()
                # Pillow requires a reopen after verify. Decode here so errors precede runtime changes.
                data.seek(0)
                with Image.open(data) as mask:
                    brush = mask.convert("L")
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Invalid inpaint brush mask: {exc}") from exc
    else:
        if not rect_raw:
            return None
        try:
            rect = json.loads(rect_raw)
        except ValueError as exc:
            raise ValueError("Invalid inpaint mask rectangle") from exc
        if not isinstance(rect, dict):
            raise ValueError("Invalid inpaint mask rectangle")
        x = max(0.0, min(1.0, _coerce_float(rect.get("x"), 0.0)))
        y = max(0.0, min(1.0, _coerce_float(rect.get("y"), 0.0)))
        w = max(0.0, min(1.0 - x, _coerce_float(rect.get("w"), 0.0)))
        h = max(0.0, min(1.0 - y, _coerce_float(rect.get("h"), 0.0)))
        if w <= 0.001 or h <= 0.001:
            raise ValueError("Inpaint mask is too small")
        rect = {"x": x, "y": y, "w": w, "h": h}
    content_map = {"fill": 0, "original": 1, "latent_noise": 2, "latent_nothing": 3}
    area = str(form.get("inpaint_area") or "only_masked").strip()
    return {
        "rect": rect,
        "brush": brush,
        "mask_image_bytes_b64": len(mask_image_raw),
        "mask_blur": _coerce_int(form.get("inpaint_mask_blur"), 4, minimum=0, maximum=64),
        "inpainting_fill": content_map.get(str(form.get("inpainting_fill") or "original").strip(), 1),
        "inpaint_full_res": area != "whole_picture",
        "inpaint_full_res_padding": _coerce_int(form.get("inpaint_full_res_padding"), 32, minimum=0, maximum=256),
        "inpainting_mask_invert": 1 if _coerce_bool(form.get("inpainting_mask_invert"), False) else 0,
    }


def summarize_inpaint_request(inpaint: dict[str, Any] | None) -> dict[str, Any] | None:
    if not inpaint:
        return None
    return {
        "mode": "brush" if inpaint.get("brush") is not None else "rect",
        "rect": inpaint.get("rect"),
        "mask_image_bytes_b64": inpaint["mask_image_bytes_b64"],
        "brush_smoothing_radius": 0.6 if inpaint.get("brush") is not None else 0,
        "mask_blur": inpaint.get("mask_blur"),
        "inpainting_fill": inpaint.get("inpainting_fill"),
        "inpaint_full_res": inpaint.get("inpaint_full_res"),
        "inpaint_full_res_padding": inpaint.get("inpaint_full_res_padding"),
        "inpainting_mask_invert": inpaint.get("inpainting_mask_invert"),
    }

def make_inpaint_mask_bytes(image_bytes: bytes, inpaint: dict[str, Any]) -> bytes:
    with Image.open(BytesIO(image_bytes)) as img:
        width, height = img.size
    mask = inpaint.get("brush")
    if mask is not None:
        if mask.size != (width, height):
            mask = mask.resize((width, height), Image.Resampling.LANCZOS)
        # Freehand strokes already use round joins/caps in the browser. This tiny
        # blur only normalizes stair-stepped raster edges before A1111 receives
        # the mask; the regular Mask blur setting remains the real blend knob.
        mask = mask.filter(ImageFilter.GaussianBlur(radius=0.6))
    else:
        rect = inpaint.get("rect") or {}
        mask = Image.new("L", (width, height), 0)
        x0 = max(0, min(width - 1, int(round(rect["x"] * width))))
        y0 = max(0, min(height - 1, int(round(rect["y"] * height))))
        x1 = max(x0 + 1, min(width, int(round((rect["x"] + rect["w"]) * width))))
        y1 = max(y0 + 1, min(height, int(round((rect["y"] + rect["h"]) * height))))
        ImageDraw.Draw(mask).rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)  # PIL rectangles include both corners
    bio = BytesIO()
    mask.save(bio, format="PNG")
    return bio.getvalue()


def apply_inpaint_payload(payload: dict[str, Any], image_bytes: bytes, inpaint: dict[str, Any]) -> None:
    payload["mask"] = b64_of_bytes(make_inpaint_mask_bytes(image_bytes, inpaint))
    payload["mask_blur"] = inpaint["mask_blur"]
    payload["inpainting_fill"] = inpaint["inpainting_fill"]
    payload["inpaint_full_res"] = inpaint["inpaint_full_res"]
    payload["inpaint_full_res_padding"] = inpaint["inpaint_full_res_padding"]
    payload["inpainting_mask_invert"] = inpaint["inpainting_mask_invert"]

def gallery_available() -> bool:
    try:
        return GALLERY_ROOT.is_dir()
    except OSError:  # e.g. a stale NFS handle
        return False


def _gallery_root_resolved() -> Path:
    return GALLERY_ROOT.resolve()


def repair_gallery_permissions(*, failure_observed_at: float | None = None) -> bool:
    """Best-effort repair for NFS-imported gallery files that arrive unreadable.

    Some external writers create files in the gallery as nobody:nogroup mode 700.
    The controller can index those filenames but cannot read the bytes to make
    thumbnails. A tiny sudoers-limited helper fixes only image readability.

    Single-flight: concurrent callers wait for a running repair, and a caller
    whose failure predates the last completed repair reuses it. Without
    ``failure_observed_at`` (opportunistic repairs) the cooldown applies.
    """
    cmd = GALLERY_PERMISSIONS_REPAIR_CMD.strip()
    if not cmd:
        return False
    with _GALLERY_REPAIR_LOCK:
        now = time.time()
        if failure_observed_at is not None and _GALLERY_REPAIR_STATE["completed_at"] >= failure_observed_at:
            return True
        if failure_observed_at is None and now - _GALLERY_REPAIR_STATE["started_at"] < GALLERY_PERMISSIONS_REPAIR_COOLDOWN_SECONDS:
            return False
        _GALLERY_REPAIR_STATE["started_at"] = now
        try:
            subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        except (OSError, subprocess.SubprocessError) as exc:
            app.logger.warning("Gallery permission repair failed: %s", exc)
            return False
        _GALLERY_REPAIR_STATE["completed_at"] = time.time()
        return True


def _gallery_id_for_rel(rel_path: Path) -> str:
    raw = rel_path.as_posix().encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _gallery_rel_for_id(image_id: str) -> Path:
    try:
        padded = image_id + ("=" * (-len(image_id) % 4))
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
    except Exception as exc:
        raise ValueError("Invalid gallery image id") from exc
    rel = Path(decoded)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Invalid gallery image path")
    return rel


def _gallery_path_for_id(image_id: str) -> tuple[Path, Path]:
    if not gallery_available():
        raise FileNotFoundError(f"Gallery root is not available: {GALLERY_ROOT}")
    rel = _gallery_rel_for_id(image_id)
    root = _gallery_root_resolved()
    candidate = (root / rel).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Gallery image escapes source root")
    if not candidate.exists() or not candidate.is_file() or candidate.suffix.lower() not in GALLERY_EXTENSIONS:
        raise FileNotFoundError("Gallery image not found")
    return candidate, rel


def _thumb_path_for_rel(rel: Path) -> Path:
    # Keep source extension in the thumbnail filename so foo.jpg and foo.png do not collide.
    return GALLERY_THUMB_ROOT / rel.parent / f"{rel.name}.webp"


def _file_revision(st: os.stat_result) -> str:
    return f"{st.st_dev}-{st.st_ino}-{st.st_size}-{st.st_mtime_ns}-{st.st_ctime_ns}"


def _gallery_thumbnail_revision(source_stat: os.stat_result) -> str:
    return f"{_GALLERY_THUMB_RECIPE}-{_file_revision(source_stat)}"


def _iter_gallery_files(root: Path):
    """(path, stat) for gallery images under ``root``; one stat per image, none for other files.

    A folder that vanished or may not be read is skipped. Any other folder error (the share went away) is raised:
    a partial walk must not pass for the whole gallery.
    """
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif os.path.splitext(entry.name)[1].lower() in GALLERY_EXTENSIONS and entry.is_file(follow_symlinks=True):
                            yield Path(entry.path), entry.stat(follow_symlinks=True)
                    except OSError:
                        continue
        except (FileNotFoundError, PermissionError) as exc:
            if directory == root:
                raise
            app.logger.warning("Skipped gallery folder %a: %s", str(directory), exc)


def _scan_gallery_index(progressive: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """Walk the gallery; OSError when it is unavailable or the walk could not finish."""
    root_key = str(GALLERY_ROOT)
    root = _gallery_root_resolved()
    items: list[dict[str, Any]] = []
    batch_size = max(16, GALLERY_INDEX_PROGRESS_BATCH)
    for child, file_stat in _iter_gallery_files(root):
        rel = child.relative_to(root)
        try:
            image_id = _gallery_id_for_rel(rel)
        except UnicodeEncodeError:
            app.logger.warning("Skipped a gallery image whose name is not valid UTF-8: %a", str(rel))
            continue
        items.append({
            "id": image_id,
            "name": child.name,
            "rel_path": rel.as_posix(),
            "folder": rel.parent.as_posix() if rel.parent.as_posix() != "." else "",
            "mtime": file_stat.st_mtime,
            "size": file_stat.st_size,
            "thumb_url": f"/api/gallery/thumb/{image_id}?v={_gallery_thumbnail_revision(file_stat)}",
        })
        if progressive and len(items) % batch_size == 0:
            with _GALLERY_LOCK:
                _GALLERY_INDEX.update({"loaded_at": time.time(), "root": root_key, "items": list(items), "complete": False})
                _GALLERY_SORT_CACHE.clear()
    if not gallery_available():
        raise FileNotFoundError(f"{GALLERY_ROOT} became unavailable during the scan")
    return root_key, items


_GALLERY_PERSISTED_SIGNATURE: dict[str, str | None] = {"value": None}


def _persist_gallery_index_cache(root_key: str, items: list[dict[str, Any]], loaded_at: float) -> None:
    """Persist the index for fast startup; skipped when nothing changed since the last write."""
    signature = hashlib.sha256(json.dumps([root_key, [item["thumb_url"] for item in items]], separators=(",", ":")).encode()).hexdigest()
    if signature == _GALLERY_PERSISTED_SIGNATURE["value"]:
        return
    try:
        _atomic_write_json(GALLERY_INDEX_CACHE_FILE, {"loaded_at": loaded_at, "root": root_key, "items": items, "complete": True, "thumb_recipe": _GALLERY_THUMB_RECIPE}, compact=True)
    except OSError as exc:
        app.logger.warning("Could not persist the gallery index cache: %s", exc)
        return
    _GALLERY_PERSISTED_SIGNATURE["value"] = signature


def load_gallery_index_cache_file() -> None:
    data = _load_json_file(GALLERY_INDEX_CACHE_FILE, dict)
    items = data.get("items")
    if data.get("root") != str(GALLERY_ROOT) or data.get("thumb_recipe") != _GALLERY_THUMB_RECIPE or not isinstance(items, list):
        return
    with _GALLERY_LOCK:
        if _GALLERY_INDEX.get("root") == data["root"] and _GALLERY_INDEX.get("loaded_at"):
            return  # a concurrent scan already published the live index
        _GALLERY_INDEX.update({
            "loaded_at": _coerce_float(data.get("loaded_at"), 0.0),
            "root": data.get("root"),
            "items": items,
            "complete": bool(data.get("complete", True)),
        })
        _GALLERY_SORT_CACHE.clear()


def _refresh_gallery_index_background() -> None:
    global _GALLERY_INDEX_REFRESHING
    root_key = str(GALLERY_ROOT)
    with _GALLERY_LOCK:
        # If a complete snapshot already exists, keep it stable for the UI while
        # the refresh walks the NAS tree. Publishing partial batches over a
        # complete sorted index makes thumbnails pop into different positions.
        publish_progressively = not (
            _GALLERY_INDEX.get("root") == root_key
            and _GALLERY_INDEX.get("complete")
            and bool(_GALLERY_INDEX.get("items"))
        )
    try:
        root_key, items = _scan_gallery_index(progressive=publish_progressively)
        loaded_at = time.time()
        with _GALLERY_LOCK:
            _GALLERY_INDEX.update({"loaded_at": loaded_at, "root": root_key, "items": items, "complete": True})
            _GALLERY_SORT_CACHE.clear()
        _persist_gallery_index_cache(root_key, items, loaded_at)
    except Exception as exc:
        # The previous index and its cache file stay: an unreachable share must not empty the gallery.
        with _GALLERY_LOCK:
            _GALLERY_INDEX["failed_at"] = time.time()
        app.logger.warning("Gallery scan failed; keeping the previous index: %s", exc, exc_info=not isinstance(exc, OSError))
    finally:
        with _GALLERY_LOCK:
            _GALLERY_INDEX_REFRESHING = False


def _schedule_gallery_index_refresh() -> None:
    global _GALLERY_INDEX_REFRESHING
    with _GALLERY_LOCK:
        if _GALLERY_INDEX_REFRESHING:
            return
        _GALLERY_INDEX_REFRESHING = True
    _GALLERY_THUMB_EXECUTOR.submit(_refresh_gallery_index_background)


def sorted_gallery_items_nonblocking(sort: str = "newest") -> tuple[list[dict[str, Any]], bool]:
    """Return currently-known gallery items without forcing a full tree walk.

    If the in-memory index is missing or stale, schedule/continue a background
    refresh and return the best cached or progressively-scanned subset so the UI
    can paint immediately after a browser refresh.
    """
    root_key = str(GALLERY_ROOT)
    sort = sort if sort in GALLERY_SORTS else "newest"

    def snapshot() -> tuple[list[dict[str, Any]], float, bool]:
        # Items and their loaded_at are read together so the sort cache key matches the items.
        with _GALLERY_LOCK:
            loaded_at = float(_GALLERY_INDEX.get("loaded_at") or 0.0)
            stale = _GALLERY_INDEX.get("root") != root_key or time.time() - loaded_at >= GALLERY_INDEX_TTL_SECONDS or not _GALLERY_INDEX.get("complete")
            retry = time.time() - _GALLERY_INDEX["failed_at"] >= GALLERY_INDEX_TTL_SECONDS
            return list(_GALLERY_INDEX.get("items") or []), loaded_at, stale and retry

    cached_items, index_loaded_at, needs_refresh = snapshot()
    if not cached_items and not index_loaded_at:
        load_gallery_index_cache_file()
        cached_items, index_loaded_at, needs_refresh = snapshot()
    if needs_refresh:
        _schedule_gallery_index_refresh()

    with _GALLERY_LOCK:
        cached = _GALLERY_SORT_CACHE.get(sort)
        if cached and cached.get("index_loaded_at") == index_loaded_at:
            return list(cached.get("items") or []), bool(needs_refresh or _GALLERY_INDEX_REFRESHING)

    if sort == "name":
        sorted_items = sorted(cached_items, key=lambda item: (str(item.get("name") or "").lower(), str(item.get("rel_path") or "").lower()))
    elif sort == "folder":
        sorted_items = sorted(cached_items, key=lambda item: (str(item.get("folder") or "").lower(), str(item.get("name") or "").lower()))
    elif sort == "oldest":
        sorted_items = sorted(cached_items, key=lambda item: float(item.get("mtime") or 0))
    else:
        sorted_items = sorted(cached_items, key=lambda item: float(item.get("mtime") or 0), reverse=True)
    with _GALLERY_LOCK:
        _GALLERY_SORT_CACHE[sort] = {"index_loaded_at": index_loaded_at, "items": list(sorted_items)}
    return sorted_items, bool(needs_refresh or _GALLERY_INDEX_REFRESHING)


def _gallery_thumb_lock(thumb_path: Path) -> threading.Lock:
    return _GALLERY_THUMB_LOCKS[hash(str(thumb_path)) % len(_GALLERY_THUMB_LOCKS)]


@functools.lru_cache(maxsize=500)  # one maximum-size gallery page
def _stored_thumbnail_revision(thumb_path: Path, file_revision: str) -> str | None:
    # Keyed by the thumbnail's own stat identity, so a replaced file rereads its marker.
    try:
        with Image.open(thumb_path) as image:
            return image.getexif().get(270)  # ImageDescription, written together with the pixels
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno is not None:
            raise
        return None  # Pillow could not identify/decode this cached thumbnail


def ensure_gallery_thumbnail(source_path: Path, rel: Path) -> Path:
    thumb_path = _thumb_path_for_rel(rel)
    with _gallery_thumb_lock(thumb_path):
        revision = _gallery_thumbnail_revision(source_path.stat())
        try:
            thumbnail_stat = thumb_path.stat()
        except FileNotFoundError:
            pass
        else:
            if _stored_thumbnail_revision(thumb_path, _file_revision(thumbnail_stat)) == revision:
                return thumb_path
        thumb_path.parent.mkdir(parents=True, exist_ok=True)
        with _atomic_replace(thumb_path) as tmp:
            with Image.open(source_path) as source:
                if source.format == "JPEG":
                    # Let libjpeg decode at a reduced scale (still >= the thumbnail size).
                    source.draft("RGB", (GALLERY_THUMB_SIZE, GALLERY_THUMB_SIZE))
                oriented = _oriented_rgb_source(source)
                if oriented.has_transparency_data:
                    # Resample alpha, including palette/PNG color keys, with the foreground.
                    oriented = oriented.convert("RGBA")
                oriented.thumbnail((GALLERY_THUMB_SIZE, GALLERY_THUMB_SIZE), Image.Resampling.LANCZOS)
                exif = Image.Exif()
                exif[270] = revision
                thumb = _flatten_to_rgb(oriented, "#111318")
                thumb.save(tmp, format="WEBP", quality=78, method=4, exif=exif, icc_profile=thumb.info.get("icc_profile", b""))
            if revision != _gallery_thumbnail_revision(source_path.stat()):
                raise OSError("Gallery image changed while creating its thumbnail")
        return thumb_path


def _prefetch_gallery_thumbnail_item(item: dict[str, Any]) -> None:
    image_id = str(item.get("id") or "")
    try:
        source_path, rel = _gallery_path_for_id(image_id)
        ensure_gallery_thumbnail(source_path, rel)
        with _GALLERY_THUMB_PREFETCH_LOCK:
            _GALLERY_THUMB_FRESH[image_id] = item["thumb_url"]
    except PermissionError:
        repair_gallery_permissions()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        app.logger.debug("Gallery thumbnail prefetch failed for %s: %s", item.get("rel_path"), exc)
    except Exception:  # nobody reads this task's result
        app.logger.exception("Gallery thumbnail prefetch failed for %s", item.get("rel_path"))
    finally:
        with _GALLERY_THUMB_PREFETCH_LOCK:
            _GALLERY_THUMB_PREFETCH_INFLIGHT.discard(image_id)


def prefetch_gallery_thumbnails(items: list[dict[str, Any]]) -> None:
    """Queue thumbnail generation for a page; freshness is checked on the worker, not the request thread."""
    for item in items[:max(0, GALLERY_PREFETCH_THUMBS)]:
        image_id = str(item.get("id") or "")
        with _GALLERY_THUMB_PREFETCH_LOCK:
            if not image_id or _GALLERY_THUMB_FRESH.get(image_id) == item["thumb_url"] or image_id in _GALLERY_THUMB_PREFETCH_INFLIGHT:
                continue
            _GALLERY_THUMB_PREFETCH_INFLIGHT.add(image_id)
        _GALLERY_THUMB_EXECUTOR.submit(_prefetch_gallery_thumbnail_item, dict(item))


@app.get("/api/gallery")
def api_gallery_list():
    sort = str(request.args.get("sort") or "newest")
    offset = _coerce_int(request.args.get("offset"), 0, minimum=0)
    limit = _coerce_int(request.args.get("limit"), 120, minimum=1, maximum=500)
    items, index_refreshing = sorted_gallery_items_nonblocking(sort)
    page_items = items[offset:offset + limit]
    prefetch_gallery_thumbnails(page_items)
    return jsonify({
        "ok": True,
        "enabled": gallery_available(),
        "source_root": str(GALLERY_ROOT),
        "total": len(items),
        "offset": offset,
        "limit": limit,
        "items": page_items,
        "index_refreshing": bool(index_refreshing),
        "index_complete": bool(_GALLERY_INDEX.get("complete")),
    })


@app.get("/api/gallery/thumb/<image_id>")
def api_gallery_thumb(image_id: str):
    try:
        source_path, rel = _gallery_path_for_id(image_id)
        try:
            thumb_path = ensure_gallery_thumbnail(source_path, rel)
        except PermissionError:
            repair_gallery_permissions(failure_observed_at=time.time())
            thumb_path = ensure_gallery_thumbnail(source_path, rel)
        response = send_file(thumb_path, mimetype="image/webp", max_age=31536000, conditional=True, etag=True)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404


@app.get("/api/gallery/source/<image_id>")
def api_gallery_source(image_id: str):
    try:
        source_path, _rel = _gallery_path_for_id(image_id)
        if not os.access(source_path, os.R_OK):
            repair_gallery_permissions(failure_observed_at=time.time())
        response = send_file(source_path, max_age=31536000, conditional=True, etag=True)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response
    except (OSError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404


@app.post("/api/gallery/select/<image_id>")
def api_gallery_select(image_id: str):
    try:
        source_path, rel = _gallery_path_for_id(image_id)
        if not os.access(source_path, os.R_OK):
            repair_gallery_permissions(failure_observed_at=time.time())
            if not os.access(source_path, os.R_OK):
                raise ApiError(403, "Gallery image is not readable")
        source_stat = source_path.stat()
    except FileNotFoundError as exc:
        raise ApiError(404, str(exc)) from exc
    except ValueError as exc:
        raise ApiError(400, str(exc)) from exc
    return jsonify({
        "ok": True,
        "source_url": f"/api/gallery/source/{_gallery_id_for_rel(rel)}?v={_file_revision(source_stat)}",
        "rel_path": rel.as_posix(),
        "filename": source_path.name,
    })


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    state = load_state()
    return jsonify(
        {
            "ok": True,
            "synced": bool(state.get("parameters")),
            "settings_summary": preferred_settings_summary(state),
            "last_result_url": result_url(state),
            "last_upscale_url": upscale_url(),
            "last_tiled_url": tiled_url(),
            "last_input_url": input_url(),
            "last_input_original_url": input_original_url(),
            "last_generation": compact_last_generation(state.get("last_generation")),
            "presets": preset_choices(),
        }
    )


@app.post("/api/save-preset")
def api_save_preset():
    payload = json_object_body()
    name = str(payload.get("name") or "").strip()
    if not name:
        return jsonify({"ok": False, "error": "Preset name is required"}), 400
    settings = payload.get("settings")
    if not isinstance(settings, dict):
        return jsonify({"ok": False, "error": "Preset settings are required"}), 400
    settings = validated_settings_summary(settings)
    with _PRESETS_LOCK:
        presets = load_presets()
        presets[name] = {"name": name, "settings": settings, "updated_at": time.time()}
        save_presets(presets)
    return jsonify({"ok": True, "name": name, "presets": preset_choices()})


@app.post("/api/delete-preset")
def api_delete_preset():
    payload = json_object_body()
    name = str(payload.get("name") or "").strip()
    if not name:
        return jsonify({"ok": False, "error": "Preset name is required"}), 400
    with _PRESETS_LOCK:
        presets = load_presets()
        if name not in presets:
            return jsonify({"ok": False, "error": "Preset not found"}), 404
        del presets[name]
        save_presets(presets)
    return jsonify({"ok": True, "name": name, "presets": preset_choices()})


@app.post("/api/load-preset")
def api_load_preset():
    payload = json_object_body()
    name = str(payload.get("name") or "").strip()
    presets = load_presets()
    preset = presets.get(name)
    if not preset:
        return jsonify({"ok": False, "error": "Preset not found"}), 404
    settings = validated_settings_summary(preset.get("settings") or {})
    with locked_state() as state:
        summary = store_loaded_settings(state, parameters_from_settings_summary(settings, state.get("parameters") or {}), settings)
    return jsonify({"ok": True, "name": name, "settings_summary": summary, "presets": preset_choices()})


@app.post("/api/load-settings-from-png")
def api_load_settings_from_png():
    image_bytes, source_label = request_image_bytes()
    verify_image_bytes(image_bytes)
    parsed = png_info_from_image_bytes(image_bytes, source_label)  # a slow A1111 call that may fail: before the state is touched
    with locked_state() as state:
        summary = store_loaded_settings(state, parsed["parameters"], parsed["settings_summary"])
    return jsonify({"ok": True, "settings_summary": summary, "presets": preset_choices()})


@app.post("/api/png-info")
def api_png_info():
    image_bytes, source_label = request_image_bytes()
    verify_image_bytes(image_bytes)
    return jsonify({"ok": True, **png_info_from_image_bytes(image_bytes, source_label)})


@app.post("/api/create-preset-from-png")
def api_create_preset_from_png():
    name = str(request.form.get("name") or "").strip()
    if not name:
        return jsonify({"ok": False, "error": "Preset name is required"}), 400
    image_bytes, source_label = request_image_bytes()
    verify_image_bytes(image_bytes)
    parsed = png_info_from_image_bytes(image_bytes, source_label)
    with _PRESETS_LOCK:
        presets = load_presets()
        presets[name] = {"name": name, "settings": parsed["settings_summary"], "updated_at": time.time(), "source": source_label}
        save_presets(presets)
    return jsonify({"ok": True, "name": name, "settings_summary": parsed["settings_summary"], "presets": preset_choices()})



@app.get("/api/a1111-settings")
def api_a1111_settings():
    try:
        options = fetch_a1111_options()
    except requests.RequestException as exc:
        return jsonify({"ok": False, "error": str(exc), "options": {}, "schema": []}), 502
    schema, errors = merged_settings_schema(options)
    return jsonify({"ok": True, "options": options, "schema": schema, "errors": errors})


@app.post("/api/a1111-settings")
@serialized_a1111_runtime
def api_apply_a1111_settings():
    payload = json_object_body()
    changes = payload.get("changes", {})
    if not isinstance(changes, dict):
        return jsonify({"ok": False, "error": "changes must be an object"}), 400
    changes = {str(key): value for key, value in changes.items() if not str(key).startswith("_")}
    failure: requests.RequestException | None = None
    try:
        before = fetch_a1111_options()
        if changes:
            try:
                set_a1111_options(changes)
            except requests.RequestException as exc:
                failure = exc  # the options before the failing one stay applied: report what A1111 has now
            finally:
                invalidate_runtime_caches()
        after = fetch_a1111_options() if changes else before
    except requests.RequestException as exc:
        return jsonify({"ok": False, "error": str(failure or exc)}), 502
    schema, errors = merged_settings_schema(after)
    result = {"ok": True, "options": after, "schema": schema, "errors": errors}
    if not changes:
        return jsonify({**result, "changed": [], "failed": [], "message": "No settings changed."})
    changed = [key for key in changes if before.get(key) != after.get(key)]
    failed = [key for key in changes if after.get(key) != changes.get(key)]
    # A checkpoint/VAE chosen here is the controller's selection too, exactly as through /api/model and /api/vae.
    for option_key, parameter_key, summary_key in (("sd_model_checkpoint", "Model", "model"), ("sd_vae", "VAE", "vae")):
        if option_key in changed and after.get(option_key):
            persist_selected_checkpoint_setting(parameter_key, summary_key, str(after[option_key]))
    result.update({"changed": changed, "failed": failed})
    if failure is not None:
        return jsonify({**result, "ok": False, "error": str(failure)}), 502
    return jsonify(result)


def _openclaw_token_count(text: str, steps: int) -> dict[str, Any]:
    response = requests.post(f"{A1111_URL}/sdapi/v1/openclaw/token-count", json={"text": text, "steps": steps}, timeout=20)
    response.raise_for_status()
    data = response.json()
    if data.get("ok", True) is False:
        raise RuntimeError(data.get("error") or "openclaw token counter failed")
    return {"token_count": data.get("token_count"), "max_length": data.get("max_length")}


@app.post("/api/token-count")
def api_token_count():
    """Token counts for both prompts, with selected embeddings composed in as generation does."""
    payload = json_object_body()
    steps = _coerce_int(payload.get("steps"), 20, minimum=1, maximum=1000)
    embeddings = normalize_embeddings(payload.get("embeddings") or [])
    known = fetch_known_embedding_names()
    texts = {
        "positive": compose_prompt_with_extra_networks(str(payload.get("positive") or ""), embeddings, known_embeddings=known),
        "negative": compose_negative_prompt_with_embeddings(str(payload.get("negative") or ""), embeddings, known_embeddings=known),
    }
    counts, errors = _parallel_fetch({side: (functools.partial(_openclaw_token_count, text, steps), None) for side, text in texts.items()})
    if errors:
        raise ApiError(502, "Token count failed", "; ".join(f"{side}: {error}" for side, error in errors.items()))
    return jsonify({"ok": True, "source": "openclaw", **counts})


@app.post("/api/clear-cond-cache")
@serialized_a1111_runtime
def api_clear_cond_cache():
    try:
        response = requests.post(f"{A1111_URL}/sdapi/v1/openclaw/clear-cond-cache", timeout=20)
        response.raise_for_status()
        data = response.json()
        if not data.get("ok", False):
            return jsonify({"ok": False, "error": data.get("error") or "A1111 cache clear endpoint failed", "details": data}), 502
        return jsonify({"ok": True, **data})
    except (requests.RequestException, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502




def booru_seed_valence(lookup: str) -> tuple[str | None, str | None]:
    for label, pattern in BOORU_SEED_POSITIVE_TAG_PATTERNS:
        if pattern.search(lookup):
            return "positive", label
    for label, pattern in BOORU_SEED_NEGATIVE_TAG_PATTERNS:
        if pattern.search(lookup):
            return "negative", label
    return None, None


def prompt_seed_key(tag: str) -> str:
    return re.sub(r"[\s_-]+", "_", str(tag or "").strip().lower())


def add_seed_tag(target: list[str], seen: set[str], tag: str, limit: int) -> None:
    raw = str(tag or "").strip()
    cleaned = SDXL_ILLUSTRIOUS_SEED_TAG_REWRITES.get(booru_normalize_lookup(raw) or raw.lower(), raw).replace("_", " ")
    if not cleaned or len(target) >= limit:
        return
    key = prompt_seed_key(cleaned)
    if key not in seen:
        seen.add(key)
        target.append(cleaned)


_BOORU_SEED_TEXT_TAGS = {"text", "translated", "hard-translated", "text_focus", "wall_of_text", "mirrored_text", "foreground_text", "background_text", "censored_text", "speech_bubble", "thought_bubble", "sound_effects"}


def _booru_seed_negative_wanted(lookup: str, group: str) -> bool:
    if "logo" in lookup and lookup != "logo" or "username" in lookup and lookup != "username":
        return False
    return group != "text_translation" or lookup in _BOORU_SEED_TEXT_TAGS


def build_booru_seed_prompts(positive_limit: int | None = None, negative_limit: int | None = None, mode: str = "quality") -> dict[str, Any]:
    """Quality seeds for both prompts. "broad" adds medium, rendering and quality-adjacent tags. Neither mode holds
    rating, subject, clothing or hair tags."""
    status = ensure_booru_tag_db_ready()
    if not status.get("ready"):
        raise RuntimeError(f"Booru tag DB is not ready: {status.get('error') or 'not imported'}")
    broad = mode == "broad"
    positive_limit = _coerce_int(positive_limit, 1800 if broad else 300, minimum=1, maximum=10000)
    negative_limit = _coerce_int(negative_limit, 1200, minimum=1, maximum=5000)
    positive: list[str] = []
    negative: list[str] = []
    seen_positive: set[str] = set()
    seen_negative: set[str] = set()

    for tag in SDXL_ILLUSTRIOUS_POSITIVE_SEED_TAGS + (SDXL_ILLUSTRIOUS_MEDIUM_SEED_TAGS + SDXL_ILLUSTRIOUS_TECH_QUALITY_SEED_TAGS if broad else []):
        add_seed_tag(positive, seen_positive, tag, positive_limit)
    for tag in SDXL_ILLUSTRIOUS_NEGATIVE_SEED_TAGS:
        add_seed_tag(negative, seen_negative, tag, negative_limit)

    with sqlite3.connect(BOORU_TAG_DB_FILE) as conn:
        for (raw_name,) in conn.execute(
            """
            SELECT name
            FROM tags
            WHERE category IN (?, ?)
            ORDER BY COALESCE(post_count, 0) DESC, name COLLATE NOCASE ASC
            """,
            tuple(sorted(BOORU_SEED_ALLOWED_CATEGORIES)),
        ):
            name = str(raw_name or "").strip()
            if not name:
                continue
            lookup = booru_normalize_lookup(name) or name.lower()
            valence, group = booru_seed_valence(lookup)
            if valence == "positive":
                add_seed_tag(positive, seen_positive, name, positive_limit)
            elif valence == "negative":
                if _booru_seed_negative_wanted(lookup, group):
                    add_seed_tag(negative, seen_negative, name, negative_limit)
            elif broad and prompt_seed_key(name) not in seen_negative and any(pattern.search(lookup) for _label, pattern in BOORU_SEED_QUALITY_ADJACENT_PATTERNS):
                add_seed_tag(positive, seen_positive, name, positive_limit)
    return {
        "positive": ", ".join(positive),
        "negative": ", ".join(negative),
        "positive_count": len(positive),
        "negative_count": len(negative),
    }


@app.post("/api/booru-tags/seed-prompts")
def api_booru_tags_seed_prompts():
    payload = json_object_body()
    try:
        result = build_booru_seed_prompts(payload.get("positive_limit"), payload.get("negative_limit"), payload.get("mode", "quality"))
        return jsonify({"ok": True, **result})
    except (RuntimeError, sqlite3.Error, requests.RequestException) as exc:
        return jsonify({"ok": False, "error": str(exc), "db": booru_tag_db_status()}), 502


BOORU_LOOKUP_MAX_CHUNKS = 1000


@app.post("/api/booru-tags/lookup")
def api_booru_tags_lookup():
    payload = json_object_body()
    chunks = payload.get("chunks", [])
    if not isinstance(chunks, list):
        return jsonify({"ok": False, "error": "chunks must be a list", "results": []}), 400
    try:
        results, status = lookup_booru_tags([str(item or "") for item in chunks[:BOORU_LOOKUP_MAX_CHUNKS]])
        return jsonify({"ok": True, "results": results, "db": status, "limit": BOORU_LOOKUP_MAX_CHUNKS, "truncated": len(chunks) > BOORU_LOOKUP_MAX_CHUNKS})
    except (RuntimeError, sqlite3.Error, requests.RequestException) as exc:
        return jsonify({"ok": False, "error": str(exc), "results": [], "db": booru_tag_db_status()}), 502


@app.post("/api/lora-note")
def api_lora_note():
    payload = json_object_body()
    name = str(payload.get("name") or "").strip()
    if not name:
        return jsonify({"ok": False, "error": "name is required"}), 400
    updates: dict[str, Any] = {}
    for text_key in ("triggers", "notes"):
        if text_key in payload:
            updates[text_key] = str(payload.get(text_key) or "").strip()
    for numeric_key in ("last_te", "last_unet"):
        if numeric_key in payload:
            raw = payload.get(numeric_key)
            if raw in (None, ""):
                updates[numeric_key] = None
                continue
            try:
                number = float(raw)
            except (TypeError, ValueError):
                number = math.nan
            if not math.isfinite(number):
                return jsonify({"ok": False, "error": f"{numeric_key} must be a number"}), 400
            updates[numeric_key] = number
    with locked_state() as state:
        notes = state.setdefault("lora_notes", {})
        current = {**(notes.get(name) or {}), **updates, "updated_at": time.time()}
        notes[name] = current
    return jsonify({"ok": True, "name": name, "notes": current})



@app.get("/api/options")
def api_options():
    state = load_state()
    fetched, errors = _parallel_fetch({
        "models": (fetch_model_choices, []),
        "checkpoints": (fetch_current_checkpoints, {}),
        "sampler_metadata": (fetch_sampler_metadata, []),
        "multi_sampler_extension": (fetch_multi_sampler_extension, None),
        "schedulers": (fetch_scheduler_choices, []),
        "upscalers": (fetch_upscaler_choices, []),
        "vaes": (fetch_vae_choices, []),
        "loras": (fetch_lora_choices, []),
        "embeddings": (fetch_embedding_choices, []),
        "hypernetworks": (fetch_hypernetwork_choices, []),
        "sdpa_backend": (fetch_sdpa_backend_status, None),
    })
    checkpoints = fetched.pop("checkpoints")
    sampler_metadata = fetched.pop("sampler_metadata")
    extension = fetched.pop("multi_sampler_extension")
    return jsonify({
        "ok": True,
        **fetched,
        "current_model": checkpoints.get("current_model"),
        "current_vae": checkpoints.get("current_vae"),
        "samplers": [item["name"] for item in sampler_metadata if item.get("name")],
        "multi_sampler": multi_sampler_options(extension, errors.get("multi_sampler_extension")),
        "errors": errors,
        "controller_settings": controller_settings(state),
    })


def _switch_checkpoint_option(kind: str, label: str, option_key: str, parameter_key: str, fetch_choices: Callable[[], list[str]], fetch_current: Callable[[], Any]):
    payload = json_object_body()
    value = str(payload.get(kind) or "").strip()
    if not value:
        return jsonify({"ok": False, "error": f"{label} is required"}), 400
    try:
        available = set(fetch_choices())
        if available and value not in available:
            return jsonify({"ok": False, "error": f"{label} not found: {value}"}), 404
        set_a1111_options({option_key: value})
    except requests.RequestException as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502
    finally:
        invalidate_runtime_caches()
    state = persist_selected_checkpoint_setting(parameter_key, kind, value)
    return jsonify({"ok": True, kind: value, "settings_summary": preferred_settings_summary(state), f"current_{kind}": fetch_current()})


@app.post("/api/model")
@serialized_a1111_runtime
def api_model():
    return _switch_checkpoint_option("model", "Model", "sd_model_checkpoint", "Model", fetch_model_choices, fetch_current_model)


@app.post("/api/vae")
@serialized_a1111_runtime
def api_vae():
    return _switch_checkpoint_option("vae", "VAE", "sd_vae", "VAE", fetch_vae_choices, fetch_current_vae)



@app.get("/api/training-options")
def api_training_options():
    return jsonify({"ok": True, **fetch_training_options()})


@app.get("/api/training-status")
def api_training_status():
    try:
        progress = fetch_a1111_progress_cached()
    except (requests.RequestException, ValueError) as exc:
        progress = {"ok": False, "error": str(exc), "active": False, "progress": 0.0}
    return jsonify({"ok": True, "state": load_training_state(), "progress": progress, "dataset_prep": {"active": bool(load_dataset_prep_state().get("active"))}})


@app.post("/api/training/create-embedding")
@serialized_a1111_runtime
def api_training_create_embedding():
    payload = json_object_body()
    try:
        result = create_a1111_embedding(payload)
        return jsonify({"ok": True, **result, **fetch_training_options()})
    except (requests.RequestException, RuntimeError) as exc:  # before ValueError: JSONDecodeError is both
        return jsonify({"ok": False, "error": str(exc)}), 502
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.post("/api/training/create-hypernetwork")
@serialized_a1111_runtime
def api_training_create_hypernetwork():
    payload = json_object_body()
    try:
        result = create_a1111_hypernetwork(payload)
        return jsonify({"ok": True, **result, **fetch_training_options()})
    except (requests.RequestException, RuntimeError) as exc:  # before ValueError: JSONDecodeError is both
        return jsonify({"ok": False, "error": str(exc)}), 502
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.post("/api/training/inspect-dataset")
def api_training_inspect_dataset():
    payload = json_object_body()
    try:
        return jsonify({"ok": True, "dataset": inspect_training_dataset(payload.get("path") or payload.get("dataset_directory"))})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.get("/api/training/dataset-prep-status")
def api_training_dataset_prep_status():
    return jsonify({"ok": True, "state": load_dataset_prep_state()})


@app.post("/api/training/prepare-dataset")
def api_training_prepare_dataset():
    try:
        payload = dataset_prep_request(json_object_body())
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    worker = threading.Thread(target=run_dataset_prep_job, args=(payload,), daemon=True)
    return _start_background_job(DATASET_PREP_LOCK, load_dataset_prep_state, save_dataset_prep_state, worker,
                                 busy="A dataset prep job is already running", request_data=payload,
                                 progress=0.0, current=0, total=0)


@app.post("/api/training/start")
def api_training_start():
    payload = json_object_body()
    try:
        mode, request_payload = normalize_training_payload(payload)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    job_id = f"{time.time_ns()}-{random.randrange(1 << 30)}"
    worker = threading.Thread(target=run_a1111_training_job, args=(mode, request_payload, job_id), daemon=True, name="training")
    return _start_background_job(TRAINING_LOCK, load_training_state, save_training_state, worker,
                                 busy="A training job is already running", request_data=request_payload,
                                 queued=True, job_id=job_id, mode=mode, history=[])


@app.post("/api/training/interrupt")
def api_training_interrupt():
    with TRAINING_LOCK:
        state = load_training_state()
        if state.get("active") and state.get("queued"):
            # Still waiting for the runtime: cancel it rather than interrupting whatever A1111 is running. Decided
            # under the lock the worker takes to leave the queue, so it either sees the cancel or is already running.
            save_training_state(finished_training_state(state, {k: state.get(k) for k in ("started_at", "mode", "request", "job_id")} | {"result": None, "error": "Cancelled before training started"}))
            return jsonify({"ok": True, "cancelled": True, "state": load_training_state()})
        target_id = state.get("job_id") if state.get("active") else None
    # The job holds the controller's runtime, but A1111 may still be finishing another client's work first:
    # interrupting now would stop that work, and the training would run on, recorded as interrupted.
    probe = a1111_probe() if target_id is not None else None
    if probe is not None:
        job = str((probe.get("state") or {}).get("job") or "")
        if not job.startswith("train"):
            running = f"it is running {job}" if job else "no job is running"
            return jsonify({"ok": False, "error": f"A1111 is not training yet ({running}); nothing was interrupted. Try again once training shows progress."}), 409
    try:
        response = requests.post(f"{A1111_URL}/sdapi/v1/interrupt", timeout=30)
        response.raise_for_status()
        with TRAINING_LOCK:
            state = load_training_state()
            if target_id is not None and state.get("active") and state.get("job_id") == target_id:
                state["interrupt_requested_at"] = time.time()
                save_training_state(state)
        return jsonify({"ok": True, "state": load_training_state()})
    except requests.RequestException as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502



@app.post("/api/lora-normalization/preview")
def api_lora_normalization_preview():
    payload = json_object_body()
    try:
        loras = normalize_loras(payload.get("loras") or payload.get("loras_json") or [])
        return jsonify({"ok": True, **lora_normalization_plan(loras), "state": load_lora_normalization_state()})
    except requests.RequestException as exc:
        return jsonify({"ok": False, "error": str(exc), "state": load_lora_normalization_state()}), 502


@app.post("/api/lora-normalization/cleanup")
def api_lora_normalization_cleanup():
    """Report (``dry_run``, the default) or remove redundant X_FIX_FIX… LoRAs; see cleanup_redundant_lora_fixes."""
    payload = json_object_body()
    # Deleting needs an explicit JSON false; anything else previews.
    if payload.get("dry_run", True) is not False:
        return jsonify({"ok": True, **cleanup_redundant_lora_fixes(dry_run=True)})
    return _api_lora_normalization_cleanup_now()


@serialized_a1111_runtime
def _api_lora_normalization_cleanup_now():
    return jsonify({"ok": True, **cleanup_redundant_lora_fixes(dry_run=False)})


@app.get("/api/lora-normalization/status")
def api_lora_normalization_status():
    return jsonify({"ok": True, **load_lora_normalization_state()})


@app.post("/api/lora-normalization/normalize")
def api_lora_normalization_normalize():
    payload = json_object_body()
    loras = normalize_loras(payload.get("loras") or payload.get("loras_json") or [])
    if not loras:
        return jsonify({"ok": False, "error": "No active LoRAs supplied"}), 400
    worker = threading.Thread(target=run_lora_normalization_job, args=(loras,), daemon=True)
    return _start_background_job(LORA_NORMALIZATION_LOCK, load_lora_normalization_state, save_lora_normalization_state, worker,
                                 busy="A LoRA normalization job is already running", request_data={"loras": loras})


@app.get("/api/model-converter-options")
def api_model_converter_options():
    try:
        return jsonify({"ok": True, **fetch_model_converter_options(), "state": load_model_converter_state()})
    except (requests.RequestException, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc), "models": [], "vaes": [], "state": load_model_converter_state()}), 502


@app.get("/api/model-converter-status")
def api_model_converter_status():
    return jsonify({"ok": True, **load_model_converter_state()})


@app.post("/api/model-convert")
def api_model_convert():
    payload = json_object_body()
    try:
        resolved = normalize_model_converter_payload(payload)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    worker = threading.Thread(target=run_model_converter_job, args=(resolved, payload), daemon=True, name="model-converter")
    return _start_background_job(MODEL_CONVERTER_LOCK, load_model_converter_state, save_model_converter_state, worker,
                                 busy="A model conversion is already running", request_data=payload, result="")


@app.post("/api/model-merge")
@serialized_a1111_runtime
def api_model_merge():
    payload = json_object_body()
    try:
        with long_runtime_job("Checkpoint merge"):
            message = run_a1111_model_merge(payload)
    except (RuntimeError, requests.RequestException) as exc:  # before ValueError: JSONDecodeError is both
        return jsonify({"ok": False, "error": str(exc)}), 502
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        invalidate_runtime_caches()
    # The merge already succeeded; listing failures are reported, not turned into a merge failure.
    listing, errors = _parallel_fetch({"models": (fetch_model_choices, []), "checkpoints": (fetch_current_checkpoints, {})})
    return jsonify({
        "ok": True,
        "message": message,
        "models": listing["models"],
        "current_model": listing["checkpoints"].get("current_model"),
        "errors": errors,
    })


@app.get("/api/model-management")
def api_model_management_list():
    kinds = set(request.args.getlist("kind")) or None
    if kinds is not None and not kinds <= set(MODEL_MANAGEMENT_DIRS):
        return jsonify({"ok": False, "error": f"kind must be one of: {', '.join(MODEL_MANAGEMENT_DIRS)}", "models": []}), 400
    try:
        return jsonify({"ok": True, "models": list_managed_model_files(kinds)})
    except OSError as exc:
        return jsonify({"ok": False, "error": str(exc), "models": []}), 500


@app.post("/api/model-management/delete")
@serialized_a1111_runtime
def api_model_management_delete():
    payload = json_object_body()
    try:
        deleted = delete_managed_model_file(payload.get("kind"), payload.get("relative_path"))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404
    except OSError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502
    refresh_error = None
    try:
        response = requests.post(f"{A1111_URL}/sdapi/v1/{MODEL_REFRESH_ENDPOINTS[deleted['kind']]}", timeout=120)
        response.raise_for_status()
    except requests.RequestException as exc:
        refresh_error = f"File deleted, but A1111 did not refresh its list: {exc}"
    finally:
        invalidate_runtime_caches()
    return jsonify({"ok": True, "deleted": deleted, "refresh_error": refresh_error, "models": list_managed_model_files({deleted["kind"]})})


@app.post("/api/model-info")
def api_model_info():
    payload = json_object_body()
    try:
        info = fetch_model_info(payload.get("model") or payload.get("primary_model_name"))
        return jsonify({"ok": True, "info": info})
    except (requests.RequestException, RuntimeError) as exc:  # before ValueError: JSONDecodeError is both
        return jsonify({"ok": False, "error": str(exc)}), 502
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.post("/api/runtime-performance/cudnn-benchmark")
@serialized_a1111_runtime
def api_runtime_performance_cudnn_benchmark():
    data = json_object_body()
    if not isinstance(data.get("enabled"), bool):
        return jsonify({"ok": False, "error": "enabled must be true or false"}), 400
    performance = {**current_performance_settings(), "cudnn_benchmark": data["enabled"]}
    try:
        runtime_status = apply_cudnn_benchmark_settings(performance)
    except RuntimeError as exc:
        return jsonify({"ok": False, "error": "cuDNN benchmark toggle failed", "detail": str(exc)}), 502
    # Persist only after the runtime accepted it, and only this key: concurrent edits survive.
    with locked_state() as state:
        last_settings = state.get("last_settings") if isinstance(state.get("last_settings"), dict) else {}
        persisted = last_settings.get("performance")
        base = normalize_performance_settings(persisted) if isinstance(persisted, dict) and persisted else performance
        last_settings["performance"] = {**base, "cudnn_benchmark": data["enabled"]}
        state["last_settings"] = last_settings
    invalidate_runtime_caches()
    return jsonify({"ok": True, "performance": performance, "runtime_performance_status": {"cudnn_benchmark": runtime_status}})


@app.post("/api/controller-settings/lora-fix-mode")
def api_controller_lora_fix_mode():
    payload = json_object_body()
    mode = normalize_lora_fix_mode(payload.get("mode") or payload.get("lora_fix_mode"))
    if mode is None:
        return jsonify({"ok": False, "error": f"mode must be one of: {', '.join(LORA_FIX_MODES)}"}), 400
    return jsonify({"ok": True, "controller_settings": persist_lora_fix_mode(mode)})


@app.post("/api/lora-merge")
@serialized_a1111_runtime
def api_lora_merge():
    payload = json_object_body()
    try:
        with controller_activity("lora_merge", "Merging LoRAs"):
            result = merge_lora_safetensors(payload)
    except requests.RequestException as exc:  # before ValueError: JSONDecodeError is both
        return jsonify({"ok": False, "error": str(exc)}), 502
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    # The merge already succeeded; a failed listing is reported, not turned into a merge failure.
    listing, errors = _parallel_fetch({"loras": (fetch_lora_choices, [])})
    return jsonify({"ok": True, "result": result, "loras": listing["loras"], "errors": errors})


@app.get("/api/progress")
def api_progress():
    try:
        data = fetch_a1111_progress_cached()
        return jsonify({"ok": True, **data})
    except (requests.RequestException, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc), "active": False, "progress": 0.0}), 502


NO_BASELINE_ERROR = "No controller parameters saved yet. Load settings from a PNG or preset, or select an input image and generate once to establish a baseline."
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
# Guards the staged last_input*/last_*_input files so an original/processed pair
# always comes from the same request.
_INPUT_FILES_LOCK = threading.Lock()
# Page id -> number of its newest staged input selection (guarded by _INPUT_FILES_LOCK; the oldest page goes first).
_INPUT_SELECTIONS: dict[str, int] = {}
_INPUT_SELECTIONS_MAX_PAGES = 64


def requested_input_selection() -> tuple[str, int] | None:
    """The upload's ``input_selection``, "<page id>:<n>": n grows with every image the page selects."""
    raw = request.form.get("input_selection")
    if not raw:
        return None
    page, _, number = raw.rpartition(":")
    if not page or len(page) > 64 or not re.fullmatch(r"[0-9]{1,15}", number):
        raise ApiError(400, "Invalid input selection")
    return page, int(number)


def replace_state_file(stem: str, suffix: str, data: bytes) -> Path:
    """Atomically publish ``state/<stem><suffix>`` and drop same-stem files with other suffixes."""
    target = STATE_DIR / f"{stem}{suffix}"
    with _atomic_replace(target) as tmp:
        tmp.write_bytes(data)
    for old in STATE_DIR.glob(f"{stem}.*"):
        if old != target:
            old.unlink(missing_ok=True)
    return target


def _stage_original_file(source_name: str | None, data: bytes) -> Path:
    # Re-warming an identical input must not invalidate a browser's versioned source URL.
    # Hold _INPUT_FILES_LOCK throughout comparison/publication; compare incrementally to avoid
    # allocating another full-size copy of the upload.
    suffix = _input_suffix(source_name)
    current = latest_state_file("last_input_original")
    if current is not None and current.suffix == suffix:
        with current.open("rb") as f:
            if os.fstat(f.fileno()).st_size == len(data):
                view = memoryview(data)
                chunk = 1024 * 1024
                if all(f.read(chunk) == view[i:i + chunk] for i in range(0, len(data), chunk)):
                    return current
    return replace_state_file("last_input_original", suffix, data)


def _input_suffix(source_name: str | None) -> str:
    suffix = Path(source_name or "input.png").suffix.lower()
    return suffix if suffix in IMAGE_SUFFIXES else ".png"


def oriented_image_bytes(raw_bytes: bytes, source_name: str | None) -> tuple[bytes, str, bool, str]:
    """The source as the browser displays it: EXIF rotation applied (re-encoded as PNG only when needed).

    Inpaint masks are drawn over the displayed image; A1111 would rotate the init
    image but not the mask, misaligning them on phone photos.
    """
    with Image.open(BytesIO(raw_bytes)) as image:
        if image.getexif().get(_EXIF_ORIENTATION_TAG, 1) == 1:
            return raw_bytes, _input_suffix(source_name), False, "unprocessed"
        oriented = ImageOps.exif_transpose(image)
    return _png_bytes(oriented), ".png", False, "exif-oriented"


def verify_image_bytes(raw_bytes: bytes) -> None:
    try:
        with Image.open(BytesIO(raw_bytes)) as image:
            image.verify()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ApiError(400, "The input is not a readable image", str(exc)) from exc


def preprocess_input_bytes(raw_bytes: bytes, parameters: dict[str, Any], edit: InputEdit = _NO_INPUT_EDIT) -> tuple[bytes, str, bool, str]:
    try:
        # Input edits belong to the selected source; they never become a preset or a baseline setting.
        return preprocess_upload_image_cached(raw_bytes, {**parameters, "_input_edit": edit})
    except (Image.UnidentifiedImageError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ApiError(400, "The input is not a readable image", str(exc)) from exc
    except OSError as exc:
        # PIL reports truncated/corrupt image data as OSError; filesystem failures are not the caller's fault.
        if exc.errno is None:
            raise ApiError(400, "The input is not a readable image", str(exc)) from exc
        raise


@dataclasses.dataclass
class StagedInput:
    original_url: str | None  # both URLs are None when a newer selection kept its place
    input_url: str | None
    payload_bytes: bytes
    cache_hit: bool
    cache_key: str


def stage_generation_input(raw_bytes: bytes, source_name: str | None, parameters: dict[str, Any], *, preprocess: bool = True, edit: InputEdit = _NO_INPUT_EDIT,
                           cached_revision: str | None = None, selection: tuple[str, int] | None = None) -> StagedInput:
    """Publish the untouched source and the exact canvas sent to A1111.

    ``selection`` (see requested_input_selection) orders one page's uploads: requests may finish out of order, and
    the image selected last must stay the staged one. An older one gets its canvas without being published.
    """
    if preprocess:
        payload_bytes, ext, cache_hit, cache_key = preprocess_input_bytes(raw_bytes, parameters, edit)
    elif edit != _NO_INPUT_EDIT:
        payload_bytes, ext, cache_hit, cache_key = edited_input_bytes(raw_bytes, edit), ".png", False, "edited"
    else:
        verify_image_bytes(raw_bytes)
        payload_bytes, ext, cache_hit, cache_key = oriented_image_bytes(raw_bytes, source_name)
    with _INPUT_FILES_LOCK:
        # A warmup or generation may finish its preprocessing after another tab replaced the source.
        if cached_revision is not None:
            current = _cached_input_path()
            try:
                current_revision = _file_revision(current.stat()) if current is not None else None
            except FileNotFoundError:
                current_revision = None
            if current_revision != cached_revision:
                raise ApiError(409, _STALE_INPUT_MESSAGE)
        if selection is not None and selection[1] < _INPUT_SELECTIONS.get(selection[0], 0):
            return StagedInput(None, None, payload_bytes, cache_hit, cache_key)
        original_path = _stage_original_file(source_name, raw_bytes)
        input_path = replace_state_file("last_input", ext, payload_bytes)
        if selection is not None:
            _INPUT_SELECTIONS.pop(selection[0], None)
            _INPUT_SELECTIONS[selection[0]] = selection[1]
            if len(_INPUT_SELECTIONS) > _INPUT_SELECTIONS_MAX_PAGES:
                del _INPUT_SELECTIONS[next(iter(_INPUT_SELECTIONS))]
        return StagedInput(file_timestamp_url("/files/last-input-original", original_path),
                           file_timestamp_url("/files/last-input", input_path), payload_bytes, cache_hit, cache_key)


def write_result_image(data: dict[str, Any], path: Path, *, last: bool = False) -> Path:
    """Atomically write the response's result image (see _result_item) to ``path`` (send_images=True requests)."""
    images = data.get("images")
    image = _result_item(images, parse_a1111_info(data.get("info")), last) if isinstance(images, list) else None
    if not isinstance(image, str) or not image:
        raise ApiError(502, "A1111 returned no image data")
    try:
        decoded = base64.b64decode(image, validate=True)
    except ValueError as exc:
        raise ApiError(502, "A1111 returned invalid base64 image data") from exc
    with _atomic_replace(path) as tmp:
        tmp.write_bytes(decoded)
    return path


def publish_result(data: dict[str, Any], path: Path, saved_format: str | None, *, last: bool = False) -> Path:
    """Put the result image at ``path``: a copy of A1111's saved file (no second encode inside A1111, seconds at
    4096²) or, when ``saved_format`` is None, the image from the response."""
    if saved_format is None:
        return write_result_image(data, path, last=last)
    saved = saved_result_file(data, saved_format, last=last)
    with _atomic_replace(path) as tmp:
        shutil.copyfile(saved, tmp)
    return path


def resolve_result_path(data: dict[str, Any], saved_format: str | None, own_file: Path) -> tuple[Path, Path | None]:
    """(file to serve as the last result, A1111's saved file when that is the one served). Without a saved file the
    image goes to ``own_file``."""
    if saved_format is None:
        return write_result_image(data, own_file), None
    saved = saved_result_file(data, saved_format)
    return saved, saved


class Stopwatch:
    """Consecutive phase timings: ``lap(name)`` records the time since the previous lap."""

    def __init__(self) -> None:
        self.started = self.last = time.perf_counter()
        self.laps: dict[str, float] = {}

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.laps[f"{name}_seconds"] = round(now - self.last, 3)
        self.last = now

    def summary(self) -> dict[str, float]:
        return {**self.laps, "total_seconds": round(self.last - self.started, 3)}


@dataclasses.dataclass
class PreparedGeneration:
    """``effective`` is what the user asked for (persisted and summarized); ``payload_parameters`` is what is sent,
    which differs only by the fixed-mode LoRA _FIX swap."""
    effective: dict[str, Any]
    payload_parameters: dict[str, Any]
    requested_loras: list[dict[str, Any]]
    lora_fix_results: list[dict[str, Any]]
    extras: GenerationExtras
    workflow_settings: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)


def prepare_generation(form: Any, *, require_parameters: bool = True) -> PreparedGeneration:
    """Effective parameters for a request: persisted baseline + form overrides + LoRA fix mode."""
    state = load_state()
    parameters = state.get("parameters") or {}
    if require_parameters and not parameters:
        raise ApiError(400, NO_BASELINE_ERROR)
    workflow_settings = parse_workflow_settings(form)
    requested_loras = normalize_loras(form.get("loras_json", []))
    effective = apply_generation_overrides(parameters, form)
    payload_parameters = dict(effective)
    try:
        _loras, fix_results = apply_lora_fix_mode_to_parameters(payload_parameters, parse_lora_tags(effective.get("Prompt", ""))[1], form)
    except RuntimeError as exc:
        raise ApiError(502, "LoRA _FIX normalization failed", str(exc), requested_loras=requested_loras) from exc
    return PreparedGeneration(effective, payload_parameters, requested_loras, fix_results, GenerationExtras.from_form(form, state.get("last_settings")), workflow_settings)


def apply_generation_runtime(extras: GenerationExtras, parameters: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Apply runtime performance settings; returns (status, whether the model override must be sent)."""
    try:
        with controller_activity("runtime_options", "Applying runtime options", detail=f"{extras.performance['quantization_backend'].upper()} quantization"):
            status = apply_runtime_performance_settings(extras.performance)
    except RuntimeError as exc:
        raise ApiError(502, "runtime performance settings failed", str(exc)) from exc
    return status, should_send_model_override(parameters, _RUNTIME_PERFORMANCE_CACHE.get("options"))


def submit_generation(kind: str, payload: dict[str, Any], extras: GenerationExtras, stopwatch: Stopwatch | None = None, *, model: str | None, after_restart: AfterRestart | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Switch the SDPA backend and run the A1111 request; returns (response data, SDPA status)."""
    try:
        with controller_activity("sdpa_backend", "Applying SDPA backend", detail=extras.performance["sdpa_backend"].upper()):
            backend_status = set_sdpa_backend(extras.performance["sdpa_backend"])
        if stopwatch:
            stopwatch.lap("backend_switch")
        data = run_a1111_generation(kind, payload, model=model, after_restart=after_restart)
    except RuntimeError as exc:
        if payload.get("override_settings", {}).get("sd_model_checkpoint"):
            invalidate_runtime_caches()  # A1111 keeps the override even when the job fails
        error, _, detail = str(exc).partition("\n")
        raise ApiError(502, error, detail or None) from exc
    if stopwatch:
        stopwatch.lap("a1111_request")
    record_model_override_sent(payload.get("override_settings", {}).get("sd_model_checkpoint"))
    return data, backend_status


def compact_last_generation(record: dict[str, Any] | None) -> dict[str, Any] | None:
    """The small per-run summary returned as ``last_generation`` (``mode``: txt2img, img2img, multi-sampler, upscale or tiled)."""
    if not record:
        return None
    return {key: record.get(key) for key in ("mode", "generated_at", "started_at", "duration_seconds", "resolved_seed")}


def generation_record(mode: str, prepared: PreparedGeneration, payload: dict[str, Any], data: dict[str, Any], *, started_at: float, backend_status: dict[str, Any], runtime_status: dict[str, Any], saved_result_path: Path | None, timings: dict[str, Any], **request_summary: Any) -> dict[str, Any]:
    finished_at = time.time()
    parsed_info = parse_a1111_info(data.get("info"))
    _, payload_loras = parse_lora_tags(payload.get("prompt", ""))
    return {
        "mode": mode,
        "generated_at": finished_at,
        "started_at": started_at,
        "duration_seconds": round(finished_at - started_at, 2),
        "request_payload_summary": {
            "seed": payload.get("seed"),
            "width": payload.get("width"),
            "height": payload.get("height"),
            "denoising_strength": payload.get("denoising_strength"),
            "cfg_scale": payload.get("cfg_scale"),
            "steps": payload.get("steps"),
            "lora_count": len(payload_loras),
            "lora_signature": lora_signature(payload_loras),
            "requested_loras": prepared.requested_loras,
            "lora_fix_results": prepared.lora_fix_results,
            "send_images": payload.get("send_images"),
            "save_images": payload.get("save_images"),
            "saved_result_path": str(saved_result_path) if saved_result_path is not None else None,
            **request_summary,
        },
        "resolved_seed": parsed_info.get("seed"),
        "resolved_subseed": parsed_info.get("subseed"),
        "response_info_summary": {
            "seed": parsed_info.get("seed"),
            "subseed": parsed_info.get("subseed"),
            "image_paths": parsed_info.get("image_paths"),
            "job_timestamp": parsed_info.get("job_timestamp"),
            "infotext": (parsed_info.get("infotexts") or [None])[0],
        },
        "sdpa_backend": backend_status,
        "runtime_performance_status": runtime_status,
        "model_override_sent": "sd_model_checkpoint" in payload["override_settings"],
        "timings": timings,
    }


def persist_last_result(result_path: Path, record: dict[str, Any]) -> None:
    with locked_state() as state:
        state["last_result_path"] = str(result_path)
        state["last_generation"] = record


@app.post("/api/rotate-input")
def api_rotate_input():
    edit = request_input_edit()
    raw_bytes, _ = request_image_bytes()
    return send_file(BytesIO(edited_input_bytes(raw_bytes, edit)), mimetype="image/png")


@app.post("/api/preprocess-input")
def api_preprocess_input():
    # Pure local image work: deliberately not serialized behind A1111 generations.
    # Warms the cache and stages the input for the next generation; the UI only needs to know it worked.
    edit = request_input_edit()
    raw_bytes, source_name = request_image_bytes()
    parameters = load_state().get("parameters") or {}
    if not parameters:
        raise ApiError(400, NO_BASELINE_ERROR)
    staged = stage_generation_input(raw_bytes, source_name, apply_generation_overrides(parameters, request.form), edit=edit,
                                    cached_revision=requested_cached_input_revision(), selection=requested_input_selection())
    if staged.original_url is None:
        raise ApiError(409, "A newer input image was selected in the meantime")
    return jsonify({"ok": True})


@app.post("/api/txt2img")
@serialized_a1111_runtime
def api_txt2img():
    stopwatch = Stopwatch()
    prepared = prepare_generation(request.form, require_parameters=False)
    stopwatch.lap("lora_normalization")
    runtime_status, model_override = apply_generation_runtime(prepared.extras, prepared.payload_parameters)
    stopwatch.lap("runtime_options")
    saved_format = saved_result_format()
    with controller_activity("payload", "Building A1111 txt2img payload"):
        payload = build_txt2img_payload(prepared.payload_parameters, prepared.extras, save_images=True, send_images=saved_format is None, include_model_override=model_override)
    settings_summary = save_last_settings(prepared)
    stopwatch.lap("payload")
    started_at = time.time()
    data, backend_status = submit_generation("txt2img", payload, prepared.extras, stopwatch, model=prepared.payload_parameters.get("Model"))
    with controller_activity("result_write", "Writing txt2img result"):
        result_path, saved = resolve_result_path(data, saved_format, LAST_TXT2IMG_FILE)
    stopwatch.lap("result_write")
    record = generation_record("txt2img", prepared, payload, data, started_at=started_at, backend_status=backend_status, runtime_status=runtime_status, saved_result_path=saved, timings=stopwatch.summary())
    persist_last_result(result_path, record)
    return jsonify({
        "ok": True,
        "message": "txt2img generation complete",
        "last_result_url": result_url_for_path(result_path),
        "last_generation": compact_last_generation(record),
        "effective_parameter_summary": settings_summary,
    })


@app.post("/api/generate")
@serialized_a1111_runtime
def api_generate():
    edit = request_input_edit()
    try:
        inpaint = parse_inpaint_request(request.form)
    except ValueError as exc:
        raise ApiError(400, str(exc)) from exc
    raw_bytes, source_name = request_image_bytes()
    stopwatch = Stopwatch()
    prepared = prepare_generation(request.form)
    stopwatch.lap("lora_normalization")
    # Inpainting uses the full edited preview canvas rather than the generation crop.
    staged = stage_generation_input(raw_bytes, source_name, prepared.effective, preprocess=not inpaint, edit=edit,
                                    cached_revision=requested_cached_input_revision(), selection=requested_input_selection())
    stopwatch.lap("preprocess")
    runtime_status, model_override = apply_generation_runtime(prepared.extras, prepared.payload_parameters)
    stopwatch.lap("runtime_options")
    with controller_activity("payload", "Building A1111 payload"):
        saved_format = saved_result_format()
        payload = build_core_payload(prepared.payload_parameters, b64_of_bytes(staged.payload_bytes), prepared.extras, save_images=True, send_images=saved_format is None, include_model_override=model_override)
        if inpaint:
            apply_inpaint_payload(payload, staged.payload_bytes, inpaint)
    settings_summary = save_last_settings(prepared)
    stopwatch.lap("payload")
    started_at = time.time()
    data, backend_status = submit_generation("img2img", payload, prepared.extras, stopwatch, model=prepared.payload_parameters.get("Model"))
    with controller_activity("result_write", "Writing generated result"):
        result_path, saved = resolve_result_path(data, saved_format, LAST_RESULT_FILE)
    stopwatch.lap("result_write")
    record = generation_record(
        "img2img", prepared, payload, data, started_at=started_at, backend_status=backend_status, runtime_status=runtime_status,
        saved_result_path=saved, timings=stopwatch.summary(),
        preprocess_cache_hit=staged.cache_hit, preprocess_cache_key=staged.cache_key,
        inpaint=summarize_inpaint_request(inpaint),
    )
    persist_last_result(result_path, record)
    return jsonify({
        "ok": True,
        "message": "Generation complete",
        "last_result_url": result_url_for_path(result_path),
        "last_input_url": staged.input_url,
        "last_input_original_url": staged.original_url,
        "last_generation": compact_last_generation(record),
        "effective_parameter_summary": settings_summary,
    })


def _run_single_img2img_pass(mode: str, job_parameters: dict[str, Any], image_bytes: bytes, prepared: PreparedGeneration, result_file: Path, apply_job_payload: Callable[[dict[str, Any]], None]) -> dict[str, Any] | None:
    """Shared upscale/tiled flow: one img2img pass whose final image lands in ``result_file``; returns last_generation."""
    extras = dataclasses.replace(prepared.extras, denoise_step_delta=0.0)
    _runtime_status, model_override = apply_generation_runtime(extras, job_parameters)
    saved_format = saved_result_format()
    with controller_activity("payload", f"Building A1111 {mode} payload"):
        payload = build_core_payload(job_parameters, b64_of_bytes(image_bytes), extras, save_images=True, send_images=saved_format is None, include_model_override=model_override)
        apply_job_payload(payload)
    started_at = time.time()
    data, _backend_status = submit_generation("img2img", payload, extras, model=job_parameters.get("Model"))
    publish_result(data, result_file, saved_format, last=mode == "upscale")  # USDU returns [redraw, seams fix]
    finished_at = time.time()
    return compact_last_generation({"mode": mode, "generated_at": finished_at, "started_at": started_at, "duration_seconds": round(finished_at - started_at, 2), "resolved_seed": parse_a1111_info(data.get("info")).get("seed")})


@app.post("/api/upscale")
@serialized_a1111_runtime
def api_upscale():
    edit = request_input_edit()
    raw_bytes, _source_name = request_image_bytes()
    if edit != _NO_INPUT_EDIT:
        raw_bytes = edited_input_bytes(raw_bytes, edit)
    else:
        verify_image_bytes(raw_bytes)
    settings = normalize_ultimate_upscale_settings(request.form)
    settings["upscaler_index"] = installed_upscaler_index(settings["upscaler"])
    prepared = prepare_generation(request.form)
    # Persist the img2img baseline, not the upscale's target size/denoise/resize mode.
    save_last_settings(prepared)
    job_parameters = {
        **prepared.payload_parameters,
        "Size-1": str(settings["target_width"]),
        "Size-2": str(settings["target_height"]),
        "Denoising strength": str(settings["denoising_strength"]),
        "Resize mode": "Just resize",
    }
    last_generation = _run_single_img2img_pass("upscale", job_parameters, raw_bytes, prepared, LAST_UPSCALE_FILE, lambda payload: apply_ultimate_upscale_payload(payload, settings))
    return jsonify({"ok": True, "last_upscale_url": upscale_url(), "settings_summary": preferred_settings_summary(load_state()), "last_generation": last_generation})


@app.post("/api/tiled")
@serialized_a1111_runtime
def api_tiled():
    edit = request_input_edit()
    raw_bytes, _source_name = request_image_bytes()
    verify_image_bytes(raw_bytes)
    settings = normalize_tiled_settings(request.form)
    installed_upscaler_index(settings["upscaler"])  # Tiled Diffusion takes the name but fails on an unknown one
    prepared = prepare_generation(request.form)
    # With an upscaler, Tiled Diffusion enlarges the input and the canvas by scale_factor
    # itself, so the input goes in at target / scale to come out at the target size.
    scale = settings["scale_factor"] if settings["upscaler"] != "None" else 1.0
    job_parameters = {
        **prepared.payload_parameters,
        "Size-1": str(max(64, round(settings["target_width"] / scale / 8) * 8)),
        "Size-2": str(max(64, round(settings["target_height"] / scale / 8) * 8)),
        "Denoising strength": str(settings["denoising_strength"]),
        "Resize mode": "Crop and resize",
    }
    payload_bytes, _ext, _cache_hit, _cache_key = preprocess_input_bytes(raw_bytes, job_parameters, edit)
    save_last_settings(prepared)  # the img2img baseline, once the input is known good
    last_generation = _run_single_img2img_pass("tiled", job_parameters, payload_bytes, prepared, LAST_TILED_FILE, lambda payload: apply_tiled_payload(payload, settings))
    return jsonify({"ok": True, "last_tiled_url": tiled_url(), "settings_summary": preferred_settings_summary(load_state()), "last_generation": last_generation})


@app.post("/api/multi-sampler-save")
def api_multi_sampler_save():
    payload = json_object_body()
    name = str(payload.get("name") or "").strip()
    if not name:
        raise ApiError(400, "Name is required")
    try:
        samplers, switch_ats, schedulers = normalize_multi_sampler_chain(payload)
    except ValueError as exc:
        raise ApiError(400, str(exc)) from exc
    try:
        data = save_multi_sampler_custom(name=name, samplers=samplers, switch_ats=switch_ats, schedulers=schedulers)
    except (RuntimeError, requests.RequestException) as exc:
        raise ApiError(502, str(exc)) from exc
    return jsonify({"ok": True, **data})


def _multi_sampler_snapshot_urls(snapshot_dir: Path) -> list[dict[str, str]]:
    def order(path: Path) -> tuple[int, str]:
        if path.name == "final.png":
            return (10**9, path.name)
        match = re.search(r"step-(\d+)", path.name)
        return (int(match.group(1)) if match else 10**8, path.name)

    if not snapshot_dir.exists():
        return []
    return [
        {"name": path.name, "url": file_timestamp_url(f"/files/multi-sampler/{snapshot_dir.name}/{path.name}", path)}
        for path in sorted(snapshot_dir.glob("*.png"), key=order)
    ]


@app.post("/api/generate-multi-sampler")
@serialized_a1111_runtime
def api_generate_multi_sampler():
    edit = request_input_edit()
    try:
        samplers, switch_ats, schedulers = normalize_multi_sampler_chain(request.form)
    except ValueError as exc:
        raise ApiError(400, str(exc)) from exc
    snapshot_every = _coerce_int(request.form.get("multi_sampler_snapshot_every"), 1, minimum=1)
    snapshot_max = _coerce_int(request.form.get("multi_sampler_snapshot_max"), 0, minimum=0)
    raw_bytes, source_name = request_image_bytes()
    stopwatch = Stopwatch()
    prepared = prepare_generation(request.form)
    stopwatch.lap("lora_normalization")
    staged = stage_generation_input(raw_bytes, source_name, prepared.effective, edit=edit,
                                    cached_revision=requested_cached_input_revision(), selection=requested_input_selection())
    stopwatch.lap("preprocess")
    chain = multi_sampler_compat_payload(samplers, switch_ats, schedulers)
    job_parameters = {**prepared.payload_parameters, "Sampler": MULTI_SAMPLER_PREVIEW_NAME}
    try:
        preview = prepare_multi_sampler_preview(samplers=samplers, switch_ats=switch_ats, schedulers=schedulers)
    except (RuntimeError, requests.RequestException) as exc:
        raise ApiError(502, "Multi-sampler preview could not be prepared", str(exc)) from exc
    runtime_status, model_override = apply_generation_runtime(prepared.extras, job_parameters)
    stopwatch.lap("runtime_options")
    saved_format = saved_result_format()
    payload = build_core_payload(job_parameters, b64_of_bytes(staged.payload_bytes), prepared.extras, save_images=True, send_images=saved_format is None, include_model_override=model_override)
    payload.setdefault("alwayson_scripts", {})["openclaw multi-sampler"] = {"args": [True, preview["snapshot_dir"], snapshot_every, snapshot_max, "Approx cheap"]}
    # Persist the img2img baseline (not the preview sampler) plus the chain for the UI to restore.
    save_last_settings(prepared, multi_sampler=chain)
    stopwatch.lap("payload")
    started_at = time.time()

    def reregister_preview(resubmit: dict[str, Any]) -> None:
        # The preview sampler lives only in A1111's memory; a restart drops it.
        try:
            preview.update(prepare_multi_sampler_preview(samplers=samplers, switch_ats=switch_ats, schedulers=schedulers))
        except requests.RequestException as exc:
            raise RuntimeError(f"Multi-sampler preview could not be re-registered: {exc}") from exc
        resubmit["alwayson_scripts"]["openclaw multi-sampler"]["args"][1] = preview["snapshot_dir"]

    data, backend_status = submit_generation("img2img", payload, prepared.extras, stopwatch, model=job_parameters.get("Model"), after_restart=reregister_preview)
    result_path, saved = resolve_result_path(data, saved_format, LAST_RESULT_FILE)
    stopwatch.lap("result_write")
    record = generation_record(
        "multi-sampler", prepared, payload, data, started_at=started_at, backend_status=backend_status, runtime_status=runtime_status,
        saved_result_path=saved, timings=stopwatch.summary(),
        multi_sampler=chain,
    )
    persist_last_result(result_path, record)
    return jsonify({
        "ok": True,
        "last_result_url": result_url_for_path(result_path),
        "last_input_url": staged.input_url,
        "last_input_original_url": staged.original_url,
        "settings_summary": preferred_settings_summary(load_state()),
        "last_generation": compact_last_generation(record),
        "snapshots": _multi_sampler_snapshot_urls(multi_sampler_snapshot_host_dir(preview["snapshot_dir"])),
        "multi_sampler": chain,
    })


@app.get("/files/multi-sampler/<run_id>/<path:filename>")
def get_multi_sampler_snapshot(run_id: str, filename: str):
    path = contained_file_path(MULTI_SAMPLER_SNAPSHOT_ROOT, run_id, filename, suffix=".png")
    if path is None:
        return ("Not found", 404)
    return send_file(path)


def _requires_revision() -> bool:
    """``require_revision=1``: serve only the exact file whose revision the URL's ``t`` names, else 409."""
    return request.args.get("require_revision") == "1"


def _state_file_download_name(kind: str, st: os.stat_result, suffix: str) -> str:
    """A name worth saving under for a file whose own name in state/ is fixed."""
    return f"{kind}-{time.strftime('%Y%m%d-%H%M%S', time.localtime(st.st_mtime))}{suffix}"


def _send_result_file(path: Path | None, missing: str, kind: str):
    pin = _requires_revision()
    try:
        stream = path.open("rb") if path is not None else None
    except FileNotFoundError:
        stream = None
    if stream is None:
        if pin:
            raise ApiError(409, _STALE_RESULT_MESSAGE)
        return missing, 404
    try:
        # Fixed state filenames end in .png, but they contain the backend's actual encoding.
        # Inspect and serve the same open inode while another generation can replace the path.
        st = os.fstat(stream.fileno())
        if pin and _file_revision(st) != request.args.get("t"):
            raise ApiError(409, _STALE_RESULT_MESSAGE)
        saved_by_a1111 = path not in (LAST_RESULT_FILE, LAST_TXT2IMG_FILE, LAST_UPSCALE_FILE, LAST_TILED_FILE)
        header = stream.read(16)
        if saved_by_a1111:
            suffix = path.suffix  # A1111's directly served saved file already has the right filename.
        elif header.startswith(b"\x89PNG\r\n\x1a\n"):
            suffix = ".png"
        elif header.startswith(b"\xff\xd8\xff"):
            suffix = ".jpg"
        elif header[:4] == b"RIFF" and header[8:12] == b"WEBP":
            suffix = ".webp"
        elif header[4:12] in (b"ftypavif", b"ftypavis"):
            suffix = ".avif"
        else:
            stream.seek(0)
            try:
                with Image.open(stream) as image:
                    suffix = "." + image.format.lower()
            except Image.UnidentifiedImageError:
                suffix = ".bin"
        stream.seek(0)
        download_name = path.name if saved_by_a1111 else _state_file_download_name(kind, st, suffix)
        response = send_file(stream, download_name=download_name, conditional=False,
                             etag=_file_revision(st), last_modified=st.st_mtime)
        response.content_length = st.st_size
        return response.make_conditional(request.environ, accept_ranges=True, complete_length=st.st_size)
    except BaseException:
        stream.close()
        raise


@app.get("/files/last-result")
def get_last_result():
    return _send_result_file(result_file_of_url(request.args.get("t", "")) or current_last_result_path(load_state()), "No result yet", "result")


@app.get("/files/last-upscale")
def get_last_upscale():
    return _send_result_file(LAST_UPSCALE_FILE, "No upscale yet", "upscale")


@app.get("/files/last-tiled")
def get_last_tiled():
    return _send_result_file(LAST_TILED_FILE, "No tiled result yet", "tiled")


def _send_state_file(stem: str, missing: str, *, fallback_stem: str | None = None):
    pin = _requires_revision()
    with _INPUT_FILES_LOCK:  # a concurrent stage may swap the file's suffix
        path = latest_state_file(stem)
        if path is None and fallback_stem and not pin:
            path = latest_state_file(fallback_stem)
        if path is None:
            if pin:
                raise ApiError(409, _STALE_INPUT_MESSAGE)
            return (missing, 404)
        try:
            with path.open("rb") as f:
                st = os.fstat(f.fileno())
                if pin and _file_revision(st) != request.args.get("t"):
                    raise ApiError(409, _STALE_INPUT_MESSAGE)
                data = f.read()
        except FileNotFoundError as exc:
            if pin:
                raise ApiError(409, _STALE_INPUT_MESSAGE) from exc
            return (missing, 404)
        except OSError:
            return (missing, 404)
    return send_file(BytesIO(data), download_name=_state_file_download_name("input", st, path.suffix))


@app.get("/files/last-input")
def get_last_input():
    return _send_state_file("last_input", "No input yet")


@app.get("/files/last-input-original")
def get_last_input_original():
    return _send_state_file("last_input_original", "No input yet", fallback_stem="last_input")


VIDEO_HISTORY_LIMIT = 40
_VIDEO_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def a1111_video(method: str, path: str, body: dict[str, Any] | None = None, *, timeout: float = 15) -> dict[str, Any]:
    """One call to A1111's video API. Its own refusals are written for the user and keep their status."""
    try:
        response = requests.request(method, f"{A1111_URL}/sdapi/v1/video/{path}", json=body, timeout=timeout)
        data = response.json()
    except requests.ConnectionError as exc:
        raise ApiError(503, "A1111 is not running, or still starting") from exc
    except (requests.RequestException, ValueError) as exc:
        raise ApiError(502, "A1111 did not answer properly", str(exc)) from exc
    if not response.ok:
        raise ApiError(response.status_code, str(data.get("detail") or f"A1111 answered HTTP {response.status_code}"))
    return data


def video_url(name: str) -> str:
    return f"/files/video/{name}"


def video_job_payload(job: dict[str, Any]) -> dict[str, Any]:
    return {**job, "url": video_url(job["file"]) if job.get("file") else None}


def video_history(limit: int = VIDEO_HISTORY_LIMIT) -> list[dict[str, Any]]:
    """The newest saved videos with the settings A1111 wrote beside each one."""
    found: list[dict[str, Any]] = []
    try:
        days = sorted((path for path in VIDEO_OUTPUT_ROOT.iterdir() if _VIDEO_DAY_RE.fullmatch(path.name)), reverse=True)
    except FileNotFoundError:
        return found
    for day in days:
        for path in sorted(day.glob("*.mp4"), reverse=True):
            if len(found) >= limit:
                return found
            try:
                settings = json.loads(path.with_suffix(".json").read_text())
            except (OSError, ValueError):
                settings = None  # the video itself can still be shown
            found.append({"url": video_url(f"{day.name}/{path.name}"), "name": path.name, "settings": settings if isinstance(settings, dict) else {}})
    return found


@app.get("/api/video/options")
def api_video_options():
    return jsonify({"ok": True, **a1111_video("GET", "models")})


@app.get("/api/video/status")
def api_video_status():
    data = a1111_video("GET", "jobs")
    return jsonify({**data, "ok": True, "jobs": [video_job_payload(job) for job in data["jobs"]]})


@app.get("/api/video/history")
def api_video_history():
    return jsonify({"ok": True, "videos": video_history()})


@app.post("/api/video/generate")
def api_video_generate():
    # Not serialized with other A1111 work: A1111 queues videos itself and lets them and pictures take turns.
    try:
        settings = json.loads(request.form.get("settings") or "")
    except ValueError:
        settings = None
    if not isinstance(settings, dict):
        raise ApiError(400, "The video settings are missing")
    edit = request_input_edit()
    raw_bytes, _ = request_image_bytes()
    body = {**settings, "start_image": b64_of_bytes(edited_input_bytes(raw_bytes, edit))}
    end_image = request.files.get("end_image")
    if end_image:
        body["end_image"] = b64_of_bytes(edited_input_bytes(end_image.read(), _NO_INPUT_EDIT))
    return jsonify({"ok": True, "job": video_job_payload(a1111_video("POST", "jobs", body, timeout=60)["job"])})


@app.post("/api/video/cancel")
def api_video_cancel():
    job_id = str(json_object_body().get("id") or "")
    if not re.fullmatch(r"[0-9a-f]{16}", job_id):
        raise ApiError(400, "Name the video to cancel")
    return jsonify({"ok": True, "job": video_job_payload(a1111_video("POST", f"jobs/{job_id}/cancel", {})["job"])})


@app.post("/api/video/unload")
def api_video_unload():
    return jsonify({"ok": True, **a1111_video("POST", "unload", {}, timeout=60)})


@app.get("/files/video/<day>/<name>")
def get_video(day: str, name: str):
    path = contained_file_path(VIDEO_OUTPUT_ROOT, day, name, suffix=".mp4") if _VIDEO_DAY_RE.fullmatch(day) else None
    if path is None:
        raise ApiError(404, "This video is no longer in the output folder")
    return send_file(path, mimetype="video/mp4", download_name=path.name, conditional=True)


def _startup_maintenance() -> None:
    try:
        prune_preprocess_cache(force=True)
        with locked_state() as state:
            state.pop("last_experiment", None)  # an earlier version wrote it; nothing reads it
    except Exception:
        app.logger.exception("Startup maintenance failed")


if __name__ == "__main__":
    load_gallery_index_cache_file()
    _schedule_gallery_index_refresh()
    threading.Thread(target=_startup_maintenance, daemon=True, name="startup-maintenance").start()
    # Threaded serving keeps gallery/thumbnail/status requests responsive while a
    # generation waits on A1111; runtime-mutating work is serialized by
    # _A1111_RUNTIME_LOCK (serialized_a1111_runtime / long_runtime_job).
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
