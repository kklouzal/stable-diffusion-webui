from __future__ import annotations
import copy
import hashlib
import logging
import time
import os
import re
import threading

import lora_patches
import network
import network_lora
import network_glora
import network_hada
import network_ia3
import network_lokr
import network_full
import network_norm
import network_oft

import torch
from concurrent.futures import ThreadPoolExecutor
from typing import Union

from modules import cache, shared, devices, sd_models, errors, scripts, sd_hijack, torchao_model_cache, torchao_weight_quant, openclaw_cuda_graphs, openclaw_cache_epochs, openclaw_lora_factor_transfers
import modules.textual_inversion.textual_inversion as textual_inversion
import modules.models.sd3.mmdit
import open_clip.model
import sgm.modules.encoders.modules


LORA_SOURCE_SCHEMA_REVISION = "lora-source-v4"
LORA_APPLIED_IMPLEMENTATION_REVISION = "lora-applied-v5"
# Diagnostic output can serialize this marker. Real applied states contain tuples of adapter signatures.
_PARTIAL_WEIGHT_UPDATE = ("incomplete LoRA weight update",)
_network_application_lock = threading.RLock()
_lora_steady_state_lock = threading.Lock()
_lora_steady_state_telemetry = {
    "calls": 0, "hits": 0, "misses": 0, "invalidations": {},
    "milliseconds": {"identity": 0.0, "load_parse": 0.0, "publication": 0.0, "total": 0.0},
    "avoided": {"file_reload": 0, "delta_recompute": 0, "physical_apply": 0, "quantization": 0, "mha_rebuild": 0},
}

def lora_steady_state_telemetry():
    with _lora_steady_state_lock:
        return copy.deepcopy(_lora_steady_state_telemetry)

def _record_lora_steady_state(*, hit, reason, identity_ms, load_parse_ms=0.0, publication_ms=0.0, total_ms=0.0):
    with _lora_steady_state_lock:
        t = _lora_steady_state_telemetry
        t["calls"] += 1
        t["hits" if hit else "misses"] += 1
        t["invalidations"][reason] = t["invalidations"].get(reason, 0) + 1
        t["milliseconds"]["identity"] += identity_ms
        t["milliseconds"]["load_parse"] += load_parse_ms
        t["milliseconds"]["publication"] += publication_ms
        t["milliseconds"]["total"] += total_ms
        if hit:
            for operation in t["avoided"]:
                t["avoided"][operation] += 1
_applied_state_key = None
_model_token = None
"""Identity token of the model loaded_networks, networks_in_memory and _applied_state_key refer to; that model holds
it as network_lora_model_token (see _adopt_model)."""


module_types = [
    network_lora.ModuleTypeLora(),
    network_hada.ModuleTypeHada(),
    network_ia3.ModuleTypeIa3(),
    network_lokr.ModuleTypeLokr(),
    network_full.ModuleTypeFull(),
    network_norm.ModuleTypeNorm(),
    network_glora.ModuleTypeGLora(),
    network_oft.ModuleTypeOFT(),
]


re_digits = re.compile(r"\d+")
re_x_proj = re.compile(r"(.*)_([qkv]_proj)$")
re_compiled = {}

suffix_conversion = {
    "attentions": {},
    "resnets": {
        "conv1": "in_layers_2",
        "conv2": "out_layers_3",
        "norm1": "in_layers_0",
        "norm2": "out_layers_0",
        "time_emb_proj": "emb_layers_1",
        "conv_shortcut": "skip_connection",
    }
}


def convert_diffusers_name_to_compvis(key, is_sd2, layer_mapping):
    def match(match_list, regex_text):
        regex = re_compiled.get(regex_text)
        if regex is None:
            regex = re.compile(regex_text)
            re_compiled[regex_text] = regex

        r = re.match(regex, key)
        if not r:
            return False

        match_list.clear()
        match_list.extend([int(x) if re.match(re_digits, x) else x for x in r.groups()])
        return True

    m = []

    if match(m, r"lora_unet_conv_in(.*)"):
        return f'diffusion_model_input_blocks_0_0{m[0]}'

    if match(m, r"lora_unet_conv_out(.*)"):
        return f'diffusion_model_out_2{m[0]}'

    if match(m, r"lora_unet_time_embedding_linear_(\d+)(.*)"):
        return f"diffusion_model_time_embed_{m[0] * 2 - 2}{m[1]}"

    if match(m, r"lora_unet_down_blocks_(\d+)_(attentions|resnets)_(\d+)_(.+)"):
        suffix = suffix_conversion.get(m[1], {}).get(m[3], m[3])
        return f"diffusion_model_input_blocks_{1 + m[0] * 3 + m[2]}_{1 if m[1] == 'attentions' else 0}_{suffix}"

    if match(m, r"lora_unet_mid_block_(attentions|resnets)_(\d+)_(.+)"):
        suffix = suffix_conversion.get(m[0], {}).get(m[2], m[2])
        return f"diffusion_model_middle_block_{1 if m[0] == 'attentions' else m[1] * 2}_{suffix}"

    if match(m, r"lora_unet_up_blocks_(\d+)_(attentions|resnets)_(\d+)_(.+)"):
        suffix = suffix_conversion.get(m[1], {}).get(m[3], m[3])
        return f"diffusion_model_output_blocks_{m[0] * 3 + m[2]}_{1 if m[1] == 'attentions' else 0}_{suffix}"

    if match(m, r"lora_unet_down_blocks_(\d+)_downsamplers_0_conv"):
        return f"diffusion_model_input_blocks_{3 + m[0] * 3}_0_op"

    if match(m, r"lora_unet_up_blocks_(\d+)_upsamplers_0_conv"):
        # The upsampler follows the up block's last resnet and, when the block has them, its attentions: index 1 in the
        # attention-free first up block of SD1/SD2, index 2 in every other block (SDXL's first two up blocks have
        # attentions, so its first upsampler is output_blocks_2_2, as ComfyUI and diffusers map it).
        block = f"diffusion_model_output_blocks_{2 + m[0] * 3}"
        return f"{block}_1_conv" if f"{block}_1_conv" in layer_mapping else f"{block}_2_conv"

    if match(m, r"lora_te_text_model_encoder_layers_(\d+)_(.+)"):
        if is_sd2:
            if 'mlp_fc1' in m[1]:
                return f"model_transformer_resblocks_{m[0]}_{m[1].replace('mlp_fc1', 'mlp_c_fc')}"
            elif 'mlp_fc2' in m[1]:
                return f"model_transformer_resblocks_{m[0]}_{m[1].replace('mlp_fc2', 'mlp_c_proj')}"
            else:
                return f"model_transformer_resblocks_{m[0]}_{m[1].replace('self_attn', 'attn')}"

        return f"transformer_text_model_encoder_layers_{m[0]}_{m[1]}"

    if match(m, r"lora_te2_text_model_encoder_layers_(\d+)_(.+)"):
        if 'mlp_fc1' in m[1]:
            return f"1_model_transformer_resblocks_{m[0]}_{m[1].replace('mlp_fc1', 'mlp_c_fc')}"
        elif 'mlp_fc2' in m[1]:
            return f"1_model_transformer_resblocks_{m[0]}_{m[1].replace('mlp_fc2', 'mlp_c_proj')}"
        else:
            return f"1_model_transformer_resblocks_{m[0]}_{m[1].replace('self_attn', 'attn')}"

    return key


def _reset_openclip_projection_before_load(clip, *_args):
    projection = clip.network_lora_clip_g_projection
    if getattr(projection, "network_current_names", ()):
        # Partial checkpoint loads can omit the raw projection. Restore the base before resetting its backup.
        if projection.network_weights_backup is None:
            raise RuntimeError("Missing base backup for the applied SDXL CLIP-G text projection")
        network_restore_weights_from_backup(projection)
    network_reset_cached_weight(projection)
    sd_model = sd_models.model_data.sd_model
    if getattr(sd_model, "network_lora_clip_g_projection", None) is projection:
        sd_model.network_lora_model_token = None


def _sdxl_clip_g_text_projection(embedder):
    if (
        type(embedder) is not sd_hijack.sd_hijack_open_clip.FrozenOpenCLIPEmbedder2WithCustomWords
        or type(embedder.wrapped) is not sgm.modules.encoders.modules.FrozenOpenCLIPEmbedder2
        or embedder.wrapped.legacy
    ):
        return None
    clip = embedder.wrapped.model
    if type(clip) is not open_clip.model.CLIP or type(clip.text_projection) is not torch.nn.Parameter or clip.text_projection.ndim != 2:
        return None

    projection = getattr(clip, "network_lora_clip_g_projection", None)
    if projection is None:
        projection = network.OpenCLIPTextProjection(clip)
        clip.network_lora_clip_g_projection = projection
        clip.register_load_state_dict_pre_hook(_reset_openclip_projection_before_load)
    return projection


def assign_network_names_to_compvis_modules(sd_model):
    network_layer_mapping = {}
    clip_g_projection = None

    if shared.sd_model.is_sdxl:
        for i, embedder in enumerate(shared.sd_model.conditioner.embedders):
            if not hasattr(embedder, 'wrapped'):
                continue

            for name, module in embedder.wrapped.named_modules():
                network_name = f'{i}_{name.replace(".", "_")}'
                network_layer_mapping[network_name] = module
                module.network_layer_name = network_name

            if i == 1:
                clip_g_projection = _sdxl_clip_g_text_projection(embedder)
    else:
        cond_stage_model = getattr(shared.sd_model.cond_stage_model, 'wrapped', shared.sd_model.cond_stage_model)

        for name, module in cond_stage_model.named_modules():
            network_name = name.replace(".", "_")
            network_layer_mapping[network_name] = module
            module.network_layer_name = network_name

    for name, module in shared.sd_model.model.named_modules():
        network_name = name.replace(".", "_")
        network_layer_mapping[network_name] = module
        module.network_layer_name = network_name

    previous = getattr(sd_model, "network_layer_mapping", None)
    layers_replaced = previous is None or previous.keys() != network_layer_mapping.keys() or any(previous[name] is not layer for name, layer in network_layer_mapping.items())
    projection_replaced = getattr(sd_model, "network_lora_clip_g_projection", None) is not clip_g_projection
    sd_model.network_layer_mapping = network_layer_mapping
    sd_model.network_lora_clip_g_projection = clip_g_projection
    _adopt_model(sd_model, layers_replaced or projection_replaced)


def _adopt_model(sd_model, layers_replaced=False):
    """Make `sd_model` the model that parsed networks and the applied state refer to.

    Parsed networks hold the layers of the model they were matched against (NetworkModule.sd_module, the key match,
    the shapes), and the applied state key describes weights merged into that model. When another model becomes
    current (a load, or a switch to a cached model, which runs no model_loaded callback) or the model's layers were
    replaced, both are dropped: the cache would otherwise keep the old model's layers (and their CPU weight backups)
    alive and apply stale parses, and an equal applied key would skip merging into the new model. Layers carry their
    own merge state (network_current_names and backups), so the next publication reconciles every layer.
    """
    global _applied_state_key, _model_token
    checkpoint_token = getattr(sd_model, "checkpoint_load_token", None)
    if (
        not layers_replaced
        and _model_token is not None
        and getattr(sd_model, "network_lora_model_token", None) is _model_token
        and getattr(sd_model, "network_lora_checkpoint_token", None) is checkpoint_token
    ):
        return
    with openclaw_cache_epochs.epoch_transaction():
        with _network_application_lock:
            dropped_sources = list(networks_in_memory)
            had_applied_state = bool(loaded_networks) or _applied_state_key is not None
            networks_in_memory.clear()
            for source_key in dropped_sources:
                openclaw_cache_epochs.observe("E12", "invalidate", reason="entry_invalid", semantic_key=source_key)
            openclaw_cache_epochs.set_size("E12", current_size=0, capacity=shared.opts.lora_in_memory_limit)
            _set_loaded_networks([])
            _applied_state_key = None
            _model_token = object()
            sd_model.network_lora_model_token = _model_token
            sd_model.network_lora_checkpoint_token = checkpoint_token
            if dropped_sources:
                openclaw_cache_epochs.bump_epoch("lora_source_epoch", reason="checkpoint_loaded")
            if had_applied_state:
                openclaw_cache_epochs.bump_epoch("lora_applied_epoch", reason="checkpoint_loaded")


class BundledTIHash(str):
    """The "TI hashes" infotext value of a LoRA-bundled embedding: the LoRA's name while lora_bundled_ti_to_infotext
    is on. While it is off the value is empty and false, so sd_hijack_clip leaves the embedding out (`if not
    shorthash`) instead of writing "<embedding>: "."""

    def __init__(self, hash_str):
        self.hash = hash_str

    def __str__(self):
        return self.hash if shared.opts.lora_bundled_ti_to_infotext else ''

    def __bool__(self):
        return bool(str(self))


def network_file_signature(filename):
    """Return exact source-byte identity: the SHA-256 of the file's bytes.

    A digest is reused while the file revision (device, inode, size, mtime_ns, ctime_ns; the validity contract of
    modules.hashes) read from the opened file is unchanged: every write or utime changes ctime, and NFS
    close-to-open consistency revalidates attributes at open. Re-hashing cost 0.1-0.2 s per LoRA per activation
    from page cache and seconds from the NAS. A file whose revision changes during hashing has no verified digest.
    """
    key = os.path.realpath(os.fspath(filename))
    try:
        with open(filename, "rb") as source:
            revision, memoized = _memoized_revision_signature(key, source)
            if memoized is not None:
                return memoized
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
            unchanged = cache.file_revision(os.fstat(source.fileno())) == revision
    except OSError:
        return None
    if not unchanged:
        return None
    signature = ("sha256", digest.hexdigest())
    with _file_signature_lock:
        _file_signature_memo.pop(key, None)
        _file_signature_memo[key] = (revision, signature)
        while len(_file_signature_memo) > _file_signature_memo_capacity:
            _file_signature_memo.pop(next(iter(_file_signature_memo)))
    return signature


def _memoized_revision_signature(key, source):
    """(revision of the opened file `source`, its memoized signature or None when that revision has none)."""
    revision = cache.file_revision(os.fstat(source.fileno()))
    with _file_signature_lock:
        memo = _file_signature_memo.get(key)
    return revision, memo[1] if memo is not None and memo[0] == revision else None


def _memoized_file_signature(filename):
    """The memoized signature of the file's current revision, or None: no memo for it, or the file cannot be opened
    (network_file_signature then reports it as missing)."""
    try:
        with open(filename, "rb") as source:
            return _memoized_revision_signature(os.path.realpath(filename), source)[1]
    except OSError:
        return None


_file_signature_lock = threading.Lock()
_file_signature_memo = {}
_file_signature_memo_capacity = 1024
_file_signature_workers = 8


def network_file_signatures(filenames):
    """network_file_signature of each file, in order. Memoized digests are taken first, in this thread: a warm
    request (every digest memoized) creates no threads (8 files: ~0.12 ms instead of ~3.5 ms with a pool). Distinct files that
    miss are hashed concurrently (file reads and hashlib release the GIL): the uncached digests of a request's LoRAs
    cost about the slowest file instead of their sum (~0.5 s for the eight production LoRAs from page cache). Each
    digest is the one a sequential call returns."""
    filenames = [os.fspath(filename) for filename in filenames]
    signatures = {filename: _memoized_file_signature(filename) for filename in dict.fromkeys(filenames)}
    missing = [filename for filename, signature in signatures.items() if signature is None]
    if len(missing) == 1:
        signatures[missing[0]] = network_file_signature(missing[0])
    elif missing:
        with ThreadPoolExecutor(max_workers=min(len(missing), _file_signature_workers), thread_name_prefix="lora-signature") as executor:
            signatures.update(zip(missing, executor.map(network_file_signature, missing)))
    return [signatures[filename] for filename in filenames]


def _execution_identity():
    # Immutable semantic identity, not lifecycle history: epochs may advance on
    # a clean unload/reactivation while device and precision remain equivalent.
    return (
        str(getattr(devices, "device", None)),
        str(getattr(devices, "dtype", None)),
        str(getattr(devices, "dtype_unet", None)),
    )

def _application_mode():
    """How the published networks reach the forwards: merged into the layer weights, or added per forward
    (lora_functional, whose forwards restore the base weights in place). Part of the applied state: switching it
    with the same networks must publish again, so merged weights are re-applied before sampling and CUDA graphs
    captured in the other mode are dropped (openclaw_cuda_graphs.note_lora_loaded)."""
    return "functional" if getattr(shared.opts, "lora_functional", False) else "merged"


def clone_network_for_use(net):
    """Return an independent per-prompt-use Network wrapper.

    LoRA module objects store a back-reference to their owning Network so they
    can read te/unet/dyn multipliers while calculating deltas. If the same LoRA
    is mentioned more than once in a prompt, reusing one Network object for every
    occurrence makes the last occurrence overwrite multipliers for all earlier
    occurrences. Share the immutable loaded tensors, but give each prompt
    occurrence its own Network/module wrapper and multiplier state.
    """

    cloned = copy.copy(net)
    cloned.modules = {}
    for key, module in getattr(net, "modules", {}).items():
        module_clone = copy.copy(module)
        module_clone.network = cloned
        cloned.modules[key] = module_clone
    cloned.bundle_embeddings = dict(getattr(net, "bundle_embeddings", {}))
    return cloned


def network_source_key(network_on_disk, source_signature=None, resolved_filename=None):
    """Semantic parsed-artifact key: canonical source bytes plus parser contract."""
    if network_on_disk is None:
        return None
    filename = resolved_filename if resolved_filename is not None else os.path.realpath(os.fspath(network_on_disk.filename))
    if source_signature is None:
        source_signature = network_file_signature(filename)
    # Parsed source identity is bytes + parser contract. Runtime lifecycle
    # epochs are transitions, not properties of the immutable adapter.
    return (filename, source_signature, LORA_SOURCE_SCHEMA_REVISION)


def _loaded_source_key(net):
    # A published key describes the bytes already parsed, even if the file later changes.
    try:
        return net.source_key
    except AttributeError:
        return network_source_key(getattr(net, "network_on_disk", None), getattr(net, "source_signature", None))


def network_applied_state_key(networks_to_apply):
    """Identity of the complete ordered effective LoRA state."""
    ordered = tuple((
        _loaded_source_key(net),
        float(getattr(net, "te_multiplier", 1.0)).hex(),
        float(getattr(net, "unet_multiplier", 1.0)).hex(),
        getattr(net, "dyn_dim", None),
        tuple(sorted(getattr(net, "modules", {}).keys())),
    ) for net in networks_to_apply)
    return (ordered, _execution_identity(), _application_mode(), LORA_APPLIED_IMPLEMENTATION_REVISION)


def current_text_encoder_state_identity():
    """The part of the published LoRA state the text encoders run with, which the conditioning cache keys on: the
    ordered networks that have text encoder layers, each with its source, te multiplier, dyn dim and those layers, plus
    how the published state was applied (execution identity, merged/functional, implementation revision).

    Networks without text encoder layers, unet multipliers and U-Net layers leave every text encoder weight as it is
    (each layer sums only the deltas of the networks that touch it, in application order). Bundled embeddings are
    covered by the textual_inversion_epoch their publication bumps."""
    with _network_application_lock:
        applied_key = _applied_state_key or network_applied_state_key(())
        published = tuple(loaded_networks)
    ordered = []
    for net in published:
        text_encoder_layers = tuple(sorted(key for key in getattr(net, "modules", {}) if network.is_text_encoder_key(key)))
        if text_encoder_layers:
            ordered.append((
                _loaded_source_key(net),
                float(getattr(net, "te_multiplier", 1.0)).hex(),
                getattr(net, "dyn_dim", None),
                text_encoder_layers,
            ))
    return (tuple(ordered), *applied_key[1:])


def _apply_loaded_state_to_model():
    model = getattr(shared, "sd_model", None)
    projection = getattr(model, "network_lora_clip_g_projection", None)
    merged = _application_mode() == "merged"
    transfer_factors = (
        merged and bool(loaded_networks) and not getattr(model, "lowvram", False)
        and not (devices.fp8 or devices.mxfp8 or devices.nvfp4)
    )
    with openclaw_lora_factor_transfers.eager_factor_transfers(devices.device, enabled=transfer_factors):
        if projection is not None:
            # Raw pooling follows the merged-weight lifetime even when ordinary LoRA forwards are functional.
            network_apply_weights(projection)
        if not merged:
            return
        seen = set()
        for layer in getattr(model, "network_layer_mapping", {}).values():
            marker = id(layer)
            if marker in seen:
                continue
            seen.add(marker)
            # Top-level conditioner wrappers are retained in the mapping for LoRA
            # name resolution, but cannot have weights applied directly. MHA owns
            # the combined in-projection weight even though it has no `.weight`.
            if getattr(layer, "weight", None) is None and not isinstance(layer, torch.nn.MultiheadAttention):
                continue
            network_apply_weights(layer)


def _bundled_embedding_plan(new_networks, emb_db, previous_bundle_embeddings):
    """Choose one deterministic bundled embedding per name without replacing folder TIs."""
    planned = {}
    for net in new_networks:
        for name, embedding in net.bundle_embeddings.items():
            if name in planned:
                continue
            existing = emb_db.word_embeddings.get(name)
            if existing is not None and existing is not previous_bundle_embeddings.get(name):
                continue
            if emb_db.expected_shape != -1 and emb_db.expected_shape != embedding.shape:
                continue
            planned[name] = embedding
    return planned


def _embeddings_registered(emb_db, bundles):
    return all(emb_db.word_embeddings.get(name) is embedding for name, embedding in bundles.items())


def _published_bundles_current(emb_db):
    """Whether emb_db holds exactly the bundled embeddings the published networks register.

    A textual inversion reload publishes a database built from the embedding folders only, which drops bundled
    embeddings while the applied LoRA key stays equal, so key equality alone does not prove them registered.
    """
    planned = _bundled_embedding_plan(loaded_networks, emb_db, loaded_bundle_embeddings)
    return planned == loaded_bundle_embeddings and _embeddings_registered(emb_db, planned)


def _embedding_db_snapshot(emb_db):
    return dict(emb_db.word_embeddings), {token: list(entries) for token, entries in emb_db.ids_lookup.items()}


def _restore_embedding_db(emb_db, snapshot):
    words, lookup = snapshot
    restored_words = dict(words)
    restored_lookup = {token: list(entries) for token, entries in lookup.items()}
    with emb_db._publication_lock:
        emb_db.ids_lookup, emb_db.word_embeddings = restored_lookup, restored_words


def _replace_bundled_embeddings(emb_db, previous, planned):
    """Stage a complete bundled-TI replacement, then publish it atomically."""
    staged_db = copy.copy(emb_db)
    staged_db.word_embeddings = emb_db.word_embeddings.copy()
    staged_db.ids_lookup = {token: entries.copy() for token, entries in emb_db.ids_lookup.items()}

    for name, embedding in previous.items():
        if staged_db.word_embeddings.get(name) is embedding:
            staged_db.register_embedding_by_name(None, shared.sd_model, name)
    for name, embedding in planned.items():
        staged_db.register_embedding_by_name(embedding, shared.sd_model, name)

    # Keep publication inside the surrounding epoch transaction, matching the
    # global epoch transaction -> TI publication lock order used by folder TIs.
    with emb_db._publication_lock:
        emb_db.ids_lookup, emb_db.word_embeddings = staged_db.ids_lookup, staged_db.word_embeddings


def _publish_applied_state(new_networks, emb_db=None):
    """Apply weights, bundled TIs, epochs, and graph state as one transaction."""
    global _applied_state_key, loaded_bundle_embeddings
    emb_db = emb_db or sd_hijack.model_hijack.embedding_db
    wanted_key = network_applied_state_key(new_networks)
    with openclaw_cache_epochs.epoch_transaction():
        with _network_application_lock:
            previous_bundles = dict(loaded_bundle_embeddings)
            planned_bundles = _bundled_embedding_plan(new_networks, emb_db, previous_bundles)
            bundle_changed = previous_bundles != planned_bundles or not _embeddings_registered(emb_db, planned_bundles)
            if wanted_key == _applied_state_key and not bundle_changed:
                openclaw_cache_epochs.observe("E12", "hit", reason="cache_hit", semantic_key=wanted_key)
                return False

            previous_networks = list(loaded_networks)
            previous_key = _applied_state_key
            db_snapshot = _embedding_db_snapshot(emb_db)
            touched_embeddings = list({id(embedding): embedding for embedding in (*previous_bundles.values(), *planned_bundles.values())}.values())
            loaded_flags = [(embedding, embedding.loaded) for embedding in touched_embeddings]

            try:
                if bundle_changed:
                    _replace_bundled_embeddings(emb_db, previous_bundles, planned_bundles)
                _set_loaded_networks(new_networks)
                _apply_loaded_state_to_model()
            except Exception as application_error:
                _set_loaded_networks(previous_networks)
                try:
                    _apply_loaded_state_to_model()
                    _restore_embedding_db(emb_db, db_snapshot)
                    for embedding, loaded in loaded_flags:
                        embedding.loaded = loaded
                except Exception as rollback_error:
                    _set_loaded_networks([])
                    _applied_state_key = None
                    try:
                        _restore_embedding_db(emb_db, db_snapshot)
                        _replace_bundled_embeddings(emb_db, previous_bundles, {})
                        _apply_loaded_state_to_model()
                    except Exception as fail_closed_error:
                        failure = RuntimeError("LoRA application rollback and fail-closed cleanup failed")
                        failure.add_note(f"LoRA rollback raised {type(rollback_error).__name__} ({rollback_error})")
                        failure.add_note(f"Fail-closed cleanup raised {type(fail_closed_error).__name__} ({fail_closed_error})")
                        raise failure from application_error
                    loaded_bundle_embeddings = {}
                    for embedding in touched_embeddings:
                        embedding.loaded = False
                    openclaw_cache_epochs.bump_epoch("lora_applied_epoch", reason="other")
                    if previous_bundles:
                        openclaw_cache_epochs.bump_epoch("textual_inversion_epoch", reason="other")
                        openclaw_cache_epochs.bump_epoch("tokenizer_epoch", reason="other")
                    openclaw_cache_epochs.observe("E12", "reject", reason="other", semantic_key=wanted_key)
                    openclaw_cuda_graphs.note_lora_loaded()
                    failure = RuntimeError("LoRA application rollback failed closed")
                    failure.add_note(f"LoRA rollback raised {type(rollback_error).__name__} ({rollback_error})")
                    raise failure from application_error
                _applied_state_key = previous_key
                loaded_bundle_embeddings = previous_bundles
                openclaw_cache_epochs.observe("E12", "reject", reason="rejected", semantic_key=wanted_key)
                raise application_error

            _applied_state_key = wanted_key
            loaded_bundle_embeddings = planned_bundles
            for embedding in touched_embeddings:
                embedding.loaded = planned_bundles.get(embedding.name) is embedding
            openclaw_cache_epochs.bump_epoch("lora_applied_epoch", reason="published")
            if bundle_changed:
                openclaw_cache_epochs.bump_epoch("textual_inversion_epoch", reason="published")
                openclaw_cache_epochs.bump_epoch("tokenizer_epoch", reason="published")
            openclaw_cache_epochs.observe("E12", "publish", reason="published", semantic_key=wanted_key)
            openclaw_cuda_graphs.note_lora_loaded()
            return True


def network_layer_for_key(layer_mapping, key):
    """(layer name, layer) of the converted LoRA key `key` in `layer_mapping`; (key, None) when no layer has it.

    LoRAs name CLIP text encoder layers in the text_model layout (`..._transformer_text_model_encoder_...`). The
    CLIPTextModel of transformers 5 holds its embeddings/encoder/final_layer_norm directly (no text_model submodule;
    sd_models remaps checkpoints the same way), so its layers are mapped as `..._transformer_encoder_...`.
    """
    layer = layer_mapping.get(key)
    if layer is None and "transformer_text_model_" in key:
        flat = key.replace("transformer_text_model_", "transformer_", 1)
        layer = layer_mapping.get(flat)
        if layer is not None:
            return flat, layer
    return key, layer


def uses_legacy_unet_alias_precedence(filename, key, parts, aliases, is_sd2, layer_mapping, offsets):
    """Recognize mixed native and Diffusers exports with two complete LoRA groups."""
    if not filename.lower().endswith(".safetensors") or not key.startswith("diffusion_model_") or len(aliases) != 2:
        return False
    native = "lora_unet_" + key.removeprefix("diffusion_model_")
    if native not in aliases:
        return False
    other = next(stem for stem in aliases if stem != native)
    if not other.startswith("lora_unet_") or convert_diffusers_name_to_compvis(other, is_sd2, layer_mapping) != key:
        return False

    standard = {"lora_down.weight", "lora_up.weight"}
    schema = set(parts)
    if schema not in (standard, standard | {"alpha"}) or any(group.keys() != schema for group in aliases.values()):
        return False

    # Buffered deserialization does not preserve the mmap reader's file order.
    if offsets is not None:
        winners = {max(aliases, key=lambda stem: offsets[f"{stem}.{part}"]) for part in schema}
        if len(winners) != 1:
            return False
        parts.update(aliases[next(iter(winners))])
        return True

    # The mmap reader's old per-part winner must be one complete group.
    return any(all(group[part] is tensor for part, tensor in parts.items()) for group in aliases.values())


def load_network(name, network_on_disk):
    filename = os.path.realpath(network_on_disk.filename)
    before = os.stat(filename)
    revision = cache.file_revision(before)
    safetensors_source = filename.lower().endswith(".safetensors")
    mmap_safetensors = safetensors_source and not shared.opts.disable_mmap_load_safetensors
    net = network.Network(name, network_on_disk)
    net.mtime = before.st_mtime
    net.may_borrow_cpu_weights = mmap_safetensors
    net.source_signature = network_file_signature(filename)
    if net.source_signature is None:
        raise RuntimeError(f"LoRA {name}: unable to verify the source revision")
    net.source_key = network_source_key(network_on_disk, net.source_signature, filename)

    sd = sd_models.read_state_dict(filename)

    # this should not be needed but is here as an emergency fix for an unknown error people are experiencing in 1.2.0
    if not hasattr(shared.sd_model, 'network_layer_mapping'):
        assign_network_names_to_compvis_modules(shared.sd_model)

    keys_failed_to_match = {}
    layer_mapping = shared.sd_model.network_layer_mapping
    clip_g_projection = getattr(shared.sd_model, "network_lora_clip_g_projection", None)
    is_sd2 = 'model_transformer_resblocks' in layer_mapping
    if hasattr(shared.sd_model, 'diffusers_weight_map'):
        diffusers_weight_map = shared.sd_model.diffusers_weight_map
    elif hasattr(shared.sd_model, 'diffusers_weight_mapping'):
        diffusers_weight_map = {}
        for k, v in shared.sd_model.diffusers_weight_mapping():
            diffusers_weight_map[k] = v
        shared.sd_model.diffusers_weight_map = diffusers_weight_map
    else:
        diffusers_weight_map = None

    matched_networks = {}
    first_stems = {}
    aliases_by_layer = {}
    bundle_embeddings = {}

    for key_network, weight in sd.items():

        if diffusers_weight_map:
            key_network_without_network_parts, network_name, network_weight = key_network.rsplit(".", 2)
            network_part = network_name + '.' + network_weight
        else:
            key_network_without_network_parts, _, network_part = key_network.partition(".")

        if key_network_without_network_parts == "bundle_emb":
            emb_name, vec_name = network_part.split(".", 1)
            emb_dict = bundle_embeddings.get(emb_name, {})
            if vec_name.split('.')[0] == 'string_to_param':
                _, k2 = vec_name.split('.', 1)
                emb_dict['string_to_param'] = {k2: weight}
            else:
                emb_dict[vec_name] = weight
            bundle_embeddings[emb_name] = emb_dict
            continue

        if diffusers_weight_map:
            key = diffusers_weight_map.get(key_network_without_network_parts, key_network_without_network_parts)
        elif clip_g_projection is not None and key_network_without_network_parts == "lora_te2_text_projection":
            key = network.SDXL_CLIP_G_TEXT_PROJECTION
        else:
            key = convert_diffusers_name_to_compvis(key_network_without_network_parts, is_sd2, layer_mapping)

        if clip_g_projection is not None and key == network.SDXL_CLIP_G_TEXT_PROJECTION:
            sd_module = clip_g_projection
        else:
            key, sd_module = network_layer_for_key(layer_mapping, key)

        if sd_module is None:
            m = re_x_proj.match(key)
            if m:
                sd_module = layer_mapping.get(m.group(1), None)

        # SDXL loras seem to already have correct compvis keys, so only need to replace "lora_unet" with "diffusion_model"
        if sd_module is None and "lora_unet" in key_network_without_network_parts:
            key, sd_module = network_layer_for_key(layer_mapping, key_network_without_network_parts.replace("lora_unet", "diffusion_model"))
        elif sd_module is None and "lora_te1_text_model" in key_network_without_network_parts:
            key, sd_module = network_layer_for_key(layer_mapping, key_network_without_network_parts.replace("lora_te1_text_model", "0_transformer_text_model"))

            # some SD1 Loras also have correct compvis keys
            if sd_module is None:
                key, sd_module = network_layer_for_key(layer_mapping, key_network_without_network_parts.replace("lora_te1_text_model", "transformer_text_model"))

        # kohya_ss OFT module
        elif sd_module is None and "oft_unet" in key_network_without_network_parts:
            key, sd_module = network_layer_for_key(layer_mapping, key_network_without_network_parts.replace("oft_unet", "diffusion_model"))

        # KohakuBlueLeaf OFT module
        if sd_module is None and "oft_diag" in key:
            key = key_network_without_network_parts.replace("lora_unet", "diffusion_model").replace("lora_te1_text_model", "0_transformer_text_model")
            key, sd_module = network_layer_for_key(layer_mapping, key)

        if sd_module is None:
            keys_failed_to_match[key_network] = key
            continue

        stem = key_network_without_network_parts
        if key not in matched_networks:
            matched_networks[key] = network.NetworkWeights(network_key=key_network, sd_key=key, w={}, sd_module=sd_module)
            first_stems[key] = stem

        parts = matched_networks[key].w
        first_stem = first_stems[key]
        if stem != first_stem or key in aliases_by_layer:
            if key not in aliases_by_layer:
                aliases_by_layer[key] = {first_stem: dict(parts)}
            aliases_by_layer[key].setdefault(stem, {})[network_part] = weight
        parts[network_part] = weight

    offsets = None
    if aliases_by_layer and safetensors_source and not mmap_safetensors:
        from safetensors import safe_open

        with safe_open(filename, framework="pt", device="cpu", backend="pread") as adapter:
            offsets = {key: index for index, key in enumerate(adapter.offset_keys())}
        if cache.file_revision(os.stat(filename)) != revision:
            raise RuntimeError(f"LoRA {name}: source changed while reading adapter tensor order")

    legacy_target_count = 0
    for key, aliases in aliases_by_layer.items():
        parts = matched_networks[key].w
        if uses_legacy_unet_alias_precedence(filename, key, parts, aliases, is_sd2, layer_mapping, offsets):
            legacy_target_count += 1
            continue
        for group in aliases.values():
            for part, tensor in group.items():
                if parts[part] is not tensor and not torch.equal(parts[part], tensor):
                    raise ValueError(f"LoRA {name}: conflicting {part} tensors target {key}")
    if legacy_target_count:
        logging.info("LoRA %s: retained complete legacy UNet groups for %d overlapping targets", name, legacy_target_count)

    for key, weights in matched_networks.items():
        if isinstance(weights.sd_module, network.OpenCLIPTextProjection):
            factors = {"lora_up.weight", "lora_down.weight"}
            if not factors <= weights.w.keys() <= factors | {"alpha", "scale"}:
                raise ValueError(f"LoRA {name}: SDXL CLIP-G text projection requires standard up/down factors without bias")
            up, down = weights.w["lora_up.weight"], weights.w["lora_down.weight"]
            out_dim, in_dim = weights.sd_module.weight.shape
            if (
                up.ndim != 2 or down.ndim != 2 or not up.is_floating_point() or not down.is_floating_point()
                or up.shape[0] != out_dim or down.shape[1] != in_dim or up.shape[1] != down.shape[0] or down.shape[0] == 0
            ):
                raise ValueError(
                    f"LoRA {name}: SDXL CLIP-G text projection factors must compose to [{out_dim}, {in_dim}], "
                    f"got up {tuple(up.shape)}, down {tuple(down.shape)}"
                )

        net_module = None
        for nettype in module_types:
            net_module = nettype.create_module(net, weights)
            if net_module is not None:
                break

        if net_module is None:
            raise AssertionError(f"Could not find a module type (out of {', '.join([x.__class__.__name__ for x in module_types])}) that would accept those keys: {', '.join(weights.w)}")

        net.modules[key] = net_module

    embeddings = {}
    for emb_name, data in bundle_embeddings.items():
        embedding = textual_inversion.create_embedding_from_data(
            data, emb_name, filename=network_on_disk.filename + "/" + emb_name,
            source_may_be_mapped=net.may_borrow_cpu_weights,
        )
        embedding.loaded = None
        embedding.shorthash = BundledTIHash(name)
        embeddings[emb_name] = embedding

    if not net.modules and not embeddings:
        raise ValueError(f"LoRA {name}: no weights or bundled embeddings apply to the active model")
    if isinstance(network_on_disk, network.NetworkOnDisk):
        net.infotext_hash = network_on_disk.hash_for_source(filename, revision)
    # CPU-mapped tensors can change until the last factor or embedding is copied. The hash must refer to that revision too.
    if cache.file_revision(os.stat(filename)) != revision:
        raise RuntimeError(f"LoRA {name}: source changed while reading adapter tensors")
    net.source_revision = revision
    net.bundle_embeddings = embeddings
    # Keys that name no layer of the loaded model: their weights cannot be applied. ExtraNetworkLora.activate reports
    # them in the "Lora errors" infotext of every request that uses the network (cached parses included).
    net.unmatched_keys = tuple(sorted(keys_failed_to_match))

    if keys_failed_to_match:
        logging.debug(f"Network {network_on_disk.filename} didn't match keys: {keys_failed_to_match}")

    return net


def purge_networks_from_memory():
    evicted = False
    while len(networks_in_memory) > shared.opts.lora_in_memory_limit and len(networks_in_memory) > 0:
        name = next(iter(networks_in_memory))
        networks_in_memory.pop(name, None)
        openclaw_cache_epochs.observe("E12", "eviction", reason="capacity", semantic_key=name)
        evicted = True

    openclaw_cache_epochs.set_size("E12", current_size=len(networks_in_memory), capacity=shared.opts.lora_in_memory_limit)
    # Only an evicted network can free device memory (functional forwards move LoRA factors to the device); an
    # unconditional empty_cache on every activation released the allocator's cached blocks mid-request.
    if evicted:
        devices.torch_gc()


def resolve_network(name):
    """Resolve names using the same filename precedence for every activation."""
    return available_networks.get(name) if name.lower() in forbidden_network_aliases else available_network_aliases.get(name)


def _publish_infotext_hashes(prepared):
    """Update the catalog hash index after publication, without reading source files."""
    global available_network_hash_lookup
    updated = None
    for net in prepared:
        disk = net.network_on_disk
        if not isinstance(disk, network.NetworkOnDisk) or available_networks.get(disk.name) is not disk or net.source_revision is None:
            continue
        identity = (net.source_revision, net.infotext_hash)
        if disk._hash_identity == identity:
            continue
        old = disk.shorthash
        disk._hash_identity = identity
        new = disk.shorthash
        if old == new:
            continue
        if updated is None:
            updated = available_network_hash_lookup.copy()
        if updated.get(old) is disk:
            # Other catalog files can share an AddNet hash or its shortened prefix.
            replacement = next((entry for entry in reversed(available_networks.values()) if entry is not disk and entry.shorthash == old), None)
            if replacement is None:
                updated.pop(old)
            else:
                updated[old] = replacement
        if new:
            updated[new] = disk
    if updated is not None:
        available_network_hash_lookup = updated


def load_networks(names, te_multipliers=None, unet_multipliers=None, dyn_dims=None):
    """Stage parsing off-lock, then atomically publish source and applied state."""
    started = time.perf_counter()
    emb_db = sd_hijack.model_hijack.embedding_db
    _adopt_model(shared.sd_model)

    unavailable = [name for name in names if resolve_network(name) is None]
    if unavailable:
        update_available_networks_by_names(unavailable)
    networks_on_disk = [resolve_network(name) for name in names]
    if any(item is None for item in networks_on_disk):
        list_available_networks()
        networks_on_disk = [resolve_network(name) for name in names]
    if any(item is None for item in networks_on_disk):
        openclaw_cache_epochs.observe("E12", "reject", reason="rejected", semantic_key=("missing", len(names)))
        raise RuntimeError("one or more requested LoRA sources are unavailable")

    filenames = [os.path.realpath(item.filename) for item in networks_on_disk]
    signatures = network_file_signatures(filenames)
    source_keys = [network_source_key(item, signature, filename) for item, signature, filename in zip(networks_on_disk, signatures, filenames)]
    identity_done = time.perf_counter()
    te_values = te_multipliers or [1.0] * len(names)
    unet_values = unet_multipliers or [1.0] * len(names)
    dyn_values = dyn_dims or [None] * len(names)
    cached_by_key = {getattr(net, "source_key", None): net for net in loaded_networks}
    cached_by_key.update({key: net for key, net in networks_in_memory.items() if key in source_keys})
    ordered = tuple((source_key, float(te).hex(), float(unet).hex(), dyn, tuple(sorted(getattr(cached_by_key.get(source_key), "modules", {}).keys()))) for source_key, te, unet, dyn in zip(source_keys, te_values, unet_values, dyn_values))
    wanted_key = (ordered, _execution_identity(), _application_mode(), LORA_APPLIED_IMPLEMENTATION_REVISION)
    with _network_application_lock:
        if all(source_key in cached_by_key for source_key in source_keys) and wanted_key == _applied_state_key and _published_bundles_current(emb_db):
            elapsed = (time.perf_counter() - started) * 1000.0
            _record_lora_steady_state(hit=True, reason="semantic_signature_equal", identity_ms=(identity_done-started)*1000.0, total_ms=elapsed)
            openclaw_cache_epochs.observe("E12", "hit", reason="cache_hit", semantic_key=wanted_key)
            return False
    active_by_key = {_loaded_source_key(net): net for net in loaded_networks}
    staged_cache = {}
    staged_publications = []
    prepared = []

    # Disk parsing is intentionally outside epoch_transaction and application lock.
    for index, (name, item, source_key) in enumerate(zip(names, networks_on_disk, source_keys)):
        net = active_by_key.get(source_key) or staged_cache.get(source_key) or networks_in_memory.get(source_key)
        if net is not None:
            openclaw_cache_epochs.observe("E12", "hit", reason="cache_hit", semantic_key=source_key)
        else:
            openclaw_cache_epochs.observe("E12", "miss", reason="cache_miss", semantic_key=source_key)
            try:
                net = load_network(name, item)
                if net.source_key != source_key:
                    raise RuntimeError(f"LoRA {name}: source changed before reading adapter tensors")
            except Exception as error:
                openclaw_cache_epochs.observe("E12", "reject", reason="rejected", semantic_key=source_key)
                reason = str(error)[:384] if isinstance(error, ValueError) else type(error).__name__
                raise RuntimeError(f"LoRA source parse rejected for {name!r}: {reason}") from error
            staged_publications.append((source_key, net))
        staged_cache[source_key] = net
        # Cached parsed networks are immutable; every activation owns wrappers and multipliers.
        use = clone_network_for_use(net)
        use.mentioned_name = name
        use.te_multiplier = te_multipliers[index] if te_multipliers else 1.0
        use.unet_multiplier = unet_multipliers[index] if unet_multipliers else 1.0
        use.dyn_dim = dyn_dims[index] if dyn_dims else None
        prepared.append(use)

    parse_done = time.perf_counter()
    with openclaw_cache_epochs.epoch_transaction():
        with _network_application_lock:
            publication_started = time.perf_counter()
            # Applying an incompatible adapter can fail after a successful parse. Leave the previous
            # parsed cache and its eviction order intact until the application has committed.
            _publish_applied_state(prepared, emb_db=emb_db)
            for source_key, net in staged_publications:
                canonical_path = source_key[0]
                stale_keys = [key for key in networks_in_memory if key != source_key and key[0] == canonical_path]
                for stale_key in stale_keys:
                    networks_in_memory.pop(stale_key, None)
                    openclaw_cache_epochs.observe("E12", "invalidate", reason="entry_invalid", semantic_key=stale_key)
                networks_in_memory[source_key] = net
            for source_key in source_keys:  # evict least recently used: requested sources become the newest
                if source_key in networks_in_memory:
                    networks_in_memory[source_key] = networks_in_memory.pop(source_key)
            if staged_publications:
                openclaw_cache_epochs.bump_epoch("lora_source_epoch", reason="published")
                for source_key, _net in staged_publications:
                    openclaw_cache_epochs.observe("E12", "publish", reason="published", semantic_key=source_key)
            _publish_infotext_hashes(prepared)

    purge_networks_from_memory()
    finished = time.perf_counter()
    _record_lora_steady_state(hit=False, reason="semantic_signature_changed", identity_ms=(identity_done-started)*1000.0, load_parse_ms=(parse_done-identity_done)*1000.0, publication_ms=(finished-publication_started)*1000.0, total_ms=(finished-started)*1000.0)
    openclaw_cache_epochs.observe("E12", "miss", reason="dependency_changed", semantic_key=wanted_key)
    return True

def allowed_layer_without_weight(layer):
    if isinstance(layer, torch.nn.LayerNorm) and not layer.elementwise_affine:
        return True

    return False


def checkpoint_weight(self, field):
    """The checkpoint's own tensor of parameter `field` when loading rounded it to a smaller float type, else None.

    A merge into the rounded weight rounds twice, which adds as much error again as storing the result does.
    """
    source = getattr(self, "checkpoint_weights", None)
    tensor = source.tensors.get(field) if source is not None else None
    parameter = getattr(self, field, None)
    if (
        tensor is None or parameter is None or parameter.dtype not in (torch.bfloat16, torch.float16) or not tensor.is_floating_point()
        or torch.finfo(tensor.dtype).eps >= torch.finfo(parameter.dtype).eps or tensor.shape != parameter.shape
    ):
        return None
    if cache.file_cache_key(source.filename) != source.file_key:
        raise RuntimeError(f"Checkpoint source changed before merging LoRA weights: {source.filename}")
    return tensor


def store_weights_backup(weight, source=None):
    """CPU copy of a layer's base: of `source`, its more precise checkpoint tensor, when there is one."""
    if weight is None:
        return None
    if source is not None:
        return source.to(devices.cpu, copy=True)

    window = openclaw_lora_factor_transfers.current_window()
    if (window is not None and type(weight) is torch.nn.Parameter
            and not torch.is_grad_enabled() and network_lora.plain_pointwise_dispatch()):
        backup = window.try_copy_backup(weight)
        if backup is not None:
            return backup
    return weight.to(devices.cpu, copy=True)


def restore_weights_backup(obj, field, weight):
    """Write the backup into parameter `field`. Returns it on the parameter's device if it is the more precise one."""
    if weight is None:
        setattr(obj, field, None)
        return None

    parameter = getattr(obj, field)
    precise = weight.to(parameter.device) if weight.dtype != parameter.dtype else None
    with torch.no_grad():
        parameter.copy_(weight if precise is None else precise)
    return precise


def network_restore_weights_from_backup(self: Union[torch.nn.Conv2d, torch.nn.Linear, torch.nn.GroupNorm, torch.nn.LayerNorm, torch.nn.MultiheadAttention]):
    """Restore the layer's base weight and bias. Returns those with more precision than their parameters, by field."""
    weights_backup = getattr(self, "network_weights_backup", None)
    bias_backup = getattr(self, "network_bias_backup", None)
    precise = {}

    if weights_backup is None and bias_backup is None:
        return precise

    if weights_backup is not None:
        if isinstance(self, torch.nn.MultiheadAttention):
            # out_proj is a separately named Linear with its own immutable
            # backup/application lifecycle. MHA owns only combined Q/K/V.
            in_proj_backup = weights_backup[0] if isinstance(weights_backup, tuple) else weights_backup
            restore_weights_backup(self, 'in_proj_weight', in_proj_backup)
        else:
            precise['weight'] = restore_weights_backup(self, 'weight', weights_backup)

    bias_field = 'in_proj_bias' if isinstance(self, torch.nn.MultiheadAttention) else 'bias'
    precise[bias_field] = restore_weights_backup(self, bias_field, bias_backup)
    return precise


def network_apply_weights(self: Union[torch.nn.Conv2d, torch.nn.Linear, torch.nn.GroupNorm, torch.nn.LayerNorm, torch.nn.MultiheadAttention]):
    """
    Applies the currently selected set of networks to the weights of torch layer self.
    If weights already have this particular set of networks applied, does nothing.
    If not, restores original weights from backup and alters weights according to networks.
    """

    network_layer_name = getattr(self, 'network_layer_name', None)
    if network_layer_name is None:
        return

    # No LoRA published and none merged into this layer: nothing to back up, restore or apply. This is every
    # patched forward of a no-LoRA request.
    if not loaded_networks and not getattr(self, "network_current_names", ()):
        return

    # Quant-managed Linear layers are rebuilt atomically by model-level prepare
    # from immutable BF16 masters. Generic backup/copy_ cannot cross TorchAO
    # tensor-subclass boundaries and must not become a second application path.
    if getattr(devices, "nvfp4", False) and getattr(self, "network_nvfp4_base_weight", None) is not None:
        return
    if getattr(devices, "mxfp8", False) and getattr(self, "network_mxfp8_base_weight", None) is not None:
        return

    current_names = getattr(self, "network_current_names", ())
    wanted_names = network_layer_wanted_names(network_layer_name)
    # No published network touches this layer and none is merged into it: its weights are the base, so a LoRA set
    # change that does not involve it needs no backup, restore or merge.
    if not wanted_names and not current_names:
        return

    weights_backup = getattr(self, "network_weights_backup", None)
    # The weight and bias backups describe the same unmodified layer, so they are taken together. A bias-less
    # layer backs up None ("no bias"); a bias that a network created on it later must not be taken for a
    # missing backup on the next change of the network set.
    take_backups = weights_backup is None and wanted_names != ()
    bias_field = 'in_proj_bias' if isinstance(self, torch.nn.MultiheadAttention) else 'bias'
    if take_backups:
        if current_names != () and not allowed_layer_without_weight(self):
            raise RuntimeError(f"{network_layer_name} - no backup weights found and current weights are not unchanged")

        if isinstance(self, torch.nn.MultiheadAttention):
            weights_backup = store_weights_backup(self.in_proj_weight)
        else:
            weights_backup = store_weights_backup(self.weight, checkpoint_weight(self, 'weight'))

        bias_backup = store_weights_backup(getattr(self, bias_field, None), checkpoint_weight(self, bias_field))

        # Unlike weight which always has value, some modules don't have bias.
        # Only report if bias is not None and current bias are not unchanged.
        if bias_backup is not None and current_names != ():
            raise RuntimeError("no backup bias found and current bias are not unchanged")

        self.network_weights_backup = weights_backup
        self.network_bias_backup = bias_backup

    if current_names != wanted_names:
        # Weights and an existing bias are restored and merged in place (copy_), so the tensors captured CUDA graphs
        # read stay the same objects. A bias-less layer is the exception: a network bias creates a Parameter on it and
        # the restore removes it, so every merge change there replaces the object graphs captured. The published-state
        # notification cannot see that when the state returns to an earlier key (a failed publish rolled back to the
        # previous networks), so a replaced bias drops the graphs itself.
        bias_parameter = getattr(self, bias_field, None)
        try:
            # Restoration can fail between fields. Rollback must retry even if it wants the previous signature.
            self.network_current_names = _PARTIAL_WEIGHT_UPDATE
            precise = network_restore_weights_from_backup(self)
            # The delta calculation is pure. A failure there leaves the layer at its restored base.
            self.network_current_names = ()

            target = self.in_proj_weight if isinstance(self, torch.nn.MultiheadAttention) else self.weight
            if target is None:
                raise RuntimeError(f"LoRA target {network_layer_name} has no packed projection weight")
            # Forwards, and with them these lazy merges, run under bf16 autocast, which would round the float32
            # matmul/einsum results of calc_updown to bf16.
            with torch.no_grad(), torch.autocast(target.device.type, enabled=False), devices.ieee_matmul_precision():
                merged_weight, merged_bias = network_merge_loaded_deltas(self, network_layer_name, precise)
                if merged_weight is not None:
                    # Bias is only produced with a weight. Mark both writes as incomplete until they succeed.
                    self.network_current_names = _PARTIAL_WEIGHT_UPDATE
                    target.copy_(merged_weight)
                if merged_bias is not None:
                    bias = getattr(self, bias_field)
                    if bias is None:
                        setattr(self, bias_field, torch.nn.Parameter(merged_bias.to(target.dtype), requires_grad=False))
                    else:
                        bias.copy_(merged_bias)
        finally:
            if getattr(self, bias_field, None) is not bias_parameter:
                openclaw_cuda_graphs.invalidate("lora_bias_parameter_replaced", network_layer_name)

        self.network_current_names = wanted_names


def network_merge_loaded_deltas(self, network_layer_name, precise):
    """Return float32 (weight, bias) of layer self with every loaded network applied; None for an unchanged one.

    Each network's delta is added to a float32 copy of the base (the checkpoint's own weight in `precise` when the
    parameter is a rounded one, the fp16 master when fp8 storage keeps one) and the caller rounds the sum to the stored dtype once, as reference merges do (diffusers fuse_lora,
    kohya-ss merge_lora, ComfyUI). Adding each delta into the bf16/fp8 weight in turn rounded W + delta once per
    network, which swamps the small deltas of stacked LoRAs. A network that cannot be applied to this layer raises
    (network_layer_delta): generating with some of a requested network's layers silently left out is never an
    option. Callers hold no_grad and disable autocast.
    """
    merged_weight = None
    merged_bias = None
    pointwise_layer = False
    owned_weight = False
    is_mha = isinstance(self, torch.nn.MultiheadAttention)
    is_packed = is_mha or isinstance(self, modules.models.sd3.mmdit.QkvLinear)
    weight_field = 'in_proj_weight' if is_mha else 'weight'
    bias_field = 'in_proj_bias' if is_mha else 'bias'

    for net in loaded_networks:
        module = net.modules.get(network_layer_name)
        projections = network_qkv_projections(net, network_layer_name) if is_packed or module is None else ()
        if module is None and not any(projections):
            continue
        if any(projections) and not is_packed:
            raise RuntimeError(f"LoRA {net.name}: q/k/v projection keys for layer {network_layer_name}, which is a {type(self).__name__}, not a combined q/k/v projection")
        if module is not None and any(projections):
            raise RuntimeError(f"LoRA {net.name}: both packed and split q/k/v weights target {network_layer_name}")

        weight = merged_weight
        if weight is None:
            pointwise_layer = (
                type(self) is torch.nn.Linear and network_lora.plain_pointwise_dispatch()
                and type(self.weight) is torch.nn.Parameter and self.weight.is_cuda
                and self.weight.numel() >= network_lora._POINTWISE_MIN_ELEMENTS and getattr(self, "fp16_weight", None) is None
            )
            owned_weight = pointwise_layer
            weight = network_merge_base(self, weight_field, precise)
        if weight is None:
            raise RuntimeError(f"LoRA {net.name}: layer {network_layer_name} has no weight for this adapter")
        if owned_weight and type(module) is network_lora.NetworkModuleLora:
            try:
                updated = network_lora.merge_into_owned_scratch(self, module, weight)
            except Exception as e:
                raise RuntimeError(f"LoRA {net.name} cannot be applied to layer {network_layer_name}: {e}") from e
            if updated is not None:
                merged_weight = updated
                continue
        if module is not None:
            delta, bias_delta = network_layer_delta(net, network_layer_name, module, weight)
        else:
            delta, bias_delta = network_qkv_delta(net, network_layer_name, projections, weight)
        # An overridden addition can return a plain tensor referencing storage its caller still holds.
        # Only an ordinary ATen sum of plain operands proves the result is private again.
        owned_weight = (
            pointwise_layer and type(weight) is torch.Tensor and type(delta) is torch.Tensor
            and network_lora.plain_pointwise_dispatch()
        )
        merged_weight = weight + delta
        if bias_delta is not None:
            bias = merged_bias if merged_bias is not None else network_merge_base(self, bias_field, precise)
            merged_bias = network_merge_bias(net, network_layer_name, bias, bias_delta, weight.shape[0])

    return merged_weight, merged_bias


def network_layer_delta(net, network_layer_name, module, weight):
    """(weight delta, extra bias or None) of network module `module` for the float32 layer weight `weight`.

    Raises naming the network and layer when the delta cannot be computed or does not have weight's shape: adding a
    broadcastable delta of another shape (an SD1 LoRA's 768-wide cross-attention on SDXL's 2048) applies a wrong
    update, and skipping the layer silently drops part of the requested network.
    """
    try:
        updown, ex_bias = module.calc_updown(weight)
    except Exception as e:
        raise RuntimeError(f"LoRA {net.name} cannot be applied to layer {network_layer_name}: {e}") from e

    if len(weight.shape) == 4 and weight.shape[1] == 9 and updown.shape[1] == 4:
        # inpainting model. zero pad updown to make channel[1]  4 to 9
        updown = torch.nn.functional.pad(updown, (0, 0, 0, 0, 0, 5))

    if updown.shape != weight.shape:
        raise RuntimeError(f"LoRA {net.name} cannot be applied to layer {network_layer_name}: delta shape {tuple(updown.shape)} != weight shape {tuple(weight.shape)}")
    return updown, ex_bias


def network_qkv_projections(net, network_layer_name):
    """The q, k and v projection modules `net` has for the combined q/k/v layer `network_layer_name` (None when absent)."""
    return tuple(net.modules.get(f"{network_layer_name}_{projection}_proj", None) for projection in "qkv")


def network_qkv_delta(net, network_layer_name, projections, weight):
    """Return packed weight and optional bias deltas, with zeros for untouched projections."""
    deltas = []
    biases = []
    chunks = weight.chunk(3, 0)
    for projection, module, chunk in zip("qkv", projections, chunks, strict=True):
        if module is None:
            delta, bias = torch.zeros_like(chunk), None
        else:
            projection_name = f"{network_layer_name}_{projection}_proj"
            delta, bias = network_layer_delta(net, projection_name, module, chunk)
            if bias is not None:
                bias = network_merge_bias(net, projection_name, None, bias, chunk.shape[0])
        deltas.append(delta)
        biases.append(bias)

    packed_bias = None
    if any(bias is not None for bias in biases):
        packed_bias = torch.cat([
            bias if bias is not None else chunk.new_zeros(chunk.shape[0])
            for bias, chunk in zip(biases, chunks, strict=True)
        ])
    return torch.cat(deltas), packed_bias


def network_merge_bias(net, layer_name, base, delta, size):
    if delta.shape != (size,):
        raise RuntimeError(f"LoRA {net.name} cannot be applied to layer {layer_name}: bias delta shape {tuple(delta.shape)} != bias shape {(size,)}")
    return delta.float() if base is None else base + delta


def network_merge_base(self, field, precise):
    """Float32 copy of the base weight/bias `field` of layer self, on its device; None when absent.

    `precise` holds the bases that the parameters only store rounded (network_restore_weights_from_backup).
    fp8 storage with "Cache FP16 weight for LoRA" keeps an fp16 master (fp16_weight/fp16_bias) that is more
    precise than the fp8 parameter, so merges start from it.
    """
    base = precise.get(field)
    if base is None:
        base = getattr(self, f'fp16_{field}', None)
    if base is None:
        base = getattr(self, field)
    if base is None:
        return None
    device = self.in_proj_weight.device if isinstance(self, torch.nn.MultiheadAttention) else self.weight.device
    return base.to(device=device, dtype=torch.float32, copy=True)


def network_forward(org_module, input, original_forward):
    """
    Old way of applying Lora by executing operations during layer's forward.
    Stacking many loras this way results in big performance degradation.
    """

    # A transition from merged to functional mode can leave a merge on a layer
    # even when this request has no adapters at all.
    if getattr(org_module, "network_current_names", ()):
        bias_parameter = getattr(org_module, "bias", None)
        network_restore_weights_from_backup(org_module)
        network_reset_cached_weight(org_module)
        if getattr(org_module, "bias", None) is not bias_parameter:
            openclaw_cuda_graphs.invalidate("lora_bias_parameter_replaced", org_module.network_layer_name)

    network_layer_name = getattr(org_module, "network_layer_name", None)
    if not loaded_networks:
        return original_forward(org_module, input)

    targeted = network_layer_wanted_names(network_layer_name)
    # Preserve the UNet's functional upcast handling. Unmapped or unrelated
    # layers, including VAE layers, keep the base forward input unchanged.
    if targeted or (network_layer_name is not None and network_layer_name.startswith("diffusion_model_")):
        weight = getattr(org_module, "weight", None)
        if weight is None or weight.dtype != torch.float32:
            input = devices.cond_cast_unet(input)

    y = original_forward(org_module, input)
    if not targeted:
        return y

    for lora in loaded_networks:
        module = lora.modules.get(network_layer_name, None)
        if module is None:
            continue

        y = module.forward(input, y)

    return y


def network_reset_cached_weight(self: Union[torch.nn.Conv2d, torch.nn.Linear]):
    self.network_current_names = ()
    self.network_weights_backup = None
    self.network_bias_backup = None


def network_reset_before_load(self, state_dict, prefix):
    """Forget the layer's merged networks before a checkpoint is loaded into it. Loads are not strict: a parameter the
    checkpoint lacks keeps its value, so the merged weights, or a bias that a network created, must not stay behind as
    the new base."""
    if getattr(self, "network_current_names", ()):
        weight, bias = ("in_proj_weight", "in_proj_bias") if isinstance(self, torch.nn.MultiheadAttention) else ("weight", "bias")
        if f"{prefix}{weight}" not in state_dict or (getattr(self, bias, None) is not None and f"{prefix}{bias}" not in state_dict):
            network_restore_weights_from_backup(self)
    network_reset_cached_weight(self)


def network_loaded_weight_signature(net, text_encoder=True, unet=True):
    """Identity of network net's merged contribution: its source, multipliers, dyn dim and the merge implementation.
    A layer's modules use only one of the multipliers (network.is_text_encoder_key), so a layer's signature names only
    the ones it uses (text_encoder/unet): changing the other leaves its merge as it is. The published set's signature
    (network_wanted_names) names both."""
    return (
        _loaded_source_key(net),
        float(getattr(net, "te_multiplier", 1.0)).hex() if text_encoder else None,
        float(getattr(net, "unet_multiplier", 1.0)).hex() if unet else None,
        getattr(net, "dyn_dim", None),
        LORA_APPLIED_IMPLEMENTATION_REVISION,
    )


# (published Network objects, their wanted names, wanted names per layer); see _wanted_names_state().
_wanted_names_memo = ((), (), {})


def _wanted_names_state():
    """(published networks, their signatures in application order, {layer name: signatures of the networks that
    touch that layer, in application order}).

    Every patched Linear/Conv/norm forward reads this, so it is built once per published set (at publish, by
    _set_loaded_networks) and reused while loaded_networks holds exactly the same Network objects; the memo holds
    them, so their ids cannot be reused by other objects. Published networks are immutable: load_networks stamps
    source and multiplier fields on fresh per-use clones before publishing, so a changed LoRA set always arrives as
    different objects. A network touches the layers its modules are keyed by, and through q/k/v projection modules
    the combined projection they belong to; its signature for a layer names the multipliers of those modules.
    """
    global _wanted_names_memo
    published = _wanted_names_memo[0]
    if len(published) == len(loaded_networks) and all(held is net for held, net in zip(published, loaded_networks)):
        return _wanted_names_memo
    published = tuple(loaded_networks)
    names = tuple(network_loaded_weight_signature(x) for x in published)
    by_layer = {}
    for net in published:
        text_encoder_uses = {}  # layer -> whether each module that touches it is a text encoder module
        for key in net.modules:
            m = re_x_proj.match(key)
            for layer in (key, m.group(1)) if m else (key,):
                text_encoder_uses.setdefault(layer, set()).add(network.is_text_encoder_key(key))
        signatures = {}
        for layer, uses in text_encoder_uses.items():
            used = (True in uses, False in uses)
            if used not in signatures:
                signatures[used] = network_loaded_weight_signature(net, *used)
            by_layer.setdefault(layer, []).append(signatures[used])
    _wanted_names_memo = (published, names, {layer: tuple(layer_names) for layer, layer_names in by_layer.items()})
    return _wanted_names_memo


def network_wanted_names():
    """Signatures of the published LoRA set in application order: the state quant-managed layers compare with
    their network_current_names (prepare_quant_active_config rebuilds all of them for a set)."""
    return _wanted_names_state()[1]


def network_layer_wanted_names(network_layer_name):
    """Signatures of the published networks that touch layer `network_layer_name`, in application order; the
    generic merge compares them with the layer's network_current_names, so a LoRA set change re-merges only the
    layers whose networks changed (the merge of the others would be bit-identical)."""
    return _wanted_names_state()[2].get(network_layer_name, ())


def _set_loaded_networks(networks_to_load):
    """Publish the LoRA list and build its wanted names once (also drops the memo's references to the old set)."""
    loaded_networks[:] = networks_to_load
    network_wanted_names()


# TorchAO-quantized (MXFP8/NVFP4) LoRA support. Each backend keeps its own state under
# network_<backend.name>_* attributes: per managed Linear module the immutable BF16
# base_weight/base_bias masters and merged_lora_applied; per model the managed_modules
# list and the active_config_signature/prepare_stats/prepare_error/active_config_ready
# markers of the one prepared active configuration.


def network_quant_active_config_signature(backend):
    """Return the currently active in-memory quantized+LoRA weight signature for `backend`.

    This intentionally describes only the one active configuration, not a disk
    cache key for every possible LoRA permutation. If any field that changes
    effective weights changes, eager preparation invalidates and rebuilds the
    model's in-memory prepared state.
    """

    checkpoint_info = getattr(shared.sd_model, "sd_checkpoint_info", None)
    checkpoint_key = (
        getattr(checkpoint_info, "filename", None),
        getattr(checkpoint_info, "hash", None),
        getattr(checkpoint_info, "sha256", None),
    )
    coverage = tuple(sorted(getattr(shared.opts, f"{backend.name}_linear_coverage", ()) or ()))

    loras = []
    for net in loaded_networks:
        loras.append((
            net.name,
            net.te_multiplier,
            net.unet_multiplier,
            net.dyn_dim,
            # Immutable identity of the bytes this network was parsed from (stamped by load_networks); re-hashing
            # the file on disk here cost a full read per LoRA per request and could only differ from the loaded
            # weights, never describe them better.
            net.source_key,
        ))

    return (checkpoint_key, coverage, backend.config_name, tuple(loras))


def network_quant_mark_model_unprepared(backend, model=None):
    model = model or getattr(shared, "sd_model", None)
    if model is None:
        return
    backend.clear_prepared_markers(model)


def network_quant_is_model_prepared(backend, model=None):
    model = model or getattr(shared, "sd_model", None)
    if model is None:
        return False
    # Hot-path guard: ExtraNetworkLora.activate() prepares the active config
    # before sampling. Validate the cheap per-module state marker so an explicit
    # unload/clear cannot leave a same-signature stale prepared config reusable.
    return bool(getattr(model, f"network_{backend.name}_active_config_ready", False)) and network_quant_managed_modules_match_current_names(backend, model, network_wanted_names())


network_quant_missing = object()


def network_quant_snapshot_state(backend, module):
    return (
        module,
        module._parameters.get("weight"),
        module._parameters.get("bias"),
        getattr(module, "network_current_names", network_quant_missing),
        getattr(module, f"network_{backend.name}_merged_lora_applied", network_quant_missing),
    )


def network_quant_restore_attr(module, attr, value):
    if value is network_quant_missing:
        try:
            delattr(module, attr)
        except Exception:
            pass
    else:
        setattr(module, attr, value)


def network_quant_restore_state(backend, snapshot):
    module, weight, bias, current_names, merged_lora = snapshot
    if weight is not None:
        module._parameters["weight"] = weight
    if bias is not None:
        module._parameters["bias"] = bias
    elif "bias" in module._parameters:
        module._parameters["bias"] = None
    network_quant_restore_attr(module, "network_current_names", current_names)
    network_quant_restore_attr(module, f"network_{backend.name}_merged_lora_applied", merged_lora)


def network_quant_managed_modules(backend, model):
    if model is None:
        return []
    managed_attr = f"network_{backend.name}_managed_modules"
    managed_modules = getattr(model, managed_attr, None)
    if managed_modules is None:
        base_attr = f"network_{backend.name}_base_weight"
        managed_modules = [(fqn, module) for fqn, module in model.named_modules() if getattr(module, base_attr, None) is not None]
        setattr(model, managed_attr, managed_modules)
    return managed_modules


def network_quant_managed_modules_match_current_names(backend, model, wanted_names):
    managed_modules = network_quant_managed_modules(backend, model)
    return all(getattr(module, "network_current_names", ()) == wanted_names for _fqn, module in managed_modules)


def network_quant_capture_managed_base(backend, model, force=False):
    base_weight_attr = f"network_{backend.name}_base_weight"
    captured = 0
    with torch.no_grad():
        for _fqn, module in network_quant_managed_modules(backend, model):
            if getattr(module, base_weight_attr, None) is not None and not force:
                continue
            backend.capture_base(module)
            captured += 1
    return captured


def prepare_quant_active_config(backend):
    """Prepare the one active in-memory quantized+LoRA weight configuration for `backend`.

    This is deliberately a model-level transaction. The hot Linear.forward()
    path must not merge LoRAs, scan active LoRAs, or quantize weights during
    sampling. For the current checkpoint + coverage + active LoRA signature,
    this rebuilds managed Linear layers from immutable BF16 master weights,
    applies active LoRA deltas once, quantizes the final effective weights
    once, and marks the model prepared. Returns True when nothing needs
    preparing (backend inactive or no managed modules).
    """

    model = getattr(shared, "sd_model", None)
    if model is None:
        return False

    name, label = backend.name, backend.label
    if not getattr(devices, name, False):
        network_quant_mark_model_unprepared(backend, model)
        return True

    signature = network_quant_active_config_signature(backend)
    if getattr(model, f"network_{name}_active_config_signature", None) == signature and network_quant_is_model_prepared(backend, model):
        return True

    managed_modules = network_quant_managed_modules(backend, model)
    if not managed_modules:
        network_quant_mark_model_unprepared(backend, model)
        return True

    # A just-loaded, unchanged base is already quantized. Only the first activation can claim this token;
    # subsequent adapter changes and explicit invalidations use the normal rebuild transaction.
    base_attr = f"network_{name}_new_base_config"
    new_base = getattr(model, base_attr, None)
    if new_base is not None:
        delattr(model, base_attr)
        _checkpoint, coverage, config, adapters = signature
        if not adapters and new_base == (config, coverage) and all(
            backend.is_quant_tensor(module.weight)
            and (module.bias is None or module.bias.dtype == torch.bfloat16)
            and not getattr(module, "network_current_names", ())
            for _fqn, module in managed_modules
        ):
            setattr(model, f"network_{name}_prepare_stats", {
                "signature": signature, "prepared_linear": 0, "quantized_linear": len(managed_modules),
                "untouched_linear": 0, "failed_linear": 0, "failed_layers": [],
                "active_lora_count": 0, f"{name}_linear_coverage": list(coverage),
            })
            setattr(model, f"network_{name}_active_config_signature", signature)
            setattr(model, f"network_{name}_active_config_ready", True)
            return True

    # Rebuilding replaces the weight and bias Parameter of every managed module (quantize_ swaps the weight for a
    # TorchAO tensor subclass, so nothing can be updated in place). CUDA graphs captured on the previous parameters
    # would replay against freed memory, so the rebuild is a mutable runtime boundary: it drops them and keeps replay
    # and capture out until it completes, whatever invalidation the caller's path already did.
    with openclaw_cuda_graphs.mutable_runtime_boundary(f"lora_{name}_prepare", label):
        network_quant_mark_model_unprepared(backend, model)
        network_quant_capture_managed_base(backend, model)

        wanted_names = network_wanted_names()
        from torchao.quantization import quantize_
        quantize_config = backend.make_config()
        backend.validate_config(quantize_config)
        quantize_fn = quantize_

        prepared = 0
        quantized = 0
        untouched = 0
        failed = 0
        failures = []
        snapshots = []

        for fqn, module in managed_modules:
            snapshots.append(network_quant_snapshot_state(backend, module))
            if network_apply_quant_merged_lora(backend, module, quantize_config=quantize_config, quantize_fn=quantize_fn):
                prepared += 1
                if backend.is_quant_tensor(getattr(module, "weight", None)):
                    quantized += 1
                else:
                    untouched += 1
                module.network_current_names = wanted_names
            else:
                failed += 1
                failures.append(getattr(module, "network_layer_name", fqn))

        stats = {
            "signature": signature,
            "prepared_linear": prepared,
            "quantized_linear": quantized,
            "untouched_linear": untouched,
            "failed_linear": failed,
            "failed_layers": failures[:50],
            "active_lora_count": len(loaded_networks),
            f"{name}_linear_coverage": sorted(getattr(shared.opts, f"{name}_linear_coverage", ()) or ()),
        }
        setattr(model, f"network_{name}_prepare_stats", stats)

        if failed == 0:
            setattr(model, f"network_{name}_active_config_signature", signature)
            setattr(model, f"network_{name}_active_config_ready", True)
            try:
                delattr(model, f"network_{name}_prepare_error")
            except Exception:
                pass
            if prepared:
                print(
                    f"Prepared active {label} LoRA config: "
                    f"prepared {prepared} Linear, quantized {quantized}, "
                    f"untouched {untouched}, "
                    f"LoRAs {len(loaded_networks)}",
                    flush=True,
                )
            return True

        for snapshot in reversed(snapshots):
            network_quant_restore_state(backend, snapshot)

        message = f"failed to prepare active {label} LoRA config for {failed} Linear modules: {failures[:10]}"
        setattr(model, f"network_{name}_prepare_error", message)
        logging.warning(message)
        return False


def network_quant_lora_ops_for_layer(self, network_layer_name):
    """Return LoRA operations for a quantized LoRA-managed Linear.

    This mirrors A1111's normal direct-module and SD3 QkvLinear split q/k/v
    handling closely enough that quantized LoRA-managed layers do not silently
    mark a LoRA set current while skipping a supported split projection mutation.
    """
    ops = []
    unsupported = []
    for net in loaded_networks:
        module = net.modules.get(network_layer_name, None)
        module_q, module_k, module_v = projections = network_qkv_projections(net, network_layer_name)
        if module is not None:
            if any(projections) and isinstance(self, modules.models.sd3.mmdit.QkvLinear):
                raise RuntimeError(f"LoRA {net.name}: both packed and split q/k/v weights target {network_layer_name}")
            ops.append(("direct", net, module))
            continue

        module_out = net.modules.get(network_layer_name + "_out_proj", None)

        if isinstance(self, modules.models.sd3.mmdit.QkvLinear) and any(projections) and module_out is None:
            ops.append(("qkv", net, projections))
            continue

        if module_q or module_k or module_v or module_out:
            unsupported.append((net, tuple(name for name, value in (("q_proj", module_q), ("k_proj", module_k), ("v_proj", module_v), ("out_proj", module_out)) if value is not None)))

    return ops, unsupported


def network_apply_quant_merged_lora(backend, self, quantize_config=None, quantize_fn=None):
    name, label = backend.name, backend.label
    network_layer_name = getattr(self, 'network_layer_name', None)
    base_weight = getattr(self, f'network_{name}_base_weight', None)
    if network_layer_name is None or base_weight is None:
        return False

    wanted_names = network_wanted_names()
    original_snapshot = network_quant_snapshot_state(backend, self)

    try:
        ops_for_layer, unsupported_ops = network_quant_lora_ops_for_layer(self, network_layer_name)
        if unsupported_ops:
            details = ", ".join(f"{net.name}:{'/'.join(parts)}" for net, parts in unsupported_ops)
            raise RuntimeError(f"unsupported {label} LoRA split projection target(s): {details}")

        with torch.no_grad():
            # Sum all deltas in float32 (autocast would round matmul/einsum results to bf16) and round to the BF16
            # effective weight once, as network_apply_weights does.
            weight = base_weight.to(device=devices.device, dtype=torch.float32)
            base_bias = getattr(self, f'network_{name}_base_bias', None)
            bias = base_bias.to(device=devices.device, dtype=torch.float32) if base_bias is not None else None

            with torch.autocast(devices.device.type, enabled=False), devices.ieee_matmul_precision():
                for op_kind, net, payload in ops_for_layer:
                    if op_kind == "direct":
                        updown, ex_bias = network_layer_delta(net, network_layer_name, payload, weight)
                        weight = weight + updown
                        if ex_bias is not None:
                            bias = network_merge_bias(net, network_layer_name, bias, ex_bias, weight.shape[0])
                        continue

                    if op_kind == "qkv":
                        delta, bias_delta = network_qkv_delta(net, network_layer_name, payload, weight)
                        weight = weight + delta
                        if bias_delta is not None:
                            bias = network_merge_bias(net, network_layer_name, bias, bias_delta, weight.shape[0])
                        continue

                    raise RuntimeError(f"unsupported {label} LoRA operation kind: {op_kind}")

            self.weight = torch.nn.Parameter(weight.to(torch.bfloat16), requires_grad=False)
            if bias is not None:
                self.bias = torch.nn.Parameter(bias.to(torch.bfloat16), requires_grad=False)
            elif self.bias is not None:
                self.bias = None

            if quantize_config is None or quantize_fn is None:
                from torchao.quantization import quantize_
                quantize_config = backend.make_config()
                backend.validate_config(quantize_config)
                quantize_fn = quantize_
            quantize_fn(self, quantize_config, filter_fn=lambda module, fqn: module is self, device=devices.device)
            self.network_current_names = wanted_names
            setattr(self, f"network_{name}_merged_lora_applied", bool(ops_for_layer))
            return True
    except Exception as e:
        # Restore the pre-call quantized/base state before reporting preparation
        # failure so callers never see partially merged effective weights.
        network_quant_restore_state(backend, original_snapshot)
        logging.warning(f"Network {network_layer_name}: {label} merged LoRA failed: {e}", exc_info=True)
        return False


def network_quant_prepared_forward(backend, self, input):
    # Quant-managed LoRA weights must be prepared once per active config,
    # outside the sampling hot path. If a caller reaches forward before
    # ExtraNetworkLora.activate() prepared the model, prepare the whole
    # model once here; never fall back to per-layer functional LoRA in this
    # path because that reintroduces LoRA-count-sensitive step time.
    model = getattr(shared, "sd_model", None)
    if not network_quant_is_model_prepared(backend, model):
        if not prepare_quant_active_config(backend):
            message = getattr(model, f"network_{backend.name}_prepare_error", f"{backend.label} LoRA active config is not prepared")
            raise RuntimeError(message)
    return originals.Linear_forward(self, input)


def network_Linear_forward(self, input):
    # Constant attribute names keep this per-forward dispatch as cheap as a plain check.
    if getattr(self, 'network_mxfp8_base_weight', None) is not None:
        return network_quant_prepared_forward(torchao_weight_quant.MXFP8, self, input)

    if getattr(self, 'network_nvfp4_base_weight', None) is not None:
        return network_quant_prepared_forward(torchao_weight_quant.NVFP4, self, input)

    if shared.opts.lora_functional and not isinstance(self, modules.models.sd3.mmdit.QkvLinear):
        return network_forward(self, input, originals.Linear_forward)

    network_apply_weights(self)

    return originals.Linear_forward(self, input)


def network_Linear_load_state_dict(self, state_dict, prefix, *args, **kwargs):
    network_reset_before_load(self, state_dict, prefix)

    return originals.Linear_load_state_dict(self, state_dict, prefix, *args, **kwargs)


def network_Conv2d_forward(self, input):
    if shared.opts.lora_functional:
        return network_forward(self, input, originals.Conv2d_forward)

    network_apply_weights(self)

    return originals.Conv2d_forward(self, input)


def network_Conv2d_load_state_dict(self, state_dict, prefix, *args, **kwargs):
    network_reset_before_load(self, state_dict, prefix)

    return originals.Conv2d_load_state_dict(self, state_dict, prefix, *args, **kwargs)


def network_GroupNorm_prepare(self):
    """What network_GroupNorm_forward does before torch's GroupNorm kernel: apply (or restore) the merged network
    weights on the module. False when the functional path must run instead (lora_functional), which adds per-network
    terms to the output. modules/openclaw_nhwc_groupnorm.py calls this before running another GroupNorm kernel."""
    if shared.opts.lora_functional:
        return False

    network_apply_weights(self)
    return True


def network_GroupNorm_forward(self, input):
    if not network_GroupNorm_prepare(self):
        return network_forward(self, input, originals.GroupNorm_forward)

    return originals.GroupNorm_forward(self, input)


def network_GroupNorm_load_state_dict(self, state_dict, prefix, *args, **kwargs):
    network_reset_before_load(self, state_dict, prefix)

    return originals.GroupNorm_load_state_dict(self, state_dict, prefix, *args, **kwargs)


def network_LayerNorm_forward(self, input):
    if shared.opts.lora_functional:
        return network_forward(self, input, originals.LayerNorm_forward)

    network_apply_weights(self)

    return originals.LayerNorm_forward(self, input)


def network_LayerNorm_load_state_dict(self, state_dict, prefix, *args, **kwargs):
    network_reset_before_load(self, state_dict, prefix)

    return originals.LayerNorm_load_state_dict(self, state_dict, prefix, *args, **kwargs)


def network_MultiheadAttention_forward(self, query, key, value, *args, **kwargs):
    network_apply_weights(self)
    if shared.opts.lora_functional:
        # Stock MHA reads out_proj's parameters directly, bypassing Linear.forward.
        network_apply_weights(self.out_proj)
    if (
        self.in_proj_bias is not None and self.out_proj.bias is None
        and query is key is value and self.batch_first and query.ndim == 3 and not self.training
    ):
        # Batched self-attention can take the native fast path, which requires an output bias when there is an input
        # bias. Give key and value a same-shape view to select MHA's ordinary path with the same input elements.
        if query.is_nested or query.layout != torch.strided:
            raise RuntimeError("Mixed-bias LoRA attention requires dense query, key and value tensors")
        key = value = query.view_as(query)
    return originals.MultiheadAttention_forward(self, query, key, value, *args, **kwargs)


def network_MultiheadAttention_load_state_dict(self, state_dict, prefix, *args, **kwargs):
    network_reset_before_load(self, state_dict, prefix)

    return originals.MultiheadAttention_load_state_dict(self, state_dict, prefix, *args, **kwargs)


def process_network_files(names: list[str] | None, available: dict, aliases: dict, forbidden: dict):
    """Add the network files under the Lora directories (only those named in `names` when given) to the registries
    `available`, `aliases` and `forbidden` (forbidden aliases) that the caller publishes."""
    candidates = list(shared.walk_files(shared.cmd_opts.lora_dir, allowed_extensions=[".pt", ".ckpt", ".safetensors"]))
    candidates += list(shared.walk_files(shared.cmd_opts.lyco_dir_backcompat, allowed_extensions=[".pt", ".ckpt", ".safetensors"]))
    candidates = [x for x in candidates if not any(torchao_model_cache.is_cache_path(x, backend.cache_dir_name) for backend in torchao_weight_quant.BACKENDS.values())]
    for filename in candidates:
        if os.path.isdir(filename):
            continue
        name = os.path.splitext(os.path.basename(filename))[0]
        # if names is provided, only load networks with names in the list
        if names and name not in names:
            continue
        try:
            entry = network.NetworkOnDisk(name, filename)
        except OSError:  # should catch FileNotFoundError and PermissionError etc.
            errors.report(f"Failed to load network {name} from {filename}", exc_info=True)
            continue

        # A filename may be scanned after a different file claimed it as an alias.
        # In either order, get_alias() must fall back to the other file's actual name.
        if name in aliases and aliases[name].name != name:
            forbidden[name.lower()] = 1
        available[name] = entry

        if entry.alias in aliases:
            forbidden[entry.alias.lower()] = 1

        aliases[name] = entry
        aliases[entry.alias] = entry


def _publish_available_networks(available, aliases, forbidden):
    """Replace the registries with complete new ones instead of rebuilding them in place: GET /sdapi/v1/loras
    iterates available_networks on the event loop, outside queue_lock, and saw "dictionary changed size during
    iteration" or a half-built registry while a refresh or a generation's name lookup rebuilt it."""
    global available_networks, available_network_aliases, forbidden_network_aliases, available_network_hash_lookup
    hash_lookup = {entry.shorthash: entry for entry in available.values() if entry.shorthash}
    available_networks, available_network_aliases, forbidden_network_aliases, available_network_hash_lookup = available, aliases, forbidden, hash_lookup


def update_available_networks_by_names(names: list[str]):
    available, aliases, forbidden = dict(available_networks), dict(available_network_aliases), dict(forbidden_network_aliases)
    process_network_files(names, available, aliases, forbidden)
    _publish_available_networks(available, aliases, forbidden)


def list_available_networks():
    os.makedirs(shared.cmd_opts.lora_dir, exist_ok=True)

    available, aliases, forbidden = {}, {}, {"none": 1, "Addams": 1}
    process_network_files(None, available, aliases, forbidden)
    _publish_available_networks(available, aliases, forbidden)


re_network_name = re.compile(r"(.*)\s*\([0-9a-fA-F]+\)")


def infotext_pasted(infotext, params):
    if "AddNet Module 1" in [x[1] for x in scripts.scripts_txt2img.infotext_fields]:
        return  # if the other extension is active, it will handle those fields, no need to do anything

    added = []

    for k in params:
        if not k.startswith("AddNet Model "):
            continue

        num = k[13:]

        if params.get("AddNet Module " + num) != "LoRA":
            continue

        name = params.get("AddNet Model " + num)
        if name is None:
            continue

        m = re_network_name.match(name)
        if m:
            name = m.group(1)

        multiplier = params.get("AddNet Weight A " + num, "1.0")

        added.append(f"<lora:{name}:{multiplier}>")

    if added:
        params["Prompt"] += "\n" + "".join(added)


originals: lora_patches.LoraPatches = None

extra_network_lora = None

available_networks = {}
available_network_aliases = {}
loaded_networks = []
loaded_bundle_embeddings = {}
networks_in_memory = {}
available_network_hash_lookup = {}
forbidden_network_aliases = {}

list_available_networks()
