from __future__ import annotations
import json
import logging
import math
import os
import sys
import hashlib
import time
import threading
from dataclasses import dataclass, field

import torch
import numpy as np
from PIL import Image, ImageOps
import random
import cv2
from skimage import exposure
from typing import Any

import modules.sd_hijack
from modules import devices, prompt_parser, masking, sd_samplers, lowvram, infotext_utils, extra_networks, sd_vae_approx, scripts, sd_samplers_common, sd_unet, errors, rng, profiling, sd_vae_taesd, openclaw_generation_diagnostics, openclaw_cache_epochs, generation_last, openclaw_cuda_graphs, openclaw_vae_decode_graphs
from modules.rng import slerp # noqa: F401
from modules.sd_hijack import model_hijack
from modules.sd_samplers_common import images_tensor_to_samples, decode_first_stage, approximation_indexes, float_images_to_uint8
from modules.shared import opts, cmd_opts, state
import modules.shared as shared
import modules.paths as paths
import modules.face_restoration
import modules.images as images
import modules.styles
import modules.sd_models as sd_models
import modules.sd_vae as sd_vae
from ldm.data.util import AddMiDaS
from ldm.models.diffusion.ddpm import LatentDepth2ImageDiffusion

from einops import repeat
from blendmodes.blend import blendLayers, BlendType


# some of those options should not be changed at all because they would break the model, so I removed them from options.
opt_C = 4
opt_f = 8


def setup_color_correction(image):
    logging.info("Calibrating color correction.")
    correction_target = cv2.cvtColor(np.asarray(image.copy()), cv2.COLOR_RGB2LAB)
    return correction_target


def apply_color_correction(correction, original_image):
    logging.info("Applying color correction.")
    image = Image.fromarray(cv2.cvtColor(exposure.match_histograms(
        cv2.cvtColor(
            np.asarray(original_image),
            cv2.COLOR_RGB2LAB
        ),
        correction,
        channel_axis=2
    ), cv2.COLOR_LAB2RGB).astype("uint8"))

    image = blendLayers(image, original_image, BlendType.LUMINOSITY)

    return image.convert('RGB')


def uncrop(image, dest_size, paste_loc):
    x, y, w, h = paste_loc
    base_image = Image.new('RGBA', dest_size)
    image = images.resize_image(1, image, w, h)
    base_image.paste(image, (x, y))
    image = base_image

    return image


def apply_overlay(image, paste_loc, overlay):
    if overlay is None:
        return image, image.copy()

    if paste_loc is not None:
        image = uncrop(image, (overlay.width, overlay.height), paste_loc)

    original_denoised_image = image.copy()

    image = image.convert('RGBA')
    image.alpha_composite(overlay)
    image = image.convert('RGB')

    return image, original_denoised_image

def create_binary_mask(image, round=True):
    if image.mode != 'RGBA' and image.has_transparency_data:
        # LA/PA/La/RGBa, and P/L/RGB with a "transparency" key: their alpha is the mask, as for RGBA (images.flatten)
        image = image.convert('RGBA')

    if image.mode == 'RGBA' and image.getextrema()[-1] != (255, 255):
        if round:
            image = image.split()[-1].convert("L").point(lambda x: 255 if x > 128 else 0)
        else:
            image = image.split()[-1].convert("L")
    else:
        image = image.convert('L')
    return image


def prepare_image_mask(image_mask, init_size, *, mask_round, invert, blur_x, blur_y):
    """The img2img inpaint mask as StableDiffusionProcessingImg2Img.init uses it, and ControlNet with it: binary
    (create_binary_mask, thresholded when mask_round), stretched onto the init image (init_size) when its size differs,
    inverted when invert, then the separable Gaussian blur (blur_x horizontally, blur_y vertically; 0 disables an
    axis). Returns a mode "L" image of init_size.

    The mask covers the init image: "only masked" crops in its coordinates and the other paths resize both the same
    way, so a mask of another size is stretched onto the image first. Bilinear does not ring, so the masked area (and
    the crop around it) grows by at most a pixel."""
    image_mask = create_binary_mask(image_mask, round=mask_round)
    if image_mask.size != init_size:
        image_mask = image_mask.resize(init_size, resample=Image.Resampling.BILINEAR)
    if invert:
        image_mask = ImageOps.invert(image_mask)
    if blur_x > 0 or blur_y > 0:
        np_mask = np.asarray(image_mask)
        if blur_x > 0:
            kernel_size = 2 * int(2.5 * blur_x + 0.5) + 1
            np_mask = cv2.GaussianBlur(np_mask, (kernel_size, 1), blur_x)
        if blur_y > 0:
            kernel_size = 2 * int(2.5 * blur_y + 0.5) + 1
            np_mask = cv2.GaussianBlur(np_mask, (1, kernel_size), blur_y)
        image_mask = Image.fromarray(np_mask)
    return image_mask


def _resize_latent_mask(image, size, round=True):
    latmask = image.convert('L').resize(size, resample=Image.Resampling.BOX)
    latmask = np.asarray(latmask, dtype=np.float32) / 255.0

    if round:
        latmask = (latmask >= 0.5).astype(np.float32)

    return latmask


def _latent_blend_masks(latmask, channels):
    """Return (mask, nmask) for blending the init latent back in: nmask = latmask weights the sampled latent and
    mask = 1 - nmask the init latent. Both stay float32 like the latents they blend (they never reach the UNet); in a
    16-bit model dtype a soft mask is quantized and mask + nmask misses 1 by up to 2**-9 (bfloat16)."""
    nmask = torch.from_numpy(latmask).to(device=shared.device, dtype=torch.float32).unsqueeze(0).expand(channels, -1, -1)
    return 1.0 - nmask, nmask


def _clone_cache_value(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, Image.Image):
        return value.copy()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, list):
        return [_clone_cache_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_cache_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _clone_cache_value(item) for key, item in value.items()}
    return value


def _replay_conditioning_infotext(target, written):
    """Apply the infotext entries a conditioning computation wrote to model_hijack.extra_generation_params.

    Text encoders write them only while they run ("TI hashes", "Emphasis" in sd_hijack_clip), so the cond cache
    captures them in an empty dict and applies them on misses and hits alike. As in sd_hijack_clip, "TI hashes" is
    prepended to an existing value with each entry kept once (a hit replays the same entries every iteration and
    hires pass); other entries are assigned.
    """
    for key, value in written.items():
        previous = target.get(key) if key == "TI hashes" else None
        target[key] = ", ".join(dict.fromkeys(f"{value}, {previous}".split(", "))) if previous else value


def _cache_stats(**extra):
    return {"hits": 0, "misses": 0, "compute_seconds": 0.0, **extra}


def _reset_cache_stats(stats, **extra):
    stats.clear()
    stats.update(_cache_stats(**extra))


def _record_cache_stats_hit(stats):
    stats["hits"] += 1


def _record_cache_stats_miss(stats, started_at):
    stats["misses"] += 1
    stats["compute_seconds"] = round(float(stats.get("compute_seconds") or 0.0) + (time.perf_counter() - started_at), 3)


# Extra networks whose effect on the conditioning the cond cache key holds otherwise: LoRA through the published text
# encoder state (active_lora_cond_signature); hypernetworks act on the U-Net's cross-attention only.
_COND_KEY_COVERED_EXTRA_NETWORKS = frozenset(("lora", "lyco", "hypernet"))


def _conditioning_extra_network_data(extra_network_data):
    """The prompt's extra-network parameters the conditioning may depend on: those of networks it does not cover."""
    return {name: params for name, params in (extra_network_data or {}).items() if name not in _COND_KEY_COVERED_EXTRA_NETWORKS}


# color_corrections is cached separately: only when the request computed it (a caller's preset value is its own).
# Only unmasked requests enter this cache. Compositing state belongs to its caller.
_IMG2IMG_INIT_CACHE_ATTRS = ("init_latent", "image_conditioning")


def _image_to_chw_float32_array(image, scale_to_signed=False):
    image = np.array(image).astype(np.float32) / 255.0
    if scale_to_signed:
        image = image * 2.0 - 1.0

    return np.moveaxis(image, 2, 0)


def _full_masked_image_conditioning(sd_model, x, width, height):
    # The "masked-image" in this case will just be all 0.5 since the entire image is masked.
    image_conditioning = torch.ones(x.shape[0], 3, height, width, device=x.device) * 0.5
    image_conditioning = images_tensor_to_samples(image_conditioning, approximation_indexes.get(opts.sd_vae_encode_method))

    # Add the fake full 1s mask to the first dimension.
    image_conditioning = torch.nn.functional.pad(image_conditioning, (0, 0, 0, 0, 1, 0), value=1.0)
    image_conditioning = image_conditioning.to(x.dtype)

    return image_conditioning


def txt2img_image_conditioning(sd_model, x, width, height):
    if sd_model.model.conditioning_key in {'hybrid', 'concat'}: # Inpainting models
        return _full_masked_image_conditioning(sd_model, x, width, height)

    elif sd_model.model.conditioning_key == "crossattn-adm": # UnCLIP models

        return x.new_zeros(x.shape[0], 2*sd_model.noise_augmentor.time_embed.dim, dtype=x.dtype, device=x.device)

    else:
        if sd_model.is_sdxl_inpaint:
            return _full_masked_image_conditioning(sd_model, x, width, height)

        # Dummy zero conditioning if we're not using inpainting or unclip models.
        # Still takes up a bit of memory, but no encoder call.
        # Pretty sure we can just make this a 1x1 image since its not going to be used besides its batch size.
        return x.new_zeros(x.shape[0], 5, 1, 1, dtype=x.dtype, device=x.device)


@dataclass(repr=False)
class StableDiffusionProcessing:
    sd_model: object = None
    outpath_samples: str = None
    outpath_grids: str = None
    prompt: str = ""
    prompt_for_display: str = None
    negative_prompt: str = ""
    styles: list[str] = None
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0
    seed_resize_from_h: int = -1
    seed_resize_from_w: int = -1
    seed_enable_extras: bool = True
    sampler_name: str = None
    scheduler: str = None
    batch_size: int = 1
    n_iter: int = 1
    steps: int = 50
    cfg_scale: float = 7.0
    width: int = 512
    height: int = 512
    restore_faces: bool = None
    tiling: bool = None
    do_not_save_samples: bool = False
    do_not_save_grid: bool = False
    _tile_samples_only = False
    extra_generation_params: dict[str, Any] = None
    overlay_images: list = None
    eta: float = None
    do_not_reload_embeddings: bool = False
    denoising_strength: float = None
    ddim_discretize: str = None
    s_min_uncond: float = None
    s_churn: float = None
    s_tmax: float = None
    s_tmin: float = None
    s_noise: float = None
    override_settings: dict[str, Any] = None
    override_settings_restore_afterwards: bool = True
    sampler_index: int = None
    refiner_checkpoint: str = None
    refiner_switch_at: float = None
    token_merging_ratio = 0
    token_merging_ratio_hr = 0
    disable_extra_networks: bool = False
    firstpass_image: Image = None

    scripts_value: scripts.ScriptRunner = field(default=None, init=False)
    script_args_value: list = field(default=None, init=False)
    scripts_setup_complete: bool = field(default=False, init=False)

    cached_uc = [None, None]
    cached_c = [None, None]
    conditioning_cache_lock = threading.RLock()
    cached_img2img_init = [None, None]
    cached_img2img_init_lock = threading.RLock()
    cached_img2img_init_stats = _cache_stats(
        last_hit=False,
        cached=False,
        bypass_reason=None,
    )

    comments: dict = None
    sampler: sd_samplers_common.Sampler | None = field(default=None, init=False)
    is_using_inpainting_conditioning: bool = field(default=False, init=False)
    paste_to: tuple | None = field(default=None, init=False)

    is_hr_pass: bool = field(default=False, init=False)

    c: tuple = field(default=None, init=False)
    uc: tuple = field(default=None, init=False)

    rng: rng.ImageRNG | None = field(default=None, init=False)
    color_corrections: list = field(default=None, init=False)

    all_prompts: list = field(default=None, init=False)
    all_negative_prompts: list = field(default=None, init=False)
    all_seeds: list = field(default=None, init=False)
    all_subseeds: list = field(default=None, init=False)
    iteration: int = field(default=0, init=False)
    main_prompt: str = field(default=None, init=False)
    main_negative_prompt: str = field(default=None, init=False)

    prompts: list = field(default=None, init=False)
    negative_prompts: list = field(default=None, init=False)
    seeds: list = field(default=None, init=False)
    subseeds: list = field(default=None, init=False)
    extra_network_data: dict = field(default=None, init=False)

    user: str = field(default=None, init=False)

    sd_model_name: str = field(default=None, init=False)
    sd_model_hash: str = field(default=None, init=False)
    sd_vae_name: str = field(default=None, init=False)
    sd_vae_hash: str = field(default=None, init=False)

    is_api: bool = field(default=False, init=False)

    def __post_init__(self):
        if self.sampler_index is not None:
            print("sampler_index argument for StableDiffusionProcessing does not do anything; use sampler_name", file=sys.stderr)

        self.comments = {}

        if self.styles is None:
            self.styles = []

        self.sampler_noise_scheduler_override = None

        self.extra_generation_params = self.extra_generation_params or {}
        self.override_settings = self.override_settings or {}
        self.script_args = self.script_args or {}

        self.refiner_checkpoint_info = None

        if not self.seed_enable_extras:
            self.subseed = -1
            self.subseed_strength = 0
            self.seed_resize_from_h = 0
            self.seed_resize_from_w = 0

        self.cached_uc = StableDiffusionProcessing.cached_uc
        self.cached_c = StableDiffusionProcessing.cached_c
        self.openclaw_img2img_init_cache_stats = None

    def fill_fields_from_opts(self):
        self.s_min_uncond = self.s_min_uncond if self.s_min_uncond is not None else opts.s_min_uncond
        self.s_churn = self.s_churn if self.s_churn is not None else opts.s_churn
        self.s_tmin = self.s_tmin if self.s_tmin is not None else opts.s_tmin
        self.s_tmax = (self.s_tmax if self.s_tmax is not None else opts.s_tmax) or float('inf')
        self.s_noise = self.s_noise if self.s_noise is not None else opts.s_noise

    @property
    def sd_model(self):
        return shared.sd_model

    @sd_model.setter
    def sd_model(self, value):
        pass

    @property
    def scripts(self):
        return self.scripts_value

    @scripts.setter
    def scripts(self, value):
        self.scripts_value = value

        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    @property
    def script_args(self):
        return self.script_args_value

    @script_args.setter
    def script_args(self, value):
        self.script_args_value = value

        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    def setup_scripts(self):
        self.scripts_setup_complete = True

        self.scripts.setup_scrips(self, is_ui=not self.is_api)

    def comment(self, text):
        self.comments[text] = 1

    def txt2img_image_conditioning(self, x, width=None, height=None):
        self.is_using_inpainting_conditioning = self.sd_model.model.conditioning_key in {'hybrid', 'concat'}

        return txt2img_image_conditioning(self.sd_model, x, width or self.width, height or self.height)

    def depth2img_image_conditioning(self, source_image, latent_image=None):
        # AddMiDaS accepts one signed HWC image at a time via NumPy/OpenCV.
        transformer = AddMiDaS(model_type="dpt_hybrid")
        source_rows = source_image.permute(0, 2, 3, 1).to(device="cpu", dtype=torch.float32)
        transformed = [transformer({"jpg": row})["midas_in"] for row in source_rows]
        midas_in = torch.from_numpy(np.stack(transformed)).to(device=shared.device)

        # Full VAE encoding can sample the posterior. Keep the draw even when resize mode 3
        # supplies a different diffusion grid than the source image's encoded grid.
        encoded = images_tensor_to_samples(source_image * 0.5 + 0.5, approximation_indexes.get(opts.sd_vae_encode_method))
        target_size = encoded.shape[2:] if latent_image is None else latent_image.shape[2:]
        batch_size = self.batch_size if latent_image is None else latent_image.shape[0]
        midas_in = midas_in.expand(batch_size, -1, -1, -1)
        depth = self.sd_model.depth_model(midas_in)
        conditioning = torch.nn.functional.interpolate(depth, size=target_size, mode="bicubic", align_corners=False)

        depth_min, depth_max = torch.aminmax(conditioning.flatten(1), dim=1)
        depth_min = depth_min[:, None, None, None]
        depth_range = depth_max[:, None, None, None] - depth_min
        # Bicubic interpolation can introduce rounding noise into an exactly constant map.
        source_min, source_max = torch.aminmax(depth.flatten(1), dim=1)
        flat = ((source_max - source_min) == 0)[:, None, None, None] | (depth_range == 0)
        normalized = 2. * (conditioning - depth_min) / depth_range.masked_fill(flat, 1.) - 1.
        return normalized.masked_fill_(flat, 0.)

    def edit_image_conditioning(self, source_image):
        conditioning_image = shared.sd_model.encode_first_stage(source_image).mode()

        return conditioning_image

    def unclip_image_conditioning(self, source_image):
        c_adm = self.sd_model.embedder(source_image)
        if self.sd_model.noise_augmentor is not None:
            noise_level = 0 # TODO: Allow other noise levels?
            noise_level = repeat(c_adm.new_tensor([noise_level]), '1 -> b', b=c_adm.shape[0])
            c_adm, noise_level_emb = self.sd_model.noise_augmentor(c_adm, noise_level=noise_level)
            c_adm = torch.cat((c_adm, noise_level_emb), 1)
        return c_adm

    def inpainting_image_conditioning(self, source_image, latent_image, image_mask=None, round_image_mask=True):
        self.is_using_inpainting_conditioning = True

        # Handle the different mask inputs
        if image_mask is not None:
            if torch.is_tensor(image_mask):
                conditioning_mask = image_mask
            else:
                conditioning_mask = np.array(image_mask.convert("L"))
                conditioning_mask = conditioning_mask.astype(np.float32) / 255.0
                conditioning_mask = torch.from_numpy(conditioning_mask[None, None])

                if round_image_mask:
                    # Caller is requesting a discretized mask as input, so we round to either 1.0 or 0.0
                    conditioning_mask = torch.round(conditioning_mask)

        else:
            conditioning_mask = source_image.new_ones(1, 1, *source_image.shape[-2:])

        # Create another latent image, this time with a masked version of the original input.
        # Smoothly interpolate between the masked and unmasked latent conditioning image using a parameter.
        conditioning_mask = conditioning_mask.to(device=source_image.device, dtype=source_image.dtype)
        conditioning_image = torch.lerp(
            source_image,
            source_image * (1.0 - conditioning_mask),
            getattr(self, "inpainting_mask_weight", shared.opts.inpainting_mask_weight)
        )

        # Encode the new masked image using first stage of network.
        conditioning_image = self.sd_model.get_first_stage_encoding(self.sd_model.encode_first_stage(conditioning_image))

        # Latent resize encodes the original pixels and stretches their latent representation.
        if getattr(self, "resize_mode", None) == 3 and conditioning_image.shape[-2:] != latent_image.shape[-2:]:
            conditioning_image = torch.nn.functional.interpolate(conditioning_image, size=latent_image.shape[-2:], mode="bilinear", align_corners=False)

        # Create the concatenated conditioning tensor to be fed to `c_concat`
        conditioning_mask = torch.nn.functional.interpolate(conditioning_mask, size=latent_image.shape[-2:])
        conditioning_mask = conditioning_mask.expand(conditioning_image.shape[0], -1, -1, -1)
        image_conditioning = torch.cat([conditioning_mask, conditioning_image], dim=1)
        image_conditioning = image_conditioning.to(shared.device).type(self.sd_model.dtype)

        return image_conditioning

    def img2img_image_conditioning_reads_source(self):
        """Whether img2img_image_conditioning uses source_image (else it returns dummy zeros)."""
        return (
            # HACK: Using introspection as the Depth2Image model doesn't appear to uniquely
            # identify itself with a field common to all models. The conditioning_key is also hybrid.
            isinstance(self.sd_model, LatentDepth2ImageDiffusion)
            or self.sd_model.cond_stage_key == "edit"
            or self.sampler.conditioning_key in {'hybrid', 'concat', 'crossattn-adm'}
            or self.sampler.model_wrap.inner_model.is_sdxl_inpaint
        )

    def img2img_image_conditioning(self, source_image, latent_image, image_mask=None, round_image_mask=True):
        """source_image may be None when img2img_image_conditioning_reads_source() is False."""
        if not self.img2img_image_conditioning_reads_source():
            # Dummy zero conditioning if we're not using inpainting or depth model.
            return latent_image.new_zeros(latent_image.shape[0], 5, 1, 1)

        source_image = devices.cond_cast_float(source_image)

        if isinstance(self.sd_model, LatentDepth2ImageDiffusion):
            return self.depth2img_image_conditioning(source_image, latent_image)

        if self.sd_model.cond_stage_key == "edit":
            conditioning = self.edit_image_conditioning(source_image)
            if getattr(self, "resize_mode", None) == 3 and conditioning.shape[-2:] != latent_image.shape[-2:]:
                conditioning = torch.nn.functional.interpolate(conditioning, size=latent_image.shape[-2:], mode="bilinear", align_corners=False)
            return conditioning

        if self.sampler.conditioning_key in {'hybrid', 'concat'}:
            return self.inpainting_image_conditioning(source_image, latent_image, image_mask=image_mask, round_image_mask=round_image_mask)

        if self.sampler.conditioning_key == "crossattn-adm":
            return self.unclip_image_conditioning(source_image)

        # is_sdxl_inpaint
        return self.inpainting_image_conditioning(source_image, latent_image, image_mask=image_mask, round_image_mask=round_image_mask)

    def init(self, all_prompts, all_seeds, all_subseeds):
        pass

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        raise NotImplementedError()

    def close(self):
        self.sampler = None
        self.c = None
        self.uc = None
        request_cache = getattr(self, "_request_conditioning_cache", None)
        if request_cache is not None:
            request_cache.clear()
        if not opts.persistent_cond_cache:
            cleared = sum(1 for item in (StableDiffusionProcessing.cached_c, StableDiffusionProcessing.cached_uc) if item[0] is not None)
            StableDiffusionProcessing.cached_c = [None, None]
            StableDiffusionProcessing.cached_uc = [None, None]
            if cleared:
                openclaw_cache_epochs.observe("E05", "invalidate", reason="cache_disabled", count=cleared)
            self._publish_cond_cache_occupancy()

    @staticmethod
    def _publish_cond_cache_occupancy():
        """E05 telemetry size: the filled slots of the four process-wide conditioning caches."""
        slots = (StableDiffusionProcessing.cached_c, StableDiffusionProcessing.cached_uc, StableDiffusionProcessingTxt2Img.cached_hr_c, StableDiffusionProcessingTxt2Img.cached_hr_uc)
        openclaw_cache_epochs.set_size("E05", current_size=sum(1 for item in slots if item[0] is not None), capacity=len(slots))

    def get_token_merging_ratio(self, for_hr=False):
        if for_hr:
            return self.token_merging_ratio_hr or opts.token_merging_ratio_hr or self.token_merging_ratio or opts.token_merging_ratio

        return self.token_merging_ratio or opts.token_merging_ratio

    def add_vae_encoder_generation_param(self):
        if opts.sd_vae_encode_method != 'Full':
            self.extra_generation_params['VAE Encoder'] = opts.sd_vae_encode_method

    def setup_prompts(self):
        if isinstance(self.prompt,list):
            self.all_prompts = self.prompt
        elif isinstance(self.negative_prompt, list):
            self.all_prompts = [self.prompt] * len(self.negative_prompt)
        else:
            self.all_prompts = self.batch_size * self.n_iter * [self.prompt]

        if isinstance(self.negative_prompt, list):
            self.all_negative_prompts = self.negative_prompt
        else:
            self.all_negative_prompts = [self.negative_prompt] * len(self.all_prompts)

        if len(self.all_prompts) != len(self.all_negative_prompts):
            raise RuntimeError(f"Received a different number of prompts ({len(self.all_prompts)}) and negative prompts ({len(self.all_negative_prompts)})")

        self.all_prompts = [shared.prompt_styles.apply_styles_to_prompt(x, self.styles) for x in self.all_prompts]
        self.all_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(x, self.styles) for x in self.all_negative_prompts]

        self.main_prompt = self.all_prompts[0]
        self.main_negative_prompt = self.all_negative_prompts[0]

    def active_lora_cond_signature(self):
        """Return the published LoRA state the text encoders run with (networks.current_text_encoder_state_identity)."""
        try:
            import networks
            return networks.current_text_encoder_state_identity()
        except (ImportError, AttributeError):
            return ()

    def cached_params(self, cache_namespace, required_prompts, steps, extra_network_data, hires_steps=None, use_old_scheduling=False):
        """Return the complete semantic conditioning key and atomic dependency snapshot."""
        relevant_epochs = openclaw_cache_epochs.epoch_subset((
            "checkpoint_object_epoch", "conditioner_epoch", "textual_inversion_epoch",
            "tokenizer_epoch", "conditioning_hook_epoch", "precision_epoch", "device_epoch",
        ))
        effective_network_state = self.active_lora_cond_signature()
        openclaw_cache_epochs.observe_dependency("E05", dict(relevant_epochs))
        return (
            cache_namespace,
            relevant_epochs,
            tuple(required_prompts),
            steps,
            hires_steps,
            use_old_scheduling,
            opts.CLIP_stop_at_last_layers,
            opts.sdxl_clip_l_skip,
            shared.sd_model.sd_checkpoint_info,
            effective_network_state,
            _conditioning_extra_network_data(extra_network_data),
            opts.sdxl_crop_left,
            opts.sdxl_crop_top,
            self.width,
            self.height,
            opts.fp8_storage,
            opts.cache_fp16_weight,
            devices.dtype, devices.dtype_inference, devices.force_fp16, devices.fp8,
            opts.emphasis,
            opts.use_old_emphasis_implementation,
            opts.comma_padding_backtrack,
            # SdConditioning is a plain list for ==; SDXL reads its size and negative flag
            # (hires conds use the hires size, not self.width/height).
            getattr(required_prompts, "width", None),
            getattr(required_prompts, "height", None),
            getattr(required_prompts, "is_negative_prompt", False),
            # The SDXL refiner conditioner embeds these.
            opts.sdxl_refiner_low_aesthetic_score,
            opts.sdxl_refiner_high_aesthetic_score,
            # Decide the "TI hashes" infotext that cache hits replay (a LoRA-bundled embedding's entry is empty while
            # lora_bundled_ti_to_infotext is off; the option exists while the Lora extension is loaded).
            opts.textual_inversion_add_hashes_to_infotext,
            getattr(opts, "lora_bundled_ti_to_infotext", None),
        )

    def get_conds_with_caching(self, cache_namespace, function, required_prompts, steps, cache, extra_network_data, hires_steps=None):
        """Return conditioning from one namespace-owned, atomically published cache slot."""
        if shared.opts.use_old_scheduling:
            old_schedules = prompt_parser.get_learned_conditioning_prompt_schedules(required_prompts, steps, hires_steps, False)
            new_schedules = prompt_parser.get_learned_conditioning_prompt_schedules(required_prompts, steps, hires_steps, True)
            if old_schedules != new_schedules:
                self.extra_generation_params["Old prompt editing timelines"] = True

        persistent = opts.persistent_cond_cache
        if not persistent:
            # Overrides are applied after the processing object is constructed.
            # Keep within-request reuse without reading or publishing a shared slot.
            if not hasattr(self, "_request_conditioning_cache"):
                self._request_conditioning_cache = {}
            cache = self._request_conditioning_cache.setdefault(cache_namespace, [None, None])

        # Global order: epoch transaction -> conditioning cache lock. Holding the
        # epoch transaction across capture, compare, compute, and publication
        # prevents any dependency bump from making this result stale in flight.
        with openclaw_cache_epochs.epoch_transaction():
            cached_params = self.cached_params(cache_namespace, required_prompts, steps, extra_network_data, hires_steps, shared.opts.use_old_scheduling)
            stats = getattr(self, "openclaw_cond_cache_stats", None)
            if stats is None:
                stats = self.openclaw_cond_cache_stats = _cache_stats()
            semantic_key = cached_params  # observe() digests it (opaquely) itself

            with StableDiffusionProcessing.conditioning_cache_lock:
                if cache[0] is not None and cached_params == cache[0]:
                    _record_cache_stats_hit(stats)
                    openclaw_cache_epochs.observe("E05", "hit", reason="cache_hit", semantic_key=semantic_key)
                    _replay_conditioning_infotext(model_hijack.extra_generation_params, cache[2])
                    return cache[1]

                # An occupied slot with a different key: some key input (prompt, settings or a dependency epoch) changed.
                openclaw_cache_epochs.observe("E05", "miss", reason="cache_miss" if cache[0] is None else "dependency_changed", semantic_key=semantic_key)
                started = time.perf_counter()
                infotext = model_hijack.extra_generation_params
                model_hijack.extra_generation_params = {}
                try:
                    with devices.autocast():
                        computed = function(shared.sd_model, required_prompts, steps, hires_steps, shared.opts.use_old_scheduling)
                except Exception:
                    openclaw_cache_epochs.observe("E05", "reject", reason="rejected", semantic_key=semantic_key)
                    raise
                finally:
                    infotext, model_hijack.extra_generation_params = model_hijack.extra_generation_params, infotext

                _replay_conditioning_infotext(model_hijack.extra_generation_params, infotext)
                cache[:] = [cached_params, computed, infotext]
                _record_cache_stats_miss(stats, started)
                openclaw_cache_epochs.observe("E05", "publish", reason="published", semantic_key=semantic_key)
                if persistent:
                    self._publish_cond_cache_occupancy()
                return computed

    def setup_conds(self):
        prompts = prompt_parser.SdConditioning(self.prompts, width=self.width, height=self.height)
        negative_prompts = prompt_parser.SdConditioning(self.negative_prompts, width=self.width, height=self.height, is_negative_prompt=True)

        sampler_config = sd_samplers.find_sampler_config(self.sampler_name)
        total_steps = sampler_config.total_steps(self.steps) if sampler_config else self.steps
        self.firstpass_steps = total_steps

        self.uc = self.get_conds_with_caching("uc", prompt_parser.get_learned_conditioning, negative_prompts, total_steps, self.cached_uc, self.extra_network_data)
        self.c = self.get_conds_with_caching("c", prompt_parser.get_multicond_learned_conditioning, prompts, total_steps, self.cached_c, self.extra_network_data)

    def get_conds(self):
        return self.c, self.uc

    def parse_extra_network_prompts(self):
        self.prompts, self.extra_network_data = extra_networks.parse_prompts(self.prompts)

    def save_samples(self) -> bool:
        """Returns whether generated images need to be written to disk"""
        return opts.samples_save and not self.do_not_save_samples and (opts.save_incomplete_images or not state.interrupted and not state.skipped)


class Processed:
    def __init__(self, p: StableDiffusionProcessing, images_list, seed=-1, info="", subseed=None, all_prompts=None, all_negative_prompts=None, all_seeds=None, all_subseeds=None, index_of_first_image=0, infotexts=None, comments=""):
        self.images = images_list
        self.prompt = p.prompt
        self.negative_prompt = p.negative_prompt
        self.seed = seed
        self.subseed = subseed
        self.subseed_strength = p.subseed_strength
        self.info = info
        self.comments = "".join(f"{comment}\n" for comment in p.comments)
        self.width = p.width
        self.height = p.height
        self.sampler_name = p.sampler_name
        self.cfg_scale = p.cfg_scale
        self.image_cfg_scale = getattr(p, 'image_cfg_scale', None)
        self.steps = p.steps
        self.batch_size = p.batch_size
        self.restore_faces = p.restore_faces
        self.face_restoration_model = opts.face_restoration_model if p.restore_faces else None
        self.sd_model_name = p.sd_model_name
        self.sd_model_hash = p.sd_model_hash
        self.sd_vae_name = p.sd_vae_name
        self.sd_vae_hash = p.sd_vae_hash
        self.seed_resize_from_w = p.seed_resize_from_w
        self.seed_resize_from_h = p.seed_resize_from_h
        self.denoising_strength = getattr(p, 'denoising_strength', None)
        self.extra_generation_params = p.extra_generation_params
        self.index_of_first_image = index_of_first_image
        self.styles = p.styles
        self.job_timestamp = state.job_timestamp
        self.clip_skip = opts.CLIP_stop_at_last_layers
        self.token_merging_ratio = p.token_merging_ratio
        self.token_merging_ratio_hr = p.token_merging_ratio_hr

        self.eta = p.eta
        self.ddim_discretize = p.ddim_discretize
        self.s_churn = p.s_churn
        self.s_tmin = p.s_tmin
        self.s_tmax = p.s_tmax
        self.s_noise = p.s_noise
        self.s_min_uncond = p.s_min_uncond
        self.sampler_noise_scheduler_override = p.sampler_noise_scheduler_override
        self.prompt = self.prompt if not isinstance(self.prompt, list) else self.prompt[0]
        self.negative_prompt = self.negative_prompt if not isinstance(self.negative_prompt, list) else self.negative_prompt[0]
        self.seed = int(self.seed if not isinstance(self.seed, list) else self.seed[0]) if self.seed is not None else -1
        self.subseed = int(self.subseed if not isinstance(self.subseed, list) else self.subseed[0]) if self.subseed is not None else -1
        self.is_using_inpainting_conditioning = p.is_using_inpainting_conditioning

        self.all_prompts = all_prompts or p.all_prompts or [self.prompt]
        self.all_negative_prompts = all_negative_prompts or p.all_negative_prompts or [self.negative_prompt]
        self.all_seeds = all_seeds or p.all_seeds or [self.seed]
        self.all_subseeds = all_subseeds or p.all_subseeds or [self.subseed]
        self.infotexts = infotexts or [info] * len(images_list)
        self.version = program_version()
        self.openclaw_cond_cache_stats = getattr(p, "openclaw_cond_cache_stats", None)
        self.openclaw_img2img_init_cache_stats = getattr(p, "openclaw_img2img_init_cache_stats", None)
        self.openclaw_script_timings = getattr(p, "openclaw_script_timings", None)
        self.openclaw_extension_timings = getattr(p, "openclaw_extension_timings", None)
        self.openclaw_generation_diagnostics = getattr(p, "openclaw_generation_diagnostics", None)
        self.openclaw_generation_diagnostics_history = getattr(p, "openclaw_generation_diagnostics_history", None)

    def js(self):
        obj = {
            "prompt": self.all_prompts[0],
            "all_prompts": self.all_prompts,
            "negative_prompt": self.all_negative_prompts[0],
            "all_negative_prompts": self.all_negative_prompts,
            "seed": self.seed,
            "all_seeds": self.all_seeds,
            "subseed": self.subseed,
            "all_subseeds": self.all_subseeds,
            "subseed_strength": self.subseed_strength,
            "width": self.width,
            "height": self.height,
            "sampler_name": self.sampler_name,
            "cfg_scale": self.cfg_scale,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "restore_faces": self.restore_faces,
            "face_restoration_model": self.face_restoration_model,
            "sd_model_name": self.sd_model_name,
            "sd_model_hash": self.sd_model_hash,
            "sd_vae_name": self.sd_vae_name,
            "sd_vae_hash": self.sd_vae_hash,
            "seed_resize_from_w": self.seed_resize_from_w,
            "seed_resize_from_h": self.seed_resize_from_h,
            "denoising_strength": self.denoising_strength,
            "extra_generation_params": self.extra_generation_params,
            "index_of_first_image": self.index_of_first_image,
            "infotexts": self.infotexts,
            "styles": self.styles,
            "job_timestamp": self.job_timestamp,
            "clip_skip": self.clip_skip,
            "is_using_inpainting_conditioning": self.is_using_inpainting_conditioning,
            "version": self.version,
            "openclaw_generation_diagnostics": self.openclaw_generation_diagnostics,
            "openclaw_generation_diagnostics_history": self.openclaw_generation_diagnostics_history,
            "openclaw_img2img_init_cache_stats": self.openclaw_img2img_init_cache_stats,
        }

        return json.dumps(obj, default=lambda o: None)

    def infotext(self, p: StableDiffusionProcessing, index):
        return create_infotext(p, self.all_prompts, self.all_seeds, self.all_subseeds, comments=[], position_in_batch=index % self.batch_size, iteration=index // self.batch_size)

    def get_token_merging_ratio(self, for_hr=False):
        return self.token_merging_ratio_hr if for_hr else self.token_merging_ratio


def create_random_tensors(shape, seeds, subseeds=None, subseed_strength=0.0, seed_resize_from_h=0, seed_resize_from_w=0, p=None):
    g = rng.ImageRNG(shape, seeds, subseeds=subseeds, subseed_strength=subseed_strength, seed_resize_from_h=seed_resize_from_h, seed_resize_from_w=seed_resize_from_w)
    return g.next()


class DecodedSamples(list):
    already_decoded = True


def samples_to_uint8_images(samples):
    """Convert clamped [0, 1] CHW torch image tensors to HWC uint8 NumPy arrays (rounded; see float_images_to_uint8).

    A batch tensor is quantized in one device pass and copied out once; a list is converted per sample.
    """

    if isinstance(samples, torch.Tensor):
        return float_images_to_uint8(samples).cpu().numpy()

    return [float_images_to_uint8(sample).cpu().numpy() for sample in samples]


def decoded_images_device():
    """Where decoded images are kept: on the device, so the float/clamp/uint8 conversions run there and only uint8
    is copied out, unless lowvram/medvram offloads the models to the CPU."""
    return devices.cpu if lowvram.is_enabled(shared.sd_model) else shared.device


def decode_latent_batch(model, batch):
    """Decode a latent batch with the VAE onto decoded_images_device(), checking the UNet output and the decode for
    nonfinite values. A nonfinite decode retries once in the auto_vae_precision dtype. An OOM decodes one sample at a time."""
    target_device = decoded_images_device()

    def decode_single_samples(current_batch):
        samples = DecodedSamples()

        for i in range(current_batch.shape[0]):
            sample = decode_first_stage(model, current_batch[i:i + 1])[0]
            devices.test_for_nans(sample, "vae")
            samples.append(sample.to(target_device))

        return samples

    devices.test_for_nans(batch, "unet")

    try:
        decoded = decode_first_stage(model, batch)
        devices.test_for_nans(decoded, "vae")

    except torch.cuda.OutOfMemoryError:
        devices.torch_gc()
        return decode_single_samples(batch)

    except devices.NansException as e:
        if shared.opts.auto_vae_precision_bfloat16 and devices.dtype_vae != torch.bfloat16:
            autofix_dtype = torch.bfloat16
            autofix_dtype_text = "bfloat16"
            autofix_dtype_setting = "Automatically convert VAE to bfloat16"
            autofix_dtype_comment = ""
        elif shared.opts.auto_vae_precision:
            autofix_dtype = torch.float32
            autofix_dtype_text = "32-bit float"
            autofix_dtype_setting = "Automatically revert VAE to 32-bit floats"
            autofix_dtype_comment = "\nTo always start with 32-bit VAE, use --no-half-vae commandline flag."
        else:
            raise e

        if devices.dtype_vae == autofix_dtype:
            raise e

        errors.print_error_explanation(
            "The VAE produced a non-finite value.\n"
            f"Web UI will now convert VAE into {autofix_dtype_text} and retry.\n"
            f"To disable this behavior, disable the '{autofix_dtype_setting}' setting.{autofix_dtype_comment}"
        )

        def retry():
            # Do not capture a new decoder graph before the precision retry has passed.
            # SDXL scales in float32 before rounding to the VAE dtype, including after promotion.
            retry_batch = batch.float() if getattr(model, "decode_first_stage_takes_float32", False) else batch.to(autofix_dtype)
            approximation = approximation_indexes.get(shared.opts.sd_vae_decode_method, 0)
            result = sd_samplers_common.samples_to_images_tensor(retry_batch, approximation, model)
            devices.test_for_nans(result, "vae")
            return result

        decoded = sd_vae.retry_vae_precision(model, autofix_dtype, retry)

    return DecodedSamples(decoded.to(target_device))


def prepare_decoded_batch(p, samples):
    """Return a clamped float32 image batch, validating replacement images supplied by scripts."""
    already_decoded = getattr(samples, 'already_decoded', False)
    if not already_decoded:
        if opts.sd_vae_decode_method != 'Full':
            p.extra_generation_params['VAE Decoder'] = opts.sd_vae_decode_method
        samples = decode_latent_batch(p.sd_model, samples)

    images = torch.stack(samples).float()
    if already_decoded:
        devices.test_for_nans(images, "vae")
    return torch.clamp((images + 1.0) / 2.0, min=0.0, max=1.0)


def get_fixed_seed(seed):
    if seed == '' or seed is None:
        seed = -1
    elif isinstance(seed, str):
        try:
            seed = int(seed)
        except Exception:
            seed = -1

    if seed == -1:
        return int(random.randrange(4294967294))

    return seed


def fix_seed(p):
    p.seed = get_fixed_seed(p.seed)
    p.subseed = get_fixed_seed(p.subseed)


def _batch_slice_range(batch_number, batch_size):
    batch_start = batch_number * batch_size
    return batch_start, batch_start + batch_size


def program_version():
    import launch

    res = launch.git_tag()
    if res == "<none>":
        res = None

    return res


def create_infotext(p, all_prompts, all_seeds, all_subseeds, comments=None, iteration=0, position_in_batch=0, use_main_prompt=False, index=None, all_negative_prompts=None):
    """
    this function is used to generate the infotext that is stored in the generated images, it's contains the parameters that are required to generate the imagee
    Args:
        p: StableDiffusionProcessing
        all_prompts: list[str]
        all_seeds: list[int]
        all_subseeds: list[int]
        comments: list[str]
        iteration: int
        position_in_batch: int
        use_main_prompt: bool
        index: int
        all_negative_prompts: list[str]

    Returns: str

    Extra generation params
    p.extra_generation_params dictionary allows for additional parameters to be added to the infotext
    this can be use by the base webui or extensions.
    To add a new entry, add a new key value pair, the dictionary key will be used as the key of the parameter in the infotext
    the value generation_params can be defined as:
        - str | None
        - List[str|None]
        - callable func(**kwargs) -> str | None

    When defined as a string, it will be used as without extra processing; this is this most common use case.

    Defining as a list allows for parameter that changes across images in the job, for example, the 'Seed' parameter.
    The list should have the same length as the total number of images in the entire job.

    Defining as a callable function allows parameter cannot be generated earlier or when extra logic is required.
    For example 'Hires prompt', due to reasons the hr_prompt might be changed by process in the pipeline or extensions
    and may vary across different images, defining as a static string or list would not work.

    The function takes locals() as **kwargs, as such will have access to variables like 'p' and 'index'.
    the base signature of the function should be:
        func(**kwargs) -> str | None
    optionally it can have additional arguments that will be used in the function:
        func(p, index, **kwargs) -> str | None
    note: for better future compatibility even though this function will have access to all variables in the locals(),
        it is recommended to only use the arguments present in the function signature of create_infotext.
    For actual implementation examples, see StableDiffusionProcessingTxt2Img.init > get_hr_prompt.
    """

    if use_main_prompt:
        index = 0
    elif index is None:
        index = position_in_batch + iteration * p.batch_size

    if all_negative_prompts is None:
        all_negative_prompts = p.all_negative_prompts

    clip_skip = getattr(p, 'clip_skip', opts.CLIP_stop_at_last_layers)
    enable_hr = getattr(p, 'enable_hr', False)
    token_merging_ratio = p.get_token_merging_ratio()
    token_merging_ratio_hr = p.get_token_merging_ratio(for_hr=True)

    prompt_text = p.main_prompt if use_main_prompt else all_prompts[index]
    negative_prompt = p.main_negative_prompt if use_main_prompt else all_negative_prompts[index]

    uses_ensd = opts.eta_noise_seed_delta != 0
    if uses_ensd:
        uses_ensd = sd_samplers_common.is_sampler_using_eta_noise_seed_delta(p)

    generation_params = {
        "Steps": p.steps,
        "Sampler": p.sampler_name,
        "Schedule type": p.scheduler,
        "CFG scale": p.cfg_scale,
        "Image CFG scale": getattr(p, 'image_cfg_scale', None),
        "Seed": p.all_seeds[0] if use_main_prompt else all_seeds[index],
        "Face restoration": opts.face_restoration_model if p.restore_faces else None,
        "Size": f"{p.width}x{p.height}",
        "Model hash": p.sd_model_hash if opts.add_model_hash_to_info else None,
        "Model": p.sd_model_name if opts.add_model_name_to_info else None,
        "FP8 weight": opts.fp8_storage if devices.fp8 else None,
        "MXFP8 weight": opts.mxfp8_storage if devices.mxfp8 else None,
        "MXFP8 Linear coverage": ",".join(opts.mxfp8_linear_coverage) if devices.mxfp8 else None,
        "NVFP4 weight": opts.nvfp4_storage if devices.nvfp4 else None,
        "NVFP4 Linear coverage": ",".join(opts.nvfp4_linear_coverage or []) if devices.nvfp4 else None,
        "Cache FP16 weight for LoRA": opts.cache_fp16_weight if devices.fp8 else None,
        "VAE hash": p.sd_vae_hash if opts.add_vae_hash_to_info else None,
        "VAE": p.sd_vae_name if opts.add_vae_name_to_info else None,
        "Variation seed": (None if p.subseed_strength == 0 else (p.all_subseeds[0] if use_main_prompt else all_subseeds[index])),
        "Variation seed strength": (None if p.subseed_strength == 0 else p.subseed_strength),
        "Seed resize from": (None if p.seed_resize_from_w <= 0 or p.seed_resize_from_h <= 0 else f"{p.seed_resize_from_w}x{p.seed_resize_from_h}"),
        "Denoising strength": p.extra_generation_params.get("Denoising strength"),
        "Conditional mask weight": getattr(p, "inpainting_mask_weight", shared.opts.inpainting_mask_weight) if p.is_using_inpainting_conditioning else None,
        "Clip skip": None if clip_skip <= 1 else clip_skip,
        "SDXL CLIP-L skip": opts.sdxl_clip_l_skip if getattr(shared.sd_model, "is_sdxl", False) and opts.sdxl_clip_l_skip else None,
        "ENSD": opts.eta_noise_seed_delta if uses_ensd else None,
        "Token merging ratio": None if token_merging_ratio == 0 else token_merging_ratio,
        "Token merging ratio hr": None if not enable_hr or token_merging_ratio_hr == 0 else token_merging_ratio_hr,
        "Init image hash": getattr(p, 'init_img_hash', None),
        "RNG": opts.randn_source if opts.randn_source != "GPU" else None,
        "Tiling": "True" if p.tiling else None,
        **p.extra_generation_params,
        "Version": program_version() if opts.add_version_to_infotext else None,
        "User": p.user if opts.add_user_name_to_info else None,
    }

    for key, value in generation_params.items():
        try:
            if isinstance(value, list):
                generation_params[key] = value[index]
            elif callable(value):
                generation_params[key] = value(**locals())
        except Exception:
            errors.report(f'Error creating infotext for key "{key}"', exc_info=True)
            generation_params[key] = None

    generation_params_text = ", ".join([k if k == v else f'{k}: {infotext_utils.quote(v)}' for k, v in generation_params.items() if v is not None])

    negative_prompt_text = f"\nNegative prompt: {negative_prompt}" if negative_prompt else ""

    return f"{prompt_text}{negative_prompt_text}\n{generation_params_text}".strip()


def store_processing_override_settings(p: StableDiffusionProcessing):
    # Every registered option the request overrides, as it reads now. An option never saved to the settings file is
    # absent from opts.data and reads as its default; it must be stored too, or its override outlives the request.
    return {k: opts.data[k] if k in opts.data else opts.get_default(k) for k in p.override_settings.keys() if k in opts.data_labels}


def _override_callbacks(changed_keys, *, reload_checkpoint, reload_vae):
    """The calls that make the loaded model match changed options, each once: the checkpoint and VAE reloads, then
    the onchange callback of every other changed option (e.g. cross_attention_optimization re-hijacks the model,
    fp8_storage and the mxfp8/nvfp4 options reload the weights). The options are set without their callbacks
    (opts.set(run_callbacks=False)) so that several options sharing a callback run it once."""
    callbacks = []
    if reload_checkpoint:
        callbacks.append(sd_models.reload_model_weights)
    if reload_vae:
        callbacks.append(sd_vae.reload_vae_weights)
    for k in changed_keys:
        if k in ('sd_model_checkpoint', 'sd_vae'):
            continue
        onchange = opts.data_labels[k].onchange
        if onchange is not None and onchange not in callbacks:
            callbacks.append(onchange)
    return callbacks


def apply_processing_override_settings(p: StableDiffusionProcessing):
    """Sets p.override_settings and applies them to the loaded model (see _override_callbacks). They are applied
    whole or not at all: if setting an option or applying it fails, every option the request set is restored
    (restore_processing_override_settings) and the failure propagates, so a checkpoint that fails to load is not
    left configured for every later request."""
    # if no checkpoint override or the override checkpoint can't be found, remove override entry and load opts checkpoint
    # and if after running refiner, the refiner model is not unloaded - webui swaps back to main model here, if model over is present it will be reloaded afterwards
    if sd_models.checkpoint_aliases.get(p.override_settings.get('sd_model_checkpoint')) is None:
        p.override_settings.pop('sd_model_checkpoint', None)
        sd_models.reload_model_weights()

    previous = store_processing_override_settings(p)
    try:
        changed = [k for k, v in p.override_settings.items() if opts.set(k, v, is_api=True, run_callbacks=False)]
        for callback in _override_callbacks(changed, reload_checkpoint='sd_model_checkpoint' in p.override_settings, reload_vae='sd_vae' in p.override_settings):
            callback()
    except BaseException as apply_failure:
        try:
            restore_processing_override_settings(previous)
        except BaseException as restore_failure:
            apply_failure.add_note(f"Restoring settings after this failure also failed: {type(restore_failure).__name__}: {restore_failure}")
        raise


def restore_processing_override_settings(stored_opts):
    """Sets every stored option back first, then applies the changed ones (_override_callbacks; the VAE is reloaded
    whenever sd_vae is stored). A failing reload or callback therefore cannot leave a later option at the request's
    value; the first failure is raised once every callback has run. The checkpoint is not reloaded here: the next
    generation's apply_processing_override_settings loads the configured one."""
    changed, failures = [], []
    for k, v in stored_opts.items():
        if opts.data.get(k, opts.get_default(k)) == v:
            continue
        try:
            setattr(opts, k, v)
        except Exception as e:
            failures.append(e)
        else:
            changed.append(k)

    for callback in _override_callbacks(changed, reload_checkpoint=False, reload_vae='sd_vae' in stored_opts):
        try:
            callback()
        except Exception as e:
            failures.append(e)

    if failures:
        raise RuntimeError(f"restoring settings {list(stored_opts)} failed: {'; '.join(f'{type(e).__name__}: {e}' for e in failures)}") from failures[0]


def _failed_batch_images(p):
    """The `images` a script's postprocess_batch gets when its batch failed: an empty batch of the shape the
    decoded batch would have had."""
    return torch.empty((0, 3, p.height, p.width), dtype=torch.float32)


def process_images_for_tiles(p: StableDiffusionProcessing) -> Processed | None:
    """Return one completed sample per input tile, or None when the batch was interrupted or skipped."""
    expected = len(p.init_images)
    previous = p._tile_samples_only
    p._tile_samples_only = True
    try:
        result = process_images(p)
    finally:
        p._tile_samples_only = previous
    if state.interrupted or state.stopping_generation or state.skipped or p._skipped_a_batch:
        return None
    if len(result.images) != expected:
        raise RuntimeError(f"tile batch returned {len(result.images)} samples for {expected} input tiles")
    return result


def process_images(p: StableDiffusionProcessing) -> Processed:
    p._active_extra_network_data = None
    p._generation_last_snapshot = None
    p._skipped_a_batch = False
    stored_opts = None
    failure = None  # the exception process_images is raising, once there is one
    script_runner = p.scripts
    previous_script_lifecycle = script_runner.begin_generation(p) if script_runner is not None else None

    try:
        if script_runner is not None:
            script_runner.before_process(p)

        # before_process may add override settings (e.g. the extra options section), so snapshot after it.
        stored_opts = store_processing_override_settings(p)
        apply_processing_override_settings(p)

        sd_models.apply_token_merging(p.sd_model, p.get_token_merging_ratio())

        # backwards compatibility, fix sampler and scheduler if invalid
        sd_samplers.fix_p_invalid_sampler_and_scheduler(p)

        with profiling.Profiler():
            res = process_images_inner(p)

    except BaseException as e:
        failure = e
        # Scripts remove their per-request hooks (UNet/VAE patches, sampler wrappers, CFG callbacks) in
        # postprocess_batch/postprocess, which a failed generation never reached; left installed they would
        # change the next request. Runs before extra networks and override settings are restored, as on success.
        if script_runner is not None:
            script_runner.cleanup_failed_generation(p, e, lambda: _failed_batch_images(p), lambda: Processed(p, []))
        raise

    finally:
        # The script lifecycle ends whatever the cleanup does. A restore failure is raised when nothing else is;
        # otherwise it is reported and attached to the propagating exception as a note, never replacing it.
        try:
            try:
                active_extra_network_data = p._active_extra_network_data
                if active_extra_network_data is not None:
                    extra_networks.deactivate(p, active_extra_network_data)
            except BaseException as deactivation_failure:
                if failure is None:
                    failure = deactivation_failure
                    raise
                errors.display(deactivation_failure, "deactivating extra networks after a failed generation")
                failure.add_note(f"deactivating extra networks after this failure also failed: {type(deactivation_failure).__name__}: {deactivation_failure}")
            finally:
                p._active_extra_network_data = None
                try:
                    sd_models.apply_token_merging(p.sd_model, 0)
                except Exception as reset_failure:
                    if failure is None:
                        failure = reset_failure
                        raise
                    errors.display(reset_failure, "resetting token merging after a failed generation")
                    failure.add_note(f"resetting token merging after this failure also failed: {type(reset_failure).__name__}: {reset_failure}")
                finally:
                    try:
                        if p.override_settings_restore_afterwards and stored_opts is not None:
                            restore_processing_override_settings(stored_opts)
                    except Exception as restore_failure:
                        if failure is None:
                            raise
                        errors.display(restore_failure, "restoring override settings after a failed generation")
                        failure.add_note(f"restoring override settings after this failure also failed: {type(restore_failure).__name__}: {restore_failure}")
        finally:
            if script_runner is not None:
                script_runner.end_generation(p, previous_script_lifecycle)

    # A request whose cleanup failed (e.g. extra network deactivation) is not a completed generation.
    generation_last.persist_or_report(p, p._generation_last_snapshot)
    p._generation_last_snapshot = None
    return res


def process_images_inner(p: StableDiffusionProcessing) -> Processed:
    """this is the main loop that both txt2img and img2img use; it calls func_init once inside all the scopes and func_sample once per batch"""

    if isinstance(p.prompt, list):
        assert(len(p.prompt) > 0)
    else:
        assert p.prompt is not None

    seed = get_fixed_seed(p.seed)
    subseed = get_fixed_seed(p.subseed)

    if p.restore_faces is None:
        p.restore_faces = opts.face_restoration

    if p.tiling is None:
        p.tiling = opts.tiling

    if p.refiner_checkpoint not in (None, "", "None", "none"):
        p.refiner_checkpoint_info = sd_models.get_closet_checkpoint_match(p.refiner_checkpoint)
        if p.refiner_checkpoint_info is None:
            raise Exception(f'Could not find checkpoint with name {p.refiner_checkpoint}')

    if hasattr(shared.sd_model, 'fix_dimensions'):
        p.width, p.height = shared.sd_model.fix_dimensions(p.width, p.height)

    p.sd_model_name = shared.sd_model.sd_checkpoint_info.name_for_extra
    p.sd_model_hash = shared.sd_model.sd_model_hash
    p.sd_vae_name = sd_vae.get_loaded_vae_name()
    p.sd_vae_hash = sd_vae.get_loaded_vae_hash()

    modules.sd_hijack.model_hijack.apply_circular(p.tiling)
    modules.sd_hijack.model_hijack.clear_comments()

    p.fill_fields_from_opts()
    p.setup_prompts()

    if isinstance(seed, list):
        p.all_seeds = seed
    else:
        p.all_seeds = [int(seed) + (x if p.subseed_strength == 0 else 0) for x in range(len(p.all_prompts))]

    if isinstance(subseed, list):
        p.all_subseeds = subseed
    else:
        p.all_subseeds = [int(subseed) + x for x in range(len(p.all_prompts))]

    if os.path.exists(cmd_opts.embeddings_dir) and not p.do_not_reload_embeddings:
        model_hijack.embedding_db.load_textual_inversion_embeddings()

    if p.scripts is not None:
        p.scripts.process(p)

    infotexts = []
    output_images = []

    def append_output_image(output_image, text):
        infotexts.append(text)
        output_images.append(output_image)

    # Generation is pure inference; inference_mode avoids autograd view/version-counter overhead.
    with torch.inference_mode(), p.sd_model.ema_scope():
        with devices.autocast():
            if p.disable_extra_networks:
                extra_networks.activate(p, {})
            p.init(p.all_prompts, p.all_seeds, p.all_subseeds)

            # for OSX, loading the model during sampling changes the generated picture, so it is loaded here
            if shared.opts.live_previews_enable and opts.show_progress_type == "Approx NN":
                sd_vae_approx.model()

            sd_unet.apply_unet()

        if state.job_count == -1:
            state.job_count = p.n_iter

        for n in range(p.n_iter):
            p.iteration = n

            if state.skipped:
                # The skipped batch's images are its last latent, decoded: not a completed generation.
                p._skipped_a_batch = True
                state.skipped = False

            if state.interrupted or state.stopping_generation:
                break

            sd_models.reload_model_weights()  # model can be changed for example by refiner

            batch_start, batch_end = _batch_slice_range(n, p.batch_size)
            p.prompts = p.all_prompts[batch_start:batch_end]
            p.negative_prompts = p.all_negative_prompts[batch_start:batch_end]
            p.seeds = p.all_seeds[batch_start:batch_end]
            p.subseeds = p.all_subseeds[batch_start:batch_end]

            latent_channels = getattr(shared.sd_model, 'latent_channels', opt_C)
            p.rng = rng.ImageRNG((latent_channels, p.height // opt_f, p.width // opt_f), p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength, seed_resize_from_h=p.seed_resize_from_h, seed_resize_from_w=p.seed_resize_from_w)

            if p.scripts is not None:
                p.scripts.before_process_batch(p, batch_number=n, prompts=p.prompts, seeds=p.seeds, subseeds=p.subseeds)

            if len(p.prompts) == 0:
                break

            p.parse_extra_network_prompts()

            with devices.autocast():
                extra_networks.activate(p, p.extra_network_data)

            if p.scripts is not None:
                p.scripts.process_batch(p, batch_number=n, prompts=p.prompts, seeds=p.seeds, subseeds=p.subseeds)

            p.setup_conds()

            p.extra_generation_params.update(model_hijack.extra_generation_params)

            # params.txt should be saved after scripts.process_batch, since the
            # infotext could be modified by that callback
            # Example: a wildcard processed by process_batch sets an extra model
            # strength, which is saved as "Model Strength: 1.0" in the infotext
            if n == 0 and not cmd_opts.no_prompt_history:
                with open(os.path.join(paths.data_path, "params.txt"), "w", encoding="utf8") as file:
                    processed = Processed(p, [])
                    file.write(processed.infotext(p, 0))

            for comment in model_hijack.comments:
                p.comment(comment)

            if p.n_iter > 1:
                shared.state.job = f"Batch {n+1} out of {p.n_iter}"

            sd_models.apply_alpha_schedule_override(p.sd_model, p)

            openclaw_sample_diagnostics = openclaw_generation_diagnostics.before_sample(p, n)
            try:
                with devices.without_autocast() if devices.unet_needs_upcast else devices.autocast():
                    samples_ddim = p.sample(conditioning=p.c, unconditional_conditioning=p.uc, seeds=p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength, prompts=p.prompts)
            finally:
                openclaw_generation_diagnostics.after_sample(p, openclaw_sample_diagnostics, n)

            if p.scripts is not None:
                ps = scripts.PostSampleArgs(samples_ddim)
                p.scripts.post_sample(p, ps)
                samples_ddim = ps.samples

            x_samples_ddim = prepare_decoded_batch(p, samples_ddim)
            del samples_ddim

            if lowvram.is_enabled(shared.sd_model):
                lowvram.send_everything_to_cpu()
                devices.torch_gc()

            state.nextjob()

            if p.scripts is not None:
                p.scripts.postprocess_batch(p, x_samples_ddim, batch_number=n)

                batch_start, batch_end = _batch_slice_range(n, p.batch_size)
                p.prompts = p.all_prompts[batch_start:batch_end]
                p.negative_prompts = p.all_negative_prompts[batch_start:batch_end]

                batch_params = scripts.PostprocessBatchListArgs(list(x_samples_ddim))
                p.scripts.postprocess_batch_list(p, batch_params, batch_number=n)
                x_samples_ddim = batch_params.images

            def infotext(index=0, use_main_prompt=False):
                return create_infotext(p, p.prompts, p.seeds, p.subseeds, use_main_prompt=use_main_prompt, index=index, all_negative_prompts=p.negative_prompts)

            save_samples = p.save_samples()

            x_samples_uint8 = samples_to_uint8_images(x_samples_ddim)

            for i, x_sample in enumerate(x_samples_uint8):
                p.batch_index = i

                if p.restore_faces:
                    if save_samples and opts.save_images_before_face_restoration:
                        images.save_image(Image.fromarray(x_sample), p.outpath_samples, "", p.seeds[i], p.prompts[i], opts.samples_format, info=infotext(i), p=p, suffix="-before-face-restoration")

                    x_sample = modules.face_restoration.restore_faces(x_sample)

                image = Image.fromarray(x_sample)

                if p.scripts is not None:
                    pp = scripts.PostprocessImageArgs(image)
                    p.scripts.postprocess_image(p, pp)
                    image = pp.image

                mask_for_overlay = getattr(p, "mask_for_overlay", None)

                if not shared.opts.overlay_inpaint:
                    overlay_image = None
                elif getattr(p, "overlay_images", None) is not None and i < len(p.overlay_images):
                    overlay_image = p.overlay_images[i]
                else:
                    overlay_image = None

                if p.scripts is not None:
                    ppmo = scripts.PostProcessMaskOverlayArgs(i, mask_for_overlay, overlay_image)
                    p.scripts.postprocess_maskoverlay(p, ppmo)
                    mask_for_overlay, overlay_image = ppmo.mask_for_overlay, ppmo.overlay_image

                if p.color_corrections is not None and i < len(p.color_corrections):
                    if save_samples and opts.save_images_before_color_correction:
                        image_without_cc, _ = apply_overlay(image, p.paste_to, overlay_image)
                        images.save_image(image_without_cc, p.outpath_samples, "", p.seeds[i], p.prompts[i], opts.samples_format, info=infotext(i), p=p, suffix="-before-color-correction")
                    image = apply_color_correction(p.color_corrections[i], image)

                # If the intention is to show the output from the model
                # that is being composited over the original image,
                # we need to keep the original image around
                # and use it in the composite step.
                image, original_denoised_image = apply_overlay(image, p.paste_to, overlay_image)

                if p.scripts is not None:
                    pp = scripts.PostprocessImageArgs(image)
                    p.scripts.postprocess_image_after_composite(p, pp)
                    image = pp.image

                text = infotext(i)

                if save_samples:
                    images.save_image(image, p.outpath_samples, "", p.seeds[i], p.prompts[i], opts.samples_format, info=text, p=p)

                append_output_image(image, text)
                if opts.enable_pnginfo:
                    image.info["parameters"] = text

                if mask_for_overlay is not None and not p._tile_samples_only:
                    if opts.return_mask or opts.save_mask:
                        image_mask = mask_for_overlay.convert('RGB')
                        if save_samples and opts.save_mask:
                            images.save_image(image_mask, p.outpath_samples, "", p.seeds[i], p.prompts[i], opts.samples_format, info=text, p=p, suffix="-mask")
                        if opts.return_mask:
                            append_output_image(image_mask, text)

                    if opts.return_mask_composite or opts.save_mask_composite:
                        image_mask_composite = Image.composite(original_denoised_image.convert('RGBA').convert('RGBa'), Image.new('RGBa', image.size), images.resize_image(2, mask_for_overlay, image.width, image.height).convert('L')).convert('RGBA')
                        if save_samples and opts.save_mask_composite:
                            images.save_image(image_mask_composite, p.outpath_samples, "", p.seeds[i], p.prompts[i], opts.samples_format, info=text, p=p, suffix="-mask-composite")
                        if opts.return_mask_composite:
                            append_output_image(image_mask_composite, text)

            del x_samples_ddim

        if not infotexts:
            infotexts.append(Processed(p, []).infotext(p, 0))

        p.color_corrections = None

        index_of_first_image = 0
        unwanted_grid_because_of_img_count = len(output_images) < 2 and opts.grid_only_if_multiple
        if (opts.return_grid or opts.grid_save) and not p.do_not_save_grid and not unwanted_grid_because_of_img_count:
            grid = images.image_grid(output_images, p.batch_size)

            if opts.return_grid:
                text = infotext(use_main_prompt=True)
                infotexts.insert(0, text)
                if opts.enable_pnginfo:
                    grid.info["parameters"] = text
                output_images.insert(0, grid)
                index_of_first_image = 1
            if opts.grid_save:
                images.save_image(grid, p.outpath_grids, "grid", p.all_seeds[0], p.all_prompts[0], opts.grid_format, info=infotext(use_main_prompt=True), short_filename=not opts.grid_extended_filename, p=p, grid=True)

    res = Processed(
        p,
        images_list=output_images,
        seed=p.all_seeds[0],
        info=infotexts[0],
        subseed=p.all_subseeds[0],
        index_of_first_image=index_of_first_image,
        infotexts=infotexts,
    )

    if p.scripts is not None:
        sample_count = len(output_images)
        p.scripts.postprocess(p, res)
        if p._tile_samples_only:
            # Whole-request hooks can append diagnostic images after the generated samples.
            del res.images[sample_count:]
            del res.infotexts[sample_count:]

    # This is the common successful-completion path for UI and API generations. The snapshot is built here, while the
    # request's override settings and model are live; process_images persists it once the request's cleanup succeeded.
    # The snapshot helper ignores interrupted/cancelled and empty results, so those cannot replace the last completed
    # generation.
    p._generation_last_snapshot = generation_last.snapshot_or_report(p, res)

    return res


def old_hires_fix_first_pass_dimensions(width, height):
    """old algorithm for auto-calculating first pass size"""

    desired_pixel_count = 512 * 512
    actual_pixel_count = width * height
    scale = math.sqrt(desired_pixel_count / actual_pixel_count)
    width = math.ceil(scale * width / 64) * 64
    height = math.ceil(scale * height / 64) * 64

    return width, height


@dataclass(repr=False)
class StableDiffusionProcessingTxt2Img(StableDiffusionProcessing):
    enable_hr: bool = False
    denoising_strength: float = 0.75
    firstphase_width: int = 0
    firstphase_height: int = 0
    hr_scale: float = 2.0
    hr_upscaler: str = None
    hr_second_pass_steps: int = 0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    hr_checkpoint_name: str = None
    hr_sampler_name: str = None
    hr_scheduler: str = None
    hr_prompt: str = ''
    hr_negative_prompt: str = ''
    force_task_id: str = None

    cached_hr_uc = [None, None]
    cached_hr_c = [None, None]

    hr_checkpoint_info: dict = field(default=None, init=False)
    hr_upscale_to_x: int = field(default=0, init=False)
    hr_upscale_to_y: int = field(default=0, init=False)
    truncate_x: int = field(default=0, init=False)
    truncate_y: int = field(default=0, init=False)
    applied_old_hires_behavior_to: tuple = field(default=None, init=False)
    latent_scale_mode: dict = field(default=None, init=False)
    hr_c: tuple | None = field(default=None, init=False)
    hr_uc: tuple | None = field(default=None, init=False)
    all_hr_prompts: list = field(default=None, init=False)
    all_hr_negative_prompts: list = field(default=None, init=False)
    hr_prompts: list = field(default=None, init=False)
    hr_negative_prompts: list = field(default=None, init=False)
    hr_extra_network_data: list = field(default=None, init=False)

    def __post_init__(self):
        super().__post_init__()

        if self.firstphase_width != 0 or self.firstphase_height != 0:
            self.hr_upscale_to_x = self.width
            self.hr_upscale_to_y = self.height
            self.width = self.firstphase_width
            self.height = self.firstphase_height

        self.cached_hr_uc = StableDiffusionProcessingTxt2Img.cached_hr_uc
        self.cached_hr_c = StableDiffusionProcessingTxt2Img.cached_hr_c

    def calculate_target_resolution(self):
        if opts.use_old_hires_fix_width_height and self.applied_old_hires_behavior_to != (self.width, self.height):
            self.hr_resize_x = self.width
            self.hr_resize_y = self.height
            self.hr_upscale_to_x = self.width
            self.hr_upscale_to_y = self.height

            self.width, self.height = old_hires_fix_first_pass_dimensions(self.width, self.height)
            self.applied_old_hires_behavior_to = (self.width, self.height)

        if self.hr_resize_x == 0 and self.hr_resize_y == 0:
            self.extra_generation_params["Hires upscale"] = self.hr_scale
            # floor, not int(): a decimal scale is not an exact binary fraction and an integer product can come out a
            # few ulp low (1600 * 1.15 == 1839.9999999999998), which would shrink the hires latent by a row/column.
            self.hr_upscale_to_x = math.floor(self.width * self.hr_scale + 1e-9)
            self.hr_upscale_to_y = math.floor(self.height * self.hr_scale + 1e-9)
        else:
            self.extra_generation_params["Hires resize"] = f"{self.hr_resize_x}x{self.hr_resize_y}"

            if self.hr_resize_y == 0:
                self.hr_upscale_to_x = self.hr_resize_x
                self.hr_upscale_to_y = self.hr_resize_x * self.height // self.width
            elif self.hr_resize_x == 0:
                self.hr_upscale_to_x = self.hr_resize_y * self.width // self.height
                self.hr_upscale_to_y = self.hr_resize_y
            else:
                target_w = self.hr_resize_x
                target_h = self.hr_resize_y
                src_ratio = self.width / self.height
                dst_ratio = self.hr_resize_x / self.hr_resize_y

                if src_ratio < dst_ratio:
                    self.hr_upscale_to_x = self.hr_resize_x
                    self.hr_upscale_to_y = self.hr_resize_x * self.height // self.width
                else:
                    self.hr_upscale_to_x = self.hr_resize_y * self.width // self.height
                    self.hr_upscale_to_y = self.hr_resize_y

                self.truncate_x = (self.hr_upscale_to_x - target_w) // opt_f
                self.truncate_y = (self.hr_upscale_to_y - target_h) // opt_f

    def init(self, all_prompts, all_seeds, all_subseeds):
        if self.enable_hr:
            self.extra_generation_params["Denoising strength"] = self.denoising_strength

            if self.hr_checkpoint_name and self.hr_checkpoint_name != 'Use same checkpoint':
                self.hr_checkpoint_info = sd_models.get_closet_checkpoint_match(self.hr_checkpoint_name)

                if self.hr_checkpoint_info is None:
                    raise Exception(f'Could not find checkpoint with name {self.hr_checkpoint_name}')

                if shared.sd_model.sd_checkpoint_info == self.hr_checkpoint_info:
                    self.hr_checkpoint_info = None
                else:
                    self.extra_generation_params["Hires checkpoint"] = self.hr_checkpoint_info.short_title

            if self.hr_sampler_name is not None and self.hr_sampler_name != self.sampler_name:
                self.extra_generation_params["Hires sampler"] = self.hr_sampler_name

            def get_hr_prompt(p, index, prompt_text, **kwargs):
                hr_prompt = p.all_hr_prompts[index]
                return hr_prompt if hr_prompt != prompt_text else None

            def get_hr_negative_prompt(p, index, negative_prompt, **kwargs):
                hr_negative_prompt = p.all_hr_negative_prompts[index]
                return hr_negative_prompt if hr_negative_prompt != negative_prompt else None

            self.extra_generation_params["Hires prompt"] = get_hr_prompt
            self.extra_generation_params["Hires negative prompt"] = get_hr_negative_prompt

            self.extra_generation_params["Hires schedule type"] = None  # to be set in sd_samplers_kdiffusion.py

            if self.hr_scheduler is None:
                self.hr_scheduler = self.scheduler

            self.latent_scale_mode = shared.latent_upscale_modes.get(self.hr_upscaler, None) if self.hr_upscaler is not None else shared.latent_upscale_modes.get(shared.latent_upscale_default_mode, "nearest")
            if self.enable_hr and self.latent_scale_mode is None:
                if not any(x.name == self.hr_upscaler for x in shared.sd_upscalers):
                    raise Exception(f"could not find upscaler named {self.hr_upscaler}")

            self.calculate_target_resolution()

            if not state.processing_has_refined_job_count:
                if state.job_count == -1:
                    state.job_count = self.n_iter
                if getattr(self, 'txt2img_upscale', False):
                    total_steps = (self.hr_second_pass_steps or self.steps) * state.job_count
                else:
                    total_steps = (self.steps + (self.hr_second_pass_steps or self.steps)) * state.job_count
                shared.total_tqdm.updateTotal(total_steps)
                state.job_count = state.job_count * 2
                state.processing_has_refined_job_count = True

            if self.hr_second_pass_steps:
                self.extra_generation_params["Hires steps"] = self.hr_second_pass_steps

            if self.hr_upscaler is not None:
                self.extra_generation_params["Hires upscaler"] = self.hr_upscaler

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        self.sampler = sd_samplers.create_sampler(self.sampler_name, self.sd_model)

        if self.firstpass_image is not None and self.enable_hr:
            # here we don't need to generate image, we just take self.firstpass_image and prepare it for hires fix

            if self.latent_scale_mode is None:
                image = _image_to_chw_float32_array(self.firstpass_image, scale_to_signed=True)

                samples = None
                decoded_samples = torch.asarray(np.expand_dims(image, 0))

            else:
                image = _image_to_chw_float32_array(self.firstpass_image)
                image = torch.from_numpy(np.expand_dims(image, axis=0)).to(shared.device)  # float32: see images_tensor_to_samples

                self.add_vae_encoder_generation_param()

                samples = images_tensor_to_samples(image, approximation_indexes.get(opts.sd_vae_encode_method), self.sd_model)
                decoded_samples = None

        else:
            # here we generate an image normally

            x = self.rng.next()
            if self.scripts is not None:
                self.scripts.process_before_every_sampling(
                    p=self,
                    x=x,
                    noise=x,
                    c=conditioning,
                    uc=unconditional_conditioning
                )

            samples = self.sampler.sample(self, x, conditioning, unconditional_conditioning, image_conditioning=self.txt2img_image_conditioning(x))
            del x

            if not self.enable_hr:
                return samples

            if self.latent_scale_mode is None:
                decoded_samples = torch.stack(decode_latent_batch(self.sd_model, samples)).to(dtype=torch.float32)
            else:
                decoded_samples = None

        with sd_models.SkipWritingToConfig():
            sd_models.reload_model_weights(info=self.hr_checkpoint_info)

        return self.sample_hr_pass(samples, decoded_samples, seeds, subseeds, subseed_strength, prompts)

    def sample_hr_pass(self, samples, decoded_samples, seeds, subseeds, subseed_strength, prompts):
        if shared.state.interrupted:
            return samples

        self.is_hr_pass = True
        target_width = self.hr_upscale_to_x
        target_height = self.hr_upscale_to_y

        def save_intermediate(image, index):
            """saves image before applying hires fix, if enabled in options; takes as an argument either an image or batch with latent space images"""

            if not self.save_samples() or not opts.save_images_before_highres_fix:
                return

            if not isinstance(image, Image.Image):
                image = sd_samplers.sample_to_image(image, index, approximation=0)

            info = create_infotext(self, self.all_prompts, self.all_seeds, self.all_subseeds, [], iteration=self.iteration, position_in_batch=index)
            images.save_image(image, self.outpath_samples, "", seeds[index], prompts[index], opts.samples_format, info=info, p=self, suffix="-before-highres-fix")

        img2img_sampler_name = self.hr_sampler_name or self.sampler_name

        self.sampler = sd_samplers.create_sampler(img2img_sampler_name, self.sd_model)

        if self.latent_scale_mode is not None:
            for i in range(samples.shape[0]):
                save_intermediate(samples, i)

            samples = torch.nn.functional.interpolate(samples, size=(target_height // opt_f, target_width // opt_f), mode=self.latent_scale_mode["mode"], antialias=self.latent_scale_mode["antialias"])

            # Avoid making the inpainting conditioning unless necessary as
            # this does need some extra compute to decode / encode the image again.
            if getattr(self, "inpainting_mask_weight", shared.opts.inpainting_mask_weight) < 1.0:
                # Models whose conditioning ignores the image (plain SDXL) get the same dummy without the full-size decode.
                source_image = decode_first_stage(self.sd_model, samples) if self.img2img_image_conditioning_reads_source() else None
                image_conditioning = self.img2img_image_conditioning(source_image, samples)
            else:
                # Sized from the upscaled latent: the default width/height are the first-pass dimensions.
                image_conditioning = self.txt2img_image_conditioning(samples, samples.shape[3] * opt_f, samples.shape[2] * opt_f)
        else:
            lowres_samples = torch.clamp((decoded_samples + 1.0) / 2.0, min=0.0, max=1.0)

            batch_images = []
            for i, x_sample in enumerate(samples_to_uint8_images(lowres_samples)):
                image = Image.fromarray(x_sample)

                save_intermediate(image, i)

                image = images.resize_image(0, image, target_width, target_height, upscaler_name=self.hr_upscaler)
                batch_images.append(_image_to_chw_float32_array(image))

            decoded_samples = torch.from_numpy(np.array(batch_images)).to(shared.device)  # float32: see images_tensor_to_samples

            self.add_vae_encoder_generation_param()
            samples = images_tensor_to_samples(decoded_samples, approximation_indexes.get(opts.sd_vae_encode_method))

            # Image conditioning reads [-1, 1] sources, as on the latent path (decode_first_stage) and in img2img.
            source_image = (decoded_samples * 2 - 1).to(devices.dtype_vae) if self.img2img_image_conditioning_reads_source() else None
            image_conditioning = self.img2img_image_conditioning(source_image, samples)

        shared.state.nextjob()

        crop = (..., slice(self.truncate_y//2, samples.shape[2]-(self.truncate_y+1)//2), slice(self.truncate_x//2, samples.shape[3]-(self.truncate_x+1)//2))
        if torch.is_tensor(image_conditioning) and image_conditioning.ndim == 4 and image_conditioning.shape[-2:] == samples.shape[-2:]:
            # Spatial (inpainting-model) conditioning must cover the same latent region as the cropped samples.
            image_conditioning = image_conditioning[crop]
        samples = samples[crop]

        self.rng = rng.ImageRNG(samples.shape[1:], self.seeds, subseeds=self.subseeds, subseed_strength=self.subseed_strength, seed_resize_from_h=self.seed_resize_from_h, seed_resize_from_w=self.seed_resize_from_w)
        noise = self.rng.next()

        with devices.autocast():
            extra_networks.activate(self, self.hr_extra_network_data, for_hires=True)

        with devices.autocast():
            self.calculate_hr_conds()

        sd_models.apply_token_merging(self.sd_model, self.get_token_merging_ratio(for_hr=True))

        if self.scripts is not None:
            self.scripts.before_hr(self)
            self.scripts.process_before_every_sampling(
                p=self,
                x=samples,
                noise=noise,
                c=self.hr_c,
                uc=self.hr_uc,
            )

        samples = self.sampler.sample_img2img(self, samples, noise, self.hr_c, self.hr_uc, steps=self.hr_second_pass_steps or self.steps, image_conditioning=image_conditioning)

        sd_models.apply_token_merging(self.sd_model, self.get_token_merging_ratio())

        self.sampler = None

        decoded_samples = decode_latent_batch(self.sd_model, samples)

        self.is_hr_pass = False
        return decoded_samples

    def close(self):
        super().close()
        self.hr_c = None
        self.hr_uc = None
        if not opts.persistent_cond_cache:
            StableDiffusionProcessingTxt2Img.cached_hr_uc = [None, None]
            StableDiffusionProcessingTxt2Img.cached_hr_c = [None, None]
            self._publish_cond_cache_occupancy()

    def setup_prompts(self):
        super().setup_prompts()

        if not self.enable_hr:
            return

        if self.hr_prompt == '':
            self.hr_prompt = self.prompt

        if self.hr_negative_prompt == '':
            self.hr_negative_prompt = self.negative_prompt

        if isinstance(self.hr_prompt, list):
            self.all_hr_prompts = self.hr_prompt
        else:
            self.all_hr_prompts = self.batch_size * self.n_iter * [self.hr_prompt]

        if isinstance(self.hr_negative_prompt, list):
            self.all_hr_negative_prompts = self.hr_negative_prompt
        else:
            self.all_hr_negative_prompts = self.batch_size * self.n_iter * [self.hr_negative_prompt]

        self.all_hr_prompts = [shared.prompt_styles.apply_styles_to_prompt(x, self.styles) for x in self.all_hr_prompts]
        self.all_hr_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(x, self.styles) for x in self.all_hr_negative_prompts]

    def calculate_hr_conds(self):
        if self.hr_c is not None:
            return

        hr_prompts = prompt_parser.SdConditioning(self.hr_prompts, width=self.hr_upscale_to_x, height=self.hr_upscale_to_y)
        hr_negative_prompts = prompt_parser.SdConditioning(self.hr_negative_prompts, width=self.hr_upscale_to_x, height=self.hr_upscale_to_y, is_negative_prompt=True)

        sampler_config = sd_samplers.find_sampler_config(self.hr_sampler_name or self.sampler_name)
        steps = self.hr_second_pass_steps or self.steps
        total_steps = sampler_config.total_steps(steps) if sampler_config else steps

        self.hr_uc = self.get_conds_with_caching("hr_uc", prompt_parser.get_learned_conditioning, hr_negative_prompts, self.firstpass_steps, self.cached_hr_uc, self.hr_extra_network_data, total_steps)
        self.hr_c = self.get_conds_with_caching("hr_c", prompt_parser.get_multicond_learned_conditioning, hr_prompts, self.firstpass_steps, self.cached_hr_c, self.hr_extra_network_data, total_steps)

    def setup_conds(self):
        if self.is_hr_pass:
            # if we are in hr pass right now, the call is being made from the refiner, and we don't need to setup firstpass cons or switch model
            self.hr_c = None
            self.calculate_hr_conds()
            return

        super().setup_conds()

        self.hr_uc = None
        self.hr_c = None

        if self.enable_hr and self.hr_checkpoint_info is None and (
            shared.opts.hires_fix_use_firstpass_conds
            # In low-VRAM mode, compute before the conditioner is unloaded.
            or lowvram.is_enabled(shared.sd_model) and shared.sd_model.sd_checkpoint_info == sd_models.select_checkpoint()
        ):
            if not self.disable_extra_networks:
                with devices.autocast():
                    extra_networks.activate(self, self.hr_extra_network_data, for_hires=True)

            self.calculate_hr_conds()

            if not self.disable_extra_networks:
                with devices.autocast():
                    extra_networks.activate(self, self.extra_network_data)

    def get_conds(self):
        if self.is_hr_pass:
            return self.hr_c, self.hr_uc

        return super().get_conds()

    def parse_extra_network_prompts(self):
        res = super().parse_extra_network_prompts()

        if self.enable_hr:
            self.hr_prompts = self.all_hr_prompts[self.iteration * self.batch_size:(self.iteration + 1) * self.batch_size]
            self.hr_negative_prompts = self.all_hr_negative_prompts[self.iteration * self.batch_size:(self.iteration + 1) * self.batch_size]

            self.hr_prompts, self.hr_extra_network_data = extra_networks.parse_prompts(self.hr_prompts)

        return res


@dataclass(repr=False)
class StableDiffusionProcessingImg2Img(StableDiffusionProcessing):
    init_images: list = None
    resize_mode: int = 0
    denoising_strength: float = 0.75
    image_cfg_scale: float = None
    mask: Any = None
    mask_blur_x: int = 4
    mask_blur_y: int = 4
    mask_blur: int = None
    mask_round: bool = True
    inpainting_fill: int = 0
    inpaint_full_res: bool = True
    inpaint_full_res_padding: int = 0
    inpainting_mask_invert: int = 0
    initial_noise_multiplier: float = None
    latent_mask: Image = None
    force_task_id: str = None

    image_mask: Any = field(default=None, init=False)

    nmask: torch.Tensor = field(default=None, init=False)
    image_conditioning: torch.Tensor = field(default=None, init=False)
    init_img_hash: str = field(default=None, init=False)
    mask_for_overlay: Image = field(default=None, init=False)
    init_latent: torch.Tensor = field(default=None, init=False)
    # "latent noise" fill: (unfilled init latent, seeds of the noise filled into init_latent); sample() refills per batch.
    latent_noise_fill: tuple = field(default=None, init=False)
    _generated_inpaint_state: dict = field(default=None, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()

        self.image_mask = self.mask
        self.mask = None
        self.initial_noise_multiplier = opts.initial_noise_multiplier if self.initial_noise_multiplier is None else self.initial_noise_multiplier

    @property
    def mask_blur(self):
        if self.mask_blur_x == self.mask_blur_y:
            return self.mask_blur_x
        return None

    @mask_blur.setter
    def mask_blur(self, value):
        if isinstance(value, int):
            self.mask_blur_x = value
            self.mask_blur_y = value

    @classmethod
    def clear_img2img_init_cache(cls):
        with StableDiffusionProcessing.cached_img2img_init_lock:
            StableDiffusionProcessing.cached_img2img_init = [None, None]
            _reset_cache_stats(
                StableDiffusionProcessing.cached_img2img_init_stats,
                last_hit=False,
                cached=False,
                bypass_reason=None,
            )

    @classmethod
    def img2img_init_cache_status(cls):
        with StableDiffusionProcessing.cached_img2img_init_lock:
            stats = dict(StableDiffusionProcessing.cached_img2img_init_stats)
            stats["cached"] = StableDiffusionProcessing.cached_img2img_init[0] is not None
            return stats

    def _snapshot_img2img_init_cache_stats(self, *, last_hit, cached=None, bypass_reason=None):
        stats = StableDiffusionProcessing.cached_img2img_init_stats
        stats["last_hit"] = last_hit
        stats["cached"] = StableDiffusionProcessing.cached_img2img_init[0] is not None if cached is None else cached
        stats["bypass_reason"] = bypass_reason
        self.openclaw_img2img_init_cache_stats = dict(stats)

    def _record_img2img_init_cache_bypass(self, reason):
        with StableDiffusionProcessing.cached_img2img_init_lock:
            self._snapshot_img2img_init_cache_stats(last_hit=False, bypass_reason=reason)

    def _record_img2img_init_cache_hit(self):
        with StableDiffusionProcessing.cached_img2img_init_lock:
            stats = StableDiffusionProcessing.cached_img2img_init_stats
            _record_cache_stats_hit(stats)
            self._snapshot_img2img_init_cache_stats(last_hit=True, cached=True)

    def _record_img2img_init_cache_miss(self, started_at):
        with StableDiffusionProcessing.cached_img2img_init_lock:
            stats = StableDiffusionProcessing.cached_img2img_init_stats
            _record_cache_stats_miss(stats, started_at)
            self._snapshot_img2img_init_cache_stats(last_hit=False, cached=True)

    def _img2img_init_cache_bypass_reason(self):
        if not opts.persistent_img2img_init_cache:
            return "disabled"
        if not self.init_images:
            return "no_init_images"
        # Masked content, mask blur/rounding/inversion and "only masked" crops act only through a mask, so the key
        # below holds none of them.
        if self.image_mask is not None or self.latent_mask is not None:
            return "masked_request"
        model = self.sd_model
        vae = model.first_stage_model
        # Hypertile draws tiles during encoder attention. Reusing a latent also skips the draws that later VAE
        # and UNet passes expect after this encode.
        if getattr(vae, "__webui_hypertile_enabled", False):
            return "hypertile_vae"
        # Tiled VAE (VAEHook) replaces encoder.forward per request (in process(), before init); the key cannot see
        # what that Python override computes.
        if openclaw_cuda_graphs.instance_overrides(vae, "encode") or openclaw_cuda_graphs.instance_overrides(vae.encoder, "forward"):
            return "vae_encoder_override"
        conditioning_key = self.sampler.conditioning_key
        # Full LDM and SD3 encodes sample a Gaussian posterior. TAESD supplies the init latent directly, but an
        # LDM inpaint condition still calls the full encoder; Depth2Img uses TAESD for that encode as well.
        ldm_kl = getattr(sys.modules.get("ldm.models.autoencoder"), "AutoencoderKL", ())
        ldm_encoder = isinstance(vae, ldm_kl)
        if opts.sd_vae_encode_method != "TAESD" and (ldm_encoder or getattr(model, "is_sd3", False)):
            return "stochastic_vae_encoder"
        if ldm_encoder and conditioning_key in {"hybrid", "concat"} and not isinstance(model, LatentDepth2ImageDiffusion):
            return "stochastic_vae_encoder"
        # UnCLIP's augmentation samples noise even at the configured noise level of zero.
        if conditioning_key == "crossattn-adm" and getattr(model, "noise_augmentor", None) is not None:
            return "stochastic_image_conditioning"
        return None

    def _img2img_init_cache_key(self, key_images, key_raw_images, repeat_init_latent, add_color_corrections):
        """key_images are the raw init images when key_raw_images, else the prepared (flattened/resized) ones."""
        reason = self._img2img_init_cache_bypass_reason()
        if reason is not None:
            self._record_img2img_init_cache_bypass(reason)
            return None

        checkpoint_info = getattr(self.sd_model, "sd_checkpoint_info", None)
        checkpoint_key = (
            getattr(checkpoint_info, "filename", None),
            getattr(checkpoint_info, "hash", None),
            getattr(checkpoint_info, "sha256", None),
        )

        effective_inpainting_mask_weight = getattr(self, "inpainting_mask_weight", opts.inpainting_mask_weight)

        taesd_source = None
        if opts.sd_vae_encode_method == "TAESD":
            taesd_source = sd_vae_taesd.encoder_source_identity(self.sd_model)
            if taesd_source[1] is None:
                self._record_img2img_init_cache_bypass("taesd_weights_unavailable")
                return None

        return (
            "raw" if key_raw_images else "prepared",
            # Every committed checkpoint or VAE load bumps these, so a file replaced in place and reloaded under the
            # same name misses (under --no-hashing the hashes below are None). The names stay: switching to an
            # already-loaded checkpoint (sd_checkpoints_limit > 1) bumps no epoch. One atomic snapshot is enough:
            # epochs only grow, so a bump while this request encodes leaves an entry no later key can match.
            openclaw_cache_epochs.epoch_subset(("checkpoint_object_epoch", "vae_object_epoch", "vae_bytes_epoch")),
            tuple(images.pixel_fingerprint(image) for image in key_images),
            checkpoint_key,
            self.sd_model_name,
            self.sd_model_hash,
            sd_vae.get_loaded_vae_name(),
            sd_vae.get_loaded_vae_hash(),
            type(self.sd_model).__module__,
            type(self.sd_model).__qualname__,
            getattr(self.sd_model, "cond_stage_key", None),
            getattr(self.sd_model, "is_sdxl_inpaint", False),
            getattr(self.sampler, "conditioning_key", None),
            self.width,
            self.height,
            # apply_circular(p.tiling) also switches the VAE encoder's convolutions to circular padding.
            bool(self.tiling),
            self.resize_mode,
            self.batch_size,
            bool(repeat_init_latent),
            bool(add_color_corrections),
            opts.sd_vae_encode_method,
            taesd_source,
            effective_inpainting_mask_weight,
            opts.img2img_background_color,
            str(devices.dtype),
            str(devices.dtype_vae),
            str(devices.dtype_inference),
            devices.force_fp16, devices.fp8,
            str(shared.device),
            # upcast_attn, the NHWC GroupNorm scope, the installed AttnBlock forward and the SDPA backend: none is in
            # the weights, and each changes what the encoder computes.
            openclaw_vae_decode_graphs.execution_identity(self.sd_model.first_stage_model),
        )

    def _restore_img2img_init_cache(self, cache_key, add_color_corrections):
        """add_color_corrections is part of cache_key: an entry stored with it holds the computed color corrections; an
        entry stored without it holds none and the caller's color_corrections (e.g. Loopback's) stay as they are."""
        if cache_key is None:
            return False

        with StableDiffusionProcessing.cached_img2img_init_lock:
            cache = StableDiffusionProcessing.cached_img2img_init
            if cache[0] != cache_key:
                return False

            payload = cache[1] or {}
            is_using_inpainting_conditioning = bool(payload.get("is_using_inpainting_conditioning", False))
            generation_params = _clone_cache_value(payload.get("extra_generation_params") or {})

            for attr in _IMG2IMG_INIT_CACHE_ATTRS:
                setattr(self, attr, _clone_cache_value(payload.get(attr)))
            if add_color_corrections:
                self.color_corrections = _clone_cache_value(payload["color_corrections"])

            self.is_using_inpainting_conditioning = is_using_inpainting_conditioning
            self.extra_generation_params.update(generation_params)
            self._record_img2img_init_cache_hit()
            return True

    def _store_img2img_init_cache(self, cache_key, started_at, extra_generation_params, add_color_corrections):
        if cache_key is None:
            return

        with StableDiffusionProcessing.cached_img2img_init_lock:
            StableDiffusionProcessing.cached_img2img_init = [cache_key, {
                attr: _clone_cache_value(getattr(self, attr, None)) for attr in _IMG2IMG_INIT_CACHE_ATTRS
            } | {
                "color_corrections": _clone_cache_value(self.color_corrections) if add_color_corrections else None,
                "is_using_inpainting_conditioning": self.is_using_inpainting_conditioning,
                "extra_generation_params": _clone_cache_value(extra_generation_params),
            }]
            self._record_img2img_init_cache_miss(started_at)

    def init(self, all_prompts, all_seeds, all_subseeds):
        self.extra_generation_params["Denoising strength"] = self.denoising_strength
        # Loopback reuses this processing object with its previous result as the next input.
        self.latent_noise_fill = None
        if self._generated_inpaint_state:
            for field_name, previous in self._generated_inpaint_state.items():
                if getattr(self, field_name) is previous:
                    setattr(self, field_name, None)
        self._generated_inpaint_state = {} if self.image_mask is not None else None

        self.image_cfg_scale: float = self.image_cfg_scale if shared.sd_model.cond_stage_key == "edit" else None

        self.sampler = sd_samplers.create_sampler(self.sampler_name, self.sd_model)
        crop_region = None

        image_mask = self.image_mask
        source_conditioning_mask = None

        if image_mask is not None:
            # image_mask is passed in as RGBA by the legacy UI layer to support alpha masks,
            # but we still want to support binary masks.
            image_mask = prepare_image_mask(
                image_mask, self.init_images[0].size, mask_round=self.mask_round, invert=self.inpainting_mask_invert,
                blur_x=self.mask_blur_x, blur_y=self.mask_blur_y)
            if self.inpainting_mask_invert:
                self.extra_generation_params["Mask mode"] = "Inpaint not masked"
            if self.mask_blur_x > 0 or self.mask_blur_y > 0:
                self.extra_generation_params["Mask blur"] = self.mask_blur

            if self.inpaint_full_res:
                self._generated_inpaint_state["mask_for_overlay"] = self.mask_for_overlay = image_mask
                mask = image_mask.convert('L')
                crop_region = masking.get_crop_region_v2(mask, self.inpaint_full_res_padding)
                if crop_region:
                    crop_region = masking.expand_crop_region(crop_region, self.width, self.height, mask.width, mask.height)
                    x1, y1, x2, y2 = crop_region
                    mask = mask.crop(crop_region)
                    image_mask = images.resize_image(2, mask, self.width, self.height)
                    self._generated_inpaint_state["paste_to"] = self.paste_to = (x1, y1, x2-x1, y2-y1)
                    self.extra_generation_params["Inpaint area"] = "Only masked"
                    self.extra_generation_params["Masked area padding"] = self.inpaint_full_res_padding
                else:
                    crop_region = None
                    image_mask = None
                    self.mask_for_overlay = None
                    self.inpaint_full_res = False
                    massage = 'Unable to perform "Inpaint Only mask" because mask is blank, switch to img2img mode.'
                    model_hijack.comments.append(massage)
                    logging.info(massage)
            else:
                # The inpainting VAE sees source-sized pixels in latent resize mode.
                if self.resize_mode == 3:
                    source_conditioning_mask = image_mask
                # resize_mode 3 stretches the init latent to the target size (bilinear), so the mask stretches too.
                image_mask = images.resize_image(0 if self.resize_mode == 3 else self.resize_mode, image_mask, self.width, self.height)
                np_mask = np.asarray(image_mask, dtype=np.float32)
                np_mask = np.clip(np_mask * 2, 0, 255).astype(np.uint8)
                self._generated_inpaint_state["mask_for_overlay"] = self.mask_for_overlay = Image.fromarray(np_mask)

            self._generated_inpaint_state["overlay_images"] = self.overlay_images = []

        latent_mask = self.latent_mask if self.latent_mask is not None else image_mask

        add_color_corrections = opts.img2img_color_correction and self.color_corrections is None

        # Without a mask, and when resize_image cannot run an upscaler, the prepared image is a
        # pure function of the raw init image and fields already in the init cache key, so the
        # cache is checked before flatten/resize. Upscaler resizes depend on upscaler settings
        # the key does not cover; those requests key on the prepared image instead.
        key_raw_images = image_mask is None and (self.resize_mode == 3 or opts.upscaler_for_img2img in (None, "None"))

        def prepare_init_image(img):
            image = images.flatten(img, opts.img2img_background_color)

            if crop_region is None and self.resize_mode != 3:
                image = images.resize_image(self.resize_mode, image, self.width, self.height)

            if image_mask is not None:
                # The overlay is composited onto the output: with resize_mode 3 the image stays at its own size for the
                # VAE (its latent is stretched), so the overlay takes the image stretched to the output size.
                overlay_image = image
                if crop_region is None and self.resize_mode == 3 and image.size != (self.width, self.height):
                    overlay_image = image.resize((self.width, self.height), resample=images.LANCZOS)
                if self.mask_for_overlay.size != overlay_image.size:
                    self._generated_inpaint_state["mask_for_overlay"] = self.mask_for_overlay = images.resize_image(self.resize_mode, self.mask_for_overlay, overlay_image.width, overlay_image.height)
                image_masked = Image.new('RGBa', overlay_image.size)
                image_masked.paste(overlay_image.convert("RGBA").convert("RGBa"), mask=ImageOps.invert(self.mask_for_overlay.convert('L')))

                self.overlay_images.append(image_masked.convert('RGBA'))

            # crop_region is not None if we are doing inpaint full res
            if crop_region is not None:
                image = image.crop(crop_region)
                image = images.resize_image(2, image, self.width, self.height)

            if image_mask is not None:
                if self.inpainting_fill != 1:
                    # resize_mode 3 fills the image at its own size: the target-size mask is stretched back onto it
                    fill_mask = latent_mask if latent_mask.size == image.size else latent_mask.resize(image.size, resample=images.LANCZOS)
                    image = masking.fill(image, fill_mask)

                    if self.inpainting_fill == 0:
                        self.extra_generation_params["Masked content"] = 'fill'

            return image

        imgs = []
        for img in self.init_images:

            # Save init image
            if opts.save_init_img:
                self.init_img_hash = hashlib.md5(img.tobytes()).hexdigest()
                images.save_image(img, path=opts.outdir_init_images, basename=None, forced_filename=self.init_img_hash, save_to_dirs=False, existing_info=img.info)

            imgs.append(img if key_raw_images else prepare_init_image(img))

        if len(imgs) == 1:
            repeat_init_latent = self.batch_size > 1
            if self.overlay_images is not None and len(self.overlay_images) == 1 and self.batch_size > 1:
                self.overlay_images = self.overlay_images * self.batch_size
                if self._generated_inpaint_state is not None:
                    self._generated_inpaint_state["overlay_images"] = self.overlay_images

            if self.color_corrections is not None and len(self.color_corrections) == 1:
                self.color_corrections = self.color_corrections * self.batch_size

        elif len(imgs) <= self.batch_size:
            self.batch_size = len(imgs)
            repeat_init_latent = False
        else:
            raise RuntimeError(f"bad number of images passed: {len(imgs)}; expecting {self.batch_size} or less")

        self.add_vae_encoder_generation_param()

        if image_mask is not None and self.inpainting_fill == 3:
            self.extra_generation_params["Masked content"] = 'latent nothing'

        init_cache_key = self._img2img_init_cache_key(imgs, key_raw_images, repeat_init_latent, add_color_corrections)
        init_cache_started = time.perf_counter()
        cache_extra_generation_params = {
            key: self.extra_generation_params[key]
            for key in ("VAE Encoder", "Masked content")
            if key in self.extra_generation_params
        }
        if self._restore_img2img_init_cache(init_cache_key, add_color_corrections):
            return

        if key_raw_images:
            imgs = [prepare_init_image(img) for img in imgs]

        if add_color_corrections:
            self.color_corrections = [setup_color_correction(image) for image in imgs]
            if len(imgs) == 1:
                self.color_corrections = self.color_corrections * self.batch_size

        imgs = [_image_to_chw_float32_array(image) for image in imgs]
        # A single image stays a strided view (its NHWC memory layout reaches the VAE unchanged).
        batch_images = np.expand_dims(imgs[0], axis=0) if len(imgs) == 1 else np.array(imgs)

        # float32: images_tensor_to_samples maps it to [-1, 1] before its one cast to the VAE dtype
        image = torch.from_numpy(batch_images).to(shared.device)

        self.init_latent = images_tensor_to_samples(image, approximation_indexes.get(opts.sd_vae_encode_method), self.sd_model)

        if self.resize_mode == 3:
            self.init_latent = torch.nn.functional.interpolate(self.init_latent, size=(self.height // opt_f, self.width // opt_f), mode="bilinear")

        if repeat_init_latent:
            self.init_latent = self.init_latent.repeat(self.batch_size, 1, 1, 1)
            image = image.repeat(self.batch_size, 1, 1, 1)

        if image_mask is not None:
            init_mask = latent_mask
            latmask = _resize_latent_mask(init_mask, (self.init_latent.shape[3], self.init_latent.shape[2]), self.mask_round)
            self.mask, self.nmask = _latent_blend_masks(latmask, self.init_latent.shape[1])
            self._generated_inpaint_state.update(mask=self.mask, nmask=self.nmask)

            if self.inpainting_fill == 2:
                # Filled here with the first batch's seeds (what sample() would draw for it); sample() refills each later
                # batch with its own seeds.
                seeds = tuple(all_seeds[0:self.init_latent.shape[0]])
                self.latent_noise_fill = (self.init_latent, seeds)
                self.init_latent = self._latent_noise_filled(self.init_latent, seeds)
                self.extra_generation_params["Masked content"] = 'latent noise'

            elif self.inpainting_fill == 3:
                self.init_latent = self.init_latent * self.mask

        conditioning_mask = image_mask if source_conditioning_mask is None else source_conditioning_mask
        self.image_conditioning = self.img2img_image_conditioning((image * 2 - 1).to(devices.dtype_vae), self.init_latent, conditioning_mask, self.mask_round)
        self._store_img2img_init_cache(init_cache_key, init_cache_started, cache_extra_generation_params, add_color_corrections)

    def close(self):
        super().close()
        if not opts.persistent_img2img_init_cache:
            self.clear_img2img_init_cache()

    def _latent_noise_filled(self, init_latent, seeds):
        return init_latent * self.mask + create_random_tensors(init_latent.shape[1:], list(seeds)) * self.nmask

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        if self.latent_noise_fill is not None and tuple(seeds) != self.latent_noise_fill[1]:
            unfilled = self.latent_noise_fill[0]
            self.latent_noise_fill = (unfilled, tuple(seeds))
            self.init_latent = self._latent_noise_filled(unfilled, seeds)

        x = self.rng.next()

        if self.initial_noise_multiplier != 1.0:
            self.extra_generation_params["Noise multiplier"] = self.initial_noise_multiplier
            x *= self.initial_noise_multiplier

        if self.scripts is not None:
            self.scripts.process_before_every_sampling(
                p=self,
                x=self.init_latent,
                noise=x,
                c=conditioning,
                uc=unconditional_conditioning
            )
        samples = self.sampler.sample_img2img(self, self.init_latent, x, conditioning, unconditional_conditioning, image_conditioning=self.image_conditioning)

        if self.mask is not None:
            blended_samples = samples * self.nmask + self.init_latent * self.mask

            if self.scripts is not None:
                mba = scripts.MaskBlendArgs(samples, self.nmask, self.init_latent, self.mask, blended_samples)
                self.scripts.on_mask_blend(self, mba)
                blended_samples = mba.blended_latent

            samples = blended_samples

        del x

        return samples

    def get_token_merging_ratio(self, for_hr=False):
        return self.token_merging_ratio or ("token_merging_ratio" in self.override_settings and opts.token_merging_ratio) or opts.token_merging_ratio_img2img or opts.token_merging_ratio
