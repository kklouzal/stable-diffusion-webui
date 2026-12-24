import torch
import hashlib
import sys
import numpy as np
import torch.nn as nn
from copy import copy
from functools import partial
from typing import Optional, Any, List, NamedTuple

from scripts.logging import logger
from scripts.controlnet_lllite import clear_all_lllite
from scripts.ipadapter.plugable_ipadapter import clear_all_ip_adapter
from scripts.enums import (
    ControlModelType,
    AutoMachine,
    HiResFixOption,
    ControlNetUnionControlType,
)
from scripts.ipadapter.ipadapter_model import ImageEmbed
from modules import devices, lowvram, openclaw_cache_epochs, openclaw_cuda_graphs, openclaw_layout_folds, rng, shared, scripts, sd_unet_row_memo
from modules.sd_hijack_unet import th
from modules.sd_sampler_step import sampler_step
from modules.sd_samplers_common import encode_first_stage_mean

from ldm.modules.diffusionmodules.openaimodel import UNetModel
from ldm.modules.diffusionmodules.upscaling import AbstractLowScaleModel as LdmAbstractLowScaleModel
from ldm.modules.attention import BasicTransformerBlock
from ldm.models.diffusion.ddpm import extract_into_tensor
from sgm.modules.attention import BasicTransformerBlock as BasicTransformerBlockSGM

from modules.prompt_parser import MulticondLearnedConditioning, ComposableScheduledPromptConditioning, ScheduledPromptConditioning

POSITIVE_MARK_TOKEN = 1024
NEGATIVE_MARK_TOKEN = - POSITIVE_MARK_TOKEN
MARK_EPS = 1e-3


def prompt_context_is_marked(x):
    t = x[..., 0, :]
    m = torch.abs(t) - POSITIVE_MARK_TOKEN
    m = torch.mean(torch.abs(m)).detach().cpu().float().numpy()
    return float(m) < MARK_EPS


def mark_prompt_context(x, positive):
    """Return a marked copy of `x`; `x` itself is never mutated. The conditioning
    objects are the persistent cond cache's entries, shared with later requests
    that may not use ControlNet. Callers must use the return value.

    ControlNet tells cond (positive) from uncond (negative) rows by this mark. `x` is a
    MulticondLearnedConditioning, a ComposableScheduledPromptConditioning, a
    ScheduledPromptConditioning or a list of these; an extension that samples without
    UnetHook's process_sample marks its prompts with this function, otherwise
    unmark_prompt_context treats every row as cond."""
    if isinstance(x, list):
        return [mark_prompt_context(item, positive) for item in x]
    if isinstance(x, MulticondLearnedConditioning):
        marked = copy(x)
        marked.batch = mark_prompt_context(x.batch, positive)
        return marked
    if isinstance(x, ComposableScheduledPromptConditioning):
        marked = copy(x)
        marked.schedules = mark_prompt_context(x.schedules, positive)
        return marked
    if isinstance(x, ScheduledPromptConditioning):
        if isinstance(x.cond, dict):
            cond = x.cond['crossattn']
            if prompt_context_is_marked(cond):
                return x
            mark = POSITIVE_MARK_TOKEN if positive else NEGATIVE_MARK_TOKEN
            cond = torch.cat([torch.zeros_like(cond)[:1] + mark, cond], dim=0)
            marked = copy(x.cond)
            marked['crossattn'] = cond
            return ScheduledPromptConditioning(end_at_step=x.end_at_step, cond=marked)
        else:
            cond = x.cond
            if prompt_context_is_marked(cond):
                return x
            mark = POSITIVE_MARK_TOKEN if positive else NEGATIVE_MARK_TOKEN
            cond = torch.cat([torch.zeros_like(cond)[:1] + mark, cond], dim=0)
            return ScheduledPromptConditioning(end_at_step=x.end_at_step, cond=cond)
    return x


def unmark_prompt_context(x):
    # Same values as prompt_context_is_marked(x) and the per-row marks below,
    # read back in one device->host copy (a single stream sync per UNet call).
    t = x[..., 0, :]
    is_marked = torch.mean(torch.abs(torch.abs(t) - POSITIVE_MARK_TOKEN))
    row_mark = (torch.mean(torch.abs(t - NEGATIVE_MARK_TOKEN), dim=-1) > MARK_EPS).float()
    host = torch.cat([is_marked.detach().float().reshape(1), row_mark.detach().reshape(-1)]).cpu().numpy()
    if not float(host[0]) < MARK_EPS:
        # Unmarked context (see mark_prompt_context): every row is cond.
        mark_batch = torch.ones(size=(x.shape[0], 1, 1, 1), dtype=x.dtype, device=x.device)
        context = x
        return mark_batch, [], [], context
    context = x[:, 1:, :]
    mark_batch = row_mark[:, None, None, None].to(x.dtype)
    mark = host[1:]
    uc_indices = [i for i, item in enumerate(mark) if item < 0.5]
    c_indices = [i for i, item in enumerate(mark) if not item < 0.5]
    return mark_batch, uc_indices, c_indices, context


class HackedImageRNG:
    def __init__(self, rng, noise_modifier, sd_model):
        self.rng = rng
        self.noise_modifier = noise_modifier
        self.sd_model = sd_model

    def next(self):
        result = self.rng.next()
        x0 = self.noise_modifier
        self.noise_modifier = None
        if x0 is None:
            return result
        if result.shape[2] != x0.shape[2] or result.shape[3] != x0.shape[3]:
            return result
        x0 = x0.to(result.dtype).to(result.device)
        ts = torch.tensor([999] * result.shape[0]).long().to(result.device)
        result = predict_q_sample(self.sd_model, x0, ts, result)
        logger.info(f'[ControlNet] Initial noise hack applied to {result.shape}.')
        return result


class ControlParams:
    def __init__(
            self,
            control_model,
            preprocessor,
            hint_cond,
            weight,
            guidance_stopped,
            start_guidance_percent,
            stop_guidance_percent,
            advanced_weighting,
            control_model_type,
            hr_hint_cond,
            global_average_pooling,
            soft_injection,
            cfg_injection,
            hr_option: HiResFixOption = HiResFixOption.BOTH,
            control_context_override: Optional[Any] = None,
            effective_region_mask: Optional[torch.Tensor] = None,
            union_control_types: List[ControlNetUnionControlType] = None,
    ):
        self.control_model = control_model
        self.preprocessor = preprocessor
        self._hint_cond = hint_cond
        self._hint_cond_revision = 0
        self.weight = weight
        self.guidance_stopped = guidance_stopped
        self.start_guidance_percent = start_guidance_percent
        self.stop_guidance_percent = stop_guidance_percent
        self.advanced_weighting = advanced_weighting
        self.control_model_type = control_model_type
        self.global_average_pooling = global_average_pooling
        self.hr_hint_cond = hr_hint_cond
        self.hr_option = hr_option
        self.control_context_override = control_context_override
        self.effective_region_mask = effective_region_mask
        self.union_control_types = union_control_types or []
        self.used_hint_cond = None
        self.used_hint_cond_latent = None
        self.used_hint_inpaint_hijack = None
        self.hint_latent_vae_dtype = None
        self.inpaint_latent_vae_dtype = None
        self.soft_injection = soft_injection
        self.cfg_injection = cfg_injection

    @property
    def hint_cond(self):
        return self._hint_cond

    # fix for all the extensions that modify hint_cond,
    # by forcing used_hint_cond to update on the next timestep
    # hr_hint_cond can stay the same, since most extensions dont modify the hires pass
    # but if they do, it will cause problems
    @hint_cond.setter
    def hint_cond(self, new_hint_cond):
        self._hint_cond = new_hint_cond
        self._hint_cond_revision += 1
        self.used_hint_cond = None
        self.used_hint_cond_latent = None
        self.used_hint_inpaint_hijack = None
        self.hint_latent_vae_dtype = None
        self.inpaint_latent_vae_dtype = None

    def disabled_by_hr_option(self, is_in_high_res_fix: bool) -> bool:
        return self.hr_option.disabled_on_pass(is_in_high_res_fix)

    def apply_effective_region_mask(self, out: torch.Tensor) -> torch.Tensor:
        if self.effective_region_mask is None:
            return out

        B, C, H, W = out.shape
        mask = torch.nn.functional.interpolate(
            self.effective_region_mask.to(out.device),
            size=(H, W),
            mode="bilinear",
        )
        return out * mask


def aligned_adding(base, x, require_channel_alignment):
    if isinstance(x, float):
        if x == 0.0:
            return base
        return base + x

    if require_channel_alignment:
        zeros = torch.zeros_like(base)
        zeros[:, :x.shape[1], ...] = x
        x = zeros

    # resize to sample resolution
    base_h, base_w = base.shape[-2:]
    xh, xw = x.shape[-2:]

    if xh > 1 or xw > 1:
        if base_h != xh or base_w != xw:
            x = th.nn.functional.interpolate(x, size=(base_h, base_w), mode="nearest")

    return base + x


def decoder_join(left, skip, residual, require_channel_alignment, is_sdxl):
    if is_sdxl and not require_channel_alignment:
        joined = openclaw_layout_folds.controlnet_decoder_join(left, skip, residual)
        if joined is not None:
            return joined
    return th.cat([left, aligned_adding(skip, residual, require_channel_alignment)], dim=1)


# DFS Search for Torch.nn.Module, Written by Lvmin
def torch_dfs(model: torch.nn.Module):
    result = [model]
    for child in model.children():
        result += torch_dfs(child)
    return result


def restore_secondary_hijacks(model):
    """Undo the attention/GroupNorm hijacks (reference-only/AdaIN) that
    UnetHook.hook installed on `model`'s submodules. They are registered on the
    model, so this needs no walk over all UNet modules."""
    registered = getattr(model, '_controlnet_secondary_hijacks', None)
    if registered:
        for restore in registered.values():
            restore()
        registered.clear()


class AbstractLowScaleModel(LdmAbstractLowScaleModel):
    """ldm's noise schedule holder with its default linear schedule. q_sample moves the schedule to x_start:
    this module stays on the CPU while the revision embeds it noises are on the device."""

    def __init__(self):
        super().__init__(noise_schedule_config={})

    def q_sample(self, x_start, t, noise):
        return (extract_into_tensor(self.sqrt_alphas_cumprod.to(x_start), t, x_start.shape) * x_start +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod.to(x_start), t, x_start.shape) * noise)


def register_schedule(self):
    linear_start = 0.00085
    linear_end = 0.0120
    num_timesteps = 1000

    betas = (torch.linspace(linear_start ** 0.5, linear_end ** 0.5, num_timesteps, dtype=torch.float64) ** 2.0).numpy()

    alphas = 1. - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)
    alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

    # On the sampling device: the q_sample/eps<->x0 helpers index these per UNet call with `.to(x)`, and a
    # pageable host-to-device copy synchronizes the stream every time. Same float32 values.
    to_torch = partial(torch.tensor, dtype=torch.float32, device=devices.device)

    setattr(self, 'betas', to_torch(betas))
    # alphas_cumprod: the loaded model already has it.
    setattr(self, 'alphas_cumprod_prev', to_torch(alphas_cumprod_prev))
    setattr(self, 'sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
    setattr(self, 'sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
    setattr(self, 'log_one_minus_alphas_cumprod', to_torch(np.log(1. - alphas_cumprod)))
    setattr(self, 'sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
    setattr(self, 'sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))


def predict_q_sample(ldm, x_start, t, noise):
    return extract_into_tensor(ldm.sqrt_alphas_cumprod.to(x_start), t, x_start.shape) * x_start + extract_into_tensor(ldm.sqrt_one_minus_alphas_cumprod.to(x_start), t, x_start.shape) * noise


def predict_start_from_noise(ldm, x_t, t, noise):
    return extract_into_tensor(ldm.sqrt_recip_alphas_cumprod.to(x_t), t, x_t.shape) * x_t - extract_into_tensor(ldm.sqrt_recipm1_alphas_cumprod.to(x_t), t, x_t.shape) * noise


def predict_noise_from_start(ldm, x_t, t, x0):
    return (extract_into_tensor(ldm.sqrt_recip_alphas_cumprod.to(x_t), t, x_t.shape) * x_t - x0) / extract_into_tensor(ldm.sqrt_recipm1_alphas_cumprod.to(x_t), t, x_t.shape)


def blur(x, k):
    y = torch.nn.functional.pad(x, (k, k, k, k), mode='replicate')
    y = torch.nn.functional.avg_pool2d(y, (k*2+1, k*2+1), stride=(1, 1))
    return y


class TorchCache:
    def __init__(self, model, vae, generation):
        self.model = model
        self.vae = vae
        self.generation = generation
        self.cache = {}

    @staticmethod
    def hash(tensor):
        # Hash the exact bytes the encoder receives, including BF16 without any float conversion.
        raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
        return tensor.shape, tensor.stride(), tensor.dtype, tensor.device, hashlib.sha256(raw).digest()


def controlnet_vae_cache(p):
    model = p.sd_model
    vae = getattr(model, "first_stage_model", None)
    ldm_kl = getattr(sys.modules.get("ldm.models.autoencoder"), "AutoencoderKL", ())
    encoder = getattr(vae, "encoder", None)
    if (
        getattr(model, "is_sd3", False)
        or isinstance(vae, ldm_kl)
        or getattr(vae, "__webui_hypertile_enabled", False)
        or openclaw_cuda_graphs.instance_overrides(vae, "encode")
        or openclaw_cuda_graphs.instance_overrides(encoder, "forward")
    ):
        # Keep each unit's own prepared latent for sampling. Distinct encodes
        # requiring RNG or an external hook must still run independently.
        return None
    generation = (
        openclaw_cache_epochs.epoch_subset(("checkpoint_object_epoch", "vae_bytes_epoch", "vae_object_epoch", "device_epoch")),
        devices.device, devices.dtype_vae, devices.dtype, devices.dtype_inference, devices.force_fp16, devices.fp8,
    )
    cached = getattr(p, "controlnet_vae_cache", None)
    if cached is None or cached.model is not model or cached.vae is not vae or cached.generation != generation:
        cached = TorchCache(model, vae, generation)
        p.controlnet_vae_cache = cached
    return cached


def _can_refresh_vae_hints(process):
    """Only repeat the ordinary SDXL posterior mean encoder after precision changes."""
    model = getattr(process, "sd_model", None)
    vae = getattr(model, "first_stage_model", None)
    if vae is None:
        return False

    from modules.sd_models_xl import DiagonalGaussianMode
    from sgm.models.autoencoder import AutoencoderKL
    from sgm.models.diffusion import DiffusionEngine

    return (
        type(model) is DiffusionEngine
        and type(vae) is AutoencoderKL
        and type(vae.regularization) is DiagonalGaussianMode
        and not openclaw_cuda_graphs.instance_overrides(model, "encode_first_stage")
        and not openclaw_cuda_graphs.instance_overrides(model, "get_first_stage_encoding")
        and not torch.overrides._is_torch_function_mode_enabled()
        and not torch.utils._python_dispatch.is_in_torch_dispatch_mode()
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not any(module.training or module._forward_hooks or module._forward_pre_hooks
                    or openclaw_cuda_graphs.instance_overrides(module, "forward") for module in vae.modules())
        and controlnet_vae_cache(process) is not None
    )


class _RevisionHint(NamedTuple):
    hint_revision: int
    threshold: float
    timestep: int
    embedding: torch.Tensor


class UnetHook(nn.Module):
    def __init__(self, lowvram=False) -> None:
        super().__init__()
        self.lowvram = lowvram
        self.model = None
        self.sd_ldm = None
        self.control_params = None
        self.attention_auto_machine = AutoMachine.Read
        self.attention_auto_machine_weight = 1.0
        self.gn_auto_machine = AutoMachine.Read
        self.gn_auto_machine_weight = 1.0
        self.current_style_fidelity = 0.0
        self.current_uc_indices = []
        self.current_c_indices = []
        self.is_in_high_res_fix = False
        # OPENCLAW_CONTROLNET_FORWARD_OWNER_V2: this instance owns only the
        # wrapper carrying this opaque token. Never restore another owner.
        self._forward_hook_owner_token = object()
        self._forward_hook_wrapper = None
        self._restore_process_sample = None
        # True only while this hook's process.sample() runs. Every ControlNet
        # UNet call happens inside it; outside it the wrapper is a pass-through,
        # so a hook leaked by a failed generation can never touch a later one.
        self.sampling_active = False
        self._warned_outside_sampling = False
        # The processing object hook() was given and the generator of this hook's own noise (reference and ReVision
        # q_sample) in the running process.sample() call, created on first use; see noise_like.
        self.process = None
        self.noise_generator = None
        self.revision_hints = None
        self.hint_vae_dtype = devices.dtype_vae

    def noise_like(self, x):
        """Standard normal noise shaped like x for the reference/ReVision q_sample, from the core's generator
        (modules/rng.py, so the randn source setting applies) seeded per process.sample() call from the batch's first
        image seed: the same request gives the same noise whatever consumed the global RNG before. The seed is derived
        (sha256) rather than the image seed itself, whose generator draws the initial latent noise."""
        if self.noise_generator is None:
            digest = hashlib.sha256(f"controlnet-noise:{int(self.process.seeds[0])}".encode()).digest()
            self.noise_generator = rng.create_generator(int.from_bytes(digest[:4], "little"))
        return rng.randn_without_seed(x.shape, generator=self.noise_generator).to(x)

    @staticmethod
    def mark_hires_conds(process):
        """Replace process.hr_c/hr_uc with marked copies (conds already marked are kept as they are)."""
        for name, positive in (('hr_c', True), ('hr_uc', False)):
            conds = getattr(process, name, None)
            if conds is not None:
                setattr(process, name, mark_prompt_context(conds, positive=positive))

    @staticmethod
    def call_vae_using_process(p, x, mask=None):
        vae_cache = controlnet_vae_cache(p)
        try:
            def prepare_input(dtype):
                source = x[:, 0:3, :, :] if x.shape[1] > 3 else x
                normalized = source * 2.0 - 1.0
                if mask is not None:
                    normalized = normalized * (1.0 - mask)
                return normalized.type(dtype)

            encoder_input = prepare_input(devices.dtype_vae)
            input_dtype = encoder_input.dtype
            cache_key = vae_cache.hash(encoder_input) if vae_cache is not None else None
            vae_output = vae_cache.cache.get(cache_key) if vae_cache is not None else None
            if vae_output is None:
                model = p.sd_model

                def encode(images):
                    return torch.stack([
                        encode_first_stage_mean(model, torch.unsqueeze(img, 0).to(device=devices.device))[0].to(img.device)
                        for img in images
                    ])

                with devices.autocast():
                    vae_output = encode(encoder_input)
                    finite = torch.isfinite(vae_output).all().item()
                if not finite:
                    from modules import sd_vae

                    logger.info('ControlNet found nonfinite values in the VAE encoding. \n '
                                'Now ControlNet will automatically retry.\n '
                                'To always start with 32-bit VAE, use --no-half-vae commandline flag.')
                    # Rebuild from the untouched hint, without holding its normalized copy during the ordinary encode.
                    encoder_input = prepare_input(torch.float32)

                    def retry():
                        with devices.autocast():
                            result = encode(encoder_input)
                            if not torch.isfinite(result).all().item():
                                raise ValueError("ControlNet's full-precision VAE encode still produced nonfinite values")
                            return result

                    vae_output = sd_vae.retry_vae_precision(model, torch.float32, retry)
                if vae_cache is not None and devices.dtype_vae != input_dtype:
                    # The precision recovery changed the encoder and the effective input.
                    vae_cache = controlnet_vae_cache(p)
                    if vae_cache is not None:
                        cache_key = vae_cache.hash(encoder_input)
                if vae_cache is not None:
                    vae_cache.cache[cache_key] = vae_output
                logger.info(f'ControlNet used {str(devices.dtype_vae)} VAE to encode {vae_output.shape}.')
            latent = vae_output
            latent = latent.type(devices.dtype_unet)
            return latent
        except Exception as e:
            logger.error(e)
            raise ValueError('ControlNet failed to use VAE. Please try to add `--no-half-vae`, `--no-half` and remove `--precision full` in launch cmd.') from e

    def prepare_inpaint_hint(self, process, param):
        mask_pixel = param.used_hint_cond[:, 3:4, :, :]
        image_pixel = param.used_hint_cond[:, 0:3, :, :]
        mask_pixel = (mask_pixel > 0.5).to(mask_pixel.dtype)
        masked_latent = self.call_vae_using_process(process, image_pixel, mask=mask_pixel)
        mask_latent = torch.nn.functional.max_pool2d(mask_pixel, (8, 8))
        param.used_hint_inpaint_hijack = torch.cat([mask_latent, masked_latent], dim=1)
        param.inpaint_latent_vae_dtype = devices.dtype_vae

    def refresh_vae_hint_precision(self, process, last_inpaint_param):
        """Rebuild stale deterministic hints before the UNet consumes them."""
        # The ordinary denoising step has no precision change and no additional encode work.
        last_inpaint_dtype = getattr(last_inpaint_param, "inpaint_latent_vae_dtype", None)
        if self.hint_vae_dtype == devices.dtype_vae and last_inpaint_dtype in (None, devices.dtype_vae):
            return False

        def stale_masked():
            return (last_inpaint_param is not None and last_inpaint_param.inpaint_latent_vae_dtype is not None
                    and last_inpaint_param.inpaint_latent_vae_dtype != devices.dtype_vae)

        if not _can_refresh_vae_hints(process):
            self.hint_vae_dtype = devices.dtype_vae
            if stale_masked():
                last_inpaint_param.inpaint_latent_vae_dtype = None
            return False

        updated_inpaint = False
        # ControlNet only promotes to FP32. If an encode promotes while refreshing, revisit the earlier hints once.
        for _ in range(2):
            starting_dtype = devices.dtype_vae
            for param in self.control_params:
                if (param.used_hint_cond_latent is not None and param.hint_latent_vae_dtype is not None
                        and param.hint_latent_vae_dtype != devices.dtype_vae):
                    param.used_hint_cond_latent = self.call_vae_using_process(process, param.used_hint_cond)
                    param.hint_latent_vae_dtype = devices.dtype_vae
            if stale_masked():
                self.prepare_inpaint_hint(process, last_inpaint_param)
                updated_inpaint = True
            if starting_dtype == devices.dtype_vae:
                break
        self.hint_vae_dtype = devices.dtype_vae
        return updated_inpaint

    def guidance_schedule_handler(self, x):
        if not self.control_params:
            return

        # x.sampling_step is the last completed step: it kept every start and end one step late. DPM adaptive makes more
        # calls than the pass has steps; a unit that covers the end covers those too.
        current_sampling_percent = min(sampler_step(x.denoiser) / x.denoiser.steps, 1.0)
        for param in self.control_params:
            param.guidance_stopped = current_sampling_percent < param.start_guidance_percent or current_sampling_percent > param.stop_guidance_percent
        if self.model is not None:
            self.model.current_sampling_percent = current_sampling_percent

    def hook(self, model, sd_ldm, control_params: List[ControlParams], process):
        if self._restore_process_sample is not None and (self.model is not model or self.process is not process):
            raise RuntimeError("ControlNet must restore its current sampler before changing processing objects or models")
        self.model = model
        self.sd_ldm = sd_ldm
        self.control_params = control_params
        self.process = process

        model_is_sdxl = getattr(self.sd_ldm, 'is_sdxl', False)

        outer = self

        def process_sample(*args, **kwargs):
            # Another extension may still hold this wrapper after our request has ended.
            if retired:
                return original_sample(*args, **kwargs)
            # Mark cond/uncond (see mark_prompt_context). Marked copies only: the originals are persistent cond cache entries.
            for key, positive in (('conditioning', True), ('unconditional_conditioning', False)):
                if key in kwargs:
                    kwargs[key] = mark_prompt_context(kwargs[key], positive=positive)
            # Hires conds that exist already (hires_fix_use_firstpass_conds, lowvram); the others are computed
            # inside sample_hr_pass and marked by Script.before_hr.
            UnetHook.mark_hires_conds(process)
            previously_active, previous_generator = outer.sampling_active, outer.noise_generator
            previous_revision_hints = outer.revision_hints
            outer.sampling_active = True
            outer.noise_generator = None
            # A sample owns one batch seed, with both low-res and hires passes sharing its ReVision hints.
            outer.revision_hints = None
            try:
                return process.sample_before_CN_hack(*args, **kwargs)
            finally:
                outer.sampling_active, outer.noise_generator = previously_active, previous_generator
                outer.revision_hints = previous_revision_hints

        # Control models this hook already placed on the device (outside lowvram nothing moves them back
        # while the hook is active) and the timestep frequencies computed per device.
        models_on_device = {}
        timestep_freqs = {}

        def unet_timestep_embedding(timesteps, dim, max_period=10000):
            """The UNet's own timestep embedding (sgm util.timestep_embedding, and A1111's ldm patch of it).

            Same values as the unhooked forward: the frequencies are computed on the timesteps' device with
            the same ops (a CPU exp can differ from the device exp in the last bit), once per device instead
            of on every forward.
            """
            freqs = timestep_freqs.get((dim, max_period, timesteps.device))
            if freqs is None:
                import math
                half = dim // 2
                freqs = torch.exp(
                    -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / half
                )
                timestep_freqs[(dim, max_period, timesteps.device)] = freqs
            args = timesteps[:, None].float() * freqs[None]
            embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if dim % 2:
                embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            return embedding

        def batch_rows(t, rows):
            """Cached hint-derived tensors keep their own rows; expand a single row to the call's batch."""
            if t.shape[0] == rows:
                return t
            if t.shape[0] == 1:
                return t.expand(rows, *t.shape[1:])
            raise RuntimeError(f"ControlNet cached tensor has {t.shape[0]} rows but the UNet call has {rows}")

        def rows_are_independent(is_in_high_res_fix):
            """Whether a call can be evaluated on a subset of its rows with identical per-row results.

            PAG replays only the cond rows of main-pass calls. Units that couple rows must see the
            whole call: multi-image hints are row-aligned, and reference units draw fresh noise over
            all rows of every call. IP-Adapter now picks its image k/v per row by cond_mark, but its
            calls stay whole until a cond-row replay with it is verified against the full call.
            """
            for param in outer.control_params:
                if param.control_model_type == ControlModelType.IPAdapter:
                    return False
                hint = param.used_hint_cond
                if isinstance(hint, torch.Tensor) and hint.ndim > 0 and hint.shape[0] > 1:
                    return False
                if param.control_model_type == ControlModelType.AttentionInjection \
                        and not param.guidance_stopped and not param.disabled_by_hr_option(is_in_high_res_fix):
                    return False
            return True

        def control_is_replayable():
            """Whether a replay of a recorded call's rows may reuse its control state.

            Reference/AdaIN units run a nested UNet pass and fill attention banks per call, and
            colorfix/inpaint_only post-process the output with per-call tensors; such calls are always
            recomputed.
            """
            for param in outer.control_params:
                if param.control_model_type == ControlModelType.AttentionInjection:
                    return False
                if 'colorfix' in param.preprocessor['name'] or 'inpaint_only' in param.preprocessor['name']:
                    return False
            return True

        def prepare_control(self, x, timesteps, context, y, memo_slot):
            """Everything the hooked forward computes before the U-Net encoder."""
            is_sdxl = y is not None and model_is_sdxl
            total_t2i_adapter_embedding = [0.0] * 4
            if is_sdxl:
                total_controlnet_embedding = [0.0] * 10
            else:
                total_controlnet_embedding = [0.0] * 13
            require_inpaint_hijack = False
            is_hr_pass = bool(getattr(process, 'is_hr_pass', False))
            is_in_high_res_fix = is_hr_pass
            batch_size = int(x.shape[0])

            # Handle cond-uncond marker
            cond_mark, outer.current_uc_indices, outer.current_c_indices, context = unmark_prompt_context(context)
            # Stripping the mark token leaves a strided view; copy once instead of in every k/v projection.
            context = context.contiguous()
            outer.model.cond_mark = cond_mark

            # High-res fix
            for param in outer.control_params:
                # select which hint_cond to use
                if param.used_hint_cond is None:
                    param.used_hint_cond = param.hint_cond
                    param.used_hint_cond_latent = None
                    param.used_hint_inpaint_hijack = None

                # has high-res fix
                if isinstance(param.hr_hint_cond, torch.Tensor) and x.ndim == 4 and param.hint_cond.ndim == 4 and param.hr_hint_cond.ndim == 4:
                    _, _, h_lr, w_lr = param.hint_cond.shape
                    _, _, h_hr, w_hr = param.hr_hint_cond.shape
                    _, _, h, w = x.shape
                    h, w = h * 8, w * 8
                    lr_distance = abs(h - h_lr) + abs(w - w_lr)
                    hr_distance = abs(h - h_hr) + abs(w - w_hr)
                    # Third-party passes can still pick the closest hint by size. An explicit hires pass
                    # also sets the phase for nonspatial controls, including calls on small tiles.
                    use_hr_hint = hr_distance < lr_distance or (hr_distance == lr_distance and is_hr_pass)
                    is_in_high_res_fix = is_hr_pass or use_hr_hint
                    hint = param.hr_hint_cond if use_hr_hint else param.hint_cond
                    if param.used_hint_cond is not hint:
                        param.used_hint_cond = hint
                        param.used_hint_cond_latent = None
                        param.used_hint_inpaint_hijack = None

            self.is_in_high_res_fix = is_in_high_res_fix
            outer.is_in_high_res_fix = is_in_high_res_fix
            if memo_slot is not None and not memo_slot.replay and not rows_are_independent(is_in_high_res_fix):
                memo_slot.rec.row_subset_ok = False

            # ReVision uses the same pass restrictions as the spatial units.
            if is_sdxl:
                revision_y1280 = 0
                ignore_prompt = False
                for param in outer.control_params:
                    if (param.control_model_type != ControlModelType.ReVision or param.guidance_stopped
                            or param.disabled_by_hr_option(is_in_high_res_fix)):
                        continue
                    if outer.revision_hints is None:
                        outer.revision_hints = {}
                    cached = outer.revision_hints.get(param)
                    hint_revision = param._hint_cond_revision
                    threshold = param.preprocessor['threshold_a']
                    same_hint = cached is not None and cached.hint_revision == hint_revision
                    if same_hint and cached.threshold == threshold:
                        revision_emb = cached.embedding
                    else:
                        hint = param.hint_cond
                        # Preserve the float-to-hint-dtype rounding before the integer clamp on a CPU scalar.
                        # Cache hits never copy the timestep back from the sampling device.
                        noise_step = torch.tensor([int(threshold * 1000)], device='cpu', dtype=torch.get_default_dtype())
                        timestep = noise_step.to(hint.dtype).long().clamp(0, 999).item()
                        if same_hint and cached.timestep == timestep:
                            revision_emb = cached.embedding
                        else:
                            k = torch.tensor([timestep], device=hint.device)
                            revision_emb = outer.revision_q_sampler.q_sample(hint, k, outer.noise_like(hint))
                        outer.revision_hints[param] = _RevisionHint(hint_revision, threshold, timestep, revision_emb)
                    if isinstance(revision_emb, torch.Tensor):
                        revision_y1280 += revision_emb * param.weight
                        ignore_prompt = ignore_prompt or 'ignore_prompt' in param.preprocessor['name']

                if isinstance(revision_y1280, torch.Tensor):
                    y[:, :1280] = revision_y1280 * cond_mark[:, :, 0, 0]
                    if ignore_prompt or (getattr(process, 'prompt', '') == '' and getattr(process, 'negative_prompt', '') == ''):
                        context = torch.zeros_like(context)

            # Convert control image to latent (kept at the hint's rows; expanded per call where needed)
            for param in outer.control_params:
                if param.used_hint_cond_latent is not None:
                    continue
                if param.control_model_type not in [ControlModelType.AttentionInjection] \
                        and 'colorfix' not in param.preprocessor['name'] \
                        and 'inpaint_only' not in param.preprocessor['name']:
                    continue
                param.used_hint_cond_latent = outer.call_vae_using_process(process, param.used_hint_cond)
                param.hint_latent_vae_dtype = devices.dtype_vae

            # vram
            for param in outer.control_params:
                if getattr(param.control_model, 'disable_memory_management', False):
                    continue

                if param.control_model is not None:
                    if outer.lowvram and is_sdxl and hasattr(param.control_model, 'aggressive_lowvram'):
                        param.control_model.aggressive_lowvram()
                    elif not outer.lowvram and id(param.control_model) in models_on_device:
                        continue
                    elif hasattr(param.control_model, 'fullvram'):
                        param.control_model.fullvram()
                    elif hasattr(param.control_model, 'to'):
                        param.control_model.to(devices.get_device_for("controlnet"))
                    if not outer.lowvram:
                        models_on_device[id(param.control_model)] = param.control_model

            # handle prompt token control
            for param in outer.control_params:
                if param.guidance_stopped or param.disabled_by_hr_option(self.is_in_high_res_fix):
                    continue

                if param.control_model_type not in [ControlModelType.T2I_StyleAdapter]:
                    continue

                control = param.control_model(x=x, hint=param.used_hint_cond, timesteps=timesteps, context=context)
                control = torch.cat([control.clone() for _ in range(batch_size)], dim=0)
                control *= param.weight
                control *= cond_mark[:, :, :, 0]
                context = torch.cat([context, control.clone()], dim=1)

            # handle ControlNet / T2I_Adapter
            for param in outer.control_params:
                if param.guidance_stopped or param.disabled_by_hr_option(self.is_in_high_res_fix):
                    continue

                if not (
                    param.control_model_type.is_controlnet or
                    param.control_model_type == ControlModelType.T2I_Adapter
                ):
                    continue

                # inpaint model workaround
                x_in = x
                control_model = param.control_model.control_model

                if param.control_model_type.is_controlnet:
                    if x.shape[1] != control_model.input_blocks[0][0].in_channels and x.shape[1] == 9:
                        # inpaint_model: 4 data + 4 downscaled image + 1 mask
                        x_in = x[:, :4, ...]
                        require_inpaint_hijack = True

                assert param.used_hint_cond is not None, "Controlnet is enabled but no input image is given"

                cond_rows = None
                if (param.cfg_injection or param.global_average_pooling) and param.control_model_type.is_controlnet:
                    # "ControlNet is more important" and global average pooling zero the uncond rows of the
                    # residuals (cond_mark below), so evaluate the ControlNet on the cond rows only.
                    # An unmarked context (e.g. hires-pass conds built after process_sample marked the
                    # prompts) has no indices at all and cond_mark is all ones: every row is cond.
                    c_indices = outer.current_c_indices
                    if not c_indices and outer.current_uc_indices:
                        continue
                    if c_indices and len(c_indices) < batch_size and c_indices == list(range(c_indices[0], c_indices[0] + len(c_indices))):
                        cond_rows = slice(c_indices[0], c_indices[0] + len(c_indices))

                hint = param.used_hint_cond
                if param.control_model_type == ControlModelType.InstantID:
                    embed = param.control_context_override
                    assert isinstance(embed, ImageEmbed)
                    # Per row cond_emb * cond_mark + uncond_emb * (1 - cond_mark), cast to the call's dtype. The
                    # embeds are cast once per request and rows picked on the device; cond_mark is exactly 0/1,
                    # so the selection equals that blend.
                    cached = getattr(param, 'control_context_device', None)
                    if cached is None or cached[0] is not embed or cached[1] != (x.device, x.dtype):
                        cached = (embed, (x.device, x.dtype),
                                  embed.cond_emb.to(device=x.device, dtype=x.dtype),
                                  embed.uncond_emb.to(device=x.device, dtype=x.dtype))
                        param.control_context_device = cached
                    controlnet_context = torch.where(cond_mark[:, :, :, 0] > 0.5, cached[2], cached[3])
                else:
                    controlnet_context = context

                control_type = (
                    [
                        t.int_value()
                        for t in param.union_control_types
                        if t != ControlNetUnionControlType.UNKNOWN
                    ]
                    if param.control_model_type == ControlModelType.ControlNetUnion
                    else None
                )

                # The hint embedding depends only on the hint and the union control types: compute it once
                # per used hint (a new hint or a lowres/hires switch replaces param.used_hint_cond).
                guided_hint = None
                guided_hint_types = None if control_type is None else tuple(control_type)
                cached_guided_hint = getattr(param, 'used_guided_hint', None)
                if hasattr(control_model, 'compute_guided_hint') and cached_guided_hint is not None \
                        and cached_guided_hint[0] is param.used_hint_cond and cached_guided_hint[1] is control_model \
                        and cached_guided_hint[2] == guided_hint_types:
                    guided_hint = cached_guided_hint[3]

                # ControlNet inpaint protocol
                if guided_hint is None and hint.shape[1] == 4:
                    c = hint[:, 0:3, :, :]
                    m = hint[:, 3:4, :, :]
                    m = (m > 0.5).float()
                    hint = c * (1 - m) - m

                control_inputs = dict(x=x_in, hint=hint, timesteps=timesteps, context=controlnet_context, y=y)
                if hasattr(control_model, 'compute_guided_hint'):
                    if guided_hint is None:
                        guided_hint = control_model.compute_guided_hint(hint, control_type)
                        param.used_guided_hint = (param.used_hint_cond, control_model, guided_hint_types, guided_hint)
                    control_inputs['guided_hint'] = guided_hint
                if cond_rows is not None:
                    control_inputs = {
                        key: value[cond_rows] if isinstance(value, torch.Tensor) and value.shape[0] == batch_size else value
                        for key, value in control_inputs.items()
                    }

                control = param.control_model(**control_inputs, control_type=control_type)

                if cond_rows is not None:
                    # Zero uncond rows in the dtype c * cond_mark has: this already is the cond_mark product (cond_mark
                    # is exactly 1 on cond_rows and 0 elsewhere), so the multiply below is skipped.
                    control_rows = control
                    control = []
                    for c in control_rows:
                        full = c.new_zeros((batch_size, *c.shape[1:]), dtype=torch.promote_types(c.dtype, cond_mark.dtype))
                        full[cond_rows] = c
                        control.append(full)

                if is_sdxl:
                    control_scales = [param.weight] * 10
                else:
                    control_scales = [param.weight] * 13

                if (param.cfg_injection or param.global_average_pooling) and cond_rows is None:
                    if param.control_model_type == ControlModelType.T2I_Adapter:
                        control = [torch.cat([c.clone() for _ in range(batch_size)], dim=0) for c in control]
                    control = [c * cond_mark for c in control]

                high_res_fix_forced_soft_injection = False

                if is_in_high_res_fix:
                    if 'canny' in param.preprocessor['name']:
                        high_res_fix_forced_soft_injection = True
                    if 'mlsd' in param.preprocessor['name']:
                        high_res_fix_forced_soft_injection = True

                if param.soft_injection or high_res_fix_forced_soft_injection:
                    # important! use the soft weights with high-res fix can significantly reduce artifacts.
                    if param.control_model_type == ControlModelType.T2I_Adapter:
                        control_scales = [param.weight * x for x in (0.25, 0.62, 0.825, 1.0)]
                    elif param.control_model_type.is_controlnet:
                        control_scales = [param.weight * (0.825 ** float(12 - i)) for i in range(13)]

                if is_sdxl and param.control_model_type.is_controlnet:
                    control_scales = control_scales[:10]

                if param.advanced_weighting is not None:
                    logger.info(f"Advanced weighting enabled. {param.advanced_weighting}")
                    if param.soft_injection or high_res_fix_forced_soft_injection:
                        logger.warning("Advanced weighting overwrites soft_injection effect.")
                    control_scales = param.advanced_weighting
                    # zip() below would silently drop the residuals past the last weight (SDXL's middle
                    # block first) or apply another layout's weights (13 SD1.5 weights on SDXL's 10).
                    # T2I-Adapter keeps accepting extra trailing weights (the documented SD1.5 count is 5).
                    if len(control_scales) < len(control) or (
                            param.control_model_type.is_controlnet and len(control_scales) != len(control)):
                        raise ValueError(
                            f"ControlNet advanced_weighting has {len(control_scales)} weights, but the "
                            f"{param.control_model_type.name} model returns {len(control)} control outputs")

                # x * 1.0 == x bitwise and keeps the dtype (a Python scalar does not promote); the residuals are never
                # modified in place, so an unscaled one may stay the control model's tensor.
                control = [
                    param.apply_effective_region_mask(c if scale == 1.0 else c * scale)
                    for c, scale
                    in zip(control, control_scales)
                ]
                if param.global_average_pooling:
                    control = [torch.mean(c, dim=(2, 3), keepdim=True) for c in control]

                for idx, item in enumerate(control):
                    target = None
                    if param.control_model_type.is_controlnet:
                        target = total_controlnet_embedding
                    if param.control_model_type == ControlModelType.T2I_Adapter:
                        target = total_t2i_adapter_embedding
                    if target is not None:
                        # The first unit's residual is a fresh tensor: take it instead of adding it to 0.0.
                        target[idx] = item if isinstance(target[idx], float) and target[idx] == 0.0 else item + target[idx]

            # Replace x_t to support inpaint models
            last_inpaint_param = None
            for param in outer.control_params:
                if not isinstance(param.used_hint_cond, torch.Tensor):
                    continue
                if param.used_hint_cond.ndim < 2 or param.used_hint_cond.shape[1] != 4:
                    continue
                if x.shape[1] != 9:
                    continue
                if param.guidance_stopped or param.disabled_by_hr_option(is_in_high_res_fix):
                    continue
                if param.used_hint_inpaint_hijack is None:
                    outer.prepare_inpaint_hint(process, param)
                param.used_hint_inpaint_hijack = param.used_hint_inpaint_hijack.to(
                    device=x.device, dtype=x.dtype
                )
                x = torch.cat([x[:, :4, :, :], batch_rows(param.used_hint_inpaint_hijack, x.shape[0])], dim=1)
                last_inpaint_param = param

            if outer.refresh_vae_hint_precision(process, last_inpaint_param):
                last_inpaint_param.used_hint_inpaint_hijack = last_inpaint_param.used_hint_inpaint_hijack.to(x)
                x = torch.cat([x[:, :4, :, :], batch_rows(last_inpaint_param.used_hint_inpaint_hijack, x.shape[0])], dim=1)

            # vram
            for param in outer.control_params:
                if param.control_model is not None:
                    if outer.lowvram:
                        param.control_model.to('cpu')

            # A1111 fix for medvram.
            if shared.cmd_opts.medvram or (shared.cmd_opts.medvram_sdxl and is_sdxl):
                try:
                    # Trigger the register_forward_pre_hook
                    outer.sd_ldm.model()
                except Exception as e:
                    logger.debug("register_forward_pre_hook")
                    logger.debug(e)

            # Clear attention and AdaIn cache
            for module in outer.attn_module_list:
                module.bank = []
                module.style_cfgs = []
            for module in outer.gn_module_list:
                module.mean_bank = []
                module.var_bank = []
                module.style_cfgs = []

            # Handle attention and AdaIn control
            for param in outer.control_params:
                if param.guidance_stopped or param.disabled_by_hr_option(self.is_in_high_res_fix):
                    continue

                if param.used_hint_cond_latent is None:
                    continue

                if param.control_model_type not in [ControlModelType.AttentionInjection]:
                    continue

                ref_latent = batch_rows(param.used_hint_cond_latent, x.shape[0])
                ref_xt = predict_q_sample(outer.sd_ldm, ref_latent, torch.round(timesteps.float()).long(), outer.noise_like(ref_latent))

                # Inpaint Hijack
                if x.shape[1] == 9:
                    ref_xt = torch.cat([
                        ref_xt,
                        torch.zeros_like(ref_xt)[:, 0:1, :, :],
                        ref_latent
                    ], dim=1)

                outer.current_style_fidelity = float(param.preprocessor['threshold_a'])
                outer.current_style_fidelity = max(0.0, min(1.0, outer.current_style_fidelity))

                if is_sdxl:
                    # sdxl's attention hacking is highly unstable.
                    # We have no other methods but to reduce the style_fidelity a bit.
                    # By default, 0.5 ** 3.0 = 0.125
                    outer.current_style_fidelity = outer.current_style_fidelity ** 3.0

                if param.cfg_injection:
                    outer.current_style_fidelity = 1.0
                elif param.soft_injection or is_in_high_res_fix:
                    outer.current_style_fidelity = 0.0

                control_name = param.preprocessor['name']

                if control_name in ['reference_only', 'reference_adain+attn']:
                    outer.attention_auto_machine = AutoMachine.Write
                    outer.attention_auto_machine_weight = param.weight

                if control_name in ['reference_adain', 'reference_adain+attn']:
                    outer.gn_auto_machine = AutoMachine.Write
                    outer.gn_auto_machine_weight = param.weight

                if is_sdxl:
                    outer.original_forward(
                        x=ref_xt.to(devices.dtype_unet),
                        timesteps=timesteps.to(torch.float32),
                        context=context.to(devices.dtype_unet),
                        y=y
                    )
                else:
                    outer.original_forward(
                        x=ref_xt.to(devices.dtype_unet),
                        timesteps=timesteps.to(torch.float32),
                        context=context.to(devices.dtype_unet)
                    )

                outer.attention_auto_machine = AutoMachine.Read
                outer.gn_auto_machine = AutoMachine.Read

            return is_sdxl, x, context, cond_mark, total_controlnet_embedding, total_t2i_adapter_embedding, require_inpaint_hijack, is_in_high_res_fix

        def forward(self, x, timesteps=None, context=None, y=None, **kwargs):
            memo_slot = sd_unet_row_memo.claim()
            prefix = None
            recorded_state = None
            if memo_slot is not None and memo_slot.replay:
                prefix = sd_unet_row_memo.replay_prefix(memo_slot, (outer, self), x, context, y)
            if prefix is not None:
                # PAG replay of recorded rows: the inputs are the recorded call's rows and nothing the
                # control models see is perturbed, so reuse its control state instead of recomputing it.
                state, m = prefix.state, int(x.shape[0])

                def rows(t):
                    return sd_unet_row_memo.rows_of(t, prefix.rows, m)

                is_sdxl = state['is_sdxl']
                require_inpaint_hijack = state['require_inpaint_hijack']
                is_in_high_res_fix = state['is_in_high_res_fix']
                x = rows(state['x'])
                context = rows(state['context'])
                cond_mark = rows(state['cond_mark'])
                total_controlnet_embedding = [rows(t) for t in state['controlnet']]
                total_t2i_adapter_embedding = [rows(t) for t in state['t2i']]
                outer.current_c_indices = [i for i in state['c_indices'] if i < m]
                outer.current_uc_indices = [i for i in state['uc_indices'] if i < m]
                outer.model.cond_mark = cond_mark
                self.is_in_high_res_fix = is_in_high_res_fix
                outer.is_in_high_res_fix = is_in_high_res_fix
            else:
                raw_x, raw_context = x, context
                (is_sdxl, x, context, cond_mark, total_controlnet_embedding, total_t2i_adapter_embedding,
                 require_inpaint_hijack, is_in_high_res_fix) = prepare_control(self, x, timesteps, context, y, memo_slot)
                if sd_unet_row_memo.can_record(memo_slot, raw_x) and control_is_replayable():
                    recorded_state = dict(
                        is_sdxl=is_sdxl,
                        require_inpaint_hijack=require_inpaint_hijack,
                        is_in_high_res_fix=is_in_high_res_fix,
                        x=x,
                        context=context,
                        cond_mark=cond_mark,
                        controlnet=list(total_controlnet_embedding),
                        t2i=list(total_t2i_adapter_embedding),
                        c_indices=list(outer.current_c_indices),
                        uc_indices=list(outer.current_uc_indices),
                        encoder=None,
                    )
                    sd_unet_row_memo.attach_prefix(memo_slot, sd_unet_row_memo.Prefix((outer, self), raw_x, raw_context, y, recorded_state))

            # U-Net Encoder
            hs = []
            with th.no_grad():
                encoder = prefix.state['encoder'] if prefix is not None else None
                if encoder is not None:
                    # Nothing before the middle block differs in a PAG replay: resume from the recorded encoder rows.
                    hs = [rows(t) for t in encoder['hs']]
                    emb = rows(encoder['emb'])
                    total_t2i_adapter_embedding = [rows(t) for t in encoder['t2i']]
                    h = hs[-1]
                else:
                    t_emb = devices.cond_cast_unet(unet_timestep_embedding(timesteps, self.model_channels))
                    emb = self.time_embed(t_emb)

                    if is_sdxl:
                        assert y.shape[0] == x.shape[0]
                        emb = emb + self.label_emb(y)

                    h = x
                    for i, module in enumerate(self.input_blocks):
                        self.current_h_shape = (h.shape[0], h.shape[1], h.shape[2], h.shape[3])
                        h = module(h, emb, context)

                        t2i_injection = [3, 5, 8] if is_sdxl else [2, 5, 8, 11]

                        if i in t2i_injection:
                            h = aligned_adding(h, total_t2i_adapter_embedding.pop(0), require_inpaint_hijack)

                        hs.append(h)

                    # Hypertile draws tile layouts per wrapped encoder layer call; a replay must keep those draws.
                    if recorded_state is not None and not sd_unet_row_memo.hypertile_unet_enabled(getattr(outer.sd_ldm, 'model', None)):
                        recorded_state['encoder'] = dict(hs=list(hs), emb=emb, t2i=list(total_t2i_adapter_embedding))

                self.current_h_shape = (h.shape[0], h.shape[1], h.shape[2], h.shape[3])
                h = self.middle_block(h, emb, context)

            # U-Net Middle Block
            h = aligned_adding(h, total_controlnet_embedding.pop(), require_inpaint_hijack)

            if len(total_t2i_adapter_embedding) > 0 and is_sdxl:
                h = aligned_adding(h, total_t2i_adapter_embedding.pop(0), require_inpaint_hijack)

            # U-Net Decoder
            for i, module in enumerate(self.output_blocks):
                self.current_h_shape = (h.shape[0], h.shape[1], h.shape[2], h.shape[3])
                h = decoder_join(h, hs.pop(), total_controlnet_embedding.pop(), require_inpaint_hijack, is_sdxl)
                h = module(h, emb, context)

            # U-Net Output
            h = h.type(x.dtype)
            h = self.out(h)

            # The post-processing below converts eps -> x0 -> eps with the DDPM coefficients (about 14.6 at
            # t=999, where x0 = 14.6 * x_t - 14.6 * eps cancels). It runs in float32, like the sampler's own
            # eps/x0 conversions on its float32 latents, and rounds once to the UNet output dtype; in a
            # half-precision UNet dtype the rounded coefficients and products would perturb eps even where
            # x0 is left unchanged.
            out_dtype = h.dtype

            # Post-processing for color fix
            for param in outer.control_params:
                if param.used_hint_cond_latent is None:
                    continue
                if 'colorfix' not in param.preprocessor['name']:
                    continue
                if param.guidance_stopped or param.disabled_by_hr_option(is_in_high_res_fix):
                    continue

                k = int(param.preprocessor['threshold_a'])
                if is_in_high_res_fix:
                    k *= 2

                # Inpaint hijack
                xt = x[:, :4, :, :].float()
                eps = h.float()

                x0_origin = param.used_hint_cond_latent.float()
                t = torch.round(timesteps.float()).long()
                x0_prd = predict_start_from_noise(outer.sd_ldm, xt, t, eps)
                x0 = x0_prd - blur(x0_prd, k) + blur(x0_origin, k)

                if '+sharp' in param.preprocessor['name']:
                    detail_weight = float(param.preprocessor['threshold_b']) * 0.01
                    neg = detail_weight * blur(x0, k) + (1 - detail_weight) * x0
                    x0 = cond_mark * x0 + (1 - cond_mark) * neg

                eps_prd = predict_noise_from_start(outer.sd_ldm, xt, t, x0)

                w = max(0.0, min(1.0, float(param.weight)))
                h = (eps_prd * w + eps * (1 - w)).to(out_dtype)

            # Post-processing for restore
            for param in outer.control_params:
                if param.used_hint_cond_latent is None:
                    continue
                if 'inpaint_only' not in param.preprocessor['name']:
                    continue
                if param.used_hint_cond.shape[1] != 4:
                    continue
                if param.guidance_stopped or param.disabled_by_hr_option(is_in_high_res_fix):
                    continue

                # Inpaint hijack
                xt = x[:, :4, :, :].float()
                eps = h.float()

                mask = param.used_hint_cond[:, 3:4, :, :].float()
                mask = torch.nn.functional.max_pool2d(mask, (10, 10), stride=(8, 8), padding=1)

                x0_origin = param.used_hint_cond_latent.float()
                t = torch.round(timesteps.float()).long()
                x0_prd = predict_start_from_noise(outer.sd_ldm, xt, t, eps)
                x0 = x0_prd * mask + x0_origin * (1 - mask)
                eps_prd = predict_noise_from_start(outer.sd_ldm, xt, t, x0)

                w = max(0.0, min(1.0, float(param.weight)))
                h = (eps_prd * w + eps * (1 - w)).to(out_dtype)

            return h

        def move_all_control_model_to_cpu():
            for param in getattr(outer, 'control_params', []) or []:
                if isinstance(param.control_model, torch.nn.Module):
                    param.control_model.to("cpu")

        def forward_webui(self, x, timesteps=None, context=None, y=None, **kwargs):
            # webui will handle other compoments
            # Disabled/no-unit execution calls the captured bound baseline
            # without forwarding the wrapper's bound self a second time.
            if not outer.control_params:
                return outer.original_forward(x, timesteps=timesteps, context=context, y=y, **kwargs)
            if not outer.sampling_active:
                # Outside this hook's process.sample(): a hook leaked by a failed
                # generation (postprocess never ran), or a caller that bypassed
                # ControlNet's sample wrapper. Never apply stale control here.
                if not outer._warned_outside_sampling:
                    outer._warned_outside_sampling = True
                    logger.warning("ControlNet: UNet called outside the hooked process.sample(); control is not applied to this call.")
                return outer.original_forward(x, timesteps=timesteps, context=context, y=y, **kwargs)
            try:
                if shared.cmd_opts.lowvram:
                    lowvram.send_everything_to_cpu()
                return forward(self, x, timesteps=timesteps, context=context, y=y, **kwargs)
            except Exception as e:
                move_all_control_model_to_cpu()
                raise e
            finally:
                if outer.lowvram:
                    move_all_control_model_to_cpu()

        def hacked_basic_transformer_inner_forward(self, _baseline, x, context=None):
            x_norm1 = self.norm1(x)
            self_attn1 = None
            if self.disable_self_attn:
                # Do not use self-attention
                self_attn1 = self.attn1(x_norm1, context=context)
            else:
                # Use self-attention
                self_attention_context = x_norm1
                if outer.attention_auto_machine == AutoMachine.Write:
                    if outer.attention_auto_machine_weight > self.attn_weight:
                        self.bank.append(self_attention_context.detach().clone())
                        self.style_cfgs.append(outer.current_style_fidelity)
                if outer.attention_auto_machine == AutoMachine.Read:
                    if len(self.bank) > 0:
                        style_cfg = sum(self.style_cfgs) / float(len(self.style_cfgs))
                        self_attn1_uc = self.attn1(x_norm1, context=torch.cat([self_attention_context] + self.bank, dim=1))
                        self_attn1_c = self_attn1_uc.clone()
                        if len(outer.current_uc_indices) > 0 and style_cfg > 1e-5:
                            self_attn1_c[outer.current_uc_indices] = self.attn1(
                                x_norm1[outer.current_uc_indices],
                                context=self_attention_context[outer.current_uc_indices])
                        self_attn1 = style_cfg * self_attn1_c + (1.0 - style_cfg) * self_attn1_uc
                    self.bank = []
                    self.style_cfgs = []
                if self_attn1 is None:
                    self_attn1 = self.attn1(x_norm1, context=self_attention_context)

            x = self_attn1.to(x.dtype) + x
            x = self.attn2(self.norm2(x), context=context) + x
            x = self.ff(self.norm3(x)) + x
            return x

        def hacked_group_norm_forward(self, baseline, *args, **kwargs):
            eps = 1e-6
            x = baseline(*args, **kwargs)
            y = None
            if outer.gn_auto_machine == AutoMachine.Write:
                if outer.gn_auto_machine_weight > self.gn_weight:
                    var, mean = torch.var_mean(x, dim=(2, 3), keepdim=True, correction=0)
                    self.mean_bank.append(mean)
                    self.var_bank.append(var)
                    self.style_cfgs.append(outer.current_style_fidelity)
            if outer.gn_auto_machine == AutoMachine.Read:
                if len(self.mean_bank) > 0 and len(self.var_bank) > 0:
                    style_cfg = sum(self.style_cfgs) / float(len(self.style_cfgs))
                    var, mean = torch.var_mean(x, dim=(2, 3), keepdim=True, correction=0)
                    std = torch.maximum(var, torch.zeros_like(var) + eps) ** 0.5
                    mean_acc = sum(self.mean_bank) / float(len(self.mean_bank))
                    var_acc = sum(self.var_bank) / float(len(self.var_bank))
                    std_acc = torch.maximum(var_acc, torch.zeros_like(var_acc) + eps) ** 0.5
                    y_uc = (((x - mean) / std) * std_acc) + mean_acc
                    y_c = y_uc.clone()
                    if len(outer.current_uc_indices) > 0 and style_cfg > 1e-5:
                        y_c[outer.current_uc_indices] = x.to(y_c.dtype)[outer.current_uc_indices]
                    y = style_cfg * y_c + (1.0 - style_cfg) * y_uc
                self.mean_bank = []
                self.var_bank = []
                self.style_cfgs = []
            if y is None:
                y = x
            return y.to(x.dtype)

        active_owner = getattr(model, "_controlnet_forward_hook_owner", None)
        active_wrapper = getattr(model, "_controlnet_forward_hook_wrapper", None)
        if active_owner is outer._forward_hook_owner_token:
            # hook() may be called twice for one owner, but never wrap or
            # overwrite a callable another actor installed above our wrapper.
            if model.forward is not active_wrapper:
                raise RuntimeError("ControlNet UNet forward changed while this hook still owns it")
            outer.original_forward = model._controlnet_forward_hook_baseline
            outer._forward_hook_wrapper = active_wrapper
        elif active_owner is not None:
            raise RuntimeError("ControlNet UNet forward hook is owned by another live hook")
        else:
            outer.original_forward = model.forward
            wrapper = forward_webui.__get__(model, UNetModel)
            model._controlnet_forward_hook_baseline = outer.original_forward
            model._controlnet_forward_hook_owner = outer._forward_hook_owner_token
            model._controlnet_forward_hook_wrapper = wrapper
            # Restore by resource, not by Script instance: txt2img and img2img
            # have separate Script instances, and postprocess (the normal
            # restore point) never runs when a generation raises.
            model._controlnet_forward_hook_restore = outer.restore
            outer._forward_hook_wrapper = wrapper
            model.forward = wrapper

        if self._restore_process_sample is None:
            retired = False
            original_sample = process.sample
            missing = object()
            original_override = vars(process).get('sample', missing)
            original_alias = vars(process).get('sample_before_CN_hack', missing)
            install_alias = getattr(process, 'sample_before_CN_hack', None) is None

            def restore_sample():
                nonlocal retired
                retired = True
                if vars(process).get('sample') is process_sample:
                    if original_override is missing:
                        del process.sample
                    else:
                        process.sample = original_override
                if install_alias and vars(process).get('sample_before_CN_hack') is original_sample:
                    if original_alias is missing:
                        del process.sample_before_CN_hack
                    else:
                        process.sample_before_CN_hack = original_alias

            self._restore_process_sample = restore_sample
            if install_alias:
                process.sample_before_CN_hack = original_sample
            process.sample = process_sample

        if model_is_sdxl:
            register_schedule(sd_ldm)
            outer.revision_q_sampler = AbstractLowScaleModel()

        need_attention_hijack = any(
            param.control_model_type == ControlModelType.AttentionInjection for param in outer.control_params)

        restore_secondary_hijacks(model)
        if need_attention_hijack:
            registered = model._controlnet_secondary_hijacks = {}

            def bind_reference(module, method, replacement, bank_fields):
                key = (module, method)
                if key in registered:
                    return
                baseline = getattr(module, method)
                had_override = method in vars(module)
                owner = outer

                def forward(*args, **kwargs):
                    # An idle UNet or a foreign wrapper retaining this callable must take the ordinary block path.
                    if owner is None or not owner.sampling_active:
                        return baseline(*args, **kwargs)
                    return replacement(module, baseline, *args, **kwargs)

                def restore():
                    nonlocal owner, replacement
                    owner = replacement = None
                    if vars(module).get(method) is forward:
                        if had_override:
                            setattr(module, method, baseline)
                        else:
                            delattr(module, method)
                    for field in bank_fields:
                        getattr(module, field).clear()

                registered[key] = restore
                setattr(module, method, forward)

            attn_modules = [module for module in torch_dfs(model) if isinstance(module, BasicTransformerBlock) or isinstance(module, BasicTransformerBlockSGM)]
            attn_modules = sorted(attn_modules, key=lambda x: - x.norm1.normalized_shape[0])

            for i, module in enumerate(attn_modules):
                module.bank = []
                module.style_cfgs = []
                bind_reference(module, '_forward', hacked_basic_transformer_inner_forward, ('bank', 'style_cfgs'))
                module.attn_weight = float(i) / float(len(attn_modules))

            gn_modules = [model.middle_block]
            model.middle_block.gn_weight = 0

            if model_is_sdxl:
                input_block_indices = [4, 5, 7, 8]
                output_block_indices = [0, 1, 2, 3, 4, 5]
            else:
                input_block_indices = [4, 5, 7, 8, 10, 11]
                output_block_indices = [0, 1, 2, 3, 4, 5, 6, 7]

            for w, i in enumerate(input_block_indices):
                module = model.input_blocks[i]
                module.gn_weight = 1.0 - float(w) / float(len(input_block_indices))
                gn_modules.append(module)

            for w, i in enumerate(output_block_indices):
                module = model.output_blocks[i]
                module.gn_weight = float(w) / float(len(output_block_indices))
                gn_modules.append(module)

            for i, module in enumerate(gn_modules):
                module.mean_bank = []
                module.var_bank = []
                module.style_cfgs = []
                bind_reference(module, 'forward', hacked_group_norm_forward, ('mean_bank', 'var_bank', 'style_cfgs'))
                module.gn_weight *= 2

            outer.attn_module_list = attn_modules
            outer.gn_module_list = gn_modules
        else:
            outer.attn_module_list = []
            outer.gn_module_list = []

        scripts.script_callbacks.on_cfg_denoiser(self.guidance_schedule_handler)

    def restore(self):
        if self._restore_process_sample is not None:
            self._restore_process_sample()
            self._restore_process_sample = None
        scripts.script_callbacks.remove_callbacks_for_function(self.guidance_schedule_handler)
        clear_all_lllite()
        clear_all_ip_adapter()
        for param in self.control_params or []:
            release = getattr(getattr(param, "control_model", None), "release_request_state", None)
            if callable(release):
                release()

        model = self.model
        if model is not None and getattr(model, "_controlnet_forward_hook_owner", None) is self._forward_hook_owner_token:
            wrapper = getattr(model, "_controlnet_forward_hook_wrapper", None)
            # Only detach the wrapper installed by this owner. If another actor
            # changed model.forward, leave that live callable untouched.
            if model.forward is wrapper and wrapper is self._forward_hook_wrapper:
                restore_secondary_hijacks(model)
                model.forward = model._controlnet_forward_hook_baseline
                del model._controlnet_forward_hook_baseline
                del model._controlnet_forward_hook_owner
                del model._controlnet_forward_hook_wrapper
                del model._controlnet_forward_hook_restore
        self._forward_hook_wrapper = None
        self.control_params = None
        self.process = None

    @staticmethod
    def restore_leaked(model):
        """Restore the hook any UnetHook left on `model`, whichever Script
        instance installed it (e.g. a generation that raised before postprocess)."""
        restore = getattr(model, "_controlnet_forward_hook_restore", None)
        if restore is not None:
            restore()
