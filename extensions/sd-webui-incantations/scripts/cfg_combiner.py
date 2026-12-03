import logging
import math
from types import MethodType
import torch
import torch.nn.functional as F
from modules import script_callbacks
from modules.script_callbacks import CFGDenoiserParams
from modules.processing import StableDiffusionProcessing
from modules.sd_samplers_cfg_denoiser import STOCK_COMBINE_DENOISED
from scripts.ui_wrapper import UIWrapper, cond_crossattn
from scripts.incant_utils import timing

logger = logging.getLogger(__name__)
_SANF_KERNEL_CACHE = {}

# Infotext key recording how PAG SANF treated a replaced CFG combiner. The only combine_denoised override in this
# tree is Dynamic Thresholding's CustomCFGDenoiser, so a combiner other than the core's is Dynamic Thresholding.
SANF_NOTE_KEY = "PAG SANF note"
SANF_NOTE_OVERRIDES_DT = "Dynamic thresholding overridden by PAG SANF"


def is_stock_combiner(combine_denoised):
        """True when combine_denoised is the core CFGDenoiser's own method, not an extension's override."""
        return type(combine_denoised) is MethodType and combine_denoised.__func__ is STOCK_COMBINE_DENOISED


def sanf_gaussian_blur3(x):
        """Small cached 3x3 Gaussian blur for PAG SANF saliency maps."""
        squeeze_batch = x.ndim == 3
        x_in = x.unsqueeze(0) if squeeze_batch else x
        if min(x_in.shape[-2:]) < 2:
            return x
        channels = x_in.shape[-3]
        key = (x_in.device, x_in.dtype, channels)
        kernel = _SANF_KERNEL_CACHE.get(key)
        if kernel is None:
                coords = torch.arange(-1, 2, device=x_in.device, dtype=torch.float32)
                gaussian_1d = torch.exp(-0.5 * coords.pow(2)).to(dtype=x_in.dtype)
                gaussian_1d = gaussian_1d / gaussian_1d.sum()
                base = torch.mm(gaussian_1d[:, None], gaussian_1d[None, :])
                kernel = base.expand(channels, 1, 3, 3).contiguous()
                _SANF_KERNEL_CACHE[key] = kernel
        x_blur = F.conv2d(F.pad(x_in, (1, 1, 1, 1), mode='reflect'), kernel, groups=channels)
        return x_blur.squeeze(0) if squeeze_batch else x_blur


def _sanf_guidance_blend(cfg_x, pag_x):
        """Select CFG or PAG guidance by SANF saliency without extra stacking."""
        omega_rt = sanf_gaussian_blur3(cfg_x.abs()).float()
        omega_rs = sanf_gaussian_blur3(pag_x.abs()).float()
        soft_rt = torch.softmax(omega_rt, dim=0)
        soft_rs = torch.softmax(omega_rs, dim=0)

        # The previous 2-way stack + argmax path selected CFG on ties because
        # index 0 won. Keep that behavior while avoiding the stack/reduction.
        return torch.where(soft_rt >= soft_rs, cfg_x, pag_x)


class CFGCombinerScript(UIWrapper):
        """Owns GB10 Incantations CFG denoiser composition.

        PAG needs to change A1111's ``CFGDenoiser.combine_denoised`` result.
        The abandoned upstream extension used A1111's generic patch stack and
        attempted to unpatch on every denoiser callback.  That made ownership
        unclear and could bypass wrappers from quality-critical extensions such
        as Dynamic Thresholding / CFG-Fix.

        GB10 keeps this lifecycle explicit:
        - capture the currently-installed combine_denoised callable once
        - install one wrapper for the active batch
        - delegate base CFG to the captured callable so external wrappers still
          compose
        - restore only if the denoiser still points at our exact wrapper
        """
        # Setup menu ui detail
        def setup_ui(self, is_img2img):
            return []

        def process_batch(self, p: StableDiffusionProcessing, *args, **kwargs):
            """Register only when PAG state exists for this batch.

            The combiner is a no-op without PAG parameters, but registering it
            anyway adds a CFG denoiser callback on every sampler step and
            patches ``combine_denoised`` on the first step. Skipping that
            inactive path preserves output semantics and removes avoidable
            per-step Python work for normal generations.
            """
            logger.debug("CFGCombinerScript process_batch")
            self.remove_callbacks()
            if not getattr(p, 'incant_cfg_params', None) or p.incant_cfg_params.get('pag_params') is None:
                return
            def cfg_denoise_callback(params):
                return self.on_cfg_denoiser_callback(params, p.incant_cfg_params, p.extra_generation_params)

            script_callbacks.on_cfg_denoiser(self.track_callback(cfg_denoise_callback))
            logger.debug('Hooked CFG combiner callback')

        def postprocess_batch(self, p: StableDiffusionProcessing, *args, **kwargs):
            logger.debug("CFGCombinerScript postprocess_batch")
            cfg_dict = getattr(p, 'incant_cfg_params', None)
            cfg_timings = (cfg_dict or {}).get("openclaw_extension_timings")
            if cfg_timings:
                timing.merge_into_processing(p, "Incantations.CFGCombinerScript", cfg_timings)
                cfg_dict["openclaw_extension_timings"] = {}
            self.restore_cfg_denoiser(cfg_dict)
            self.remove_callbacks()

        def on_cfg_denoiser_callback(self, params: CFGDenoiserParams, cfg_dict: dict, generation_params: dict):
            """Callback for when the CFG denoiser is available.

            Installs one owned wrapper for the batch. Later callbacks for the
            same denoiser reuse the wrapper and only observe the mutable state
            in cfg_dict / pag_params.
            """
            self.patch_cfg_denoiser(params.denoiser, cfg_dict, generation_params)

        def patch_cfg_denoiser(self, denoiser, cfg_dict: dict, generation_params: dict):
            """Install the GB10 combine_denoised wrapper once for this denoiser.

            generation_params is the request's extra_generation_params; the wrapper records there what PAG SANF
            did with a replaced CFG combiner.
            """
            if not cfg_dict:
                    logger.error("Unable to patch CFG Denoiser, no dict passed as cfg_dict")
                    return
            if not denoiser:
                    logger.error("Unable to patch CFG Denoiser, denoiser is None")
                    return

            wrapped = cfg_dict.get('wrapped_combine_denoised')
            if cfg_dict.get('denoiser') is denoiser and wrapped is not None and denoiser.combine_denoised is wrapped:
                    return

            if cfg_dict.get('denoiser') is not None and cfg_dict.get('denoiser') is not denoiser:
                    self.restore_cfg_denoiser(cfg_dict)

            original_func = denoiser.combine_denoised

            def gb10_combine_denoised(x_out, conds_list, uncond, cond_scale):
                    return combine_denoised_pass_conds_list(
                            x_out,
                            conds_list,
                            uncond,
                            cond_scale,
                            original_func=original_func,
                            cfg_dict=cfg_dict,
                            generation_params=generation_params,
                    )

            gb10_combine_denoised.__name__ = 'gb10_incantations_combine_denoised'
            denoiser.combine_denoised = gb10_combine_denoised
            cfg_dict['denoiser'] = denoiser
            cfg_dict['original_combine_denoised'] = original_func
            cfg_dict['wrapped_combine_denoised'] = gb10_combine_denoised

        def restore_cfg_denoiser(self, cfg_dict = None):
            """Restore combine_denoised if it still points at our exact wrapper.

            If another extension has wrapped our wrapper after installation,
            do not clobber it. That is safer than blindly restoring and deleting
            someone else's outer wrapper.
            """
            if cfg_dict is None:
                    return
            denoiser = cfg_dict.get('denoiser')
            original = cfg_dict.get('original_combine_denoised')
            wrapped = cfg_dict.get('wrapped_combine_denoised')
            if denoiser is None or original is None or wrapped is None:
                    return

            if getattr(denoiser, 'combine_denoised', None) is wrapped:
                    denoiser.combine_denoised = original
            else:
                    logger.warning("Not restoring combine_denoised because another wrapper replaced the GB10 wrapper")

            cfg_dict['denoiser'] = None
            cfg_dict['original_combine_denoised'] = None
            cfg_dict['wrapped_combine_denoised'] = None


def _active_pag(pag_params):
        return (
            pag_params.pag_active
            and pag_params.pag_start_step <= pag_params.step <= pag_params.pag_end_step
            and not pag_params.pag_scale <= 0
        )


def _sanf_replaces_owned_combiner(original_func, x_out, conds_list, uncond, uncond_tensor, cond_scale, pag_params):
        if type(original_func) is not MethodType:
                return False
        function = original_func.__func__
        stock = function is STOCK_COMBINE_DENOISED
        capability = getattr(function, "_openclaw_sanf_replacement", None)
        if not stock and (type(capability) is not tuple or len(capability) != 2 or capability[0] is not function):
                return False
        if not pag_params.pag_sanf or not _active_pag(pag_params):
                return False

        # Restrict work elimination to ordinary finite scalar guidance and
        # full, well-formed CFG/pag batches. Let the captured combiner handle
        # unsupported inputs and its normal errors.
        pag_x_out = pag_params.pag_x_out
        if (
            type(x_out) is not torch.Tensor
            or x_out.ndim != 4
            or x_out.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or x_out.device.type not in ("cpu", "cuda")
            or not all(x_out.shape)
            or type(pag_x_out) is not torch.Tensor
            or pag_x_out.device != x_out.device
            or pag_x_out.dtype != x_out.dtype
            or uncond_tensor.ndim == 0
            or type(cond_scale) is not float
            or not math.isfinite(cond_scale)
            or type(pag_params.pag_scale) is not float
            or not math.isfinite(pag_params.pag_scale)
        ):
                return False
        n_uncond = uncond_tensor.shape[0]
        n_cond = x_out.shape[0] - n_uncond
        if (
            n_uncond <= 0 or n_cond <= 0
            or pag_x_out.shape != (n_cond, *x_out.shape[1:])
            or type(conds_list) not in (list, tuple)
            or len(conds_list) != n_uncond
            or (stock and getattr(uncond, "shape", None) != uncond_tensor.shape)
        ):
                return False
        for conds in conds_list:
                if type(conds) not in (list, tuple):
                        return False
                for cond in conds:
                        if type(cond) not in (list, tuple) or len(cond) != 2:
                                return False
                        index, weight = cond
                        if type(index) is not int or not 0 <= index < n_cond or type(weight) is not float or not math.isfinite(weight):
                                return False
        return stock or capability[1](original_func.__self__)


def combine_denoised_pass_conds_list(x_out, conds_list, uncond, cond_scale, *, original_func, cfg_dict, generation_params):
        """Owned combine_denoised wrapper adding PAG guidance.

        The captured original_func is intentionally called for the base CFG path
        so Dynamic Thresholding / CFG-Fix and similar extensions can still
        rescale the base CFG result before PAG is added.

        PAG SANF rebuilds the CFG term from the raw model outputs. A complete
        SANF call can skip discarded work from a recognized owned combiner.
        Other wrappers run first, preserving their side effects.
        """
        pag_params = cfg_dict.get('pag_params')
        if pag_params is None:
                return original_func(x_out, conds_list, uncond, cond_scale)

        # SDXL passes dict conditioning here; keep the original object for
        # the captured combiner, but use the cross-attention tensor for
        # shape/index math in GB10's PAG/SANF path.
        uncond_tensor = cond_crossattn(uncond)
        if uncond_tensor is None:
                raise RuntimeError("GB10 CFG combiner could not derive unconditional tensor")
        denoised_uncond = x_out[-uncond_tensor.shape[0]:]
        timings = cfg_dict.setdefault("openclaw_extension_timings", {})

        # Build the base CFG result by delegating to the captured original combiner.
        # This is intentionally important for compatibility with extensions such
        # as Dynamic Thresholding / CFG-Fix, which wrap combine_denoised to rescale
        # the CFG result. Older local code recomputed CFG here and accidentally
        # bypassed those wrappers whenever PAG was active.
        denoised = None
        if not _sanf_replaces_owned_combiner(original_func, x_out, conds_list, uncond, uncond_tensor, cond_scale, pag_params):
                with timing.timed(timings, "combine_original"):
                        denoised = original_func(x_out, conds_list, uncond, cond_scale)

        pag_x_out = pag_params.pag_x_out
        pag_scale = pag_params.pag_scale
        if not _active_pag(pag_params):
                return denoised
        if pag_x_out is None:
                logger.warning("PAG was requested but no PAG denoised output is available; using base CFG only")
                return denoised

        # The PAG pass evaluates exactly the cond rows, which lead x_out.
        n_cond = x_out.shape[0] - uncond_tensor.shape[0]
        if pag_x_out.shape[0] != n_cond:
                raise RuntimeError(f"PAG output has {pag_x_out.shape[0]} rows, expected the {n_cond} cond rows of x_out")

        # Dynamic Thresholding can be composed cleanly with the base CFG path above.
        # PAG SANF replaces the CFG contribution with a saliency-selected CFG/PAG
        # blend, so it cannot faithfully preserve a dynamically-thresholded base.
        # In that case keep the previous SANF behavior and record in the infotext
        # that the replaced combiner did not apply.
        use_saliency_map = pag_params.pag_sanf
        if use_saliency_map:
                if not is_stock_combiner(original_func):
                        generation_params[SANF_NOTE_KEY] = SANF_NOTE_OVERRIDES_DT
                denoised = denoised_uncond.clone()

        ### Add PAG guidance on top of the base CFG result
        for i, conds in enumerate(conds_list):
                for cond_index, weight in conds:
                        pag_delta = x_out[cond_index] - pag_x_out[cond_index]
                        pag_x = pag_delta * (weight * pag_scale)

                        if not use_saliency_map:
                                with timing.timed(timings, "combine_pag_blend"):
                                        denoised[i] += pag_x
                                continue

                        # Saliency Adaptive Noise Fusion arXiv.2311.10329v5
                        with timing.timed(timings, "combine_sanf_blend"):
                                model_delta = x_out[cond_index] - denoised_uncond[i]
                                sal_cfg = _sanf_guidance_blend(model_delta * (weight * cond_scale), pag_x)
                                denoised[i] += sal_cfg

        return denoised
