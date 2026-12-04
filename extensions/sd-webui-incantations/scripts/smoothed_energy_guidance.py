import logging
import weakref
from os import environ
import functools
import math

from modules import headless_ui as gr

from modules import script_callbacks, shared
from modules.openclaw_cuda_graphs import instance_overrides
from modules.script_callbacks import CFGDenoiserParams
from modules.processing import StableDiffusionProcessing

from modules.sd_sampler_step import sampler_step
from scripts.ui_wrapper import UIWrapper, cond_crossattn, xyz_field_setter
from scripts.incant_utils import module_hooks, timing

import torch
from torch.nn import functional as F

logger = logging.getLogger(__name__)
logger.setLevel(environ.get("SD_WEBUI_LOG_LEVEL", logging.INFO))

"""
An unofficial implementation of "Smoothed Energy Guidance for SDXL" for Automatic1111 WebUI.

@article{hong2024smoothed,
  title={Smoothed Energy Guidance: Guiding Diffusion Models with Reduced Energy Curvature of Attention},
  author={Hong, Susung},
  journal={arXiv preprint arXiv:2408.00760},
  year={2024}
}

Parts of the code are based off the author's official implementation at https://github.com/SusungHong/SEG-SDXL

Author: v0xie
GitHub URL: https://github.com/v0xie/sd-webui-incantations

"""


class SEGStateParams:
        def __init__(self):
                self.seg_active: bool = False
                self.seg_blur_sigma: float = 1.0
                # Blur sigmas above this are the infinite blur (a global mean); the UI's 11.0 maximum is one.
                self.seg_blur_threshold: float = 10.5
                self.seg_start_step: int = 0
                self.seg_end_step: int = 150
                self.crossattn_modules = [] # the hooked middle-block self-attention modules
                self.openclaw_extension_timings = {}
                # Set by the cfg_denoiser callback of a step that blurs: the step's CFGDenoiserParams (its .x is
                # the CFG batch [cond rows, uncond rows] the UNet calls slice) and its cond row count.
                self.denoiser_params = None
                self.n_cond = 0
                # (cond rows, rows) of the UNet call in progress, set around each call of the denoiser's inner model.
                self.call_rows = None


def cfg_row_counts(text_cond, text_uncond):
        """(cond rows, uncond rows) of A1111's CFG batch from CFGDenoiserParams' conditioning (tensor or SDXL dict)."""
        return int(cond_crossattn(text_cond).shape[0]), int(cond_crossattn(text_uncond).shape[0])


def seg_attention_grid(seq_len, latent_height, latent_width):
        """(rows, cols) of the token grid of a UNet attention layer with seq_len tokens (seq index row * cols + col).

        latent_height and latent_width are the size of the latent the UNet call denoises (the CFG batch's own
        shape, so a hires pass, cropped or not, uses its real latent). Every downsample is a stride-2 conv with
        padding 1, i.e. ceil(n / 2) per side, so the layer's grid is the level of that chain with seq_len tokens.
        Sizes that are not multiples of 64 make that grid's aspect differ from the image's (1080x1920: 34x60, not
        30x68). Returns None when no level has seq_len tokens: the layer's tokens were split (hypertile tiles).
        """
        rows, cols = latent_height, latent_width
        while rows * cols > seq_len and rows * cols > 1:
                rows, cols = (rows + 1) // 2, (cols + 1) // 2
        return (rows, cols) if rows * cols == seq_len else None


def cfg_call_rows(x_in, x, n_cond):
        """(cond rows, rows) of a UNet call on x = rows [start, start + rows) of the step's CFG batch x_in.

        A1111 calls the UNet on row slices of x_in: the whole batch, or (batch_cond_uncond off, prompts and
        negative prompts of different token lengths) chunks of it, cond rows first. Returns None when x is not
        such a slice (an extension calling the inner model on tensors of its own).
        """
        if x_in is None or not isinstance(x, torch.Tensor) or x.ndim != x_in.ndim or x.shape[1:] != x_in.shape[1:]:
                return None
        if x.untyped_storage().data_ptr() != x_in.untyped_storage().data_ptr() or x.stride() != x_in.stride():
                return None
        start, remainder = divmod(x.storage_offset() - x_in.storage_offset(), x_in.stride(0))
        rows = x.shape[0]
        if remainder or start < 0 or start + rows > x_in.shape[0]:
                return None
        return max(0, min(rows, n_cond - start)), rows


def _blur_seg_uncond_queries(output, n_cond, *, heads, head_dim, downscale_h, downscale_w, kernel_size, sigma, is_inf_blur):
        """Blur the queries of the uncond rows ``[n_cond:]`` of a full CFG batch (legacy GB10 SEG, tuned behavior).

        A1111 orders the CFG batch [cond rows, uncond rows]; legacy SEG blurs the uncond rows, so CFG pushes
        away from the smoothed-attention uncond prediction. With one cond row per uncond row (no AND prompts)
        this is exactly the tail half of the batch. n_cond is the cond row count of the UNet call.
        output is the to_q result (batch, H*W, heads*head_dim) with seq index h*W + w. It is a fresh
        tensor owned by the hook, so the blurred rows are written into it in place (one rounding copy,
        no concatenated copy of the batch) and it is returned.
        """
        n_blur = output.shape[0] - n_cond
        q_blur = output[n_cond:]
        if is_inf_blur:
                seq_len = downscale_h * downscale_w
                q_blur = q_blur.view(n_blur, -1, heads, head_dim).transpose(1, 2)
                q_blur = q_blur.permute(0, 1, 3, 2).reshape(
                        n_blur * heads, head_dim, downscale_h, downscale_w
                )
                q_blur = gaussian_blur_inf(q_blur)
                q_blur = q_blur.reshape(n_blur, heads, head_dim, seq_len)
                q_blur = q_blur.view(n_blur, heads * head_dim, seq_len).transpose(1, 2)
        else:
                q_blur = _gaussian_blur_queries_fp32(q_blur, downscale_h, downscale_w, kernel_size, sigma)
        # Every value is computed from output before this write; copy_ rounds like .to(output.dtype).
        output[n_cond:].copy_(q_blur)
        return output


class SEGExtensionScript(UIWrapper):
        def __init__(self):
                super().__init__()
                self._seg_hooked_modules = []
                self._hooked_unet = None
                self._hooked_inner_model = None

        # Setup menu ui detail
        def setup_ui(self, is_img2img) -> list:
                with gr.Accordion('Smoothed Energy Guidance', open=False):
                        active = gr.Checkbox(value=False, default=False, label="SEG Active", elem_id='seg_active', info="Recommended to keep CFG Scale fixed at 3.0, use Sigma to adjust.")
                        with gr.Row():
                                seg_blur_sigma = gr.Slider(value = 11.0, minimum = 0.0, maximum = 11.0, step = 0.5, label="SEG Blur Sigma", elem_id = 'seg_blur_sigma', info="Exponential (2^n). Values >= 11 are infinite blur")
                        with gr.Row():
                                start_step = gr.Slider(value = 0, minimum = 0, maximum = 150, step = 1, label="SEG Start Step", elem_id = 'seg_start_step', info="")
                                end_step = gr.Slider(value = 150, minimum = 0, maximum = 150, step = 1, label="SEG End Step", elem_id = 'seg_end_step', info="")

                self.infotext_fields = [
                        (active, lambda d: gr.Checkbox.update(value='SEG Active' in d)),
                        (seg_blur_sigma, 'SEG Blur Sigma'),
                        (start_step, 'SEG Start Step'),
                        (end_step, 'SEG End Step'),
                ]
                return [active, seg_blur_sigma, start_step, end_step]

        def process_batch(self, p: StableDiffusionProcessing, *args, **kwargs):
               self.seg_process_batch(p, *args, **kwargs)

        def seg_process_batch(self, p: StableDiffusionProcessing, active, seg_blur_sigma, start_step, end_step, *args, **kwargs):
                # Clean previous hook handles and callbacks before registering this batch (a failed
                # generation skips postprocess_batch, and an inactive batch registers nothing new).
                self.remove_all_hooks()
                self.remove_callbacks()
                p.incant_cfg_params['seg_params'] = None

                active = getattr(p, "seg_active", active)
                if active is False:
                        return
                seg_blur_sigma = getattr(p, "seg_blur_sigma", seg_blur_sigma)
                if seg_blur_sigma == 0.0:
                        logger.info("SEG Blur Sigma is 0, skipping SEG")
                        return
                start_step = getattr(p, "seg_start_step", start_step)
                end_step = getattr(p, "seg_end_step", end_step)

                if active:
                        p.extra_generation_params.update({
                                "SEG Active": active,
                                "SEG Blur Sigma": seg_blur_sigma,
                                "SEG Start Step": start_step,
                                "SEG End Step": end_step,
                        })
                self.create_hook(p, active, seg_blur_sigma, start_step, end_step)

        def create_hook(self, p: StableDiffusionProcessing, active, seg_blur_sigma, start_step, end_step):
                seg_params = SEGStateParams()
                p.incant_cfg_params['seg_params'] = seg_params

                seg_params.seg_active = active
                seg_params.seg_blur_sigma = seg_blur_sigma
                seg_params.seg_start_step = start_step
                seg_params.seg_end_step = end_step

                def cfg_denoise_callback(callback_params):
                        return self.on_cfg_denoiser_callback(callback_params, seg_params)

                if seg_params.seg_active:
                        self.bind_attention(seg_params)

                logger.debug('Hooked callbacks')
                script_callbacks.on_cfg_denoiser(self.track_callback(cfg_denoise_callback))

        def bind_attention(self, seg_params):
                # Get all the qv modules
                self_attn_modules = self.get_cross_attn_modules()
                if len(self_attn_modules) == 0:
                        # The request asked for SEG and its infotext already says "SEG Active"; never render
                        # without it. (module_hooks.get_modules returns [] for a model without a layer mapping.)
                        raise RuntimeError("SEG: no middle-block self-attention modules found on the loaded model")
                seg_params.crossattn_modules = self_attn_modules
                self.ready_hijack_forward(seg_params, seg_params.seg_blur_sigma)
                self._hooked_unet = weakref.ref(shared.sd_model.model.diffusion_model)

        def postprocess_batch(self, p, *args, **kwargs):
                seg_params = (getattr(p, "incant_cfg_params", None) or {}).get("seg_params")
                if seg_params is not None:
                        timing.merge_into_processing(p, "Incantations.SEGExtensionScript", seg_params.openclaw_extension_timings)
                        p.incant_cfg_params['seg_params'] = None
                self.remove_all_hooks()
                self.remove_callbacks()
                logger.debug('Removed SEG hooks and callbacks')

        def remove_all_hooks(self):
                self.remove_hook_handles()
                self._hooked_inner_model = None
                for module in self._seg_hooked_modules:
                        module_hooks.modules_remove_field(module.to_q, 'seg_enable')
                        module_hooks.modules_remove_field(module.to_q, 'seg_parent_module')
                self._seg_hooked_modules = []
                self._hooked_unet = None

        def hook_inner_model(self, inner_model, seg_params: SEGStateParams):
                """Track the CFG batch rows each call of the denoiser's inner model (the UNet call) evaluates, until remove_all_hooks."""
                if self._hooked_inner_model is not None and self._hooked_inner_model() is inner_model:
                        return

                def enter_call(module, args, kwargs):
                        denoiser_params = seg_params.denoiser_params
                        x_in = denoiser_params.x if denoiser_params is not None else None
                        seg_params.call_rows = cfg_call_rows(x_in, args[0] if args else None, seg_params.n_cond)

                def leave_call(module, args, kwargs, output):
                        seg_params.call_rows = None

                self.add_forward_pre_hook(inner_model, enter_call)
                self.add_forward_hook(inner_model, leave_call)
                self._hooked_inner_model = weakref.ref(inner_model)

        def ready_hijack_forward(self, seg_params: SEGStateParams, seg_blur_sigma):
                selfattn_modules = seg_params.crossattn_modules
                self._seg_hooked_modules = list(selfattn_modules)
                is_inf_blur = seg_blur_sigma > seg_params.seg_blur_threshold
                blur_sigma_exp = 2 ** seg_blur_sigma
                geometry_cache = {}
                for module in selfattn_modules:
                        module_hooks.modules_add_field(module.to_q, 'seg_enable', False)
                        module_hooks.modules_add_field(module.to_q, 'seg_parent_module', [module])

                # The fields above are added before this hook is installed and removed only after its handles.
                def seg_to_q_hook(module, input, kwargs, output):
                        if not module.seg_enable:
                                return
                        batch_size, seq_len, inner_dim = input[0].shape
                        h = module.seg_parent_module[0].heads
                        head_dim = inner_dim // h

                        # SEG blurs the uncond rows of A1111's CFG batch [cond rows, uncond rows] (AND prompts give
                        # more cond rows than uncond rows). A1111 evaluates that batch in one UNet call or in row
                        # chunks (batch_cond_uncond off; prompt and negative prompt of different token lengths
                        # without padding), so the rows to blur are the uncond rows of this call. A cond-only call
                        # (skip-uncond: NGMS, skip early CFG) has none.
                        call_rows = seg_params.call_rows
                        if call_rows is None:
                                raise RuntimeError("SEG: a UNet call that is not a row slice of the step's CFG batch reached the middle-block attention; SEG cannot tell its uncond rows")
                        n_cond, rows = call_rows
                        if n_cond == rows:
                                return
                        latent_h, latent_w = seg_params.denoiser_params.x.shape[-2:]
                        if batch_size != rows:
                                raise RuntimeError(
                                        f"SEG: the middle-block attention got {batch_size} rows for a {rows}-row UNet call; its tokens were "
                                        "split into tiles (hypertile tiling the middle block), which SEG cannot place on the image grid"
                                )
                        cache_key = (seq_len, latent_h, latent_w)
                        geometry = geometry_cache.get(cache_key)
                        if geometry is None:
                                grid = seg_attention_grid(seq_len, latent_h, latent_w)
                                if grid is None:
                                        raise RuntimeError(f"SEG: {seq_len} middle-block tokens are no UNet level of the {latent_h}x{latent_w} latent")
                                kernel_size = math.ceil(6 * blur_sigma_exp) + 1 - math.ceil(6 * blur_sigma_exp) % 2
                                geometry = (*grid, kernel_size)
                                geometry_cache[cache_key] = geometry
                        downscale_h, downscale_w, kernel_size = geometry

                        return _blur_seg_uncond_queries(
                                output,
                                n_cond,
                                heads=h,
                                head_dim=head_dim,
                                downscale_h=downscale_h,
                                downscale_w=downscale_w,
                                kernel_size=kernel_size,
                                sigma=blur_sigma_exp,
                                is_inf_blur=is_inf_blur,
                        )

                # Keep RemovableHandles so cleanup does not need to rewrite PyTorch hook tables globally.
                for module in selfattn_modules:
                        self.add_forward_hook(module.to_q, seg_to_q_hook)

        def get_cross_attn_modules(self):
                """ The middle block's self-attention (attn1) modules """
                middle_block_modules = module_hooks.get_modules(
                        network_layer_name_filter = 'middle_block_',
                        module_name_filter = 'CrossAttention'
                )
                return [m for m in middle_block_modules if 'attn1' in m.network_layer_name]

        def on_cfg_denoiser_callback(self, params: CFGDenoiserParams, seg_params: SEGStateParams):
                with timing.timed(seg_params.openclaw_extension_timings, "cfg_denoiser_callback"):
                        self._on_cfg_denoiser_callback(params, seg_params)

        def _on_cfg_denoiser_callback(self, params: CFGDenoiserParams, seg_params: SEGStateParams):
                # Keep SEG hooks installed for the batch; per-step work only toggles
                # the hook flag. Removing hooks here disables SEG entirely.
                if not seg_params.seg_active:
                        return

                denoiser = params.denoiser
                in_interval = seg_params.seg_start_step <= sampler_step(denoiser) <= seg_params.seg_end_step
                seg_params.denoiser_params = None
                if in_interval:
                        if self._hooked_unet is not None and self._hooked_unet() is not shared.sd_model.model.diffusion_model:
                                self.remove_all_hooks()
                                self.bind_attention(seg_params)
                        check_untiled_denoiser(denoiser)
                        n_cond, n_uncond = cfg_row_counts(params.text_cond, params.text_uncond)
                        if n_cond < 1 or n_uncond < 1 or params.x.shape[0] != n_cond + n_uncond:
                                raise RuntimeError(
                                        f"SEG: the CFG batch has {params.x.shape[0]} rows for {n_cond} cond and {n_uncond} uncond rows; "
                                        "SEG supports the [cond, uncond] batch only (not InstructPix2Pix image CFG)"
                                )
                        seg_params.denoiser_params = params
                        seg_params.n_cond = n_cond
                        self.hook_inner_model(denoiser.inner_model, seg_params)
                for module in seg_params.crossattn_modules:
                        module.to_q.seg_enable = in_interval

        def get_xyz_axis_options(self, xyz_grid) -> list:
                return [
                        xyz_grid.AxisOption("[SEG] Active", str, xyz_field_setter('seg_active', 'seg_active', boolean=True), choices=xyz_grid.boolean_choice(reverse=True)),
                        xyz_grid.AxisOption("[SEG] SEG Blur Sigma", float, xyz_field_setter("seg_blur_sigma", 'seg_active')),
                        xyz_grid.AxisOption("[SEG] SEG Start Step", int, xyz_field_setter("seg_start_step", 'seg_active')),
                        xyz_grid.AxisOption("[SEG] SEG End Step", int, xyz_field_setter("seg_end_step", 'seg_active')),
                ]


def check_untiled_denoiser(denoiser):
        """Fail when a per-request override replaces how the denoiser calls the UNet.

        Tiled Diffusion (MultiDiffusion, DemoFusion, Mixture of Diffusers) replaces the inner model's or the CFG
        denoiser's forward or sd_model.apply_model and calls the UNet on latent tiles stacked along the batch: the
        rows of a call are no longer the CFG batch's and its tokens are a tile's, so SEG would blur the wrong rows
        on the wrong grid. Same test as the CUDA-graph bypass (modules/openclaw_cuda_graphs.py).
        """
        overridden = [
                name for name, obj, attr in (
                        ("CFG denoiser forward", denoiser, "forward"),
                        ("inner model forward", denoiser.inner_model, "forward"),
                        ("sd_model.apply_model", shared.sd_model, "apply_model"),
                )
                if instance_overrides(obj, attr)
        ]
        if overridden:
                raise RuntimeError(
                        f"SEG cannot run with an extension that replaces the {', '.join(overridden)} (Tiled Diffusion): "
                        "its UNet calls are latent tiles whose rows and token grid SEG cannot locate"
                )


# Gaussian blur
# Separable form of the reflect-padded depthwise blur in
# https://github.com/SusungHong/SEG-SDXL/blob/master/pipeline_seg.py
@functools.lru_cache(maxsize=16)
def _gaussian_blur_operator(n, kernel_size, sigma, device):
        """(n, n) fp32 matrix A with A @ x == 1-D Gaussian conv of F.pad(x, mode='reflect') along x's first axis.

        Built by blurring the identity, so taps that reflect onto the same source
        pixel are summed exactly as in the padded convolution. The tensor is
        shared by the cache; callers must not mutate it. It is built on the CPU
        with CPU autocast off: the first call happens inside the UNet forward,
        and an active CPU autocast would otherwise run the conv in bf16 and
        cache a bf16 operator.
        """
        with torch.autocast("cpu", enabled=False):
                ksize_half = (kernel_size - 1) * 0.5
                x = torch.linspace(-ksize_half, ksize_half, steps=kernel_size, dtype=torch.float32)
                pdf = torch.exp(-0.5 * (x / sigma).pow(2))
                taps = pdf / pdf.sum()
                pad = kernel_size // 2
                unit_pixels = F.pad(torch.eye(n, dtype=torch.float32).unsqueeze(1), [pad, pad], mode="reflect")
                # Row j of the conv output is the response to unit pixel j, i.e. column j of A.
                operator = F.conv1d(unit_pixels, taps.view(1, 1, kernel_size)).squeeze(1).T.contiguous()
        return operator.to(device)


def _gaussian_blur_queries_fp32(q, height, width, kernel_size, sigma):
        """Reflect-padded Gaussian blur of (batch, height*width, channels) queries over their (height, width) grid.

        Returns the fp32 result; the caller rounds it to the query dtype. Same math as the reference
        k x k outer-product depthwise conv, done as two small GEMMs on the native query layout without
        permute copies. Taps and accumulation are fp32, where the reference rounded its 2-D taps to the
        query dtype; with TF32 matmul (devices.enable_tf32) the taps still keep more mantissa bits than bf16.
        """
        min_spatial = min(height, width)
        kernel_size = min(kernel_size, min_spatial - (min_spatial % 2 - 1))
        blur_h = _gaussian_blur_operator(height, kernel_size, float(sigma), q.device)
        blur_w = _gaussian_blur_operator(width, kernel_size, float(sigma), q.device)
        batch, _, channels = q.shape
        # Autocast would otherwise run these matmuls in bf16, rounding the taps and the intermediate.
        with torch.autocast(q.device.type, enabled=False):
                q_blur = blur_h @ q.float().reshape(batch, height, width * channels)
                q_blur = blur_w @ q_blur.view(batch * height, width, channels)
        return q_blur.view(batch, height * width, channels)


def gaussian_blur_inf(img):
        """The infinite-sigma blur: every pixel becomes the spatial mean of its channel."""
        return img.mean(dim=(-2, -1), keepdim=True).expand_as(img)
