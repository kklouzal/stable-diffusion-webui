from collections import namedtuple

from tqdm import trange

import modules.scripts as scripts
from modules import headless_ui as gr

from modules import devices, openclaw_cache_epochs, openclaw_cuda_graphs, processing, prompt_parser, shared, sd_samplers, sd_samplers_cfg_denoiser, sd_samplers_common, sd_unet

import torch
import k_diffusion as K


def cfg_conditioning(p, cond, uncond):
    """The [uncond, cond] CFG batch in the layout CFGDenoiser sends the model: SD-XL's dict conditioning (crossattn,
    vector) with c_concat added, tensor conditioning as c_crossattn/c_concat."""
    image_conditioning = torch.cat([p.image_conditioning] * 2)
    if isinstance(cond, dict):
        return {**sd_samplers_cfg_denoiser.catenate_conds([uncond, cond]), "c_concat": [image_conditioning]}
    return {"c_concat": [image_conditioning], "c_crossattn": [torch.cat([uncond, cond])]}


def _invert_noise(p, cond, uncond, cfg_scale, steps, *, sigma_adjustment):
    x = p.init_latent
    model = shared.sd_model
    dnw = K.external.CompVisVDenoiser(model) if model.parameterization == "v" else K.external.CompVisDenoiser(model)
    sigmas = dnw.get_sigmas(steps).flip(0)
    s_in = x.new_ones([x.shape[0]])
    shared.state.sampling_steps = steps

    for i in trange(1, len(sigmas)):
        shared.state.sampling_step += 1
        x_in = torch.cat([x] * 2)
        sigma = sigmas[i - 1] if sigma_adjustment else sigmas[i]
        sigma_in = torch.cat([sigma * s_in] * 2)
        cond_in = cfg_conditioning(p, cond, uncond)

        if sigma_adjustment and i == 1:
            # The adjusted inversion evaluates the first model timestep at positive sigma,
            # with input and output scaling from sigma zero for both eps and v prediction.
            t = dnw.sigma_to_t(torch.cat([sigmas[i] * s_in] * 2))
            c_out, c_in = (K.utils.append_dims(v, x_in.ndim) for v in dnw.get_scalings(sigma_in)[-2:])
            denoised_batch = x_in + model.apply_model(x_in * c_in, t, cond=cond_in) * c_out
            divisor = 2 * sigmas[i]
        else:
            denoised_batch = dnw(x_in, sigma_in, cond=cond_in)
            divisor = sigma

        denoised_uncond, denoised_cond = denoised_batch.chunk(2)
        denoised = denoised_uncond + (denoised_cond - denoised_uncond) * cfg_scale
        x = x + (x - denoised) / divisor * (sigmas[i] - sigmas[i - 1])
        sd_samplers_common.store_latent(x)
        del x_in, sigma_in, cond_in, denoised_batch, denoised_uncond, denoised_cond, denoised

    shared.state.nextjob()
    if sigma_adjustment:
        return x / sigmas[-1], sigmas[-1]
    scale = x.std(dim=tuple(range(1, x.ndim)), keepdim=True)
    if not torch.all(torch.isfinite(scale) & (scale > 0)):
        raise ValueError("Image noise inversion requires a finite, nonzero standard deviation for each image")
    return x / scale, sigmas[-1]


def find_noise_for_image(p, cond, uncond, cfg_scale, steps):
    return _invert_noise(p, cond, uncond, cfg_scale, steps, sigma_adjustment=False)[0]


Cached = namedtuple("Cached", ["owners", "key", "input_bytes", "inversion"])


def inversion_cache_inputs(p, model, cond, uncond):
    """Snapshot the inversion dependencies for ordinary deterministic model forwards."""
    wrapper = getattr(model, "model", None)
    unet = getattr(wrapper, "diffusion_model", None)
    if (
        not isinstance(model, torch.nn.Module) or not isinstance(wrapper, torch.nn.Module) or unet is None or model.training
        or getattr(model, "lowvram", False) or shared.loaded_hypernetworks or sd_unet.current_unet is not None
        or getattr(wrapper, "__webui_hypertile_enabled", False)
        or getattr(model, "applied_token_merged_ratio", 0)
        or torch.overrides._is_torch_function_mode_enabled() or torch.utils._python_dispatch.is_in_torch_dispatch_mode()
        or openclaw_cuda_graphs.instance_overrides(model, "apply_model")
        or openclaw_cuda_graphs.instance_overrides(model, "get_learned_conditioning")
        or torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks
        or any(module.training or module._forward_hooks or module._forward_pre_hooks
               or openclaw_cuda_graphs.instance_overrides(module, "forward") for module in wrapper.modules())
    ):
        # An inversion performs the model call itself. Do not skip request Python or its random draws.
        return None

    cond_fields = tuple(cond) if isinstance(cond, dict) else None
    uncond_fields = tuple(uncond) if isinstance(uncond, dict) else None
    inputs = (
        p.init_latent, p.image_conditioning, getattr(model, "alphas_cumprod", None),
        *(cond.values() if cond_fields is not None else (cond,)),
        *(uncond.values() if uncond_fields is not None else (uncond,)),
    )
    if any(type(t) is not torch.Tensor or t.layout != torch.strided or t.ndim == 0 or t.is_neg() or t.is_conj() for t in inputs):
        return None

    key = (
        cond_fields, uncond_fields,
        tuple((t.shape, t.stride(), t.dtype, t.device) for t in inputs),
        model.parameterization,
        type(unet).forward,
        devices.dtype, devices.dtype_inference, devices.unet_needs_upcast, devices.force_fp16, devices.fp8,
        openclaw_cuda_graphs._attention_key(),
        openclaw_cuda_graphs._runtime_branch_key(),
        openclaw_cache_epochs.epoch_subset(("checkpoint_object_epoch", "model_movement_epoch", "lora_applied_epoch",
                                            "forward_hook_epoch", "precision_epoch", "attention_epoch", "compile_epoch")),
    )
    # Contiguity ignores strides of singleton dimensions, but dtype views do not.
    packed = tuple(t.detach().reshape(-1) for t in inputs)
    if any(t.stride(0) != 1 for t in packed):
        return None
    return (model, wrapper, unet), key, tuple(t.view(torch.uint8) for t in packed)


# Based on changes suggested by briansemrau in https://github.com/AUTOMATIC1111/stable-diffusion-webui/issues/736
def find_noise_for_image_sigma_adjustment(p, cond, uncond, cfg_scale, steps):
    return _invert_noise(p, cond, uncond, cfg_scale, steps, sigma_adjustment=True)[0]


class Script(scripts.Script):
    def title(self):
        return "img2img alternative test"

    def show(self, is_img2img):
        return is_img2img

    def ui(self, is_img2img):
        info = gr.Markdown('''
        * `CFG Scale` should be 2 or lower.
        ''')

        override_sampler = gr.Checkbox(label="Override `Sampling method` to Euler?(this method is built for it)", value=True, elem_id=self.elem_id("override_sampler"))

        override_prompt = gr.Checkbox(label="Override `prompt` to the same value as `original prompt`?(and `negative prompt`)", value=True, elem_id=self.elem_id("override_prompt"))
        original_prompt = gr.Textbox(label="Original prompt", lines=1, elem_id=self.elem_id("original_prompt"))
        original_negative_prompt = gr.Textbox(label="Original negative prompt", lines=1, elem_id=self.elem_id("original_negative_prompt"))

        override_steps = gr.Checkbox(label="Override `Sampling Steps` to the same value as `Decode steps`?", value=True, elem_id=self.elem_id("override_steps"))
        st = gr.Slider(label="Decode steps", minimum=1, maximum=150, step=1, value=50, elem_id=self.elem_id("st"))

        override_strength = gr.Checkbox(label="Override `Denoising strength` to 1?", value=True, elem_id=self.elem_id("override_strength"))

        cfg = gr.Slider(label="Decode CFG scale", minimum=0.0, maximum=15.0, step=0.1, value=1.0, elem_id=self.elem_id("cfg"))
        randomness = gr.Slider(label="Randomness", minimum=0.0, maximum=1.0, step=0.01, value=0.0, elem_id=self.elem_id("randomness"))
        sigma_adjustment = gr.Checkbox(label="Sigma adjustment for finding noise for image", value=False, elem_id=self.elem_id("sigma_adjustment"))

        return [
            info,
            override_sampler,
            override_prompt, original_prompt, original_negative_prompt,
            override_steps, st,
            override_strength,
            cfg, randomness, sigma_adjustment,
        ]

    def run(self, p, _, override_sampler, override_prompt, original_prompt, original_negative_prompt, override_steps, st, override_strength, cfg, randomness, sigma_adjustment):
        # Noise inversion is request-owned. Retaining it on the Script singleton can
        # cross checkpoint/precision/device lifetimes and the old approximate latent
        # comparison could false-hit. Exact request-local reuse is safe.
        noise_cache = None
        # Override
        if override_sampler:
            p.sampler_name = "Euler"
        if override_prompt:
            p.prompt = original_prompt
            p.negative_prompt = original_negative_prompt
        if override_steps:
            p.steps = st
        if override_strength:
            p.denoising_strength = 1.0

        def sample_extra(conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
            nonlocal noise_cache
            model = p.sd_model
            sampler = None
            if p.denoising_strength == 0:
                sampler = sd_samplers.create_sampler(p.sampler_name, model)
                skip = getattr(sampler, "skip_img2img_denoising", None)
                if skip is not None:
                    return skip(p.init_latent)
            # As processing builds them: SD-XL embeds the image size and zeroes an empty negative prompt.
            positive = prompt_parser.SdConditioning([original_prompt] * p.batch_size, width=p.width, height=p.height)
            negative = prompt_parser.SdConditioning([original_negative_prompt] * p.batch_size, width=p.width, height=p.height, is_negative_prompt=True)
            # Text encoders can have their own hooks. Compare what they actually produce on this batch.
            cond = model.get_learned_conditioning(positive)
            uncond = model.get_learned_conditioning(negative)
            cache_inputs = inversion_cache_inputs(p, model, cond, uncond)
            if (
                cache_inputs is not None and noise_cache is not None
                and all(current is previous for current, previous in zip(cache_inputs[0], noise_cache.owners, strict=True))
                and noise_cache.key == cache_inputs[1]
                and all(torch.equal(current, previous) for current, previous in zip(cache_inputs[2], noise_cache.input_bytes, strict=True))
            ):
                inversion = noise_cache.inversion
            else:
                noise_cache = None
                shared.state.job_count += 1
                inversion = _invert_noise(p, cond, uncond, cfg, st, sigma_adjustment=sigma_adjustment)
                if cache_inputs is not None:
                    owners, key, input_bytes = cache_inputs
                    noise_cache = Cached(owners, key, tuple(t.clone() for t in input_bytes), inversion)

            rec_noise, inversion_sigma = inversion
            rand_noise = p.rng.next()

            combined_noise = ((1 - randomness) * rec_noise + randomness * rand_noise) / ((randomness**2 + (1-randomness)**2) ** 0.5)

            if sampler is None:
                sampler = sd_samplers.create_sampler(p.sampler_name, p.sd_model)

            # Express recovered noise relative to the full inversion. A weaker forward
            # noising level retains the corresponding fraction of the original latent.
            noise_dt = combined_noise - (p.init_latent / inversion_sigma)

            return sampler.sample_img2img(p, p.init_latent, noise_dt, conditioning, unconditional_conditioning, image_conditioning=p.image_conditioning)

        p.extra_generation_params["Decode prompt"] = original_prompt
        p.extra_generation_params["Decode negative prompt"] = original_negative_prompt
        p.extra_generation_params["Decode CFG scale"] = cfg
        p.extra_generation_params["Decode steps"] = st
        p.extra_generation_params["Randomness"] = randomness
        p.extra_generation_params["Sigma Adjustment"] = sigma_adjustment

        missing = object()
        previous_sample = vars(p).get("sample", missing)
        p.sample = sample_extra
        try:
            return processing.process_images(p)
        finally:
            noise_cache = None
            if vars(p).get("sample") is sample_extra:
                if previous_sample is missing:
                    del p.sample
                else:
                    p.sample = previous_sample
