"""scripts/img2imgalt.py's noise inversion sends the model the conditioning layout CFGDenoiser sends.

SD-XL conditioning is a dict (crossattn, vector): it used to be passed to torch.cat, which raises TypeError. It is now
batched per key with c_concat added, as CFGDenoiser does; tensor (SD1/SD2) conditioning keeps the exact tensors it had.
The decode prompts are encoded as processing encodes prompts: with the image size and, for the negative prompt,
is_negative_prompt (SD-XL zeroes an empty one). Runs the real script functions and k-diffusion's CompVisDenoiser
against a recording stub model.
"""

from types import SimpleNamespace

import pytest
import torch

from test.helpers import add_repositories_to_sys_path, init_shared, load_source

shared = init_shared()
add_repositories_to_sys_path("k-diffusion")


@pytest.fixture
def img2imgalt(monkeypatch):
    script = load_source("img2imgalt_under_test", "scripts/img2imgalt.py")
    monkeypatch.setattr(script, "sd_samplers_common", SimpleNamespace(store_latent=lambda latent: None))
    monkeypatch.setattr(shared.state, "sampling_step", 0)
    monkeypatch.setattr(shared.state, "sampling_steps", 0)
    return script


class StubModel(torch.nn.Module):
    parameterization = "eps"

    def __init__(self, sdxl, device="cpu"):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.diffusion_model = torch.nn.Identity()
        self.eval()
        self.sdxl = sdxl
        self.condition_offset = 0
        self.alphas_cumprod = torch.linspace(0.9991, 0.0047, 1000, device=device)
        self.conds = []
        self.prompts = []

    def get_learned_conditioning(self, prompts):
        self.prompts.append(prompts)
        rows = torch.stack([torch.full((77, 8), float(len(text) + 1 + self.condition_offset), device=self.alphas_cumprod.device) for text in prompts])
        if self.sdxl:
            return {"crossattn": rows, "vector": rows[:, 0, :6] * 2}
        return rows

    def apply_model(self, x, t, cond):
        self.conds.append(cond)
        crossattn = cond["crossattn"] if self.sdxl else cond["c_crossattn"][0]
        return x * 0.1 + crossattn.mean(dim=(1, 2)).reshape(-1, 1, 1, 1) * 0.01


def processing_p(model, batch_size=2):
    latent = torch.randn(batch_size, 4, 8, 8, generator=torch.Generator().manual_seed(0)).to(model.alphas_cumprod.device)
    return SimpleNamespace(
        init_latent=latent, image_conditioning=latent.new_zeros((batch_size, 5, 1, 1)), sd_model=model,
        rng=SimpleNamespace(next=lambda: torch.zeros_like(latent)),
        batch_size=batch_size, width=832, height=1216, denoising_strength=0.75,
    )


@pytest.mark.parametrize("finder", ["find_noise_for_image", "find_noise_for_image_sigma_adjustment"])
def test_sdxl_dict_conditioning_is_batched_per_key_with_c_concat(monkeypatch, img2imgalt, finder):
    model = StubModel(sdxl=True)
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    p = processing_p(model)
    cond, uncond = model.get_learned_conditioning(["a b", "a b"]), model.get_learned_conditioning(["", ""])

    noise = getattr(img2imgalt, finder)(p, cond, uncond, 1.5, 4)

    assert noise.shape == p.init_latent.shape and torch.isfinite(noise).all()
    assert len(model.conds) == 4
    for sent in model.conds:
        assert set(sent) == {"crossattn", "vector", "c_concat"}
        assert torch.equal(sent["crossattn"], torch.cat([uncond["crossattn"], cond["crossattn"]]))
        assert torch.equal(sent["vector"], torch.cat([uncond["vector"], cond["vector"]]))
        assert len(sent["c_concat"]) == 1 and torch.equal(sent["c_concat"][0], torch.cat([p.image_conditioning] * 2))


@pytest.mark.parametrize("finder", ["find_noise_for_image", "find_noise_for_image_sigma_adjustment"])
def test_tensor_conditioning_keeps_its_exact_layout(monkeypatch, img2imgalt, finder):
    model = StubModel(sdxl=False)
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    p = processing_p(model)
    cond, uncond = model.get_learned_conditioning(["a b", "a b"]), model.get_learned_conditioning(["", ""])

    getattr(img2imgalt, finder)(p, cond, uncond, 1.5, 4)

    for sent in model.conds:
        assert list(sent) == ["c_concat", "c_crossattn"]
        assert torch.equal(sent["c_crossattn"][0], torch.cat([uncond, cond]))
        assert torch.equal(sent["c_concat"][0], torch.cat([p.image_conditioning] * 2))


def test_decode_prompts_are_encoded_with_the_image_size_and_negative_flag(monkeypatch, img2imgalt):
    model = StubModel(sdxl=True)
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    p = processing_p(model, batch_size=1)
    p.extra_generation_params, p.seed, p.subseed_strength, p.seed_resize_from_h, p.seed_resize_from_w = {}, 1, 0.0, 0, 0
    sampler = SimpleNamespace(model_wrap=SimpleNamespace(get_sigmas=lambda steps: torch.ones(steps + 1)), sample_img2img=lambda p, x, noise, *args, **kwargs: noise)
    monkeypatch.setattr(img2imgalt, "sd_samplers", SimpleNamespace(create_sampler=lambda name, model: sampler))
    monkeypatch.setattr(img2imgalt, "processing", SimpleNamespace(
        process_images=lambda p: p.sample(None, None, [1], [0], 0.0, ["prompt"]),
    ))

    img2imgalt.Script().run(p, None, True, True, "decode me", "", True, 3, True, 1.0, 0.0, False)

    positive, negative = model.prompts
    assert list(positive) == ["decode me"] and not positive.is_negative_prompt
    assert list(negative) == [""] and negative.is_negative_prompt
    assert (positive.width, positive.height) == (negative.width, negative.height) == (832, 1216)
    assert len(model.conds) == 3 and all("vector" in sent for sent in model.conds)


def test_img2imgalt_reuses_noise_inversion_only_within_a_request_for_exact_inputs(monkeypatch, img2imgalt):
    model = StubModel(sdxl=True)
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    p = processing_p(model, batch_size=1)
    p.extra_generation_params, p.seed, p.subseed_strength, p.seed_resize_from_h, p.seed_resize_from_w = {}, 1, 0.0, 0, 0
    p.sampler_name, p.steps = "Euler", 4
    latent = torch.zeros_like(p.init_latent)
    image = torch.empty_strided((1, 5, 1, 1), (5, 1, 6, 6)).zero_()
    p.image_conditioning = image
    inversions = []

    def invert(p, *_args, **_kwargs):
        inversions.append(p.sd_model)
        return torch.full_like(p.init_latent, float(len(inversions))), 1.

    sampler = SimpleNamespace(
        model_wrap=SimpleNamespace(get_sigmas=lambda steps: torch.ones(steps + 1)),
        sample_img2img=lambda p, x, noise, *args, **kwargs: noise,
    )
    monkeypatch.setattr(img2imgalt, "_invert_noise", invert)
    monkeypatch.setattr(img2imgalt, "sd_samplers", SimpleNamespace(create_sampler=lambda name, model: sampler))
    monkeypatch.setattr(img2imgalt, "processing", SimpleNamespace())
    script = img2imgalt.Script()

    def sample():
        return p.sample(None, None, [1], [0], 0.0, ["prompt"]) + p.init_latent

    def first_request(p):
        p.init_latent = latent
        torch.testing.assert_close(sample(), torch.full_like(latent, 1))
        p.init_latent = latent.clone()
        torch.testing.assert_close(sample(), torch.full_like(latent, 1))
        # The old integer key truncates both elements to the same value.
        p.init_latent[0, 0, 0, 0] = 0.02
        torch.testing.assert_close(sample(), torch.full_like(latent, 2))
        image[0, 0, 0, 0] = 1
        torch.testing.assert_close(sample(), torch.full_like(latent, 3))
        model.alphas_cumprod[1] = 0.9
        torch.testing.assert_close(sample(), torch.full_like(latent, 4))
        model.condition_offset = 1
        torch.testing.assert_close(sample(), torch.full_like(latent, 5))
        torch.testing.assert_close(sample(), torch.full_like(latent, 5))

        replacement = StubModel(sdxl=True)
        replacement.alphas_cumprod = model.alphas_cumprod.clone()
        p.sd_model = replacement
        shared.sd_model = replacement
        torch.testing.assert_close(sample(), torch.full_like(latent, 6))

        handle = replacement.model.diffusion_model.register_forward_pre_hook(lambda *_args: None)
        try:
            torch.testing.assert_close(sample(), torch.full_like(latent, 7))
            torch.testing.assert_close(sample(), torch.full_like(latent, 8))
        finally:
            handle.remove()

    def run(process_images):
        monkeypatch.setattr(img2imgalt.processing, "process_images", process_images, raising=False)
        script.run(p, None, False, False, "prompt", "", False, 4, False, 1.0, 0.0, False)

    run(first_request)
    assert "sample" not in vars(p)
    run(lambda p: torch.testing.assert_close(sample(), torch.full_like(latent, 9)))
    assert len(inversions) == 9


def test_img2imgalt_restores_original_sample_on_generation_failure(monkeypatch, img2imgalt):
    p = processing_p(StubModel(sdxl=True), batch_size=1)
    p.extra_generation_params = {}
    previous_sample = object()
    p.sample = previous_sample

    def fail(p):
        assert p.sample is not previous_sample
        raise RuntimeError("generation failed")

    monkeypatch.setattr(img2imgalt, "processing", SimpleNamespace(process_images=fail))
    with pytest.raises(RuntimeError, match="generation failed"):
        img2imgalt.Script().run(p, None, False, False, "prompt", "", False, 4, False, 1.0, 0.0, False)
    assert p.sample is previous_sample


def test_img2imgalt_zero_strength_skips_noise_inversion(monkeypatch, img2imgalt):
    model = StubModel(sdxl=True)
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    p = processing_p(model, batch_size=1)
    p.extra_generation_params = {}
    p.sampler_name, p.denoising_strength = "Euler", 0.0
    sampler = SimpleNamespace(skip_img2img_denoising=lambda latent: latent)
    monkeypatch.setattr(img2imgalt, "sd_samplers", SimpleNamespace(create_sampler=lambda name, model: sampler))
    monkeypatch.setattr(img2imgalt, "processing", SimpleNamespace(
        process_images=lambda p: p.sample(None, None, [1], [0], 0.0, ["prompt"]),
    ))

    result = img2imgalt.Script().run(p, None, False, False, "prompt", "", False, 4, False, 1.0, 0.0, False)
    assert result is p.init_latent
    assert not model.prompts


@pytest.mark.parametrize("adjusted", [False, True])
def test_v_inversion_uses_the_native_denoiser(monkeypatch, img2imgalt, adjusted):
    model = StubModel(sdxl=False)
    model.parameterization = "v"
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    p = processing_p(model, batch_size=1)
    cond = model.get_learned_conditioning(["subject"])
    native = img2imgalt.K.external.CompVisVDenoiser(model)
    sigmas = native.get_sigmas(4).flip(0)
    expected = p.init_latent.clone()
    # Unit CFG is exactly the conditional denoiser. For adjusted inversion the zero
    # input sigma produces d=0 on the first step for every finite model output.
    for i in range(2 if adjusted else 1, len(sigmas)):
        sigma = sigmas[i - 1] if adjusted else sigmas[i]
        denoised = native(expected, sigma.reshape(1), cond={"c_crossattn": [cond], "c_concat": [p.image_conditioning]})
        expected = expected + (expected - denoised) / sigma * (sigmas[i] - sigmas[i - 1])
    expected = expected / (sigmas[-1] if adjusted else expected.std())
    finder = img2imgalt.find_noise_for_image_sigma_adjustment if adjusted else img2imgalt.find_noise_for_image
    actual = finder(p, cond, cond, 1., 4)
    torch.testing.assert_close(actual, expected)


def test_inverted_image_is_independent_of_other_batch_rows(monkeypatch, img2imgalt):
    model = StubModel(sdxl=False)
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    p = processing_p(model)
    p.init_latent[1] *= 10
    cond = model.get_learned_conditioning(["a", "b"])
    batched = img2imgalt.find_noise_for_image(p, cond, cond, 1., 4)
    for row in range(2):
        single = SimpleNamespace(init_latent=p.init_latent[row:row + 1], image_conditioning=p.image_conditioning[row:row + 1])
        single_cond = cond[row:row + 1]
        expected = img2imgalt.find_noise_for_image(single, single_cond, single_cond, 1., 4)
        torch.testing.assert_close(batched[row:row + 1], expected)


def test_fixed_latent_with_no_inversion_variance_fails_cleanly(monkeypatch, img2imgalt):
    model = StubModel(sdxl=False)
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    p = processing_p(model, batch_size=1)
    p.init_latent.zero_()
    cond = torch.zeros(1, 77, 8)
    with pytest.raises(ValueError, match="standard deviation for each image"):
        img2imgalt.find_noise_for_image(p, cond, cond, 1., 4)


@pytest.mark.parametrize(("delta", "seed_field"), [(0, 19), (31337, [19, 41])])
def test_alt_uses_current_batch_rng_for_initial_and_ancestral_noise(monkeypatch, img2imgalt, delta, seed_field):
    from modules import devices, rng

    model = StubModel(sdxl=False, device=devices.device)
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    monkeypatch.setitem(shared.opts.data, "randn_source", "CPU")
    monkeypatch.setitem(shared.opts.data, "eta_noise_seed_delta", delta)
    p = processing_p(model)
    seeds, subseeds = [19, 41], [5, 6]
    p.seed = seed_field
    p.sampler_name, p.steps, p.extra_generation_params = "Euler a", 3, {}
    p.subseed_strength, p.seed_resize_from_w, p.seed_resize_from_h = 0.4, 0, 0
    shape = p.init_latent.shape[1:]
    def make_rng():
        return rng.ImageRNG(shape, seeds, subseeds=subseeds, subseed_strength=p.subseed_strength)

    oracle = make_rng()
    initial, ancestral = oracle.next(), oracle.next()
    p.rng = make_rng()
    inversion_denoiser = img2imgalt.K.external.CompVisDenoiser(model)
    sampler = SimpleNamespace(
        model_wrap=inversion_denoiser,
        sample_img2img=lambda p, x, noise, *_args, **_kwargs: (noise, p.rng.next()),
    )
    monkeypatch.setattr(img2imgalt.sd_samplers, "create_sampler", lambda *args: sampler)
    monkeypatch.setattr(img2imgalt.processing, "process_images", lambda p: p.sample(None, None, seeds, subseeds, p.subseed_strength, []))
    request_noise, sampler_noise = img2imgalt.Script().run(p, None, False, False, "", "", False, 3, False, 1., 1., False)
    torch.testing.assert_close(request_noise, initial - p.init_latent / inversion_denoiser.get_sigmas(3)[0], atol=0, rtol=0)
    torch.testing.assert_close(sampler_noise, ancestral, atol=0, rtol=0)
    assert p.seed == seed_field


@pytest.mark.parametrize("strength", [0.5, 1.])
def test_timestep_sampler_uses_full_inversion_reference_at_selected_strength(monkeypatch, img2imgalt, strength):
    from modules import sd_samplers_timesteps

    model = StubModel(sdxl=False)
    model.is_sdxl = False
    model.sd_checkpoint_info = None
    monkeypatch.setattr(shared, "sd_model", model, raising=False)
    monkeypatch.setitem(shared.opts.data, "img2img_fix_steps", False)
    monkeypatch.setitem(shared.opts.data, "img2img_extra_noise", 0.)
    p = processing_p(model, batch_size=1)
    p.denoising_strength, p.steps, p.sampler_name, p.extra_generation_params = strength, 4, "DDIM", {}
    p.seed, p.subseed_strength, p.seed_resize_from_w, p.seed_resize_from_h = 1, 0., 0, 0
    p.rng = SimpleNamespace(next=lambda: torch.ones_like(p.init_latent))
    p.cfg_scale = 1.
    sampler = sd_samplers_timesteps.CompVisSampler(lambda _model, xi, **kwargs: xi, model)
    sampler.config = img2imgalt.sd_samplers.find_sampler_config("DDIM")
    monkeypatch.setattr(sampler, "initialize", lambda p: {})
    monkeypatch.setattr(sampler, "add_infotext", lambda p: None)
    monkeypatch.setattr(img2imgalt.sd_samplers, "create_sampler", lambda *_: sampler)
    monkeypatch.setattr(img2imgalt.processing, "process_images", lambda p: p.sample(None, None, [1], [0], 0., []))

    result = img2imgalt.Script().run(p, None, False, False, "", "", False, 4, False, 1., 1., False)

    # Independent DDIM forward cumulative-alpha formula. The script's normalized recovery
    # is referenced to the complete inversion, even when the forward pass starts earlier.
    full_alpha = model.alphas_cumprod[-1]
    full_sigma = torch.sqrt((1 - full_alpha) / full_alpha)
    selected_index = 501 if strength == 0.5 else 751  # the real four-step DDIM schedule
    a = model.alphas_cumprod[selected_index]
    expected = a.sqrt() * p.init_latent + (1 - a).sqrt() * (torch.ones_like(p.init_latent) - p.init_latent / full_sigma)
    torch.testing.assert_close(result, expected)
