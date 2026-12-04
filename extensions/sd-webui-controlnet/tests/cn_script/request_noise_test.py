"""The reference (reference_only/adain/adain+attn) and ReVision q_sample noise comes from a generator seeded per
process.sample() call from the batch's first image seed, not from the global RNG."""
import importlib
import types
import unittest
from unittest import mock

import torch

utils = importlib.import_module("extensions.sd-webui-controlnet.tests.utils", "utils")

from modules import rng  # noqa: E402
from scripts.controlnet import ControlModelType, ControlNetUnit, Script  # noqa: E402
from scripts.hook import AbstractLowScaleModel, UnetHook  # noqa: E402

hook_leak_test = importlib.import_module("extensions.sd-webui-controlnet.tests.cn_script.hook_leak_test")
FakeUNet, control_param = hook_leak_test.FakeUNet, hook_leak_test.control_param

SHAPE = (2, 4, 8, 8)


def sample_noise(seeds, draws=2, prior_global_draws=0):
    """Hook a fake UNet, run one p.sample() that draws hook noise `draws` times, after consuming the global RNG."""
    hook = UnetHook()
    drawn = []

    def body():
        drawn.extend(hook.noise_like(torch.zeros(SHAPE, dtype=torch.bfloat16)) for _ in range(draws))
        return drawn

    sd_model = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=FakeUNet()), is_sdxl=False)
    p = types.SimpleNamespace(sd_model=sd_model, seeds=seeds, sample=lambda *args, **kwargs: body())
    hook.hook(model=sd_model.model.diffusion_model, sd_ldm=sd_model, control_params=[control_param()], process=p)
    try:
        torch.manual_seed(prior_global_draws)
        torch.randn(prior_global_draws * 7 + 1)
        p.sample(conditioning=[], unconditional_conditioning=[])
        assert hook.noise_generator is None  # dropped when the sample() call ends
        return drawn
    finally:
        hook.restore()


class TestRequestNoise(unittest.TestCase):
    def test_same_seed_same_noise_whatever_the_global_rng_did(self):
        first = sample_noise([123, 124], prior_global_draws=0)
        second = sample_noise([123, 124], prior_global_draws=5)
        for a, b in zip(first, second):
            self.assertEqual(a.dtype, torch.bfloat16)
            self.assertEqual(tuple(a.shape), SHAPE)
            self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(first[0], first[1]))  # successive calls of one sample() draw on

    def test_noise_follows_the_first_image_seed(self):
        self.assertFalse(torch.equal(sample_noise([123])[0], sample_noise([124])[0]))
        self.assertTrue(torch.equal(sample_noise([123])[0], sample_noise([123, 999])[0]))

    def test_not_the_initial_latent_noise_of_that_seed(self):
        initial = rng.randn_without_seed(SHAPE, generator=rng.create_generator(123)).to(torch.bfloat16)
        self.assertFalse(torch.equal(sample_noise([123])[0], initial))

    def test_revision_q_sample_takes_the_hook_noise(self):
        x0 = torch.rand(1, 1280)
        t = torch.tensor([500])
        noise = torch.randn(1, 1280, generator=torch.Generator().manual_seed(0))
        sampler = AbstractLowScaleModel()
        expected = sampler.sqrt_alphas_cumprod[500].float() * x0 + sampler.sqrt_one_minus_alphas_cumprod[500].float() * noise
        torch.testing.assert_close(sampler.q_sample(x0, t, noise), expected)

    def test_refiner_uses_the_current_batch_lama_hint(self):
        script = Script()
        p = types.SimpleNamespace(refiner_checkpoint="refiner", sd_model=types.SimpleNamespace(
            sqrt_alphas_cumprod=torch.full((1000,), 0.5),
            sqrt_one_minus_alphas_cumprod=torch.full((1000,), 0.25),
        ))
        hints = [torch.full((1, *SHAPE[1:]), 2.0), torch.full((1, *SHAPE[1:]), -4.0), None]
        setup_hints = iter(hints)

        def setup_control(process):
            process.controlnet_noise_modifier = next(setup_hints)

        with mock.patch.object(script, "controlnet_hack", side_effect=setup_control) as setup:
            script.process(p)
            setup.assert_not_called()
            for batch, hint in enumerate(hints):
                with self.subTest(batch=batch):
                    # Core installs a fresh RNG before invoking each before_process_batch hook.
                    noise = torch.full(SHAPE, 8.0 + batch)
                    p.rng = types.SimpleNamespace(next=lambda noise=noise: noise)
                    script.before_process_batch(p)
                    expected = noise if hint is None else 0.5 * hint + 0.25 * noise
                    torch.testing.assert_close(p.rng.next(), expected)
                    torch.testing.assert_close(p.rng.next(), noise)

    def test_nonrefiner_uses_lama_only_for_initial_draw_in_each_batch(self):
        script = Script()
        hint = torch.full((1, *SHAPE[1:]), 2.0)
        p = hook_leak_test.fake_processing(FakeUNet(), lambda: None)
        p.sd_model.sqrt_alphas_cumprod = torch.full((1000,), 0.5)
        p.sd_model.sqrt_one_minus_alphas_cumprod = torch.full((1000,), 0.25)
        unit = ControlNetUnit(module="inpaint_only+lama")
        model = mock.Mock()
        model.control_model.global_average_pooling = False
        with (
            mock.patch.object(Script, "get_enabled_units", return_value=[unit]),
            mock.patch.object(Script, "check_sd_version_compatible"),
            mock.patch.object(Script, "load_control_model", return_value=(model, ControlModelType.ControlNet)),
            mock.patch("scripts.controlnet.get_control", return_value=([hint], [None], [])),
            mock.patch.object(UnetHook, "call_vae_using_process", return_value=hint) as encode,
        ):
            script.process(p)
            self.addCleanup(script.latest_network.restore)
            for batch in range(3):
                noise = torch.full(SHAPE, 8.0 + batch)
                p.rng = types.SimpleNamespace(next=lambda noise=noise: noise)
                script.before_process_batch(p)
                with self.subTest(batch=batch, draw="initial"):
                    torch.testing.assert_close(p.rng.next(), 0.5 * hint + 0.25 * noise)
                # Ancestral samplers draw additional noise of the same shape through the same RNG.
                with self.subTest(batch=batch, draw="ancestral"):
                    torch.testing.assert_close(p.rng.next(), noise)
            encode.assert_called_once_with(p, hint)


if __name__ == "__main__":
    unittest.main()
