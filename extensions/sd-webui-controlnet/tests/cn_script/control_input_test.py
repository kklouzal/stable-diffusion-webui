import importlib
import types
import unittest
from unittest import mock

import numpy as np
import torch
from einops import rearrange

utils = importlib.import_module("extensions.sd-webui-controlnet.tests.utils", "utils")

from scripts import controlnet, hook  # noqa: E402
from scripts.controlnet import clear_all_secondary_control_models, get_pytorch_control  # noqa: E402
from scripts.enums import ControlModelType  # noqa: E402
from scripts.hook import BasicTransformerBlockSGM, ControlParams, UnetHook  # noqa: E402


def former_get_pytorch_control(x):
    """The former convert-on-CPU implementation (independent oracle)."""
    y = torch.from_numpy(x)
    y = y.float() / 255.0
    y = rearrange(y, 'h w c -> 1 c h w')
    y = y.clone()
    y = y.to(controlnet.devices.get_device_for("controlnet"))
    return y.clone()


class TestGetPytorchControl(unittest.TestCase):
    def test_matches_former_path_values_and_layout(self):
        rng = np.random.default_rng(0)
        every_value = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
        cases = [
            every_value,
            rng.integers(0, 256, (37, 53, 3), dtype=np.uint8),
            rng.integers(0, 256, (8, 8, 4), dtype=np.uint8),
            rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)[:, ::2],  # strided view
            (rng.random((9, 7, 4)) * 255).astype(np.float32),  # inpaint maps are float32
        ]
        for x in cases:
            with self.subTest(dtype=x.dtype, shape=x.shape):
                expected = former_get_pytorch_control(x)
                got = get_pytorch_control(x)
                self.assertEqual(got.dtype, expected.dtype)
                self.assertEqual(got.shape, expected.shape)
                self.assertEqual(got.stride(), expected.stride())
                self.assertTrue(torch.equal(got, expected))
                got.add_(1)  # result owns its storage: the lookup table is untouched
        self.assertTrue(torch.equal(controlnet._UINT8_TO_UNIT, torch.arange(256, dtype=torch.float32) / 255.0))


class FakeSDXLUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_blocks = torch.nn.ModuleList(
            [torch.nn.Sequential(BasicTransformerBlockSGM(32, 1, 32)) if i in (4, 7) else torch.nn.Identity() for i in range(9)])
        self.middle_block = torch.nn.Sequential(BasicTransformerBlockSGM(64, 1, 64))
        self.output_blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(6)])

    def forward(self, x, timesteps=None, context=None, y=None, **kwargs):
        return x


def reference_only_param():
    return ControlParams(
        control_model=None, preprocessor={"name": "reference_only", "threshold_a": 0.5, "threshold_b": 0.5},
        hint_cond=torch.zeros(1, 3, 8, 8), weight=1.0, guidance_stopped=False, start_guidance_percent=0.0,
        stop_guidance_percent=1.0, advanced_weighting=None, control_model_type=ControlModelType.AttentionInjection,
        hr_hint_cond=None, global_average_pooling=False, soft_injection=False, cfg_injection=False,
    )


class TestSecondaryHijackRegistry(unittest.TestCase):
    def test_reference_hijacks_are_registered_and_restored_without_module_walks(self):
        unet = FakeSDXLUNet()
        attn = [m for m in unet.modules() if isinstance(m, BasicTransformerBlockSGM)]
        gn = [unet.middle_block] + [unet.input_blocks[i] for i in (4, 5, 7, 8)] + list(unet.output_blocks)
        originals = {m: (m._forward if m in attn else None, m.forward) for m in attn + gn}
        process = types.SimpleNamespace(sample=lambda *a, **k: None)
        sd_ldm = types.SimpleNamespace(is_sdxl=True)

        owner = UnetHook()
        owner.hook(unet, sd_ldm, [reference_only_param()], process)
        self.assertEqual(set(unet._controlnet_secondary_hijacks), {(m, "_forward") for m in attn} | {(m, "forward") for m in gn})
        for m in attn:
            self.assertNotEqual(m._forward, originals[m][0])
        for m in gn:
            self.assertNotEqual(m.forward, originals[m][1])
        owner.restore()

        walk = mock.Mock(side_effect=AssertionError("full UNet module walk"))
        with mock.patch.object(hook, "torch_dfs", walk):
            clear_all_secondary_control_models(unet)  # controlnet_main_entry / postprocess
            plain = UnetHook()
            plain.hook(unet, sd_ldm, [], process)  # a request without reference units
            plain.restore()
        walk.assert_not_called()
        self.assertFalse(unet._controlnet_secondary_hijacks)
        for m in attn:
            self.assertEqual(m._forward, originals[m][0])
        for m in gn:
            self.assertEqual(m.forward, originals[m][1])

    def test_interrupted_reference_preserves_idle_forward_and_releases_activations(self):
        unet = FakeSDXLUNet()
        block = unet.output_blocks[0]
        unet.forward = lambda x, **kwargs: block(x)
        sd = types.SimpleNamespace(is_sdxl=True)
        owner = UnetHook()
        reference = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        later = reference + 100

        def interrupted():
            owner.gn_auto_machine = hook.AutoMachine.Write
            block(reference)
            owner.gn_auto_machine = hook.AutoMachine.Read
            raise RuntimeError("interrupted before the reference statistics were consumed")

        process = types.SimpleNamespace(sample=interrupted)
        owner.hook(unet, sd, [reference_only_param()], process)
        self.addCleanup(owner.restore)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            process.sample()
        self.assertTrue(block.mean_bank)
        with self.subTest(check="idle"):
            torch.testing.assert_close(unet(later), later)
        # A different owner can wrap an installed block before cleanup.
        installed = block.forward
        foreign = lambda x: installed(x) + 1
        block.forward = foreign
        owner.restore()
        with self.subTest(check="foreign owner"):
            self.assertIs(block.forward, foreign)
            torch.testing.assert_close(block(later), later + 1)
        self.assertFalse(block.mean_bank)
        self.assertFalse(block.var_bank)
        self.assertFalse(block.style_cfgs)
        # The next request captures today's baseline, including the foreign wrapper.
        owner.hook(unet, sd, [reference_only_param()], types.SimpleNamespace(sample=lambda: None))
        owner.restore()
        self.assertIs(block.forward, foreign)


if __name__ == "__main__":
    unittest.main()
