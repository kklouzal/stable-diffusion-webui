import importlib
import json
import os
import struct
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save_file

utils = importlib.import_module("extensions.sd-webui-controlnet.tests.utils", "utils")

from modules import devices, shared  # noqa: E402
from modules.processing import StableDiffusionProcessingTxt2Img  # noqa: E402
from scripts.cldm import ControlNet, PlugableControlModel  # noqa: E402
import scripts.controlnet as controlnet_script  # noqa: E402
from internal_controlnet.cache_contract import AtomicLRU  # noqa: E402
from scripts.controlnet import Script  # noqa: E402
from scripts.controlnet_model_guess import ControlModel, build_model_by_guess  # noqa: E402
from scripts.enums import ControlModelType  # noqa: E402
from scripts.hook import ControlParams, TorchCache, UnetHook, register_schedule  # noqa: E402
from scripts import controlnet_model_guess  # noqa: E402


class TestControlVaeCache(unittest.TestCase):
    """Keys must distinguish input values and encoder state while preserving exact repeats."""

    def test_hint_refresh_admits_only_unintercepted_sdxl_posterior_mode(self):
        from modules.sd_models_xl import DiagonalGaussianMode
        from scripts.hook import _can_refresh_vae_hints
        from sgm.models.autoencoder import AutoencoderKL
        from sgm.models.diffusion import DiffusionEngine
        from sgm.modules.autoencoding.regularizers import DiagonalGaussianRegularizer

        # Real inference classes without allocating checkpoint weights.
        model = DiffusionEngine.__new__(DiffusionEngine)
        torch.nn.Module.__init__(model)
        vae = AutoencoderKL.__new__(AutoencoderKL)
        torch.nn.Module.__init__(vae)
        vae.encoder = torch.nn.Identity()
        vae.regularization = DiagonalGaussianMode()
        model.first_stage_model = vae
        model.eval()
        process = types.SimpleNamespace(sd_model=model)

        self.assertTrue(_can_refresh_vae_hints(process))
        handle = vae.encoder.register_forward_pre_hook(lambda *_args: None)
        try:
            self.assertFalse(_can_refresh_vae_hints(process))
        finally:
            handle.remove()
        vae.regularization = DiagonalGaussianRegularizer(sample=True).eval()
        self.assertFalse(_can_refresh_vae_hints(process))

    def test_exact_key_distinguishes_sub_bucket_values_layout_and_dtype(self):
        zeros = torch.zeros(1, 3, 4, 4, dtype=torch.bfloat16)
        near = zeros.clone()
        near[0, 0, 0, 0] = 2**-12
        self.assertEqual(TorchCache.hash(zeros), TorchCache.hash(zeros.clone()))
        self.assertNotEqual(TorchCache.hash(zeros), TorchCache.hash(near))
        self.assertNotEqual(TorchCache.hash(zeros), TorchCache.hash(zeros.reshape(1, 3, 2, 8)))
        self.assertNotEqual(TorchCache.hash(zeros), TorchCache.hash(zeros.contiguous(memory_format=torch.channels_last)))
        self.assertNotEqual(TorchCache.hash(zeros), TorchCache.hash(zeros.float()))

    def test_distinct_inputs_and_vae_reloads_encode_independently(self):
        calls = []

        def encode(img):
            calls.append(img.clone())
            return img + len(calls)

        model = types.SimpleNamespace(encode_first_stage=encode, get_first_stage_encoding=lambda z: z)
        p = types.SimpleNamespace(sd_model=model)
        first = torch.full((1, 3, 4, 4), 0.5)
        close = first.clone()
        close[0, 0, 0, 0] += 2**-14
        with mock.patch.multiple(
            devices, device=torch.device("cpu"), dtype_vae=torch.float32, dtype_unet=torch.float32,
            autocast=lambda: torch.autocast("cpu", enabled=False),
        ), mock.patch("scripts.hook.openclaw_cache_epochs.epoch_subset", return_value=()) as epochs:
            a = UnetHook.call_vae_using_process(p, first)
            b = UnetHook.call_vae_using_process(p, close)
            self.assertTrue(torch.equal(a, UnetHook.call_vae_using_process(p, first)))
            self.assertTrue(torch.equal(b, UnetHook.call_vae_using_process(p, close)))
            self.assertEqual(len(calls), 2)

            epochs.return_value = (("vae_bytes_epoch", 1),)
            c = UnetHook.call_vae_using_process(p, first)
            self.assertFalse(torch.equal(c, a))
            self.assertEqual(len(calls), 3)

            # Sampling a posterior makes identical image bytes insufficient.
            model.is_sd3 = True
            self.assertFalse(torch.equal(
                UnetHook.call_vae_using_process(p, first),
                UnetHook.call_vae_using_process(p, first),
            ))
            self.assertEqual(len(calls), 5)

    def test_vae_encode_with_a_bfloat16_vae(self):
        encoded = []

        def encode_first_stage(img):
            encoded.append(img.dtype)
            return torch.nn.functional.avg_pool2d(torch.cat([img, img[:, :1]], dim=1), 8)

        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(
            encode_first_stage=encode_first_stage, get_first_stage_encoding=lambda z: z))
        x = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(1))
        with mock.patch.object(devices, "dtype_vae", torch.bfloat16), \
                mock.patch.object(devices, "dtype_unet", torch.bfloat16), \
                mock.patch.object(devices, "device", torch.device("cpu")), \
                mock.patch.object(devices, "autocast", lambda *a, **k: torch.autocast("cpu", enabled=False)):
            latent = UnetHook.call_vae_using_process(p, x)
            again = UnetHook.call_vae_using_process(p, x)
        self.assertEqual(encoded, [torch.bfloat16])  # the second call hits the per-process cache
        self.assertEqual(latent.dtype, torch.bfloat16)
        self.assertEqual(tuple(latent.shape), (1, 4, 2, 2))
        self.assertTrue(torch.equal(latent, again))

    def test_successful_vae_retry_uses_original_hint_and_matches_the_next_request(self):
        encoded = []

        def encode_first_stage(image):
            encoded.append(image.clone())
            if image.dtype == torch.bfloat16:
                return torch.full_like(image, float('nan'))
            return (image - 0.0625) * 16

        vae = torch.nn.Linear(1, 1, dtype=torch.bfloat16)
        model = types.SimpleNamespace(first_stage_model=vae, encode_first_stage=encode_first_stage,
                                      get_first_stage_encoding=lambda z: z)
        p = types.SimpleNamespace(sd_model=model)
        pixels = torch.full((1, 3, 2, 2), 0.53125 + 2**-14)
        expected_input = pixels * 2 - 1
        with mock.patch.multiple(devices, device=torch.device("cpu"), dtype_vae=torch.bfloat16,
                                 dtype_unet=torch.bfloat16, autocast=nullcontext):
            first = UnetHook.call_vae_using_process(p, pixels)
            self.assertEqual(devices.dtype_vae, torch.float32)
            self.assertEqual(vae.weight.dtype, torch.float32)
            # The recovered value was published under the precise, promoted input.
            self.assertTrue(torch.equal(UnetHook.call_vae_using_process(p, pixels), first))
            self.assertEqual(len(encoded), 2)
            next_request = UnetHook.call_vae_using_process(types.SimpleNamespace(sd_model=model), pixels)

        self.assertTrue(torch.equal(encoded[1], expected_input))
        self.assertTrue(torch.equal(encoded[2], expected_input))
        self.assertTrue(torch.equal(first, next_request))
        self.assertEqual(first[0, 0, 0, 0].item(), 0.001953125)


class TestSdxlScheduleTables(unittest.TestCase):
    """register_schedule's tables are indexed with `.to(x)` on every UNet call of reference, inpaint_only and
    colorfix units; on the CPU each call was a pageable host-to-device copy (a stream sync)."""

    def test_tables_live_on_the_sampling_device_with_the_same_values(self):
        on_cpu, on_meta = types.SimpleNamespace(), types.SimpleNamespace()
        register_schedule(on_cpu)
        with mock.patch.object(devices, "device", torch.device("meta")):
            register_schedule(on_meta)
        names = ["betas", "alphas_cumprod_prev", "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod",
                 "log_one_minus_alphas_cumprod", "sqrt_recip_alphas_cumprod", "sqrt_recipm1_alphas_cumprod"]
        for name in names:
            self.assertEqual(getattr(on_meta, name).device.type, "meta")
            self.assertEqual(getattr(on_cpu, name).dtype, torch.float32)
        # Values: the scaled-linear SDXL/SD schedule, float64 numpy rounded once to float32.
        betas = np.linspace(0.00085 ** 0.5, 0.0120 ** 0.5, 1000, dtype=np.float64) ** 2
        acp = np.cumprod(1.0 - betas)
        torch.testing.assert_close(on_cpu.sqrt_recipm1_alphas_cumprod, torch.tensor(np.sqrt(1.0 / acp - 1), dtype=torch.float32), rtol=1e-6, atol=0)


TINY_SDXL_CONTROLNET = dict(
    in_channels=4,
    model_channels=32,
    hint_channels=3,
    num_res_blocks=2,
    attention_resolutions=[2, 4],
    channel_mult=[1, 2, 2],
    num_head_channels=16,
    use_linear_in_transformer=True,
    transformer_depth=[0, 1, 1],
    context_dim=16,
    num_classes="sequential",
    adm_in_channels=12,
    use_fp16=False,
)


# The union condition transformer is 320 wide (SDXL's model_channels) whatever the config says.
TINY_SDXL_UNION_CONTROLNET = dict(
    TINY_SDXL_CONTROLNET,
    model_channels=320,
    num_res_blocks=1,
    attention_resolutions=[],
    channel_mult=[1],
    num_head_channels=64,
    transformer_depth=[1],
    union_controlnet_num_control_type=8,
)


def cpu_controlnet_env():
    return mock.patch.multiple(devices, get_device_for=lambda name: torch.device("cpu"), dtype_unet=torch.float32)


def pre_hook_count(module):
    return len(module._forward_pre_hooks)


class TestAggressiveLowVram(unittest.TestCase):
    """A low-VRAM unit calls aggressive_lowvram() before every ControlNet forward on a model that is cached
    across requests: its pre-hooks must not pile up, a later full-VRAM use must drop them, and union models
    must bring their union parts to the device too."""

    def test_hooks_are_registered_once_and_removed_by_fullvram(self):
        model = PlugableControlModel(TINY_SDXL_CONTROLNET).eval()
        cm = model.control_model
        with cpu_controlnet_env(), torch.no_grad():
            for _ in range(3):
                model.aggressive_lowvram()
            hooked = [cm.time_embed, cm.input_hint_block, cm.label_emb, cm.middle_block, cm.middle_block_out, *cm.input_blocks, *cm.zero_convs]
            self.assertTrue(all(pre_hook_count(m) == 1 for m in hooked))
            x = torch.randn(2, 4, 8, 8)
            out = model(x=x, hint=torch.rand(1, 3, 64, 64), timesteps=torch.tensor([10.0, 500.0]), context=torch.randn(2, 5, 16), y=torch.randn(2, 12))
            self.assertEqual(len(out), 10)
            model.fullvram()
            self.assertTrue(all(pre_hook_count(m) == 0 for m in hooked))
            self.assertIsNone(model.gpu_component)

    def test_union_parts_are_hooked(self):
        model = PlugableControlModel(TINY_SDXL_UNION_CONTROLNET).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0, 0.02)  # task_embedding is created with torch.empty
        cm = model.control_model
        with cpu_controlnet_env(), torch.no_grad():
            model.aggressive_lowvram()
            for m in (cm.transformer_layes, cm.spatial_ch_projs, cm.control_add_embedding):
                self.assertEqual(pre_hook_count(m), 1)
            guided = cm.compute_guided_hint(torch.rand(1, 3, 64, 64), [1])
            self.assertEqual(tuple(guided.shape), (1, 320, 8, 8))
            self.assertTrue(torch.isfinite(guided).all())


class TestNhwcGroupNormLayout(unittest.TestCase):
    """NHWC GroupNorm switch, controlnet scope (modules/openclaw_nhwc_groupnorm.py): full-VRAM use keeps the weights
    channels_last like the --opt-channelslast SD model's; low-VRAM use, Control-LoRA or the scope off keep or restore
    the checkpoint layout bit for bit. The model is cached across requests, so each transition happens once."""

    def setUp(self):
        from modules import openclaw_nhwc_groupnorm, shared

        cmd_opts = getattr(shared, "cmd_opts", None) or types.SimpleNamespace()
        patches = [
            mock.patch.object(openclaw_nhwc_groupnorm, "_SCOPES", frozenset({"controlnet"})),
            mock.patch.object(shared, "cmd_opts", cmd_opts, create=True),
            mock.patch.object(cmd_opts, "opt_channelslast", True, create=True),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.switch = openclaw_nhwc_groupnorm

    @staticmethod
    def conv_weights(model):
        return [p for p in model.parameters() if p.dim() == 4 and p.shape[-1] > 1]

    def test_fullvram_converts_and_lowvram_or_scope_off_restores(self):
        model = PlugableControlModel(TINY_SDXL_CONTROLNET).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0, 0.05)  # the zero convs would make every output zero
        before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        x, hint = torch.randn(2, 4, 8, 8), torch.rand(1, 3, 64, 64)
        kwargs = dict(timesteps=torch.tensor([10.0, 500.0]), context=torch.randn(2, 5, 16), y=torch.randn(2, 12))
        with cpu_controlnet_env(), torch.no_grad():
            reference = model(x=x, hint=hint, **kwargs)
            model.fullvram()
            weights = self.conv_weights(model)
            self.assertTrue(weights and all(w.is_contiguous(memory_format=torch.channels_last) and not w.is_contiguous() for w in weights))
            for got, expected in zip(model(x=x, hint=hint, **kwargs), reference, strict=True):
                torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)  # same values, other conv algorithms
            model.aggressive_lowvram()
            self.assertTrue(all(w.is_contiguous() for w in self.conv_weights(model)))
            self.assertTrue(all(torch.equal(model.state_dict()[name], tensor) for name, tensor in before.items()))
            model.fullvram()
            with mock.patch.object(self.switch, "_SCOPES", frozenset()):
                model.fullvram()
            self.assertTrue(all(w.is_contiguous() for w in self.conv_weights(model)))
            self.assertTrue(all(torch.equal(model.state_dict()[name], tensor) for name, tensor in before.items()))

    def test_control_lora_or_an_nchw_sd_model_keep_the_checkpoint_layout(self):
        from modules import shared

        model = PlugableControlModel(TINY_SDXL_CONTROLNET).eval()
        model.is_control_lora = True
        with cpu_controlnet_env():
            model.fullvram()
        self.assertTrue(all(w.is_contiguous() for w in self.conv_weights(model)))

        model = PlugableControlModel(TINY_SDXL_CONTROLNET).eval()
        with cpu_controlnet_env(), mock.patch.object(shared.cmd_opts, "opt_channelslast", False):
            model.fullvram()
        self.assertTrue(all(w.is_contiguous() for w in self.conv_weights(model)))


class TestModelCacheCheckpointDependence(unittest.TestCase):
    """'difference' ControlNets bake the UNet's weights in at build time; other models do not depend on the loaded
    checkpoint. With --no-hashing the checkpoint sha256 is None and checkpoint switches load in place into the same
    UNet object, so the checkpoint file identifies the build a 'difference' model needs. Other models must stay
    cached across checkpoint switches (a rebuild keeps a second multi-GB copy alive on unified memory)."""

    def run_loads(self, state_dict, checkpoints):
        with tempfile.TemporaryDirectory() as tmp:
            cn_path = os.path.join(tmp, "control.safetensors")
            paths = {name: os.path.join(tmp, f"{name}.safetensors") for name in set(checkpoints)}
            for path in (cn_path, *paths.values()):
                with open(path, "wb") as f:
                    f.write(b"x")
            unet = torch.nn.Identity()
            builds = []

            def build_model_by_guess(sd, unet_arg, model_path):
                builds.append(dict(sd))
                return ControlModel(torch.nn.Linear(1, 1), ControlModelType.ControlNet)

            models = []
            with mock.patch.object(Script, "_resolve_model_path", staticmethod(lambda model: (model, cn_path))), \
                    mock.patch.object(Script, "model_load_cache", AtomicLRU(2, "test-controlnet-model")), \
                    mock.patch.object(controlnet_script, "load_state_dict", lambda path, **kwargs: dict(state_dict)), \
                    mock.patch.object(controlnet_script, "build_model_by_guess", build_model_by_guess):
                for name in checkpoints:
                    info = types.SimpleNamespace(filename=paths[name], sha256=None)
                    p = types.SimpleNamespace(sd_model=types.SimpleNamespace(sd_checkpoint_info=info, dtype=torch.float32))
                    models.append(Script.load_control_model(p, unet, "control"))
            return builds, models

    def test_difference_model_is_rebuilt_for_another_checkpoint(self):
        builds, _ = self.run_loads({"difference": torch.zeros(0), "w": torch.zeros(1)}, ["a", "a", "b", "b", "a"])
        self.assertEqual(len(builds), 3)  # a, b, then a again

    def test_difference_model_uses_checkpoint_weights_despite_active_lora(self):
        unet = torch.nn.Module()
        unet.proj = torch.nn.Linear(2, 2)
        base = torch.full_like(unet.proj.weight, 0.25)
        with torch.no_grad():
            unet.proj.weight.fill_(17)
        unet.proj.network_current_names = ("prior-request-lora",)
        unet.proj.network_weights_backup = base
        unet.proj.network_bias_backup = None  # the prior request introduced a bias
        sd = {
            "difference": torch.tensor(1),
            "input_hint_block.0.weight": torch.zeros(8, 3, 3, 3),
            "input_blocks.5.1.transformer_blocks.0.attn2.to_k.weight": torch.zeros(16, 768),
            "proj.weight": torch.full_like(base, 0.125),
            "proj.bias": torch.ones(2),
        }
        with mock.patch.object(controlnet_model_guess, "PlugableControlModel") as construct:
            build_model_by_guess(sd, unet, "difference.safetensors")
        loaded = construct.call_args.args[1]
        self.assertTrue(torch.equal(loaded["proj.weight"], torch.full_like(base, 0.375)))
        self.assertTrue(torch.equal(loaded["proj.bias"], torch.ones(2)))
        self.assertTrue(torch.equal(unet.proj.weight, torch.full_like(base, 17)))

    def test_other_models_survive_checkpoint_switches(self):
        builds, models = self.run_loads({"w": torch.zeros(1)}, ["a", "b", "a"])
        self.assertEqual(len(builds), 1)
        self.assertIs(models[0].model, models[2].model)

    def test_key_ignores_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            cn_path = os.path.join(tmp, "control.safetensors")
            with open(cn_path, "wb") as f:
                f.write(b"x")
            unet = torch.nn.Identity()

            def key(checkpoint, sha256):
                info = types.SimpleNamespace(filename=os.path.join(tmp, checkpoint), sha256=sha256)
                p = types.SimpleNamespace(sd_model=types.SimpleNamespace(sd_checkpoint_info=info, dtype=torch.bfloat16))
                with mock.patch.object(Script, "_resolve_model_path", staticmethod(lambda model: (model, cn_path))):
                    return Script._model_cache_key(p, unet, "control")

            self.assertEqual(key("a.safetensors", "aa"), key("b.safetensors", "bb"))


class TestModelCacheSourceOwnership(unittest.TestCase):
    weight_key = "input_hint_block.0.weight"
    config = dict(TINY_SDXL_CONTROLNET, use_fp16=False)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "control.safetensors"
        with torch.device("meta"):
            shaped = ControlNet(**self.config).state_dict()
        self.weights = {key: torch.ones(value.shape, dtype=value.dtype) for key, value in shaped.items()}
        self.request = types.SimpleNamespace(sd_model=types.SimpleNamespace(dtype=torch.float32))
        self.unet = torch.nn.Identity()
        for patch in (
            mock.patch.object(Script, "_resolve_model_path", return_value=("control", str(self.path))),
            mock.patch.object(Script, "model_load_cache", AtomicLRU(2, "test-source-ownership")),
            mock.patch.dict(controlnet_script.shared.opts.data, {"control_net_model_cache_size": 2}),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def replace_weight_in_place(self):
        with self.path.open("r+b") as source:
            header_size = int.from_bytes(source.read(8), "little")
            start, end = json.loads(source.read(header_size))[self.weight_key]["data_offsets"]
            source.seek(8 + header_size + start)
            source.write(struct.pack("<f", 7.0) * ((end - start) // 4))

    def build(self, weights, _unet, _model_path):
        return ControlModel(PlugableControlModel(self.config, weights, dtype=torch.float32), ControlModelType.ControlNet)

    def load(self):
        return Script.load_control_model(self.request, self.unet, "control").model.control_model

    def test_published_cpu_weights_stay_fixed_after_same_inode_edit(self):
        with mock.patch.object(controlnet_script, "build_model_by_guess", self.build):
            save_file(self.weights, self.path)
            inode = self.path.stat().st_ino
            original = self.load()
            self.assertIs(self.load(), original)
            self.replace_weight_in_place()
            self.assertEqual(self.path.stat().st_ino, inode)
            self.assertTrue(torch.equal(original.state_dict()[self.weight_key], self.weights[self.weight_key]))
            replacement = self.load()
            self.assertIsNot(replacement, original)
            self.assertTrue(torch.equal(replacement.state_dict()[self.weight_key], torch.full_like(self.weights[self.weight_key], 7)))

    def test_edit_during_model_build_does_not_publish_a_stale_cache_entry(self):
        save_file(self.weights, self.path)

        def build_then_edit(*args):
            model = self.build(*args)
            self.replace_weight_in_place()
            return model

        with mock.patch.object(controlnet_script, "build_model_by_guess", build_then_edit):
            with self.assertRaisesRegex(RuntimeError, "ControlNet source changed while building model"):
                self.load()
        self.assertEqual(Script.model_load_cache.info()["size"], 0)

        with mock.patch.object(controlnet_script, "build_model_by_guess", self.build):
            loaded = self.load()
        self.assertTrue(torch.equal(loaded.state_dict()[self.weight_key], torch.full_like(self.weights[self.weight_key], 7)))
        self.assertEqual(Script.model_load_cache.info()["size"], 1)


def a1111_hires_size(width, height, hr_scale, hr_resize_x, hr_resize_y):
    """The final hires pixel size of A1111's own calculate_target_resolution (+ its latent truncation)."""
    p = StableDiffusionProcessingTxt2Img.__new__(StableDiffusionProcessingTxt2Img)
    p.width, p.height, p.hr_scale, p.hr_resize_x, p.hr_resize_y = width, height, hr_scale, hr_resize_x, hr_resize_y
    p.extra_generation_params = {}
    p.truncate_x = p.truncate_y = 0
    p.applied_old_hires_behavior_to = None
    StableDiffusionProcessingTxt2Img.calculate_target_resolution(p)
    return (p.hr_upscale_to_y // 8 - p.truncate_y) * 8, (p.hr_upscale_to_x // 8 - p.truncate_x) * 8


class TestHiresTargetDimensions(unittest.TestCase):
    def test_matches_a1111_hires_size(self):
        cases = [
            (1024, 768, 1.5, 0, 0),
            (1024, 768, 1.0, 1536, 0),     # width only: the height follows the aspect ratio
            (1024, 768, 1.0, 0, 1152),     # height only
            (1024, 1024, 1.0, 1536, 1024),  # both: upscaled, then truncated to the requested size
            (832, 1216, 2.0, 0, 0),
            # The core floors a scaled size with 1e-9 slack: int(800 * 1.15) == 919, the hires latent is 920 px.
            (800, 800, 1.15, 0, 0),
            (1320, 1320, 1.4, 0, 0),
            (1440, 1440, 1.15, 0, 0),
            # Both dimensions, not multiples of 8: the truncation keeps ceil(requested / 8) latents.
            (1024, 1024, 1.0, 1536, 1020),
            (1024, 1024, 1.0, 1028, 1040),
            (1024, 768, 1.0, 1500, 1000),
        ]
        with mock.patch("modules.processing.opts", types.SimpleNamespace(use_old_hires_fix_width_height=False)):
            for width, height, hr_scale, hr_resize_x, hr_resize_y in cases:
                p = StableDiffusionProcessingTxt2Img.__new__(StableDiffusionProcessingTxt2Img)
                p.width, p.height, p.enable_hr = width, height, True
                p.hr_scale, p.hr_resize_x, p.hr_resize_y = hr_scale, hr_resize_x, hr_resize_y
                h, w, hr_y, hr_x = Script.get_target_dimensions(p)
                self.assertEqual((h, w), (height, width))
                self.assertEqual((hr_y, hr_x), a1111_hires_size(width, height, hr_scale, hr_resize_x, hr_resize_y), (width, height, hr_scale, hr_resize_x, hr_resize_y))

    def test_legacy_dimensions_match_both_passes_before_and_after_core_init(self):
        cases = [
            (1024, 1024, (512, 512, 1024, 1024)),
            (1280, 768, (448, 704, 768, 1280)),
        ]
        with mock.patch("modules.processing.opts", types.SimpleNamespace(use_old_hires_fix_width_height=True)):
            for width, height, expected in cases:
                with self.subTest(width=width, height=height):
                    p = StableDiffusionProcessingTxt2Img.__new__(StableDiffusionProcessingTxt2Img)
                    p.width, p.height, p.enable_hr = width, height, True
                    p.extra_generation_params = {"Existing metadata": True}
                    original = p.__dict__.copy()

                    # ControlNet normally prepares hints before p.init() resolves the sizes.
                    self.assertEqual(Script.get_target_dimensions(p), expected)
                    self.assertEqual(p.__dict__, original)
                    self.assertEqual(p.extra_generation_params, {"Existing metadata": True})

                    p.calculate_target_resolution()
                    self.assertEqual((p.height, p.width), expected[:2])
                    self.assertEqual(((p.hr_upscale_to_y // 8 - p.truncate_y) * 8,
                                      (p.hr_upscale_to_x // 8 - p.truncate_x) * 8), expected[2:])
                    # Refiner workflows prepare ControlNet at the later before-process-batch hook.
                    self.assertEqual(Script.get_target_dimensions(p), expected)


class _FakeUNet:
    def __init__(self):
        self.forward = lambda x, **kwargs: x

    def children(self):
        return []


class TestHiresCondsMarked(unittest.TestCase):
    """sample_hr_pass computes p.hr_c/p.hr_uc after process.sample started (hires_fix_use_firstpass_conds off, the
    default and the GB10 config) and runs scripts.before_hr right before sampling with them."""

    def test_hires_conds_computed_inside_sample_reach_the_unet_marked(self):
        from modules import prompt_parser as pp
        from scripts.hook import unmark_prompt_context

        gen = torch.Generator().manual_seed(0)

        def leaf():
            return pp.ScheduledPromptConditioning(end_at_step=20, cond={
                "crossattn": torch.randn(77, 8, generator=gen), "vector": torch.randn(16, generator=gen)})

        hr_c = pp.MulticondLearnedConditioning(shape=(1,), batch=[[pp.ComposableScheduledPromptConditioning([leaf()], weight=1.0)]])
        hr_uc = [[leaf()]]
        script = Script.__new__(Script)
        seen = {}

        class Txt2Img:
            hr_c = hr_uc = None

            def sample(self, conditioning, unconditional_conditioning, **kwargs):
                # sample_hr_pass: calculate_hr_conds(), scripts.before_hr(p), sampler.sample_img2img(p.hr_c, p.hr_uc)
                self.hr_c, self.hr_uc = hr_c, hr_uc
                script.before_hr(self)
                seen.update(c=self.hr_c, uc=self.hr_uc)

        process = Txt2Img()
        script.latest_network = UnetHook()
        script.latest_network.hook(_FakeUNet(), types.SimpleNamespace(is_sdxl=False), [], process)
        try:
            process.sample(conditioning=[], unconditional_conditioning=[])
        finally:
            script.latest_network.restore()

        cond = seen["c"].batch[0][0].schedules[0].cond["crossattn"]
        uncond = seen["uc"][0][0].cond["crossattn"]
        _, uc_indices, c_indices, context = unmark_prompt_context(torch.stack([cond, uncond]))
        self.assertEqual((c_indices, uc_indices), ([0], [1]))
        self.assertTrue(torch.equal(context[0], hr_c.batch[0][0].schedules[0].cond["crossattn"]))
        # The cond cache's own objects stay unmarked.
        self.assertEqual(hr_uc[0][0].cond["crossattn"].shape[0], 77)

        # Conds marked before sampling (hires_fix_use_firstpass_conds) are not marked twice.
        process.hr_c, process.hr_uc = seen["c"], seen["uc"]
        script.latest_network.sampling_active = True
        script.before_hr(process)
        self.assertEqual(process.hr_uc[0][0].cond["crossattn"].shape[0], 78)
        self.assertIs(process.hr_uc[0][0], seen["uc"][0][0])


class TestControlInterval(unittest.TestCase):
    """A unit covers the sampler steps from its Starting to its Ending Control Step, whole steps for two-call samplers."""

    @staticmethod
    def hooked_unit(start, end):
        unet = torch.nn.Module()
        unet.forward = lambda x, **_kwargs: x
        unit = ControlParams(
            control_model=None, preprocessor={"name": "none"}, hint_cond=torch.zeros(1, 3, 8, 8), weight=1.0,
            guidance_stopped=False, start_guidance_percent=start, stop_guidance_percent=end, advanced_weighting=None,
            control_model_type=ControlModelType.ControlNet, hr_hint_cond=None, global_average_pooling=False,
            soft_injection=False, cfg_injection=False)
        net = UnetHook()
        net.hook(model=unet, sd_ldm=types.SimpleNamespace(is_sdxl=False), control_params=[unit], process=types.SimpleNamespace(sample=lambda: None))
        return net, unit

    def active_steps(self, sampler_name, calls_per_step, start, end, steps=16):
        import k_diffusion.sampling
        from modules import script_callbacks, sd_samplers_common
        from modules.sd_sampler_step import sampler_step

        net, unit = self.hooked_unit(start, end)
        denoiser = types.SimpleNamespace(step=0, steps=steps, total_steps=steps * calls_per_step)
        sampler = types.SimpleNamespace(stop_at=None)
        seen = {}

        def model(x, sigma, **_kwargs):
            script_callbacks.cfg_denoiser_callback(script_callbacks.CFGDenoiserParams(
                x, x, sigma, shared.state.sampling_step, shared.state.sampling_steps, None, None, denoiser))
            seen.setdefault(sampler_step(denoiser), set()).add(not unit.guidance_stopped)
            denoiser.step += 1
            return x * 0.5

        with mock.patch.multiple(shared.state, sampling_steps=steps, sampling_step=0):
            try:
                getattr(k_diffusion.sampling, sampler_name)(
                    model, torch.ones(1, 1, 2, 2), torch.cat([torch.linspace(10, 0.5, steps), torch.zeros(1)]), disable=True,
                    callback=lambda d: sd_samplers_common.Sampler.callback_state(sampler, d))
            finally:
                net.restore()
        self.assertEqual(sorted(seen), list(range(steps)))
        self.assertTrue(all(len(states) == 1 for states in seen.values()), "a step is covered in part")
        return [step for step, states in seen.items() if True in states]

    def test_steps_covered(self):
        for sampler_name, calls_per_step in (("sample_euler", 1), ("sample_dpmpp_2m", 1), ("sample_heun", 2)):
            for start, end in ((0, 1), (0, 0.5), (0.2, 1), (0.25, 0.5), (0, 0.0)):
                with self.subTest(sampler=sampler_name, start=start, end=end):
                    self.assertEqual(self.active_steps(sampler_name, calls_per_step, start, end), [i for i in range(16) if start <= i / 16 <= end])

    def test_a_unit_that_covers_the_end_covers_the_calls_beyond_the_step_count(self):
        # DPM adaptive chooses its own number of steps, with several calls each.
        for end, active in ((1.0, [True] * 5), (0.9, [True] * 2 + [False] * 3)):
            net, unit = self.hooked_unit(0.0, end)
            seen = []
            try:
                for step in (0, 3, 4, 5, 12):
                    net.guidance_schedule_handler(types.SimpleNamespace(denoiser=types.SimpleNamespace(step=step, steps=4, total_steps=4)))
                    seen.append(not unit.guidance_stopped)
            finally:
                net.restore()
            with self.subTest(end=end):
                self.assertEqual(seen, active)


class TestPostProcessorsBindTheirUnit(unittest.TestCase):
    """Post-processors are built in a loop over units; each must keep its own unit's map (they used to be closures over
    the loop variables, so with two recolor or inpaint_only units every post-processor applied the last unit's map)."""

    def test_recolor_uses_the_feed_it_was_bound_to(self):
        import functools
        import cv2

        x = torch.full((3, 4, 4), 0.5)
        feeds = [np.full((1, 4, 4), value, dtype=np.uint8) for value in (40, 200)]
        processors = [functools.partial(controlnet_script.recolor_post_processing, final_feed=feed,
                                        to_code=cv2.COLOR_RGB2LAB, from_code=cv2.COLOR_LAB2RGB, channel=0) for feed in feeds]
        first, second = (processor(x, 0) for processor in processors)
        self.assertLess(first.mean().item(), second.mean().item())
        self.assertTrue(torch.equal(first, controlnet_script.recolor_post_processing(
            x, 0, feeds[0], cv2.COLOR_RGB2LAB, cv2.COLOR_LAB2RGB, 0)))

    def test_inpaint_only_pastes_its_own_source_outside_its_mask(self):
        import functools

        x = torch.full((3, 2, 2), 0.25)
        mask = torch.zeros((1, 1, 2, 2))  # 0 everywhere: the output is the unit's source image
        processors = [functools.partial(controlnet_script.inpaint_only_post_processing,
                                        final_inpaint_raw=torch.full((1, 3, 2, 2), value), final_inpaint_mask=mask)
                      for value in (0.1, 0.9)]
        self.assertTrue(torch.allclose(processors[0](x, 0), torch.full((3, 2, 2), 0.1)))
        self.assertTrue(torch.allclose(processors[1](x, 0), torch.full((3, 2, 2), 0.9)))


if __name__ == "__main__":
    unittest.main()
