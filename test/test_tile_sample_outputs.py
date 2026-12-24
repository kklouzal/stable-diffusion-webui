from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from test.helpers import load_source


@pytest.fixture
def tile_pipeline(initialize, monkeypatch):
    """Exercise the real CPU output loop, masks, postprocess hooks and tile scripts with a solid-red sampler."""
    import torch
    from modules import processing

    model = SimpleNamespace(sd_checkpoint_info=SimpleNamespace(name_for_extra="fixture"), sd_model_hash="", lowvram=False, ema_scope=nullcontext)
    state = SimpleNamespace(job_count=-1, skipped=False, interrupted=False, stopping_generation=False, nextjob=lambda: None)
    opts = SimpleNamespace(live_previews_enable=False, overlay_inpaint=True, return_mask=True, return_mask_composite=True,
                           enable_pnginfo=False, grid_only_if_multiple=True, return_grid=False, grid_save=False, samples_save=False,
                           img2img_background_color="white", save_mask=False, save_mask_composite=False)
    monkeypatch.setattr(processing, "shared", SimpleNamespace(sd_model=model, opts=opts, state=state))
    monkeypatch.setattr(processing, "state", state)
    monkeypatch.setattr(processing, "opts", opts)
    monkeypatch.setattr(processing.cmd_opts, "no_prompt_history", True)
    monkeypatch.setattr(processing.devices, "autocast", nullcontext)
    monkeypatch.setattr(processing, "rng", Mock())
    monkeypatch.setattr(processing, "extra_networks", Mock())
    monkeypatch.setattr(processing, "sd_models", Mock())
    monkeypatch.setattr(processing, "sd_unet", Mock())
    monkeypatch.setattr(processing, "openclaw_generation_diagnostics", Mock())
    monkeypatch.setattr(processing, "generation_last", Mock())
    monkeypatch.setattr(processing, "create_infotext", lambda *a, **k: "tile fixture")
    monkeypatch.setattr(processing, "process_images", processing.process_images_inner)

    p = Mock(prompt="fixture", seed=3, subseed=7, sd_model=model, subseed_strength=0, width=64, height=64,
             restore_faces=False, tiling=False, refiner_checkpoint=None, do_not_reload_embeddings=True,
             disable_extra_networks=False, extra_generation_params={}, color_corrections=None, overlay_images=None,
             paste_to=None, n_iter=1, do_not_save_grid=True, _tile_samples_only=False, _skipped_a_batch=False)
    p.save_samples.return_value = False

    def processed(p, images_list, seed=-1, info="", infotexts=None, **kwargs):
        return SimpleNamespace(images=images_list, seed=seed, info=info, infotexts=infotexts, infotext=lambda *a: "",
                               all_seeds=kwargs.get("all_seeds", p.all_seeds), all_subseeds=kwargs.get("all_subseeds", p.all_subseeds))

    monkeypatch.setattr(processing, "Processed", processed)
    def setup_prompts():
        p.all_prompts = ["fixture"] * p.batch_size
        p.all_negative_prompts = [""] * p.batch_size

    p.setup_prompts.side_effect = setup_prompts
    batches = []

    def sample(**kwargs):
        batches.append(p.batch_size)
        p.mask_for_overlay = Image.new("L", (p.width, p.height), 127)
        red = torch.full((3, p.height, p.width), -1.0)
        red[0] = 1.0
        return processing.DecodedSamples([red] * p.batch_size)

    p.sample.side_effect = sample

    def postprocess(p, result):
        result.images.append(Image.new("RGB", (p.width, p.height), "blue"))

    p.scripts.postprocess.side_effect = postprocess
    return processing, p, opts, state, batches, processed


def test_public_results_still_include_all_requested_auxiliary_images(tile_pipeline):
    processing, p, _, _, batches, _ = tile_pipeline
    p.batch_size = 2
    result = processing.process_images(p)
    assert batches == [2]
    assert [im.mode for im in result.images] == ["RGB", "RGB", "RGBA", "RGB", "RGB", "RGBA", "RGB"]
    assert [im.getpixel((0, 0)) for im in result.images[::3]] == [(255, 0, 0), (255, 0, 0), (0, 0, 255)]


def test_a_request_interrupted_before_its_first_image_returns_none(tile_pipeline):
    """image_grid cannot lay out zero images: this raised ZeroDivisionError."""
    processing, p, opts, state, batches, _ = tile_pipeline
    state.interrupted = True
    p.batch_size, p.do_not_save_grid, p.scripts = 1, False, None
    opts.return_grid, opts.grid_only_if_multiple = True, False
    assert processing.process_images(p).images == []

    script = load_source("prompt_matrix_fixture", "scripts/prompt_matrix.py")
    p.prompt = "a|b"
    assert script.Script().run(p, False, False, "positive", "comma", 0).images == []
    assert not batches


@pytest.mark.parametrize("name", ["sd_upscale", "poor_mans_outpainting", "outpainting_mk_2"])
@pytest.mark.parametrize("interrupt", [False, True])
def test_composition_uses_generated_samples_only(tile_pipeline, name, interrupt):
    processing, p, opts, state, batches, processed = tile_pipeline
    script = load_source(f"tile_fixture_{name}", f"scripts/{name}.py")
    script.opts, script.state, script.Processed = opts, state, processed
    state.interrupted = interrupt
    p.batch_size = 2
    if name == "sd_upscale":
        p.init_images = [Image.new("RGB", (160, 64))]
        script.shared = SimpleNamespace(sd_upscalers=[SimpleNamespace(name="None")])
        script.devices = Mock()
        args = (None, 16, 0, 1.0)
    elif name == "poor_mans_outpainting":
        p.init_images = [Image.new("RGB", (64, 128))]
        script.devices = Mock()
        args = (16, 2, 1, ["left"])
    else:
        p.init_images = [Image.new("RGB", (64, 64))]
        args = (None, 64, 2, ["left"], 1.0, 0.05)

    result = script.Script().run(p, *args)
    assert p._tile_samples_only is False
    if interrupt:
        assert not result.images and not batches
        return

    if name == "sd_upscale":
        assert result.images[0].getextrema() == ((255, 255), (0, 0), (0, 0))
        assert batches == [2, 1]
    elif name == "poor_mans_outpainting":
        assert result.images[0].crop((0, 0, 64, 128)).getextrema() == ((255, 255), (0, 0), (0, 0))
    else:
        assert len(result.images) == 2
        assert [im.getpixel((0, 0)) for im in result.images] == [(255, 0, 0)] * 2


@pytest.mark.parametrize("outcome", ["complete", "skipped", "failed"])
def test_composite_replay_uses_outer_inputs_and_live_override(initialize, monkeypatch, tmp_path, outcome):
    import base64
    from io import BytesIO
    from modules import generation_last, scripts
    from test.test_generation_last import StableDiffusionProcessingImg2Img

    monkeypatch.setenv("GENERATION_LAST_DIR", str(tmp_path))
    monkeypatch.setattr(scripts.shared, "total_tqdm", Mock())
    p = StableDiffusionProcessingImg2Img()
    p.init_images = [Image.new("RGB", (96, 64), "red")]
    p.n_iter = 3
    p.script_args = [1]
    p.override_settings = {"sd_model_checkpoint": "alternate"}
    processed = SimpleNamespace(images=[Image.new("RGB", (64, 64), "green")], all_seeds=[101], all_subseeds=[202], clip_skip=4)
    script = SimpleNamespace(args_from=1, args_to=1, title=lambda: "Composite", uses_processing_subrequests=True)
    runner = scripts.ScriptRunner()
    runner.selectable_scripts = [script]
    p.scripts = runner
    previous_model = p.sd_model

    def run(p):
        p.init_images = [Image.new("RGB", (64, 64), "blue")]
        p.n_iter = 1
        p.sd_model = SimpleNamespace(sd_checkpoint_info=SimpleNamespace(title="alternate [ff]", name="alternate"), sd_model_hash="ff")
        p.sd_vae_name = "alternate-vae"
        generation_last.persist_or_report(p, generation_last.snapshot_or_report(p, processed))
        p.sd_model = previous_model
        p.sd_vae_name = "restored-vae"
        assert generation_last.get_last_snapshot() is None
        if outcome == "failed":
            raise ValueError("outer composition failed")
        p._skipped_a_batch = outcome == "skipped"
        return processed

    script.run = run
    if outcome == "failed":
        with pytest.raises(ValueError, match="composition failed"):
            runner.run(p, *p.script_args)
    else:
        assert runner.run(p, *p.script_args) is processed
    assert getattr(p, "_generation_last_outer_request", None) is None

    snapshot = generation_last.get_last_snapshot()
    if outcome != "complete":
        assert snapshot is None
        return
    assert p._generation_last_captured is True
    params = snapshot["parameters"]
    assert (params["seed"], params["subseed"], params["n_iter"]) == (101, 202, 3)
    assert params["override_settings"]["sd_model_checkpoint"] == "alternate [ff]"
    assert params["override_settings"]["sd_vae"] == "alternate-vae"
    assert params["override_settings"]["CLIP_stop_at_last_layers"] == 4
    with Image.open(BytesIO(base64.b64decode(params["init_images"][0]))) as im:
        assert im.size == (96, 64) and im.convert("RGB").getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.parametrize("flag", ["interrupted", "stopping_generation", "skipped", "_skipped_a_batch"])
def test_full_length_cancelled_latents_are_discarded_even_with_a_sample(tile_pipeline, monkeypatch, flag):
    processing, p, _, state, _, _ = tile_pipeline
    p.init_images = [Image.new("RGB", (64, 64))]

    def interrupted_result(p):
        setattr(p if flag == "_skipped_a_batch" else state, flag, True)
        return SimpleNamespace(images=[Image.new("RGB", (64, 64))])

    monkeypatch.setattr(processing, "process_images", interrupted_result)
    assert processing.process_images_for_tiles(p) is None
    assert p._tile_samples_only is False


@pytest.mark.parametrize("subseed_strength,expected_seeds", [(0.0, [3, 4, 5, 6]), (0.5, [3, 3, 3, 3])])
def test_outpainting_seeds_match_each_completed_sample_and_saved_image(tile_pipeline, monkeypatch, subseed_strength, expected_seeds):
    processing, p, opts, state, batches, processed = tile_pipeline
    script = load_source("mk2_seed_fixture", "scripts/outpainting_mk_2.py")
    script.opts, script.state, script.Processed = opts, state, processed
    opts.samples_save = True
    opts.samples_format = "png"
    saved = []
    monkeypatch.setattr(script.images, "save_image", lambda image, path, basename, seed, *args, info, **kwargs: saved.append((seed, info)))
    monkeypatch.setattr(processing, "create_infotext", lambda p, *args, index=0, **kwargs: f"{p.seeds[index]}/{p.subseeds[index]}")
    p.batch_size, p.n_iter, p.subseed_strength = 2, 2, subseed_strength
    p.init_images = [Image.new("RGB", (64, 64))]
    result = script.Script().run(p, None, 64, 2, ["left", "up"], 1.0, 0.05)
    assert batches == [2, 2, 2, 2]
    assert result.all_seeds == expected_seeds
    assert result.all_subseeds == [7, 8, 9, 10]
    assert saved == list(zip(result.all_seeds, result.infotexts, strict=True))
    assert result.infotexts == [f"{seed}/{subseed}" for seed, subseed in zip(expected_seeds, result.all_subseeds, strict=True)]
