import pytest
import torch

from modules import sd_models_config as config

UNET_IN = "model.diffusion_model.input_blocks.0.0.weight"
SDXL_CLIP_G = "conditioner.embedders.1.model.ln_final.weight"


@pytest.mark.parametrize("state_dict,expected", [
    ({"model.diffusion_model.x_embedder.proj.weight": torch.empty(1)}, "config_sd3"),
    ({SDXL_CLIP_G: torch.empty(1), UNET_IN: torch.empty(320, 4, 3, 3)}, "config_sdxl"),
    ({SDXL_CLIP_G: torch.empty(1), UNET_IN: torch.empty(320, 9, 3, 3)}, "config_sdxl_inpainting"),
    ({SDXL_CLIP_G: torch.empty(1), UNET_IN: torch.empty(320, 4, 3, 3), "v_pred": torch.empty(())}, "config_sdxlv"),
    ({"conditioner.embedders.0.model.ln_final.weight": torch.empty(1), UNET_IN: torch.empty(384, 4, 3, 3)}, "config_sdxl_refiner"),
    ({"cond_stage_model.model.transformer.resblocks.0.attn.in_proj_weight": torch.empty(3, 1024), UNET_IN: torch.empty(320, 9, 3, 3)}, "config_sd2_inpainting"),
    ({UNET_IN: torch.empty(320, 4, 3, 3)}, "config_default"),
    ({UNET_IN: torch.empty(320, 9, 3, 3)}, "config_inpainting"),
    ({UNET_IN: torch.empty(320, 8, 3, 3)}, "config_instruct_pix2pix"),
    # Alt-Diffusion support was removed: its XLM-R text encoder keys no longer select a config of their own.
    ({UNET_IN: torch.empty(320, 4, 3, 3), "cond_stage_model.roberta.embeddings.word_embeddings.weight": torch.empty(8, 4),
      "cond_stage_model.transformation.weight": torch.empty(8, 4)}, "config_default"),
])
def test_guess_model_config_from_state_dict_by_family(state_dict, expected):
    assert config.guess_model_config_from_state_dict(dict(state_dict), "model.safetensors") == getattr(config, expected)


@pytest.mark.parametrize("name,in_channels,scaling", [
    ("config_sdxl", 4, "EpsScaling"), ("config_sdxlv", 4, "VScaling"), ("config_sdxl_inpainting", 9, "EpsScaling"), ("config_sdxl_refiner", 4, "EpsScaling"),
    ("config_default", 4, None), ("config_inpainting", 9, None), ("config_instruct_pix2pix", 8, None),
])
def test_the_detected_config_builds_a_model(initialize, name, in_channels, scaling):
    """As load_model does, with the weights on the meta device. The v-prediction, inpainting and refiner configs did not
    fit the installed sgm, so none of those checkpoints could be loaded."""
    from modules import sd_disable_initialization, sd_models

    model_config = sd_models.load_model_config(getattr(config, name))
    if "cond_stage_config" in model_config["params"]:
        model_config["params"]["cond_stage_config"] = "__is_unconditional__"  # its tokenizer would be downloaded
    with sd_disable_initialization.DisableInitialization(disable_clip=True), sd_disable_initialization.InitializeOnMeta():
        model = sd_models.instantiate_from_config(model_config)

    assert model.model.diffusion_model.input_blocks[0][0].weight.shape[1] == in_channels
    assert model.first_stage_model.decoder.conv_out.weight.shape[0] == 3
    if scaling is not None:
        assert type(model.denoiser.scaling).__name__ == scaling
        assert not isinstance(model.first_stage_model, torch.nn.Identity) and model.conditioner.embedders


def test_unclip_l_finds_its_clip_statistics(initialize, tmp_path, monkeypatch):
    """models/karlo is a mount in the container, and empty unless the owner fills it."""
    import os

    from modules import paths, sd_models

    def stats_path():
        return sd_models.load_model_config(config.config_unclip)["params"]["noise_aug_config"]["params"]["clip_stats_path"]

    monkeypatch.setattr(paths, "models_path", str(tmp_path))
    mean, std = torch.load(stats_path(), map_location="cpu", weights_only=True)
    assert mean.shape == std.shape == (768,)

    own = tmp_path / "karlo" / "ViT-L-14_stats.th"
    own.parent.mkdir()
    own.write_bytes(b"")
    assert os.path.samefile(stats_path(), own)
