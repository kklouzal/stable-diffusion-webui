"""SD-XL's empty negative prompt is zeroed (sgm force_zero_embeddings), not encoded: when a longer positive prompt makes
the uncond need padding (pad_cond_uncond), a zeroed row is padded with zeros, not with the empty prompt's encoding.

The mark travels explicitly: sd_models_xl returns ZeroedTextConditioning, prompt_parser keeps it on each schedule row,
reconstruct_cond_batch reports the zeroed rows, and CFGDenoiser.pad_cond_uncond reads them."""

import sys
from types import SimpleNamespace

import pytest
import torch

from test.helpers import init_shared

shared = init_shared()

from modules import paths, sd_models_xl  # noqa: E402,F401  (paths puts repositories/ on sys.path for sgm)
from modules import prompt_parser, sd_models, sd_samplers, sd_samplers_cfg_denoiser  # noqa: E402,F401  (sd_samplers first: import cycle)

TOKENS, CHANNELS = 77, 8


class Conditioner:
    """sgm GeneralConditioner stand-in: text rows are 1 + row index unless force-zeroed, like sgm."""

    def __init__(self):
        self.embedders = []

    def __call__(self, batch, force_zero_embeddings=()):
        rows = len(batch["txt"])
        crossattn = torch.arange(1, rows + 1, dtype=torch.float32).reshape(rows, 1, 1).expand(rows, TOKENS, CHANNELS).clone()
        vector = torch.ones(rows, 4)
        if "txt" in force_zero_embeddings:
            crossattn.zero_()
        return {"crossattn": crossattn, "vector": vector}


def encode(texts, negative):
    model = SimpleNamespace(conditioner=Conditioner())
    return sd_models_xl.get_learned_conditioning(model, prompt_parser.SdConditioning(texts, is_negative_prompt=negative))


def test_only_an_all_empty_negative_batch_is_marked_zeroed():
    assert isinstance(encode(["", ""], negative=True), prompt_parser.ZeroedTextConditioning)
    assert not isinstance(encode(["", "blurry"], negative=True), prompt_parser.ZeroedTextConditioning)
    assert not isinstance(encode([""], negative=False), prompt_parser.ZeroedTextConditioning)
    zeroed = encode([""], negative=True)
    assert torch.count_nonzero(zeroed["crossattn"]) == 0


def learned_uncond(negative_prompts, steps=10):
    model = SimpleNamespace(get_learned_conditioning=lambda texts: encode(list(texts), negative=texts.is_negative_prompt))
    return prompt_parser.get_learned_conditioning(model, prompt_parser.SdConditioning(negative_prompts, is_negative_prompt=True), steps)


def test_rows_keep_the_mark_through_schedules_and_batch_reconstruction():
    # A prompt's schedule texts are encoded together: "[:blurry:5]" encodes "" with "blurry", which sgm does not zero.
    uncond = learned_uncond(["", "blurry", "[:blurry:5]", "[|]"])

    for step in (1, 3, 7):
        assert prompt_parser.reconstruct_cond_batch(uncond, step).zeroed_text_rows == (True, False, False, True)
    assert all(isinstance(entry.cond, prompt_parser.ZeroedTextConditioning) for entry in uncond[3])


@pytest.fixture
def denoiser(monkeypatch):
    empty = torch.full((1, TOKENS, CHANNELS), 0.5)
    model_data = sd_models.SdModelData()
    model = SimpleNamespace(cond_stage_model_empty_prompt=empty)
    model.cond_stage_model_empty_prompt_clip_policy = sd_models.empty_prompt_clip_policy(model)
    model_data.sd_model, model_data.was_loaded_at_least_once = model, True
    monkeypatch.setattr(sd_models, "model_data", model_data)
    return sd_samplers_cfg_denoiser.CFGDenoiser(SimpleNamespace()), empty


def long_cond(rows):
    return prompt_parser.DictWithShape({"crossattn": torch.full((rows, 2 * TOKENS, CHANNELS), 9.0), "vector": torch.ones(rows, 4)})


def test_zeroed_rows_are_padded_with_zeros_and_encoded_rows_with_the_empty_prompt(denoiser):
    denoiser, empty = denoiser
    uncond = prompt_parser.reconstruct_cond_batch(learned_uncond(["", "blurry"]), 1)

    _cond, padded = denoiser.pad_cond_uncond(long_cond(2), uncond)

    assert padded["crossattn"].shape == (2, 2 * TOKENS, CHANNELS)
    assert torch.count_nonzero(padded["crossattn"][0]) == 0
    assert torch.equal(padded["crossattn"][1, :TOKENS], uncond["crossattn"][1])
    assert torch.equal(padded["crossattn"][1, TOKENS:], empty[0])
    assert denoiser.padded_cond_uncond


def test_unmarked_uncond_is_padded_with_the_empty_prompt_as_before(denoiser):
    denoiser, empty = denoiser
    uncond = prompt_parser.DictWithShape({"crossattn": torch.zeros(2, TOKENS, CHANNELS), "vector": torch.ones(2, 4)})

    _cond, padded = denoiser.pad_cond_uncond(long_cond(2), uncond)

    expected = torch.cat([uncond["crossattn"], empty.repeat((2, 1, 1))], axis=1)
    assert torch.equal(padded["crossattn"], expected)


def test_padding_uses_the_active_text_lora_and_refreshes_after_publication(denoiser, monkeypatch):
    from modules import devices, openclaw_cache_epochs, sd_hijack

    denoiser, baseline = denoiser
    uncond = prompt_parser.reconstruct_cond_batch(learned_uncond(["", "blurry"]), 1)
    cond = long_cond(2)
    publication = 2
    encoded = []

    def encode_active(prompts):
        assert prompts == [""]
        encoded.append(publication)
        sd_hijack.model_hijack.extra_generation_params["Emphasis"] = "padding only"
        return {"crossattn": torch.full_like(baseline, publication)}

    monkeypatch.setattr(shared.sd_model, "get_learned_conditioning", encode_active, raising=False)
    monkeypatch.setattr(devices, "dtype", torch.float32)
    monkeypatch.setattr(sd_hijack.model_hijack, "extra_generation_params", {"Emphasis": "request"})
    monkeypatch.setattr(openclaw_cache_epochs, "epoch_subset", lambda dimensions: tuple((key, publication) for key in dimensions))
    monkeypatch.setitem(sys.modules, "networks", SimpleNamespace(
        loaded_networks=[object()],
        current_text_encoder_state_identity=lambda: (("active text adapter",),),
    ))

    for _ in range(2):
        _, padded = denoiser.pad_cond_uncond(cond, uncond)
        assert torch.count_nonzero(padded["crossattn"][0, TOKENS:]) == 0
        assert torch.equal(padded["crossattn"][1, TOKENS:], torch.full_like(baseline[0], 2))
    assert encoded == [2]

    publication = 3
    _, padded = denoiser.pad_cond_uncond(cond, uncond)
    assert torch.equal(padded["crossattn"][1, TOKENS:], torch.full_like(baseline[0], 3))
    assert encoded == [2, 3]

    denoiser.p = SimpleNamespace(get_conds=lambda: (cond, uncond))
    denoiser.sampler.sampler_extra_args = {}
    denoiser.update_inner_model()
    denoiser.pad_cond_uncond(cond, uncond)
    assert encoded == [2, 3, 3]
    assert shared.sd_model.cond_stage_model_empty_prompt is baseline
    assert sd_hijack.model_hijack.extra_generation_params == {"Emphasis": "request"}


@pytest.mark.parametrize("is_sdxl", [False, True])
def test_checkpoint_padding_tracks_effective_clip_skip_with_no_lora(denoiser, monkeypatch, is_sdxl):
    from modules import devices, extra_networks

    denoiser, baseline = denoiser
    model = shared.sd_model
    model.is_sdxl = is_sdxl
    encoded = []

    def encode_empty(prompts):
        assert prompts == [""]
        policy = shared.opts.CLIP_stop_at_last_layers if not is_sdxl or shared.opts.sdxl_clip_l_skip else None
        encoded.append(policy)
        return {"crossattn": torch.full_like(baseline, policy if policy is not None else 7)}

    monkeypatch.setattr(devices, "dtype", torch.float32)
    monkeypatch.setattr(extra_networks, "activate", lambda _p, _data: None)
    monkeypatch.delitem(sys.modules, "networks", raising=False)
    monkeypatch.setattr(model, "get_learned_conditioning", encode_empty, raising=False)
    monkeypatch.setitem(shared.opts.data, "CLIP_stop_at_last_layers", 1)
    monkeypatch.setitem(shared.opts.data, "sdxl_clip_l_skip", False)

    model.cond_stage_model_empty_prompt = sd_models.get_empty_cond(model)
    encode_at_load = None if is_sdxl else 1
    assert encoded == [encode_at_load]

    uncond = torch.ones(1, TOKENS, CHANNELS)
    cond = torch.ones(1, TOKENS * 2, CHANNELS)

    def padding():
        _, padded = denoiser.pad_cond_uncond(cond, uncond)
        return padded[:, TOKENS:]

    assert torch.equal(padding(), model.cond_stage_model_empty_prompt)
    monkeypatch.setitem(shared.opts.data, "CLIP_stop_at_last_layers", 2)
    if is_sdxl:
        # Until SDXL CLIP-L skip is enabled, its layer choice ignores the skip count.
        assert torch.equal(padding(), model.cond_stage_model_empty_prompt)
        assert encoded == [encode_at_load]
        monkeypatch.setitem(shared.opts.data, "sdxl_clip_l_skip", True)

    for _ in range(2):
        assert torch.equal(padding(), torch.full_like(baseline, 2))
    assert encoded == [encode_at_load, 2]

    monkeypatch.setitem(shared.opts.data, "CLIP_stop_at_last_layers", 3)
    assert torch.equal(padding(), torch.full_like(baseline, 3))
    assert encoded == [encode_at_load, 2, 3]

    monkeypatch.setitem(shared.opts.data, "CLIP_stop_at_last_layers", 1)
    monkeypatch.setitem(shared.opts.data, "sdxl_clip_l_skip", False)
    assert torch.equal(padding(), model.cond_stage_model_empty_prompt)
    assert encoded == [encode_at_load, 2, 3]


def test_unet_only_lora_keeps_checkpoint_padding(denoiser, monkeypatch):
    denoiser, baseline = denoiser
    monkeypatch.setitem(sys.modules, "networks", SimpleNamespace(
        loaded_networks=[object()], current_text_encoder_state_identity=lambda: ((),),
    ))
    uncond = torch.zeros(1, TOKENS, CHANNELS)
    _, padded = denoiser.pad_cond_uncond(torch.ones(1, TOKENS * 2, CHANNELS), uncond)
    assert torch.equal(padded, torch.cat([uncond, baseline], dim=1))


def test_uneven_chunk_difference_keeps_the_original_conditioning(denoiser):
    denoiser, _baseline = denoiser
    cond = torch.zeros(1, TOKENS, CHANNELS)
    uncond = torch.ones(1, TOKENS + 1, CHANNELS)
    result_cond, result_uncond = denoiser.pad_cond_uncond(cond, uncond)
    assert result_cond is cond and result_uncond is uncond
    assert not denoiser.padded_cond_uncond


def test_tensor_conds_pad_exactly_as_before():
    tensor = torch.randn(3, TOKENS, CHANNELS)
    empty = torch.randn(1, TOKENS, CHANNELS)

    padded = sd_samplers_cfg_denoiser.pad_cond(tensor, 2, empty)

    assert torch.equal(padded, torch.cat([tensor, empty.repeat((3, 2, 1))], axis=1))


@pytest.mark.parametrize("sdxl", [False, True])
def test_negative_prompt_batch_with_unequal_chunk_counts(sdxl):
    def encode_rows(texts):
        count = 2 if texts[0] == "long" else 1
        crossattn = torch.arange(count * 77., dtype=torch.float32).reshape(1, -1, 1)
        if not sdxl:
            return crossattn
        if not texts[0]:
            return prompt_parser.ZeroedTextConditioning(crossattn=crossattn.zero_(), vector=torch.tensor([[10., 20.]]))
        return dict(crossattn=crossattn, vector=torch.tensor([[30., 40.]]))

    model = SimpleNamespace(get_learned_conditioning=encode_rows)
    for texts in (["", "long"], ["long", ""]):
        negative = prompt_parser.SdConditioning(texts, is_negative_prompt=True)
        schedules = prompt_parser.get_learned_conditioning(model, negative, 4)
        rows = prompt_parser.reconstruct_cond_batch(schedules, 1)
        contexts = rows["crossattn"] if sdxl else rows
        for index, text in enumerate(texts):
            source = encode_rows([text])
            expected = source["crossattn"][0] if sdxl else source[0]
            assert torch.equal(contexts[index], torch.cat([expected, expected[-1:].expand(154 - len(expected), -1)]))
            if sdxl:
                assert torch.equal(rows["vector"][index], source["vector"][0])
        if sdxl:
            assert rows.zeroed_text_rows == tuple(not text for text in texts)


def test_adaptive_solver_keeps_the_final_positive_and_negative_schedules():
    from k_diffusion import sampling

    values = {"cat": 1., "dog": 2., "red": -1., "blue": -2.}
    model = SimpleNamespace(get_learned_conditioning=lambda texts: torch.tensor([values[text] for text in texts]).reshape(-1, 1, 1))
    positive = prompt_parser.get_multicond_learned_conditioning(model, ["[cat:dog:1]"], 3)
    negative = prompt_parser.get_learned_conditioning(model, ["[red:blue:1]"], 3)
    seen = []

    def evaluate(x, sigma, **kwargs):
        step = len(seen)
        _, c = prompt_parser.reconstruct_multicond_batch(positive, step)
        uc = prompt_parser.reconstruct_cond_batch(negative, step)
        seen.append((c.item(), uc.item()))
        return x / (1 + sigma**2)

    sampling.sample_dpm_adaptive(evaluate, torch.ones(1, 1, 1, 1), 0.1, 2., disable=True)
    assert len(seen) > 4 and seen[0] == (1., -1.)
    assert all(pair == (2., -2.) for pair in seen[2:])
