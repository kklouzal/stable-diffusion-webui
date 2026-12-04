"""Float32 text encoders (sd_models.float32_text_encoder_names) against a float64 reference.

Runs the real hijacked SDXL OpenCLIP-G path (sd_hijack_open_clip.FrozenOpenCLIPEmbedder2WithCustomWords over
sgm's FrozenOpenCLIPEmbedder2, open_clip's bundled tokenizer) on a small randomly initialized text transformer of
the same architecture: penultimate hidden state with Original emphasis, and the pooled projection.
"""

import copy
from types import SimpleNamespace

import pytest
import torch

from test.helpers import init_shared

shared = init_shared()

from modules import devices, sd_models  # noqa: E402,F401  (sd_models imports sd_hijack in startup order)
from modules import sd_hijack, sd_hijack_clip, sd_hijack_open_clip  # noqa: E402


def _clip_g(width=128, heads=4, layers=6):
    import open_clip
    from sgm.modules.encoders.modules import FrozenOpenCLIPEmbedder2

    torch.manual_seed(0)
    clip = open_clip.model.CLIP(
        embed_dim=64,
        vision_cfg=open_clip.model.CLIPVisionCfg(layers=1, width=64, patch_size=16, image_size=32),
        text_cfg=open_clip.model.CLIPTextCfg(context_length=77, vocab_size=49408, width=width, heads=heads, layers=layers),
    )
    del clip.visual
    with torch.no_grad():
        # Trained CLIP weights are far from open_clip's tiny init: give the residual stream realistic magnitudes.
        for name, parameter in clip.named_parameters():
            if parameter.ndim == 2 and "embedding" not in name:
                parameter.normal_(0, 1.5 / parameter.shape[-1] ** 0.5)
        clip.token_embedding.weight.normal_(0, 0.5)
    embedder = FrozenOpenCLIPEmbedder2.__new__(FrozenOpenCLIPEmbedder2)
    torch.nn.Module.__init__(embedder)
    embedder.model = clip.eval().to(devices.device)
    embedder.device = devices.device
    embedder.max_length = 77
    embedder.return_pooled = True
    embedder.layer = "penultimate"
    embedder.layer_idx = 1
    embedder.legacy = False
    return embedder


def _encode(embedder, texts):
    hijack = sd_hijack.StableDiffusionModelHijack()
    wrapper = sd_hijack_open_clip.FrozenOpenCLIPEmbedder2WithCustomWords(embedder, hijack)
    with torch.no_grad():
        return wrapper(texts)


def _relative_l2(actual, reference):
    return ((actual.double() - reference).norm() / reference.norm()).item()


@pytest.fixture
def options(monkeypatch):
    monkeypatch.setattr(sd_hijack_clip, "opts", SimpleNamespace(
        emphasis="Original", comma_padding_backtrack=20, textual_inversion_add_hashes_to_infotext=False,
        use_old_emphasis_implementation=False, textual_inversion_templates_dir="",
    ), raising=False)


def test_float32_text_encoder_is_far_closer_to_float64_than_bfloat16(options):
    texts = ["a photograph of an astronaut riding a horse, (highly detailed:1.2), [blurry]", ""]
    embedder = _clip_g()
    reference_z, reference_pooled = _encode(copy.deepcopy(embedder).double(), texts)

    float32_z, float32_pooled = _encode(copy.deepcopy(embedder).float(), texts)
    bfloat16_z, bfloat16_pooled = _encode(copy.deepcopy(embedder).to(torch.bfloat16), texts)  # the old bf16 TE

    assert float32_z.dtype == torch.float32 and float32_pooled.dtype == torch.float32
    float32_error, bfloat16_error = _relative_l2(float32_z, reference_z), _relative_l2(bfloat16_z, reference_z)
    assert float32_error < 1e-5
    assert bfloat16_error > 1e-3
    assert bfloat16_error > 100 * float32_error
    assert _relative_l2(float32_pooled, reference_pooled) < 1e-5 < 1e-3 < _relative_l2(bfloat16_pooled, reference_pooled)


def test_float32_text_encoder_runs_with_autocast_off_and_ieee_matmuls(monkeypatch):
    seen = []
    model = torch.nn.Linear(2, 2)

    def without_autocast():
        seen.append("without_autocast")
        return torch.autocast("cpu", enabled=False)

    monkeypatch.setattr(devices, "without_autocast", without_autocast)
    matmul = torch.backends.cuda.matmul
    saved = matmul.fp32_precision
    try:
        matmul.fp32_precision = "tf32"  # devices.enable_tf32
        with sd_hijack_clip.text_encoder_precision(model):
            seen.append(matmul.fp32_precision)
        assert matmul.fp32_precision == "tf32"
        with pytest.raises(RuntimeError, match="encode failed"), sd_hijack_clip.text_encoder_precision(model):
            raise RuntimeError("encode failed")
        assert matmul.fp32_precision == "tf32"  # restored on failure too

        model.to(torch.bfloat16)  # fp8/TorchAO storage keeps a lower-precision text encoder: caller's autocast
        with sd_hijack_clip.text_encoder_precision(model):
            seen.append(matmul.fp32_precision)
    finally:
        matmul.fp32_precision = saved

    assert seen == ["without_autocast", "ieee", "without_autocast", "tf32"]


def _matmul_precision_state():
    backends = torch.backends
    return (backends.cuda.matmul.fp32_precision, backends.mkldnn.matmul.fp32_precision,
            backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())


@pytest.fixture
def tf32_process(monkeypatch):
    """The process state devices.enable_tf32 leaves, restored afterwards; autocast is a no-op stand-in."""
    monkeypatch.setattr(devices, "without_autocast", lambda: torch.autocast("cpu", enabled=False))
    backends = torch.backends
    saved = (torch.get_float32_matmul_precision(), backends.cuda.matmul.fp32_precision, backends.mkldnn.matmul.fp32_precision)
    backends.cuda.matmul.fp32_precision = "tf32"
    yield _matmul_precision_state()
    torch.set_float32_matmul_precision(saved[0])
    backends.cuda.matmul.fp32_precision, backends.mkldnn.matmul.fp32_precision = saved[1:]


def test_legacy_matmul_precision_readers_stay_consistent_inside_the_scope(tf32_process):
    # Setting only cuda.matmul.fp32_precision = "ieee" made these legacy reads raise "mix of the legacy and new APIs".
    assert tf32_process[2] is True and tf32_process[3] == "high"
    with sd_hijack_clip.text_encoder_precision(torch.nn.Linear(2, 2)):
        assert _matmul_precision_state() == ("ieee", "ieee", False, "highest")
    assert _matmul_precision_state() == tf32_process


def test_overlapping_scopes_on_two_threads_restore_the_state_they_found(tf32_process):
    import threading

    model = torch.nn.Linear(2, 2)
    first_inside, release_first, second_entered = threading.Event(), threading.Event(), threading.Event()
    errors = []

    def first():
        try:
            with sd_hijack_clip.text_encoder_precision(model):
                first_inside.set()
                assert release_first.wait(10)
        except BaseException as e:  # reported to the main thread
            errors.append(e)

    def second():
        try:
            assert first_inside.wait(10)
            with sd_hijack_clip.text_encoder_precision(model):
                second_entered.set()
                assert _matmul_precision_state()[0] == "ieee"
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    # Unserialized, the second scope saved the first one's "ieee" and restored it after the first restored TF32.
    assert not second_entered.wait(0.5)
    release_first.set()
    for thread in threads:
        thread.join(10)
    assert not errors and second_entered.is_set()
    assert _matmul_precision_state() == tf32_process


@pytest.mark.parametrize("table_dtype", [torch.float32, torch.bfloat16])
def test_textual_inversion_vectors_take_the_embedding_table_dtype(monkeypatch, table_dtype):
    # --upcast-sampling made cond_cast_unet round the vector to the bf16 UNet dtype even for a float32 table.
    monkeypatch.setattr(devices, "unet_needs_upcast", True)
    monkeypatch.setattr(devices, "dtype_unet", torch.bfloat16)
    table = torch.nn.Embedding(10, 4).to(table_dtype)
    vector = torch.tensor([[1 + 2.0 ** -12, 2.0, 3.0, 4.0]])  # not representable in bfloat16
    embeddings = SimpleNamespace(fixes=[[(1, SimpleNamespace(vec=vector))]])
    layer = sd_hijack.EmbeddingsWithFixes(table, embeddings)

    with torch.no_grad():
        out = layer(torch.tensor([[0, 5, 6, 7]]))

    assert out.dtype == table_dtype
    assert torch.equal(out[0, 2], vector[0].to(table_dtype))


@pytest.mark.parametrize("ordinary_tokens,visible_rows", [(70, 4), (74, 1), (75, 0), (77, 0)])
def test_legacy_embedding_respects_clip_payload(monkeypatch, ordinary_tokens, visible_rows):
    from modules import sd_hijack_clip_old

    monkeypatch.setattr(shared, "opts", SimpleNamespace(emphasis="Original"))
    vector = torch.arange(8, dtype=torch.float32).reshape(4, 2) + 40
    embedding = SimpleNamespace(vec=vector, name="fixture", checksum=lambda: "mock")
    hijack = SimpleNamespace(embedding_db=SimpleNamespace(
        find_embedding_at_position=lambda tokens, i: (embedding, 1) if tokens[i] == 2 else (None, None),
    ))
    tokenizer = SimpleNamespace(get_vocab=lambda: {"word": 1}, convert_tokens_to_string=str)
    encoder = SimpleNamespace(
        id_start=3, id_end=4, token_mults={}, hijack=hijack,
        wrapped=SimpleNamespace(max_length=77, tokenizer=tokenizer),
        tokenize=lambda texts: [[1] * ordinary_tokens + [2], [1]],
    )
    _, batch, used, _, hijack.fixes, _ = sd_hijack_clip_old.process_text_old(encoder, ["with TI", "plain"])
    table = torch.nn.Embedding.from_pretrained(torch.arange(10, dtype=torch.float32).reshape(5, 2))
    ids = torch.tensor(batch)
    expected = table(ids)
    if visible_rows:
        expected[0, 1 + ordinary_tokens:1 + ordinary_tokens + visible_rows] = vector[:visible_rows]

    out = sd_hijack.EmbeddingsWithFixes(table, hijack)(ids)
    assert torch.equal(out, expected)
    assert used == ([("fixture", "mock")] if visible_rows else [])


@pytest.mark.parametrize("clip_skip", [False, True])
@pytest.mark.parametrize("layer", ["last", "hidden"])
def test_sdxl_clip_l_skip_on_last_and_hidden_layer_configs(monkeypatch, clip_skip, layer):
    from transformers import CLIPTextConfig, CLIPTextModel

    transformer = CLIPTextModel(CLIPTextConfig(vocab_size=12, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                                               num_attention_heads=2, max_position_embeddings=8, eos_token_id=2)).eval()
    tokens = torch.tensor([[1, 6, 4, 2]])
    monkeypatch.setattr(sd_hijack_clip, "opts", SimpleNamespace(sdxl_clip_l_skip=clip_skip, CLIP_stop_at_last_layers=2))
    wrapper = SimpleNamespace(wrapped=SimpleNamespace(transformer=transformer, layer=layer, layer_idx=0))
    with torch.no_grad():
        result = sd_hijack_clip.FrozenCLIPEmbedderForSDXLWithCustomWords.encode_with_transformers(wrapper, tokens)
        reference = transformer(input_ids=tokens, output_hidden_states=True)
    expected = reference.hidden_states[-2] if clip_skip else reference.last_hidden_state if layer == "last" else reference.hidden_states[0]
    assert torch.equal(result, expected)
