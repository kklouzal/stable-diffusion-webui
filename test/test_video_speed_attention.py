"""The int8 attention for MiniMax-H3 (modules/video/speed: native.py, sparse.py and their kernels), dense and sparse, against exact maths. The kernels need a GPU."""
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
SPEED = Path(__file__).resolve().parents[1] / "modules" / "video" / "speed"


def load(name):
    spec = importlib.util.spec_from_file_location(f"video_speed_{name}", SPEED / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sparse():
    return load("sparse")


@pytest.fixture(scope="module")
def native():
    if not torch.cuda.is_available() or not (SPEED / "kernels.so").is_file():
        pytest.skip("needs a GPU and the built kernels")
    return load("native")


@pytest.mark.parametrize("size", [(37, 25, 25), (107, 24, 43), (7, 5, 3), (1, 1, 1)])
def test_the_curve_meets_every_token_once_and_keeps_neighbours_together(sparse, size):
    order = sparse.curve(*size)
    tokens = size[0] * size[1] * size[2]
    assert order.sort().values.equal(torch.arange(tokens))
    if tokens > 640:
        places = torch.stack(torch.meshgrid(*(torch.arange(n) for n in size), indexing="ij"), -1).view(-1, 3)[order]
        runs = places[:tokens // 64 * 64].view(-1, 64, 3)
        assert ((runs.amax(1) - runs.amin(1) + 1).float().mean(0) < 9).all()  # in the order they come, a run is as wide as the picture


def test_only_long_calls_after_the_first_fifth_are_sparse(sparse):
    late, early = {"speed_sparse": 0.98, "sigmas": torch.tensor([0.9])}, {"speed_sparse": 0.98, "sigmas": torch.tensor([0.99])}
    assert [sparse.share(20000, late), sparse.share(20000, early), sparse.share(5000, late), sparse.share(20000, {"sigmas": torch.tensor([0.9])})] == [sparse.SHARE, None, None, None]


@pytest.fixture
def h3(monkeypatch):
    """h3.py with a stand-in for the engine, whose blocks note the tokens' order and leave each token's position and row of the modulation table behind in it."""
    def run_blocks(self, h, t_emb, mod_segments, layout, options):
        self.order, rows = h[:, 0].long(), torch.empty(len(h), 1)
        for a, b, index in mod_segments:
            rows[a:b, 0] = index
        return torch.cat([h, layout.position_ids.float(), rows], 1)

    engine = types.SimpleNamespace(DiTBlock=type("DiTBlock", (), {"forward": None}), MiniMaxH3Model=type("MiniMaxH3Model", (), {"_run_blocks": run_blocks, "blocks": ("first", "last")}))
    for name, parts in {"comfy": {}, "comfy.model_management": {}, "comfy.ldm": {}, "comfy.ldm.minimax": {"model": engine}, "comfy.ops": {"CastBiasWeightContext": None}, "speed_parts": {"__path__": [str(SPEED)]},
                        "speed_parts.native": {}, "speed_parts.ltx": {"attend": None}, "speed_parts.weights": {"project": None, "rotated_int8": None}}.items():
        module = types.ModuleType(name)
        vars(module).update(parts)
        monkeypatch.setitem(sys.modules, name, module)
    try:
        yield importlib.import_module("speed_parts.h3")
    finally:
        for name in ("speed_parts.h3", "speed_parts.sparse"):
            sys.modules.pop(name, None)


def test_in_sparse_calls_the_video_lies_along_the_curve_and_comes_back_in_order(h3, sparse):
    size, video = (37, 20, 18), 14
    tokens = video + 37 * 20 * 18
    layout = types.SimpleNamespace(segments=[(0, 10, "text"), (10, video, "audio"), (video, tokens, "video")], signature=(10, 37, 40, 36, 2), position_ids=torch.rand(tokens, 3, dtype=torch.float64))
    segments = [(0, 10, 1), (10, video, 5), (video, tokens, torch.randint(9, (tokens - video,)))]  # the last one as in a clip of which a part is kept
    before = layout.position_ids.clone()

    def run(sigma):
        model, options = h3.model.MiniMaxH3Model(), {"speed_sparse": 0.98, "sigmas": torch.tensor([sigma])}
        return h3.run_blocks(model, torch.arange(tokens).float()[:, None], None, segments, layout, options), model.order, options["speed_run"]

    exact, plain, told = run(0.99)
    assert plain.equal(torch.arange(tokens)) and told == ("last", 10, None, (10, video))
    result, order, told = run(0.9)
    assert order.equal(torch.cat([torch.arange(video), video + sparse.curve(*size)])) and told == ("last", 10, sparse.SHARE, (10, video))
    assert result.equal(exact) and layout.position_ids.equal(before)


HEADS, INNER = 2, 512


def example(native, tokens, sharpness, exact=True):
    """Packed queries, keys and values from a random product, and, if wanted, the exact result of their attention.  sharpness: the norms' weights, which make the scores large."""
    torch.manual_seed(tokens)
    on = {"device": "cuda"}
    run = lambda width: torch.rand(tokens // 64 + 1, width, **on).repeat_interleave(64, 0)[:tokens]  # tokens of a run are alike and near each other, as in a clip along the curve
    a = ((run(INNER) * 3 - 1.5 + 0.7 * torch.randn(tokens, INNER, **on)) * 30).round().clamp(-127, 127).to(torch.int8)
    weight = torch.randint(-127, 128, (3 * HEADS * 128, INNER), dtype=torch.int8, **on)
    angles = run(48) * 6.28 + torch.rand(tokens, 48, **on) * 0.3
    norms = [(torch.rand(128, **on) * sharpness).to(torch.bfloat16) for _ in range(2)]
    heads = (128, False, *norms, 1e-6, torch.cat([angles.cos(), angles.sin()], 1).to(torch.bfloat16), native.fold(128))
    given = a, torch.full((tokens, 1), 1e-2, **on), weight, torch.full((len(weight),), 1e-3, **on)
    packed = native.product(*given, heads=heads, packed=True)
    if not exact:
        return packed, None
    q, k, v = (x.view(tokens, HEADS, 128).transpose(0, 1).double() for x in native.product(*given, heads=heads).split(HEADS * 128, 1))
    result = torch.softmax((q @ k.transpose(1, 2)) * torch.log(torch.tensor(2.0, dtype=torch.float64)), -1) @ v
    return packed, result.transpose(0, 1).float()


def error(result, exact):
    return ((result.float() - exact).norm() / exact.norm()).item()


@pytest.mark.parametrize("tokens,sharpness", [(4096, 2), (4100, 2), (5003, 2), (12289, 1)])
def test_int8_attention_is_close_to_exact_maths(native, tokens, sharpness):
    packed, exact = example(native, tokens, sharpness)
    dense = native.attention8(packed)
    assert error(dense, exact) < 0.03
    assert native.attention8(packed, 1000).equal(dense[1000:])
    assert error(native.attention8(packed, 700, last=1113), dense[700:1113].float()) < 1e-3


@pytest.mark.parametrize("sharpness", [2, 40, 200])
def test_the_weights_of_a_query_add_up_to_one_however_large_the_scores(native, sharpness):
    packed, _ = example(native, 4100, sharpness, exact=False)  # with 40 like H3's last block, whose heads look for single tokens
    packed.kv.view(-1, 512)[:, 256:] = 100
    packed.scale_kv.view(-1, 4)[:, 1] = 0.01
    for plan in (None, native.plan(packed, 0.2)):
        assert (native.attention8(packed, plan=plan) - 1).abs().max() < 0.01


def left_over(packed, lists):
    """The parts that are on no list, as bits"""
    parts = -(-packed.tokens // 64)
    wanted = torch.zeros(*lists.shape[:2], -(-parts // 64) * 64, dtype=torch.long, device="cuda")
    wanted[..., :parts] = 1
    wanted.scatter_(2, lists.long(), 0)
    return (wanted.unflatten(2, (-1, 64)) << torch.arange(64, device="cuda")).sum(-1)


def check_plan(packed, share, lists, still, more=0):
    parts, groups = -(-packed.tokens // 64), -(-packed.tokens // 192)
    assert lists.shape == (HEADS, groups, min(parts, max(1, round(share * parts)) + more))
    assert (lists.diff(dim=2) > 0).all() and (lists[..., -1] == parts - 1).all()  # ascending, and the last part always looked at closely: it may be short
    assert still.equal(left_over(packed, lists))


def best_parts(packed, near):
    """The rule of plan.cu in plain steps: a part is worth 2^(q mean + ln2 / 2 q^2 variance) to each of a group's eight mean queries, and the largest sums of the squared shares win."""
    tokens, parts, groups = packed.tokens, -(-packed.tokens // 64), -(-packed.tokens // 192)
    keys = packed.kv.view(parts, 32, HEADS, 512)[..., :256].unflatten(3, (2, 128)).permute(2, 0, 1, 3, 4).flatten(2, 3) * packed.scale_kv.view(HEADS, parts, 4)[..., :1, None]
    rows = (torch.arange(groups, device="cuda")[:, None, None] * 192 + torch.arange(8, device="cuda")[:, None] * 24 + torch.arange(1, 24, 4, device="cuda")).clamp(max=tokens - 1)
    queries = (packed.q.view(tokens, HEADS, 128) * packed.scale_q.view(HEADS, tokens).T[..., None])[rows].mean(2).permute(2, 0, 1, 3).double()
    keys = keys.double()
    log2 = torch.log(torch.tensor(2.0, dtype=torch.float64))
    worth = torch.einsum("hgqd,hpd->hgqp", queries, keys.mean(2)) + log2 / 2 * torch.einsum("hgqd,hpd->hgqp", queries.square(), keys.var(2, unbiased=False))
    worth = torch.softmax(worth * log2, -1).square().sum(2)
    worth[..., -1] = 2
    return worth.topk(near).indices


@pytest.mark.parametrize("tokens", [4096, 4100, 12289])
def test_the_plan_lists_the_best_parts_and_leaves_the_rest_to_the_means(native, tokens):
    packed, exact = example(native, tokens, 2)
    errors = []
    for share in (0.1, 0.3, 0.6, 1.0):
        mean, lists, still = native.plan(packed, share)
        check_plan(packed, share, lists, still)
        missed = left_over(packed, lists) & ~left_over(packed, best_parts(packed, lists.shape[2]))
        missed = (missed[..., None] >> torch.arange(64, device="cuda") & 1).sum().item()
        assert missed <= 0.005 * lists.numel()  # the kernel works in fp16: near ties may go the other way
        errors.append(error(native.attention8(packed, plan=(mean, lists, still)), exact))
    assert errors == sorted(errors, reverse=True)
    assert abs(errors[-1] - error(native.attention8(packed), exact)) < 1e-3


@pytest.mark.parametrize("always", [(700, 1113), (0, 64), (4090, 4100), (0, 4100)])
def test_everything_looks_at_the_parts_that_are_always_wanted(native, always):
    packed, _ = example(native, 4100, 2, exact=False)
    first, last = always[0] // 64, -(-always[1] // 64)
    _, lists, still = native.plan(packed, 0.2, always)
    check_plan(packed, 0.2, lists, still, last - first)
    assert all((lists == part).any(2).all() for part in range(first, last))


def test_the_plan_has_room_for_the_longest_clip(native):
    packed, _ = example(native, 200_006, 2, exact=False)  # 15 seconds of 1.7 million pixels, two pictures and the longest texts
    mean, lists, still = native.plan(packed, 0.3)
    check_plan(packed, 0.3, lists, still)
    assert native.attention8(packed, plan=(mean, lists, still)).isfinite().all()
    with pytest.raises(RuntimeError):
        native.plan(native.Packed(64 * 4096 + 1, HEADS, "cuda"), 0.3)
