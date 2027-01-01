"""MiniMax-H3's video decoder with one state per token (modules/video/speed/h3_decoder.py): which tiles see a token and how much each counts, and the attention inside the tiles.
Needs the video engine (repositories/ComfyUI) and its packages on PYTHONPATH, which takes a pytest process of its own; the attention also a GPU."""
import importlib
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
options = pytest.importorskip("comfy.options")
SPEED = Path(__file__).resolve().parents[1] / "modules" / "video" / "speed"


@pytest.fixture(scope="module")
def speed():
    if not (SPEED / "kernels.so").is_file():
        pytest.skip("needs the built kernels")
    options.enable_args_parsing(False)
    if not torch.cuda.is_available():
        importlib.import_module("comfy.cli_args").args.cpu = True
    package = types.ModuleType("speed_files")
    package.__path__ = [str(SPEED)]
    sys.modules["speed_files"] = package
    try:
        yield lambda name: importlib.import_module(f"speed_files.{name}")
    finally:
        for name in [name for name in sys.modules if name.split(".")[0] == "speed_files"]:
            del sys.modules[name]


@pytest.mark.parametrize("starts, length", [([0], 16), ([0, 9], 25), ([0, 12, 22], 38), ([0, 4, 8], 24)])
def test_the_tiles_share_every_token_as_the_engine_blends_its_pictures(speed, starts, length):
    decoder = speed("h3_decoder")
    share = decoder.ramps(starts, 16, length)
    assert torch.allclose(share.sum(0), torch.ones(length)) and ((share == 0) | (share >= decoder.CUT)).all()
    exact = torch.zeros(len(starts), length * 16)  # the engine: pixel by pixel, each tile over what the ones before it have left
    for i, at in enumerate(starts):
        over = (starts[i - 1] + 16 - at) * 16 if i else 0
        own = torch.cat([torch.arange(over) / max(over, 1), torch.ones(256 - over)])
        exact[:, at * 16:at * 16 + 256] *= 1 - own
        exact[i, at * 16:at * 16 + 256] = own
    assert (share - exact.view(len(starts), length, 16).mean(2)).abs().max() < 2 * decoder.CUT  # no more than what small shares hand to the others


def test_no_token_counts_in_more_tiles_than_the_kernel_can_sum(speed):
    decoder = speed("h3_decoder")
    engine = types.SimpleNamespace(tile_size=256, tile_overlap_min=64, vae_ratio=16)
    for length in range(8, 200, 2):  # tokens along one side of a video, which has steps of 32 pixels: 2 tokens
        starts = [at // 16 for at in decoder.Vae.split_tiles(engine, length * 16)[0]]
        assert (decoder.ramps(starts, min(length, 16), length) > 0).sum(0).max() <= 2  # of four, two along each side


def test_every_place_of_a_row_is_found_with_its_share(speed):
    torch.manual_seed(1)
    rows, share = torch.randint(50, (400,)), torch.rand(400) * (torch.rand(400) > 0.2)
    values = torch.rand(400)
    source, part = speed("h3_decoder").places(rows, share, 50)
    assert torch.allclose((values[source.long()] * part).sum(0), torch.zeros(50).index_add(0, rows, values * share))


def test_every_layer_finds_the_rows_of_the_clip_where_it_looks_for_them(speed, monkeypatch):
    """Three groups of latents, in layers that only pass on what a row is: its number in the clip (registers: 0 and below), the layer and its place.  From layer LEFT on the first latent of a group comes from the group before."""
    decoder, (height, width), calls = speed("h3_decoder"), (24, 38), []
    layers = [types.SimpleNamespace(attn=types.SimpleNamespace(heads=1), number=i) for i in range(decoder.LEFT + 2)]
    same = lambda x: x
    vit = types.SimpleNamespace(_speed_fits=True, num_register_tokens=2, register_tokens=torch.tensor([[[-1.0], [-2.0]]]), transformer_blocks=layers, pos_embed=lambda ids: ids[:, :, None, :, None, None],
                                x_embedder=same, norm_out=same, proj_out=same, out_channels=1, patch_size_t=1, patch_size=1)
    vae = types.SimpleNamespace(decoder=vit, tiling=True, tokens_chunk_size=5, tile_size=256, tile_overlap_min=64, vae_ratio=16, _speed_clip=[0, None])
    vae.split_tiles = lambda length: decoder.Vae.split_tiles(vae, length)
    corners = [(y // 16, x // 16) for y in vae.split_tiles(height * 16)[0] for x in vae.split_tiles(width * 16)[0]]

    def heads_of(layer, x, turn, out=None):
        number = x[:, 0].round()
        heads = torch.zeros(len(x), 192, dtype=torch.float16) if out is None else out
        heads[:, :6] = torch.cat([torch.stack([number // 128, number % 128, torch.full_like(number, layer.number)], 1), turn], 1)
        calls.append(layer.number)
        return heads

    def attention_in_tiles(heads, rows, asks=None, whose=None):
        seen, late = heads[:, 0, 0, :6].float(), 5 * group
        assert len(rows) == len(corners) == 6
        for (y, x), row in zip(corners, rows):
            at = torch.cartesian_prod(torch.arange(7), torch.arange(16), torch.arange(16))
            number = torch.cat([((at[:, 0] + late) * height + at[:, 1] + y) * width + at[:, 2] + x + 1, torch.tensor([-1, -2, 0])])
            place = torch.cat([2 * (at + 0.5) / torch.tensor([7, 16, 16]) - 1, torch.zeros(3, 3)]) + torch.tensor([2 * late / 7, y / 8, x / 8])
            assert torch.allclose(seen[row], torch.cat([torch.stack([number // 128, number % 128, torch.full_like(number, calls[-1])], 1), place], 1), atol=0.01)
        assert asks is None or all(torch.isin(ask, rows[tile]).all() for ask, tile in zip(asks.view(-1, decoder.native.ASK), whose))
        return seen[rows.flatten() if asks is None else asks]

    def finish(layer, x, seen):
        assert torch.allclose(seen[:, 0] * 128 + seen[:, 1], x[:, 0], atol=0.1)  # each row has its own answer

    for name, stand_in in {"attention_in_tiles": attention_in_tiles, "quantize": same, "quantize_sum": lambda x, source, share: (x[source] * share[..., None]).sum(0)}.items():
        monkeypatch.setattr(decoder.native, name, stand_in)
    monkeypatch.setattr(decoder, "heads_of", heads_of)
    monkeypatch.setattr(decoder, "finish", finish)
    clip = torch.arange(1.0, 17 * height * width + 1).view(1, 1, 17, height, width)
    for group in range(3):
        latents = clip[:, :, 5 * group:5 * group + 7]
        vae.post_quant_conv = lambda z, latents=latents: latents
        with torch.no_grad():
            made = decoder.adaptive_decode(vae, types.SimpleNamespace(shape=latents.shape, dtype=torch.float16, is_cuda=True, device="cpu"))
        kept = 1 if group else 0
        assert not made[:, :, :kept].any() and torch.allclose(made[:, :, kept:], latents[:, :, kept:], atol=0.1)
    assert calls == list(range(len(layers))) * 3


@pytest.mark.parametrize("asked", [False, True])
def test_every_tile_attends_to_its_own_rows_only(speed, asked):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    native = speed("native")
    torch.manual_seed(2)
    count, heads = 700, 8
    q, k, v = torch.randn(3, count, heads, 64, dtype=torch.float64) * torch.tensor([1.0, 2.0, 1.0]).view(3, 1, 1, 1)
    held = torch.stack([q * native.fold(64), k, v], 2).half().cuda()
    rows = torch.stack([torch.randperm(count)[:300] for _ in range(4)])
    wanted = [torch.randperm(count)[:native.ASK] for _ in range(5)] if asked else list(rows)  # a tile may be asked for any row, and more than once
    whose = [3, 0, 0, 2, 1] if asked else range(4)
    exact = torch.cat([torch.einsum("hqk,khd->qhd", (torch.einsum("qhd,khd->hqk", q[want], k[rows[tile]]) / 8).softmax(-1), v[rows[tile]]) for want, tile in zip(wanted, whose)]).flatten(1)
    asks = (torch.cat(wanted).int().cuda(), torch.tensor(whose, dtype=torch.int32).cuda()) if asked else ()
    got = native.attention_in_tiles(held, rows.int().cuda(), *asks).double().cpu()
    assert (got - exact).norm() / exact.norm() < 3e-3


def test_rows_are_summed_over_their_places_before_they_are_rounded(speed):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    native = speed("native")
    torch.manual_seed(3)
    x, source, share = torch.randn(300, 512), torch.randint(300, (3, 200)), torch.rand(3, 200)
    share[1:, ::3] = 0
    q8, scale = native.quantize_sum(x.half().cuda(), source.int().cuda(), share.cuda())
    whole_q8, whole_scale = native.quantize((x.half().float()[source] * share[..., None]).sum(0).half().cuda())
    assert ((q8.float() * scale - whole_q8.float() * whole_scale).norm() / (whole_q8.float() * whole_scale).norm()).item() < 1e-2
