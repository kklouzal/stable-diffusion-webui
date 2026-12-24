"""TeaCache lane invalidation and UNet forward ownership (scripts/teacache.py); fixtures are in conftest.py.

CPU-only. A tiny UNet stand-in follows sgm ``UNetModel.forward``'s call structure (first block blind to the
cross-attention context, deeper blocks conditioned on it), so cache decisions and restore behaviour run through
the real patched forward.
"""

from types import SimpleNamespace

import pytest
import torch


class FakeUNet:
    """sgm UNetModel.forward shape: emb from timesteps (+ y), input_blocks[0..1] ignore the context."""

    model_channels = 4
    num_classes = "sequential"

    def __init__(self):
        self.deep_calls = []  # (step, lane ordinal) of every deep-path evaluation by TeaCache's own forward path
        self.session = None
        self.time_embed = lambda t_emb: t_emb
        self.label_emb = lambda y: y
        self.input_blocks = [
            lambda h, emb, ctx: h * 1.0,
            lambda h, emb, ctx: h + emb[:, :, None, None] * 0.5,
            self._recorded_deep_block,
        ]
        self.middle_block = lambda h, emb, ctx: h * 2.0
        self.output_blocks = [lambda h, emb, ctx: h[:, :4] + 0.25 * h[:, 4:] for _ in range(3)]
        self.out = lambda h: h

    @staticmethod
    def _deep_block(h, emb, ctx):
        return h + ctx.mean(dim=(1, 2))[:, None, None, None]

    def _recorded_deep_block(self, h, emb, ctx):
        cache = self.session
        self.deep_calls.append((None, None) if cache is None else (cache.current_step, cache.lane[1]))
        return self._deep_block(h, emb, ctx)

    def reference(self, x, timesteps=None, context=None, y=None, **kwargs):
        """Uncached forward with the same graph (what TeaCache must reproduce on every refresh); never recorded."""
        emb = self.time_embed(timesteps[:, None].float().expand(-1, 4) * 0.01) + self.label_emb(y)
        hs = []
        h = x
        for block in (*self.input_blocks[:2], self._deep_block):
            h = block(h, emb, context)
            hs.append(h)
        h = self.middle_block(h, emb, context)
        for block in self.output_blocks:
            h = block(torch.cat([h, hs.pop()], dim=1), emb, context)
        return self.out(h.to(x.dtype))


def _patch(teacache, unet):
    unet._openclaw_teacache_original_forward = unet.reference
    unet._teacache_patched = True
    unet.forward = teacache.patched_forward.__get__(unet)


def _begin_step(teacache, step, steps=10, total_steps=10):
    """The core's cfg_denoiser_callback for the denoiser call number ``step`` of a pass of ``steps`` sampler steps."""
    teacache.begin_denoiser_call(SimpleNamespace(denoiser=SimpleNamespace(step=step, steps=steps, total_steps=total_steps)))


def _inputs(batch=2):
    x = torch.linspace(-1.0, 1.0, batch * 4 * 2 * 2).reshape(batch, 4, 2, 2)
    timesteps = torch.full((batch,), 500.0)
    y = torch.linspace(0.0, 1.0, batch * 4).reshape(batch, 4)
    return x, timesteps, y


def test_context_change_refreshes_lane_instead_of_reusing_stale_residual(teacache):
    """Prompt editing switches the context mid-run; SDXL's first block cannot see it, the cache key must."""
    unet = FakeUNet()
    _patch(teacache, unet)
    session = teacache.TeaCacheSession(threshold=1.0, max_consecutive=0, start=0.0, end=1.0, steps=10)
    unet.session = session
    teacache._set_cache(session)
    x, timesteps, y = _inputs()
    first_prompt = torch.zeros(2, 3, 8)
    second_prompt = torch.ones(2, 3, 8)

    _begin_step(teacache, 0)
    unet.forward(x, timesteps=timesteps, context=first_prompt, y=y)
    _begin_step(teacache, 1)
    switched = unet.forward(x, timesteps=timesteps, context=second_prompt, y=y)
    _begin_step(teacache, 2)
    unchanged = unet.forward(x, timesteps=timesteps, context=second_prompt, y=y)

    # Refresh on the switch step: output is the true forward for the new prompt, not the old prompt's residual.
    assert torch.equal(switched, unet.reference(x, timesteps=timesteps, context=second_prompt, y=y))
    assert not torch.allclose(switched, unet.reference(x, timesteps=timesteps, context=first_prompt, y=y))
    # Same conditioning next step: the cache is used again (no deep evaluation at step 3).
    assert unet.deep_calls == [(1, 0), (2, 0)]
    torch.testing.assert_close(unchanged, unet.reference(x, timesteps=timesteps, context=second_prompt, y=y))


def test_vector_conditioning_change_refreshes_lane(teacache):
    unet = FakeUNet()
    _patch(teacache, unet)
    session = teacache.TeaCacheSession(threshold=1.0, max_consecutive=0, start=0.0, end=1.0, steps=10)
    unet.session = session
    teacache._set_cache(session)
    x, timesteps, y = _inputs()
    context = torch.zeros(2, 3, 8)

    _begin_step(teacache, 0)
    unet.forward(x, timesteps=timesteps, context=context, y=y)
    _begin_step(teacache, 1)
    # Swapped vector conditioning moves the first-block distance far less than the threshold, yet the cached
    # residual belongs to different conditioning.
    out = unet.forward(x, timesteps=timesteps, context=context, y=y.flip(0))

    assert unet.deep_calls == [(1, 0), (2, 0)]
    assert torch.equal(out, unet.reference(x, timesteps=timesteps, context=context, y=y.flip(0)))


@pytest.mark.parametrize("changed", ["checkpoint", "lora", "hypernetwork"])
def test_changed_deeper_weights_refresh_even_when_lane_inputs_are_unchanged(teacache, monkeypatch, changed):
    unet = FakeUNet()
    _patch(teacache, unet)
    session = teacache.TeaCacheSession(threshold=1.0, max_consecutive=0, start=0.0, end=1.0, steps=10)
    unet.session = session
    teacache._set_cache(session)
    # Binary-exact fixture for the retained residual's subtraction and addition.
    x = torch.arange(32, dtype=torch.float32).reshape(2, 4, 2, 2) / 16
    timesteps = torch.full((2,), 400.0)
    y = torch.zeros(2, 4)
    context = torch.zeros(2, 3, 8)
    dependencies = {"checkpoint_object_epoch": 0, "lora_applied_epoch": 0, "forward_hook_epoch": 0}
    monkeypatch.setattr(teacache.openclaw_cache_epochs, "epoch_subset", lambda dimensions: tuple(
        (dimension, dependencies[dimension]) for dimension in dimensions
    ))

    _begin_step(teacache, 0)
    before = unet.forward(x, timesteps=timesteps, context=context, y=y)
    unet.middle_block = lambda h, emb, ctx: h * 3.0
    if changed == "hypernetwork":
        teacache.shared.loaded_hypernetworks[:] = [object()]
    else:
        dimension = {"checkpoint": "checkpoint_object_epoch", "lora": "lora_applied_epoch"}[changed]
        dependencies[dimension] += 1
    _begin_step(teacache, 1)
    after = unet.forward(x, timesteps=timesteps, context=context, y=y)
    _begin_step(teacache, 2)
    repeated = unet.forward(x, timesteps=timesteps, context=context, y=y)

    assert not torch.equal(before, after)
    assert torch.equal(after, unet.reference(x, timesteps=timesteps, context=context, y=y))
    assert torch.equal(after, repeated)
    assert unet.deep_calls == [(1, 0), (2, 0)]


def test_every_lane_is_bounded_by_max_consecutive_and_lanes_stay_coherent(teacache):
    """Calls of one step with the same inputs are lanes of their own, and they must refresh together."""
    unet = FakeUNet()
    _patch(teacache, unet)
    session = teacache.TeaCacheSession(threshold=1.0, max_consecutive=2, start=0.0, end=1.0, steps=10)
    unet.session = session
    teacache._set_cache(session)
    x, timesteps, y = _inputs()
    context = torch.zeros(2, 3, 8)

    for step in range(7):
        _begin_step(teacache, step)
        unet.forward(x, timesteps=timesteps, context=context, y=y)
        unet.forward(x, timesteps=timesteps, context=context, y=y)

    refreshed = {lane: [step for step, call_lane in unet.deep_calls if call_lane == lane] for lane in (0, 1)}
    # Refresh, two hits, refresh, ... for each lane. With the former shared lane-0 counter, lane 1 checked a
    # counter lane 0 had already advanced or reset in the same step and refreshed out of phase (steps 1, 3, 6):
    # on those steps one lane was fresh and the other stale, and a lane-0 distance refresh left lane 1 unbounded.
    assert refreshed[0] == [1, 4, 7]
    assert refreshed[1] == [1, 4, 7]


def test_alternating_ngms_batch_layouts_each_keep_their_own_lane(teacache):
    """NGMS drops the uncond on every other step: the cond+uncond batch and the cond-only batch alternate.

    Keyed by call index, call 0 alternated between the two signatures and never hit; keyed by signature, each
    layout reuses the residual of the last step that ran it.
    """
    unet = FakeUNet()
    _patch(teacache, unet)
    session = teacache.TeaCacheSession(threshold=1.0, max_consecutive=0, start=0.0, end=1.0, steps=10)
    unet.session = session
    teacache._set_cache(session)
    x, timesteps, y = _inputs()
    context = torch.zeros(2, 3, 8)
    layouts = [(x, timesteps, context, y), (x[:1], timesteps[:1], context[:1], y[:1])]

    outputs = []
    for step in range(6):
        _begin_step(teacache, step)
        x_in, t_in, c_in, y_in = layouts[step % 2]
        outputs.append((unet.forward(x_in, timesteps=t_in, context=c_in, y=y_in), layouts[step % 2]))

    # Only the first step of each layout evaluates the deep path; every later step is a cache hit.
    assert unet.deep_calls == [(1, 0), (2, 0)]
    for out, (x_in, t_in, c_in, y_in) in outputs:
        torch.testing.assert_close(out, unet.reference(x_in, timesteps=t_in, context=c_in, y=y_in))
    assert sorted(lane[0][0][0] for lane in session.residuals) == [(1, 4, 2, 2), (2, 4, 2, 2)]


class _CountedEncoderBlock(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.calls = 0

    def forward(self, *args):
        self.calls += 1
        return self.original(*args)


def _memo_fixture(teacache):
    unet = FakeUNet()
    _patch(teacache, unet)
    unet.training = False
    unet.time_embed = torch.nn.Identity().eval()
    unet.label_emb = torch.nn.Identity().eval()
    unet.input_blocks = torch.nn.ModuleList(_CountedEncoderBlock(block) for block in unet.input_blocks).eval()
    teacache.shared.sd_model = SimpleNamespace(model=SimpleNamespace(diffusion_model=unet))
    session = teacache.TeaCacheSession(threshold=1.0, max_consecutive=1, start=0.0, end=1.0, steps=10)
    unet.session = session
    teacache._set_cache(session)
    return unet, session


def _main_and_hidden(teacache, unet, step, change=lambda: None, hidden_rows=1, context=0.0):
    """One denoiser step; ``hidden_rows=0`` is one outside PAG's interval. Returns both passes' outputs."""
    row_memo = teacache.sd_unet_row_memo
    x, timesteps, y = _inputs()
    x = x * (1 - step / 64)
    kwargs = dict(timesteps=timesteps, context=torch.full((2, 3, 8), context), y=y)
    _begin_step(teacache, step)
    with torch.inference_mode():
        if not hidden_rows:
            return unet.forward(x, **kwargs), None
        memo = row_memo.MainPassMemo(n_cond=1)
        rec = memo.add_call(x, timesteps, {"crossattn": kwargs["context"], "vector": y})
        with row_memo.recording(rec):
            main = unet.forward(x, **kwargs)
        rec.seal()
        plain_middle, unet.middle_block = unet.middle_block, _perturbed_middle_block
        try:
            change()
            with row_memo.replaying(rec, hidden_rows):
                hidden = unet.forward(x[:hidden_rows], **{key: value[:hidden_rows] for key, value in kwargs.items()})
        finally:
            unet.middle_block = plain_middle
    return main, hidden


def _perturbed_middle_block(h, emb, ctx):
    return h * 3.0


def _hidden_reference(unet, step):
    x, timesteps, y = _inputs()
    plain_middle, unet.middle_block = unet.middle_block, _perturbed_middle_block
    try:
        return unet.reference(x[:1] * (1 - step / 64), timesteps=timesteps[:1], context=torch.zeros(1, 3, 8), y=y[:1])
    finally:
        unet.middle_block = plain_middle


def _encoder_calls(unet):
    counts = [block.calls for block in unet.input_blocks]
    for block in unet.input_blocks:
        block.calls = 0
    return counts


def test_a_computed_hidden_pass_reuses_the_encoder_blocks_of_the_main_pass(teacache):
    unet, _ = _memo_fixture(teacache)
    _, hidden = _main_and_hidden(teacache, unet, step=1)
    assert _encoder_calls(unet) == [1, 1, 1]
    assert torch.equal(hidden, _hidden_reference(unet, step=1))


def test_the_hidden_pass_uses_its_cache_when_the_main_pass_does(teacache):
    """One of them cached and the other computed is a difference PAG would scale up."""
    unet, session = _memo_fixture(teacache)
    session.max_consecutive = 2
    decisions = []
    for step in range(7):
        unet.deep_calls.clear()
        main_deep = []
        _main_and_hidden(teacache, unet, step, change=lambda deep=main_deep: deep.append(len(unet.deep_calls)))
        hidden_lane = session.lane
        assert hidden_lane[0] == "hidden"
        decisions.append((main_deep[0] == 0, session.use_cache))
    assert decisions == [(False, False), (True, True), (True, True)] * 2 + [(False, False)]
    assert len(session.residuals) == 2


def test_the_main_pass_is_computed_when_the_hidden_pass_has_nothing_cached_from_its_step(teacache):
    """PAG can leave steps out. What it computed before a refresh of the main pass is older than the main residual,
    and a computed hidden pass next to a cached main pass is the difference PAG would scale up."""
    unet, session = _memo_fixture(teacache)
    _main_and_hidden(teacache, unet, step=0)
    _main_and_hidden(teacache, unet, step=1, hidden_rows=0)  # hit
    _main_and_hidden(teacache, unet, step=2, hidden_rows=0)  # computed: at most one hit in a row
    assert len(session.residuals) == 1
    main, hidden = _main_and_hidden(teacache, unet, step=3)  # a hit without PAG
    x, timesteps, y = _inputs()
    assert torch.equal(main, unet.reference(x * (1 - 3 / 64), timesteps=timesteps, context=torch.zeros(2, 3, 8), y=y))
    assert torch.equal(hidden, _hidden_reference(unet, step=3))
    unet.deep_calls.clear()
    _main_and_hidden(teacache, unet, step=4)
    assert not unet.deep_calls and session.use_cache  # both cached


def test_every_tile_of_a_hidden_pass_follows_the_main_call_of_that_tile(teacache):
    """Tiled Diffusion makes one UNet call per batch of tiles in each denoiser call. With NGMS the main pass of every
    other step has the prompt rows only, like every hidden pass."""
    unet, session = _memo_fixture(teacache)
    row_memo = teacache.sd_unet_row_memo
    computed = []
    unet.middle_block = lambda h, emb, ctx: computed.append(True) or h * 2.0
    x, timesteps, y = _inputs()
    context = torch.zeros(2, 3, 8)
    seen = []
    for step in range(8):
        _begin_step(teacache, step)
        rows = 2 - step % 2
        rec = row_memo.MainPassMemo(n_cond=1).add_call(x[:rows], timesteps[:rows], {"crossattn": context[:rows], "vector": y[:rows]})
        passes = []
        for scope, n in ((row_memo.recording(rec), rows), (row_memo.replaying(rec, 1), 1)):
            with torch.inference_mode(), scope:
                for tile in (x, x.flip(-1) * 2):
                    computed.clear()
                    unet.forward(tile[:n], timesteps=timesteps[:n], context=context[:n], y=y[:n])
                    passes.append(bool(computed))
        seen.append(passes)
    assert seen == ([[True] * 4] * 2 + [[False] * 4] * 2) * 2
    lanes = set(session.residuals)
    assert len(lanes) == 8 and {lane[1] for lane in lanes if lane[0] == "hidden"} == {lane for lane in lanes if lane[0] != "hidden"}


def test_hidden_passes_after_alternating_batches_keep_to_their_main_lane(teacache):
    """NGMS alternates between batches with and without the negative prompt; the hidden pass has one row in both."""
    unet, session = _memo_fixture(teacache)
    session.max_consecutive = 0
    for step in range(4):
        _main_and_hidden(teacache, unet, step)
        x, timesteps, y = _inputs()
        with torch.inference_mode():
            row_memo = teacache.sd_unet_row_memo
            rec = row_memo.MainPassMemo(n_cond=1).add_call(x[:1], timesteps[:1], {"crossattn": torch.zeros(1, 3, 8), "vector": y[:1]})
            for context in (row_memo.recording(rec), row_memo.replaying(rec, 1)):
                with context:
                    unet.forward(x[:1], timesteps=timesteps[:1], context=torch.zeros(1, 3, 8), y=y[:1])
    assert len(session.residuals) == 4
    assert {lane[1] for lane in session.residuals if lane[0] == "hidden"} == {lane for lane in session.residuals if lane[0] != "hidden"}


@pytest.mark.parametrize("guard", ["epoch", "hook", "hypertile", "lowvram"])
def test_teacache_encoder_replay_falls_back_for_unsafe_scope(teacache, monkeypatch, guard):
    unet, _ = _memo_fixture(teacache)
    changes = {
        "epoch": None,
        "hook": lambda: unet.input_blocks[-1].register_forward_hook(lambda *_: None),
        "hypertile": lambda: setattr(teacache.shared.sd_model.model, "__webui_hypertile_enabled", True),
        "lowvram": lambda: setattr(teacache.shared.sd_model, "lowvram", True),
    }
    if guard == "epoch":
        epochs = [0]
        monkeypatch.setattr(teacache.openclaw_cache_epochs, "epoch_subset", lambda _: tuple(epochs))
        changes["epoch"] = lambda: epochs.append(1)
    _main_and_hidden(teacache, unet, step=0, change=changes[guard])
    assert [block.calls for block in unet.input_blocks] == [2, 2, 2]


def test_session_counts_hits_per_lane(teacache):
    session = teacache.TeaCacheSession(threshold=1.0, max_consecutive=1, start=0.0, end=1.0, steps=10)
    signature = ((1, 2), "torch.float32", "cpu")
    for _ in range(2):
        session.update_condition(torch.ones(1, 2), signature)
        session.store_current_residual(torch.zeros(1, 2))
    session.begin_step(1)
    decisions = []
    for _ in range(2):
        session.update_condition(torch.ones(1, 2), signature)
        decisions.append(session.use_cache)
    assert decisions == [True, True]
    assert session.consecutive_hits == {(signature, 0): 1, (signature, 1): 1}


class FakeControlNetHook:
    """The owner-scoped wrapper protocol of extensions/sd-webui-controlnet/scripts/hook.py (hook/restore)."""

    def __init__(self):
        self.token = object()
        self.baseline = None
        self.wrapper = None

    def hook(self, unet):
        assert getattr(unet, "_controlnet_forward_hook_owner", None) is None
        self.baseline = unet.forward
        self.wrapper = lambda *args, **kwargs: self.baseline(*args, **kwargs)
        unet._controlnet_forward_hook_owner = self.token
        unet.forward = self.wrapper

    def restore(self, unet):
        if getattr(unet, "_controlnet_forward_hook_owner", None) is self.token and unet.forward is self.wrapper:
            unet.forward = self.baseline
            del unet._controlnet_forward_hook_owner


def _processing(unet):
    return SimpleNamespace(
        sd_model=SimpleNamespace(model=SimpleNamespace(diffusion_model=unet), is_sdxl=True),
        extra_generation_params={},
        steps=20,
    )


@pytest.mark.parametrize("teacache_enabled_next", [True, False])
def test_stale_patch_under_controlnet_is_not_restored_across_its_wrapper(teacache, teacache_enabled_next):
    unet = FakeUNet()
    original = unet.reference
    unet.forward = original
    p = _processing(unet)
    script = teacache.TeaCacheScript()
    script.process(p, True)
    assert unet._teacache_patched and unet.forward is not original
    # The generation fails after process(): postprocess never runs and the patch stays installed.

    controlnet = FakeControlNetHook()
    controlnet.hook(unet)  # next request: ControlNet's process() runs before TeaCache's
    script.process(p, teacache_enabled_next)

    assert unet.forward is controlnet.wrapper
    assert unet._controlnet_forward_hook_owner is controlnet.token
    assert teacache._has_external_unet_forward_hook(p)

    script.process_before_every_sampling(p, teacache_enabled_next)
    x, timesteps, y = _inputs()
    context = torch.zeros(2, 3, 8)
    # The patch below ControlNet only delegates.
    assert torch.equal(unet.forward(x, timesteps=timesteps, context=context, y=y), original(x, timesteps=timesteps, context=context, y=y))
    assert unet.deep_calls == []

    script.postprocess(p)
    assert unet.forward is controlnet.wrapper

    controlnet.restore(unet)  # ControlNet's next process() restores its baseline: TeaCache's patch is on top again
    assert not hasattr(unet, "_controlnet_forward_hook_owner")
    script.process(p, False)

    assert unet.forward is original
    assert not unet._teacache_patched
    assert not hasattr(unet, "_openclaw_teacache_original_forward")
    assert teacache._get_cache() is None


def test_patched_forward_failure_under_wrapper_keeps_the_wrapper(teacache):
    unet = FakeUNet()

    def failing(*args, **kwargs):
        raise RuntimeError("synthetic model failure")

    unet._openclaw_teacache_original_forward = failing
    unet._teacache_patched = True
    unet.forward = teacache.patched_forward.__get__(unet)
    controlnet = FakeControlNetHook()
    controlnet.hook(unet)
    teacache._set_cache(teacache.TeaCacheSession(threshold=1.0, max_consecutive=0, start=0.0, end=1.0, steps=10))
    x, timesteps, y = _inputs()

    with pytest.raises(RuntimeError, match="synthetic model failure"):
        unet.forward(x, timesteps=timesteps, context=torch.zeros(2, 3, 8), y=y)

    assert unet.forward is controlnet.wrapper
    assert unet._teacache_patched
    assert teacache._get_cache() is None


def test_patch_from_an_earlier_script_load_is_still_restored(teacache, load_teacache):
    unet = FakeUNet()
    original = unet.reference
    unet.forward = original
    p = _processing(unet)
    teacache.TeaCacheScript().process(p, True)

    reloaded = load_teacache("teacache_reloaded")
    reloaded.TeaCacheScript().process(p, False)

    assert unet.forward is original
    assert not unet._teacache_patched


@pytest.mark.parametrize("calls_per_step", [1, 2])
def test_step_window_counts_sampler_steps_not_denoiser_calls(teacache, calls_per_step):
    """A second-order sampler makes two denoiser calls per step (total_steps = 2 * steps).

    The start/end window is in sampler steps: with start 0.3 / end 0.6 over 10 steps, only steps 4..6 (1-based)
    may reuse, whatever the sampler's call rate. Counting calls ran the window twice as fast under Heun/DPM2.
    """
    unet = FakeUNet()
    _patch(teacache, unet)
    session = teacache.TeaCacheSession(threshold=1.0, max_consecutive=0, start=0.3, end=0.6, steps=10)
    unet.session = session
    teacache._set_cache(session)
    x, timesteps, y = _inputs()
    context = torch.zeros(2, 3, 8)

    for call in range(10 * calls_per_step):
        _begin_step(teacache, call, steps=10, total_steps=10 * calls_per_step)
        unet.forward(x, timesteps=timesteps, context=context, y=y)

    cached_steps = sorted(set(range(1, 11)) - {step for step, _ in unet.deep_calls})
    assert cached_steps == [4, 5, 6]


def test_step_window_offsets_img2img_passes_by_their_initial_step(teacache):
    session = teacache.TeaCacheSession(threshold=1.0, max_consecutive=0, start=0.0, end=1.0, steps=20, initial_step=8)
    teacache._set_cache(session)
    _begin_step(teacache, 5, steps=13, total_steps=26)
    assert session.current_step == 8 + 2
    teacache._set_cache(None)


def test_denoiser_without_a_step_count_fails_closed(teacache):
    teacache._set_cache(teacache.TeaCacheSession(threshold=1.0, max_consecutive=0, start=0.0, end=1.0, steps=10))
    with pytest.raises(RuntimeError, match="no step count"):
        _begin_step(teacache, 0, steps=None, total_steps=None)
    teacache._set_cache(None)
