"""Shared conversion from CFG denoiser calls to sampler step indices."""


def sampler_step(denoiser) -> int:
    """Return the progress-based, zero-indexed sampler step for the current denoiser call.

    The public sampling counter advances after a step, so it reports the last
    completed step during a model call. The denoiser counts calls directly.
    Mapping those calls back to the sampler's step count is exact for samplers
    with a fixed call rate and follows core progress for variable-rate samplers.
    A chain of samplers has a call rate per stage: it sets denoiser.chain_stage
    to the stage's (first call, first step, steps, calls).
    """
    steps = getattr(denoiser, "steps", None)
    total_steps = getattr(denoiser, "total_steps", None)
    if not steps or not total_steps:
        raise RuntimeError(f"the CFG denoiser has no step count for this pass (steps={steps!r}, total_steps={total_steps!r})")
    first_call, first_step, steps, total_steps = getattr(denoiser, "chain_stage", None) or (0, 0, steps, total_steps)
    return first_step + (denoiser.step - first_call) * steps // total_steps
