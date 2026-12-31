"""EasyCache: leaves out the steps of a video that would hardly change it, decided anew at every step.

At each step the model predicts the finished clip.  How much that prediction still changes from step to step is what a step is worth: a clip made without one step
differs from the full one by about that change (measured, docs/gb10/VIDEO.md).  A step is left out while the change expected since the last prediction made stays
below a limit; its prediction is then the last one, moved on by the share of the last change that has been carrying on.
"""
import torch
from comfy.patcher_extension import WrappersMP
from comfy_execution.utils import get_executing_context
from server import PromptServer


class Steps:
    """One run of the sampler over a schedule. sizes: the values of each stream (the pictures, then the sound) in the packed latent."""

    def __init__(self, sigmas, sizes, limit):
        self.sigmas, self.sizes, self.limit, self.count = sigmas, sizes, limit, len(sigmas) - 1
        self.made = []  # the last two predictions made: (step, its streams)
        self.changes = self.shares = None  # for each stream: the change per step, relative to the prediction, and the share of it that carries on

    def step(self, sigma):
        return min(range(self.count), key=lambda i: abs(self.sigmas[i] - sigma))

    def expected(self, i):
        """How far the prediction will have moved at step i since the last one made. The sound counts for more the fewer steps are left to correct it."""
        weights = [1, self.count / (4 * (self.count - i))]
        return (i - self.made[-1][0]) * max(change * weight for change, weight in zip(self.changes, weights))

    def foretell(self, i):
        """The prediction of step i without the model, or None where the model has to make it: at the first two steps, at the last, and wherever much still changes."""
        if self.changes is None or i == self.count - 1 or self.expected(i) > self.limit:
            return None
        (before, old), (last, new) = self.made
        ahead = (i - last) / (last - before)
        return torch.cat([b + (b - a) * (share * ahead) for a, b, share in zip(old, new, self.shares)], 1)

    def add(self, i, prediction):
        streams = prediction.flatten(1).split(self.sizes, 1)
        if self.made:
            last, new = self.made[-1]
            moves = [(b - a).float() for a, b in zip(new, streams)]
            if len(self.made) > 1:
                before, old = self.made[0]
                pace = (last - before) / (i - last)
                earlier = [(b - a).float() for a, b in zip(old, new)]
                shares = [(move * was).sum() / was.square().sum().clamp_min(1e-30) * pace for move, was in zip(moves, earlier)]  # what stood still carries nothing on
            else:
                shares = [torch.zeros((), device=prediction.device)] * len(moves)
            changes = [move.norm() / stream.float().norm() / (i - last) for move, stream in zip(moves, streams)]
            values = torch.stack(changes + shares).tolist()  # one wait for the GPU
            self.changes, self.shares = values[:len(moves)], [min(max(share, 0.0), 1.0) for share in values[len(moves):]]
        self.made = [*self.made[-1:], (i, [stream.clone() for stream in streams])]


class SpeedSteps:
    RETURN_TYPES, FUNCTION, CATEGORY = ("MODEL",), "patch", "gb10"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "limit": ("FLOAT",)}}

    def patch(self, model, limit):
        model, steps = model.clone(), None

        def sample(executor, noise, latent_image, sampler, sigmas, *args, latent_shapes, **kwargs):
            nonlocal steps
            steps = Steps(sigmas.tolist(), [shape[1:].numel() for shape in latent_shapes], limit)
            try:
                return executor(noise, latent_image, sampler, sigmas, *args, latent_shapes=latent_shapes, **kwargs)
            finally:
                steps = None

        def predict(executor, x, timestep, *args, **kwargs):
            i = steps.step(float(timestep.max()))
            prediction = steps.foretell(i)
            if prediction is not None:
                PromptServer.instance.send_sync("speed_skipped", {"prompt_id": get_executing_context().prompt_id}, PromptServer.instance.client_id)
                return prediction.reshape(x.shape)
            prediction = executor(x, timestep, *args, **kwargs)
            steps.add(i, prediction)
            return prediction

        model.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "gb10_steps", sample)
        model.add_wrapper_with_key(WrappersMP.PREDICT_NOISE, "gb10_steps", predict)
        return (model,)
