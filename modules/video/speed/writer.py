"""Decodes a clip and writes its file at the same time.  Encoding the video takes the processor more than a second in which the GPU has nothing left to do;
this way most of it passes while the decoder is still at work, and the sound is decoded in the rest.  Encoder, settings and file are the engine's own."""
import contextlib
import os
import threading
from concurrent.futures import Future
from fractions import Fraction

import comfy.model_management
import folder_paths
import nodes
import torch
from comfy.cli_args import args
from comfy.ldm.lightricks.vae.audio_vae import AudioVAE
from comfy_api.latest import InputImpl, Types
from comfy_extras.nodes_audio import vae_decode_audio
from comfy_extras.nodes_lt_audio import LTXVAudioVAEDecode

from . import decoder
from .memory import touched


@contextlib.contextmanager
def pool_kept():
    """Giving GPU memory back takes 10 ms per gigabyte in which the GPU stands still.  In here the engine does not do it: what comes next takes its memory
    from the pool, and the rest is given back when the job is done and nobody waits any more."""
    engine = comfy.model_management
    empty, engine.soft_empty_cache = engine.soft_empty_cache, lambda force=False: None
    try:
        yield
    finally:
        engine.soft_empty_cache = empty


class Ready:
    """A picture that is in 8 bits already, for the engine's encoder, which takes [..., :3] of a picture and makes (it * 255).clamp(0, 255).byte() of that."""

    def __init__(self, picture):
        self.picture = picture

    def __getitem__(self, part):
        return Ready(self.picture[part])

    def __mul__(self, scale):
        return self

    def clamp(self, least, most):
        return self

    def byte(self):
        return self.picture


class Arriving:
    """A clip's pictures [frames, height, width, 3], from 0 to 1 or in 8 bits, as the encoder sees them: whoever asks for one waits until it is there."""

    def __init__(self):
        self.pictures, self.count, self.failed, self.change = None, 0, False, threading.Condition()

    def have(self, pictures, count):
        with self.change:
            self.pictures, self.count = pictures, max(count, self.count)
            self.change.notify_all()

    def fail(self):
        with self.change:
            self.failed = True
            self.change.notify_all()

    def wait(self, count):
        with self.change:
            self.change.wait_for(lambda: self.failed or self.count >= count)
            if self.failed:
                raise RuntimeError("the clip was not decoded to its end")
            return self.pictures

    @property
    def shape(self):
        return self.wait(1).shape

    def __iter__(self):
        for i in range(self.shape[0]):
            picture = self.wait(i + 1)[i]
            yield Ready(picture) if picture.dtype == torch.uint8 else picture


class Sound:
    """A clip's sound as the encoder sees it: the number of channels at once, the values (of the part it wants) when they are there."""

    def __init__(self, samples, vae):
        self.samples, self.vae, self.values = samples, vae, Future()
        self.rate = int(getattr(vae, "audio_sample_rate_output", vae.audio_sample_rate))

    def decode(self):
        try:
            made = LTXVAudioVAEDecode.execute(self.samples, self.vae).args[0] if isinstance(self.vae.first_stage_model, AudioVAE) else vae_decode_audio(self.vae, self.samples)
            assert (made["sample_rate"], made["waveform"].shape[1]) == (self.rate, self.vae.output_channels), "the sound differs from what its file was begun with"
            self.values.set_result(made["waveform"])
        except BaseException as error:
            self.values.set_exception(error)
            raise

    def __getitem__(self, part):
        self.part, self.shape = part, (self.vae.output_channels,)
        return self

    def float(self):
        return self.values.result()[self.part].float()


class SpeedVideoFile:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",), "fps": ("FLOAT",), "filename_prefix": ("STRING",)}, "optional": {"sound": ("LATENT",), "sound_vae": ("VAE",)}, "hidden": {"prompt": "PROMPT"}}

    RETURN_TYPES, OUTPUT_NODE, FUNCTION, CATEGORY = (), True, "write", "gb10"

    def write(self, samples, vae, fps, filename_prefix, sound=None, sound_vae=None, prompt=None):
        latent = samples["samples"]
        latent = latent.unbind()[0] if latent.is_nested else latent
        clip, sound, problems = Arriving(), sound and Sound(sound, sound_vae), []
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        file = f"{name}_{counter:05}_.mp4"

        def encode():
            try:
                audio = sound and {"waveform": sound, "sample_rate": sound.rate}
                video = InputImpl.VideoFromComponents(Types.VideoComponents(images=clip, audio=audio, frame_rate=Fraction(fps)), bit_depth=8, color_space="sRGB")
                video.save_to(os.path.join(folder, file), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264, metadata=None if args.disable_metadata or not prompt else {"prompt": prompt})
            except Exception as error:
                problems.append(error)

        thread = threading.Thread(target=encode, name="video file")
        thread.start()
        try:
            self.decode(latent, vae, clip.have)
            if sound:
                with pool_kept():
                    sound.decode()
        except BaseException:
            clip.fail()
            if sound:
                sound.values.cancel()  # does nothing where the sound was decoded, or failed itself
            raise
        finally:
            thread.join()
        if problems:
            raise problems[0]
        return {"ui": {"images": [{"filename": file, "subfolder": subfolder, "type": "output"}], "animated": (True,)}}

    @staticmethod
    def decode(latent, vae, have):
        """have(pictures, n) is called whenever the first n pictures of the clip have become final."""
        if decoder.pictures(latent, vae, have) is not None:
            return
        if decoder.is_ltx(vae):  # too large for the free memory in one piece: the engine's tiles
            whole = nodes.VAEDecodeTiled().decode(vae, {"samples": latent}, 512, 64, 64, 16)[0]
        else:
            pictures, there = None, 0

            def take(part, first, count):  # the GPU has them in 8 bits at once; on the processor that takes as long as the encoder's own work on the clip's last pictures
                nonlocal pictures, there
                if pictures is None:
                    pictures = touched(torch.empty(count, *part.shape[2:], 3, dtype=torch.uint8))
                there = first + part.shape[1]
                pictures[first:there].copy_((part * 255).clamp_(0, 255).byte().permute(1, 2, 3, 0).contiguous())
                have(pictures, there)

            vae.first_stage_model.finished_frames = take
            try:
                whole = vae.decode(latent)
            finally:
                del vae.first_stage_model.finished_frames
            if there and there == len(pictures):
                return
        whole = whole.reshape(-1, *whole.shape[-3:])
        have(whole, whole.shape[0])
