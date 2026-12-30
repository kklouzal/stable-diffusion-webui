"""Decodes a clip and writes its file at the same time.  Encoding the video takes the processor more than a second in which the GPU has nothing left to do;
this way most of it passes while the decoder is still at work.  Encoder, settings and file are the engine's own."""
import os
import threading
from fractions import Fraction

import folder_paths
import nodes
from comfy.cli_args import args
from comfy_api.latest import InputImpl, Types

from . import decoder


class Arriving:
    """A clip's pictures [frames, height, width, 3] as the encoder sees them: whoever asks for one waits until it is there."""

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
            yield self.wait(i + 1)[i]


class SpeedVideoFile:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",), "fps": ("FLOAT",), "filename_prefix": ("STRING",)}, "optional": {"audio": ("AUDIO",)}, "hidden": {"prompt": "PROMPT"}}

    RETURN_TYPES, OUTPUT_NODE, FUNCTION, CATEGORY = (), True, "write", "gb10"

    def write(self, samples, vae, fps, filename_prefix, audio=None, prompt=None):
        latent = samples["samples"]
        latent = latent.unbind()[0] if latent.is_nested else latent
        clip, problems = Arriving(), []
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        file = f"{name}_{counter:05}_.mp4"

        def encode():
            try:
                video = InputImpl.VideoFromComponents(Types.VideoComponents(images=clip, audio=audio, frame_rate=Fraction(fps)), bit_depth=8, color_space="sRGB")
                video.save_to(os.path.join(folder, file), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264, metadata=None if args.disable_metadata or not prompt else {"prompt": prompt})
            except Exception as error:
                problems.append(error)

        thread = threading.Thread(target=encode, name="video file")
        thread.start()
        try:
            self.decode(latent, vae, clip.have)
        except BaseException:
            clip.fail()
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
            vae.first_stage_model.finished_frames = lambda clip, count: have(clip[0].movedim(0, -1), count)
            try:
                whole = vae.decode(latent)
            finally:
                del vae.first_stage_model.finished_frames
        whole = whole.reshape(-1, *whole.shape[-3:])
        have(whole, whole.shape[0])
