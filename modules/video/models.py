"""The video models: what each one accepts, and the ComfyUI graph that makes one video with it.

A graph is ComfyUI's API format: {node id: {"class_type", "inputs"}}, where an input is a value or [node id, output].
Both graphs follow the workflow templates Comfy-Org ships for the model (video_minimax_h3_i2v, video_ltx2_5_i2v and
video_ltx2_5_flf2v of workflow_templates 0.11.145). Node ids double as progress labels, see PHASES.
"""
import dataclasses
import math
from pathlib import Path

MAX_SEED = 2**32 - 1
MAX_PROMPT_CHARS = 8000
# What the user sees while a node runs; nodes without an entry keep the previous text.
PHASES = {
    "clip": "Loading the text model",
    "text": "Reading the prompt",
    "transformer": "Loading the video model",
    "sample": "Drawing the video",
    "sample2": "Adding detail",
    "save": "Making the video file",
}


class InvalidRequest(ValueError):
    """The request asks for something the model cannot do; the text is shown to the user."""


@dataclasses.dataclass(frozen=True)
class Mode:
    id: str
    label: str
    steps: int
    min_steps: int
    max_steps: int
    hint: str
    lora: str | None = None
    sparse_lora: str | None = None  # takes its place in videos with sparse attention: trained for that in every step
    easycache_limit: float | None = None  # the change EasyCache may leave to be foretold, see speed/steps.py


@dataclasses.dataclass(frozen=True)
class Model:
    id: str
    label: str
    summary: str
    prompt_tip: str
    files: tuple[str, ...]  # below the video model directory
    modes: tuple[Mode, ...]
    sizes: tuple[tuple[str, float], ...]  # label, megapixels
    default_size: int
    size_step: int
    max_megapixels: float
    seconds: tuple[float, float, float]  # shortest, longest, default
    fps: tuple[int, ...]
    negative_prompt: str | None = None  # the default text; None: the model has no negative prompt
    negative_note: str = ""
    guidance: tuple[float, float, float] | None = None  # lowest, highest, default
    image_strength: tuple[float, float, float] | None = None
    notice: str = ""
    sparse_hint: str | None = None  # None: the model has no sparse attention
    easycache_hint: str | None = None  # None: the model has too few steps to leave any out
    small_first_hint: str | None = None  # None: the model has no such choice

    def missing(self, root: Path) -> list[str]:
        return [name for name in self.files if not (root / name).is_file()]

    def frames(self, seconds: float, fps: int) -> int:
        """The clip length in frames: the model's next valid count at or above the asked duration."""
        wanted = round(seconds * fps)
        if self.id == "minimax-h3":
            return 17 * max(0, math.ceil((wanted - 5) / 17)) + 5
        return 8 * math.ceil(wanted / 8) + 1

    def describe(self, root: Path) -> dict:
        missing = self.missing(root)
        return {
            "id": self.id, "label": self.label, "summary": self.summary, "prompt_tip": self.prompt_tip,
            "available": not missing, "missing": missing, "notice": self.notice,
            "modes": [dataclasses.asdict(mode) for mode in self.modes],
            "sizes": [{"label": label, "megapixels": megapixels} for label, megapixels in self.sizes],
            "default_size": self.default_size, "size_step": self.size_step, "max_megapixels": self.max_megapixels,
            "seconds": dict(zip(("min", "max", "default"), self.seconds)), "fps": list(self.fps),
            "negative_prompt": self.negative_prompt, "negative_note": self.negative_note,
            "guidance": self.guidance and dict(zip(("min", "max", "default"), self.guidance)),
            "image_strength": self.image_strength and dict(zip(("min", "max", "default"), self.image_strength)),
            "sparse_hint": self.sparse_hint, "easycache_hint": self.easycache_hint, "small_first_hint": self.small_first_hint,
        }


H3_MODEL = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
H3_TEXT = "qwen3vl_32b_minimax_h3_uncensored_nvfp4_awq.safetensors"  # made by gb10/h3-text-encoder.py
H3_VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
H3_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
H3_TURBO_4 = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
H3_TURBO_4_SPARSE = "minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_comfyui_bf16.safetensors"
H3_TURBO_8 = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
H3_UPSCALER = "minimax_h3_latent_upscaler_3d_v1_bf16.safetensors"
LTX_MODEL = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
LTX_TEXT = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
LTX_VIDEO_VAE = "ltx-2.5-video-vae-bf16.safetensors"
LTX_AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
LTX_UPSCALER = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"

MODELS = {model.id: model for model in (
    Model(
        id="minimax-h3",
        label="MiniMax-H3 · best quality",
        summary="Keeps your picture most faithfully and follows the prompt closely. Slower.",
        prompt_tip="Say what moves, how the camera moves and how it ends. Name what you want to see: it has no negative "
                   "prompt, and naming unwanted things tends to add them.",
        files=(f"diffusion_models/{H3_MODEL}", f"text_encoders/{H3_TEXT}", f"vae/{H3_VIDEO_VAE}", f"vae/{H3_AUDIO_VAE}",
               f"loras/{H3_TURBO_4}", f"loras/{H3_TURBO_4_SPARSE}", f"loras/{H3_TURBO_8}",
               f"latent_upscale_models/{H3_UPSCALER}"),
        modes=(
            Mode("fast", "Fast", 8, 6, 12, "Good motion, slightly softer skin, hair and fabric", H3_TURBO_8, easycache_limit=0.2),
            Mode("fastest", "Fastest", 4, 4, 8, "For trying out a prompt; sound is weakest", H3_TURBO_4, H3_TURBO_4_SPARSE, 0.2),
            Mode("best", "Best", 20, 12, 50, "Full detail and the best sound; about 2.5 times the time of Fast", easycache_limit=0.15),
        ),
        sizes=(("Draft", 0.4), ("Medium", 0.65), ("Full", 1.05)),
        default_size=2,
        size_step=32,
        max_megapixels=1.7,
        seconds=(4, 15, 5),
        fps=(24,),
        sparse_hint="Looks closely at only a part of the video in most steps, in Fastest in all of them. Saves about an eighth of the time at 800×800 and a quarter at 1024×1024. Small details can come out differently",
        easycache_hint="Leaves out the steps that would hardly change the video, chosen anew at every step. Saves an eighth to a quarter of the time in Fast and about a third in Best",
        small_first_hint="Makes the video small first, then enlarges it and finishes it at full size. Saves about 30 % of the time in Fast and Best and about 10 % in Fastest, from 1 million pixels on; smaller videos are made as usual. The same seed gives another video, often with a little less movement",
        notice="Its licence leaves out the US, EU, UK and South Korea unless MiniMax gives permission.",
    ),
    Model(
        id="ltx-2.5",
        label="LTX-2.5 · fastest",
        summary="Several times faster, with natural voices. Faces and objects can drift from your picture.",
        prompt_tip="Write one flowing paragraph: the action first, then details and sounds. Leave out words like camera, "
                   "viewer or lens if the picture should stay still.",
        files=(f"diffusion_models/{LTX_MODEL}", f"text_encoders/{LTX_TEXT}", f"vae/{LTX_VIDEO_VAE}", f"vae/{LTX_AUDIO_VAE}",
               f"latent_upscale_models/{LTX_UPSCALER}"),
        modes=(Mode("standard", "Standard", 11, 11, 11, "8 steps at half size, then 3 at full size; with an end picture 8 at full size"),),
        sizes=(("Draft", 0.4), ("Medium", 0.65), ("Full", 1.05), ("Large", 1.64)),
        default_size=2,
        size_step=64,
        max_megapixels=2.1,
        seconds=(2, 20, 5),
        fps=(24, 25, 30, 48),
        negative_prompt="blurry, low quality, distorted face, deformed hands, extra limbs, text, watermark, logo, flickering",
        negative_note="The negative prompt counts only when Prompt strength is above 1, which doubles the time",
        guidance=(1, 4, 1),
        image_strength=(0.3, 1, 0.7),
    ),
)}


@dataclasses.dataclass(frozen=True)
class VideoRequest:
    model: Model
    mode: Mode
    prompt: str
    sound: str
    negative_prompt: str
    width: int
    height: int
    seconds: float
    fps: int
    steps: int
    seed: int
    guidance: float
    image_strength: float
    keep_sound: bool
    sparse: bool
    easycache: bool
    small_first: bool
    frames: int

    @classmethod
    def parse(cls, body: dict, *, random_seed: int) -> "VideoRequest":
        model = MODELS.get(body["model"]) if isinstance(body.get("model"), str) else None
        if model is None:
            raise InvalidRequest("Choose a video model")
        mode_id = body.get("mode") or model.modes[0].id
        mode = next((mode for mode in model.modes if mode.id == mode_id), None)
        if mode is None:
            raise InvalidRequest(f"{model.label} has no mode called {mode_id}")

        def number(key: str, label: str, low: float, high: float, default: float, integer: bool = False):
            value = body.get(key)
            if value is None or value == "":
                return default
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
                raise InvalidRequest(f"{label} must be a number")
            if not low <= value <= high:
                raise InvalidRequest(f"{label} must be between {low:g} and {high:g}")
            if integer and value != int(value):
                raise InvalidRequest(f"{label} must be a whole number")
            return int(value) if integer else float(value)

        def text(key: str, label: str) -> str:
            value = body.get(key) or ""
            if not isinstance(value, str) or len(value) > MAX_PROMPT_CHARS:
                raise InvalidRequest(f"{label} must be text of at most {MAX_PROMPT_CHARS} characters")
            return value.strip()

        prompt = text("prompt", "The prompt")
        if not prompt:
            raise InvalidRequest("Write a prompt first: say what should happen in the video")
        width, height = (number(key, f"The video {key}", 256, 4096, 0, integer=True) for key in ("width", "height"))
        if not width or not height or width % model.size_step or height % model.size_step:
            raise InvalidRequest(f"The video size must be in steps of {model.size_step} pixels")
        if width * height > model.max_megapixels * 1_000_000:
            raise InvalidRequest(f"{width}×{height} is too large for {model.label}: the most is {model.max_megapixels:g} million pixels")
        fps = number("fps", "Frames per second", 1, 120, model.fps[0], integer=True)
        if fps not in model.fps:
            raise InvalidRequest(f"{model.label} makes videos at {', '.join(map(str, model.fps))} frames per second")
        seconds = number("seconds", "The length", *model.seconds)
        seed = number("seed", "The seed", -1, MAX_SEED, -1, integer=True)
        return cls(
            model=model, mode=mode, prompt=prompt, sound=text("sound", "The sound description"),
            negative_prompt=text("negative_prompt", "The negative prompt") if model.negative_prompt is not None else "",
            width=width, height=height, seconds=seconds, fps=fps,
            steps=number("steps", "Steps", mode.min_steps, mode.max_steps, mode.steps, integer=True),
            seed=random_seed if seed == -1 else seed,
            guidance=number("guidance", "Prompt strength", *model.guidance) if model.guidance else 1.0,
            image_strength=number("image_strength", "Picture strength", *model.image_strength) if model.image_strength else 1.0,
            keep_sound=body.get("keep_sound", True) is not False,
            sparse=model.sparse_hint is not None and body.get("sparse") is True,
            easycache=model.easycache_hint is not None and body.get("easycache") is True,
            small_first=model.small_first_hint is not None and body.get("small_first") is True and width * height >= H3_SMALL_FIRST_FROM,
            frames=model.frames(seconds, fps),
        )

    def settings(self) -> dict:
        """What was asked for, as the request that repeats it, plus the clip's real length."""
        return {
            "model": self.model.id, "mode": self.mode.id, "prompt": self.prompt, "sound": self.sound,
            "negative_prompt": self.negative_prompt, "width": self.width, "height": self.height, "seconds": self.seconds,
            "fps": self.fps, "steps": self.steps, "seed": self.seed, "guidance": self.guidance,
            "image_strength": self.image_strength, "keep_sound": self.keep_sound, "sparse": self.sparse,
            "easycache": self.easycache, "small_first": self.small_first, "frames": self.frames,
        }


def h3_prompt(request: VideoRequest, has_end_image: bool) -> str:
    """The prompt in MiniMax-H3's own layout (its prompt guide, base-en). A prompt already in that layout is kept."""
    if "integrated_multimodal_description:" in request.prompt:
        return request.prompt
    if has_end_image:
        opening = ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark "
                   f"of the target video; Picture 2 (from Shot 1) aligns with the {request.frames / request.fps:.2f}-second mark of the target video.")
    else:
        opening = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    body = request.prompt if "[Shot 1]" in request.prompt else f"[Shot 1] {request.prompt}"
    sound = request.sound or "Natural ambient sound that fits the scene."
    return f"{opening}\n\nintegrated_multimodal_description: {body}\n\noverall_soundscape: {sound}\n\nnon_diegetic_music: N/A"


def ltx_prompt(request: VideoRequest) -> str:
    return f"{request.prompt}\n\nSound: {request.sound}" if request.sound else request.prompt


def _node(class_type: str, **inputs) -> dict:
    return {"class_type": class_type, "inputs": inputs}


def _output(request: VideoRequest, video: list, sound: list, prefix: str) -> dict:
    save = _node("SpeedVideoFile", samples=video, vae=["video_vae", 0], fps=float(request.fps), filename_prefix=prefix)
    if request.keep_sound:
        save["inputs"] |= {"sound": sound, "sound_vae": ["audio_vae", 0]}
    return {"save": save}


H3_SMALL_FIRST_FROM = 1_000_000  # pixels.  Below about 640 x 640 the model loses the start picture, and at 800 x 800 enlarging the clip takes as long as a small step saves
H3_SPARSE_START = 0.2  # the first fifth of the schedule, which settles the composition, is exact with an adapter that knows nothing of sparse attention
H3_SMALL = 0.625  # of each side
H3_FULL_STEPS, H3_FULL_STEPS_TRAINED = 1 / 2, 2 / 3  # of the steps, the last ones, are made at full size. The clip must grow while the noise is still at 0.92 or more, or details stay coarse; with the
# schedule of the adapter that was trained for sparse attention it is down to that earlier
H3_FULL_STEPS_LEAST = 3  # with two, much of the start picture's fine detail is lost


def h3_graph(request: VideoRequest, start_image: str, end_image: str | None, prefix: str) -> dict:
    graph = {
        "transformer": _node("UNETLoader", unet_name=H3_MODEL, weight_dtype="default"),
        "clip": _node("CLIPLoader", clip_name=H3_TEXT, type="minimax", device="default"),
        "video_vae": _node("VAELoader", vae_name=H3_VIDEO_VAE),
        "start_image": _node("LoadImage", image=start_image),
    }
    pictures = {"first_frame": ["start_image", 0]}
    if end_image:
        graph["end_image"] = _node("LoadImage", image=end_image)
        pictures["last_frame"] = ["end_image", 0]

    model = ["transformer", 0]
    trained = request.sparse and request.mode.sparse_lora  # then all steps are sparse, on the schedule and with the solver of the training
    if request.mode.lora:
        graph["turbo"] = _node("LoraLoaderModelOnly", model=model, lora_name=trained or request.mode.lora, strength_model=1.0)
        model = ["turbo", 0]
    if trained:
        graph["shift"] = _node("MiniMaxH3SigmaShift", model=model, shift_video=6.0, shift_audio=3.0)
        model = ["shift", 0]
    if request.sparse:
        graph["sparse"] = _node("SpeedSparse", model=model, start=0.0 if trained else H3_SPARSE_START)
        model = ["sparse", 0]
    if request.easycache:
        graph["easycache"] = _node("SpeedSteps", model=model, limit=request.mode.easycache_limit)
        model = ["easycache", 0]

    def stage(name: str, noise: list, conditioning: list, sampler: list, sigmas: list, latent: list) -> dict:
        return {
            f"{name}_guider": _node("BasicGuider", model=model, conditioning=conditioning),
            name: _node("SamplerCustomAdvanced", noise=noise, guider=[f"{name}_guider", 0], sampler=sampler, sigmas=sigmas, latent_image=latent),
        }

    size = {"width": request.width, "height": request.height}
    first = {name: round(side * H3_SMALL / 32) * 32 for name, side in size.items()} if request.small_first else size
    graph |= {
        "text": _node("MiniMaxH3ImageToVideo", clip=["clip", 0], vae=["video_vae", 0], prompt=h3_prompt(request, bool(end_image)), **first, length=request.frames, **pictures),
        "sigmas": _node("BasicScheduler", model=model, scheduler="simple", steps=request.steps, denoise=1.0),
        "sampler": _node("KSamplerSelect", sampler_name="euler" if trained else "res_multistep"),
        "noise": _node("RandomNoise", noise_seed=request.seed),
    }
    if request.small_first:  # one run of the sampler, but the clip grows before its last steps (speed/grow.py)
        full_steps = max(H3_FULL_STEPS_LEAST, math.ceil((H3_FULL_STEPS_TRAINED if trained else H3_FULL_STEPS) * request.steps))
        graph |= {
            "parts": _node("SplitSigmas", sigmas=["sigmas", 0], step=request.steps - full_steps),
            "small_noise": _node("SpeedSmallNoise", noise_seed=request.seed, **size),
            **stage("sample", ["small_noise", 0], ["text", 0], ["sampler", 0], ["parts", 0], ["text", 1]),
            "upscaler": _node("LatentUpscaleModelLoader", model_name=H3_UPSCALER),
            "upscaled": _node("MiniMaxH3LatentUpscaleWithModel", model=["upscaler", 0], samples=["sample", 1], **size),
            "pictures": _node("SpeedPictures", conditioning=["text", 0], vae=["video_vae", 0], **size, **pictures),
            "grown": _node("SpeedGrow", model=model, noisy=["sample", 0], clean=["sample", 1], enlarged=["upscaled", 0], sigmas=["parts", 0], noise_seed=request.seed),
            **stage("sample2", ["noise", 0], ["pictures", 0], ["sampler", 0] if trained else ["grown", 1], ["parts", 1], ["grown", 0]),  # Euler has no memory to take along
        }
        video = ["sample2", 0]
    else:
        graph |= stage("sample", ["noise", 0], ["text", 0], ["sampler", 0], ["sigmas", 0], ["text", 1])
        video = ["sample", 0]
    if request.keep_sound:
        graph["audio_vae"] = _node("VAELoader", vae_name=H3_AUDIO_VAE)
    return graph | _output(request, video, video, prefix)


LTX_STAGE_1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
LTX_STAGE_2 = "0.85, 0.7250, 0.4219, 0.0"


def ltx_graph(request: VideoRequest, start_image: str, end_image: str | None, prefix: str) -> dict:
    """One picture: half size, then a 2x latent upscale refined at full size. With an end picture both are guides in a
    single full-size pass, as in the template: the upscale pass takes no guides."""
    def stage(name: str, latent: list, sigmas: str, seed: int, positive: list, negative: list) -> dict:
        return {
            f"{name}_noise": _node("RandomNoise", noise_seed=seed),
            f"{name}_sigmas": _node("ManualSigmas", sigmas=sigmas),
            f"{name}_guider": _node("LTXVDualCFGGuider", model=["transformer", 0], positive=positive, negative=negative,
                                    video_cfg=request.guidance, audio_cfg=request.guidance),
            f"{name}_latent": _node("LTXVConcatAVLatent", video_latent=latent[0], audio_latent=latent[1]),
            name: _node("SamplerCustomAdvanced", noise=[f"{name}_noise", 0], guider=[f"{name}_guider", 0], sampler=["sampler", 0],
                        sigmas=[f"{name}_sigmas", 0], latent_image=[f"{name}_latent", 0]),
            f"{name}_parts": _node("LTXVSeparateAVLatent", av_latent=[name, 0]),
        }

    scale = 1 if end_image else 2
    graph = {
        "transformer": _node("UNETLoader", unet_name=LTX_MODEL, weight_dtype="default"),
        "clip": _node("CLIPLoader", clip_name=LTX_TEXT, type="ltxv", device="default"),
        "video_vae": _node("VAELoader", vae_name=LTX_VIDEO_VAE),
        "audio_vae": _node("VAELoader", vae_name=LTX_AUDIO_VAE),
        "text": _node("CLIPTextEncode", clip=["clip", 0], text=ltx_prompt(request)),
        "conditioning": _node("LTXVConditioning", positive=["text", 0], negative=["negative_text" if request.guidance > 1 else "text", 0], frame_rate=float(request.fps)),
        "start_image": _node("LoadImage", image=start_image),
        "start": _node("LTXVPreprocess", image=["start_image", 0], img_compression=18),
        "empty_video": _node("EmptyLTXVLatentVideo", width=request.width // scale, height=request.height // scale,
                             length=request.frames, batch_size=1),
        "empty_audio": _node("LTXVEmptyLatentAudio", audio_vae=["audio_vae", 0], frames_number=request.frames,
                             frame_rate=float(request.fps), batch_size=1),
    }
    if request.guidance > 1:  # at 1 the model never looks at what to avoid
        graph["negative_text"] = _node("CLIPTextEncode", clip=["clip", 0], text=request.negative_prompt)
    if end_image:
        graph |= {
            "sampler": _node("SamplerEulerAncestral", eta=0.0, s_noise=1.0),
            "end_image": _node("LoadImage", image=end_image),
            "end": _node("LTXVPreprocess", image=["end_image", 0], img_compression=18),
            "start_guide": _node("LTXVAddGuide", positive=["conditioning", 0], negative=["conditioning", 1], vae=["video_vae", 0],
                                 latent=["empty_video", 0], image=["start", 0], frame_idx=0, strength=request.image_strength),
            "end_guide": _node("LTXVAddGuide", positive=["start_guide", 0], negative=["start_guide", 1], vae=["video_vae", 0],
                               latent=["start_guide", 2], image=["end", 0], frame_idx=-1, strength=request.image_strength),
        }
        graph |= stage("sample", [["end_guide", 2], ["empty_audio", 0]], LTX_STAGE_1, request.seed, ["end_guide", 0], ["end_guide", 1])
        graph["cropped"] = _node("LTXVCropGuides", positive=["end_guide", 0], negative=["end_guide", 1], latent=["sample_parts", 0])
        video, audio = ["cropped", 2], ["sample_parts", 1]
    else:
        text = ["conditioning", 0], ["conditioning", 1]
        graph |= {
            "sampler": _node("KSamplerSelect", sampler_name="euler_ancestral"),
            "start_small": _node("LTXVImgToVideoInplace", vae=["video_vae", 0], image=["start", 0], latent=["empty_video", 0],
                                 strength=request.image_strength, bypass=False),
        }
        graph |= stage("sample", [["start_small", 0], ["empty_audio", 0]], LTX_STAGE_1, request.seed, *text)
        graph |= {
            "upscaler": _node("LatentUpscaleModelLoader", model_name=LTX_UPSCALER),
            "upscaled": _node("LTXVLatentUpsampler", samples=["sample_parts", 0], upscale_model=["upscaler", 0], vae=["video_vae", 0]),
            "start_full": _node("LTXVImgToVideoInplace", vae=["video_vae", 0], image=["start", 0], latent=["upscaled", 0],
                                strength=1.0, bypass=False),
        }
        graph |= stage("sample2", [["start_full", 0], ["sample_parts", 1]], LTX_STAGE_2, request.seed, *text)
        video, audio = ["sample2_parts", 0], ["sample2_parts", 1]
    return graph | _output(request, video, audio, prefix)


GRAPHS = {"minimax-h3": h3_graph, "ltx-2.5": ltx_graph}


LOADERS = {"UNETLoader", "CLIPLoader", "VAELoader", "LatentUpscaleModelLoader", "LoraLoaderModelOnly"}


def preparing_graph(model: Model) -> dict:
    """The part of the model's usual graph that needs nothing from the user: the engine sets the models up and keeps them for the first video."""
    request = VideoRequest.parse({"model": model.id, "prompt": "-", "width": 512, "height": 512}, random_seed=0)
    loaders = {name: node for name, node in build_graph(request, "-", None, "-").items() if node["class_type"] in LOADERS}
    return loaders | {"ready": _node("SpeedReady", **{name: [name, 0] for name in loaders})}


def build_graph(request: VideoRequest, start_image: str, end_image: str | None, prefix: str) -> dict:
    return GRAPHS[request.model.id](request, start_image, end_image, prefix)
