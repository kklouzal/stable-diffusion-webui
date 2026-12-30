# Image to video

A service beside the webui turns one picture and a prompt into a short video with sound. It runs in the webui's container
as processes of its own: a crash or a restart of one never stops the other. The controller's **img2vid** tab is its only
client.

## Parts

| File | Purpose |
| --- | --- |
| `video/models.py` | What each model can do, checks of a request, and the engine graph made of it |
| `video/service.py` | The queue and JSON API on 127.0.0.1:7861; starts and stops the engine |
| `video/speed/` | The engine's one custom node: GPU kernels and other replacements for its slow parts, see [Speed](#speed) |
| `video/requirements.txt`, `check-packages.py` | The packages only the engine needs. They live in `/opt/video/packages`, which the webui never sees; the check fails the build when they do not fit the rest of the image |
| `docker/launch-video.sh` | Started by the entrypoint; runs the service and starts it again when it ends |

The engine is ComfyUI at the commit pinned in the `Dockerfile`, used without its web page. It runs only while videos are
made: it starts when someone opens the tab, and stops ten minutes after the last video (`VIDEO_IDLE_SECONDS`), which returns
all of its memory. The service alone needs about 30 MB. When the machine runs out of memory the system ends the engine
first, not the webui.

## Run

`gb10/build.sh` and `gb10/run.sh` build and start it together with the webui; their settings are listed in
[launch/README.md](launch/README.md). `VIDEO_SERVICE=0` in a container's environment leaves it out.

Videos go to `Outputs/img2vid-videos/<day>/` as H.264 MP4 with AAC sound, each with a `.json` of the settings that made it.

## Models

Files are read from `/models/local/stable-diffusion/Video`. A model whose files are missing is listed as not downloaded.

| Model | Source | Files (GiB) |
| --- | --- | --- |
| MiniMax-H3 | `Comfy-Org/MiniMax-H3` at `7361244d` | transformer int8 19.5, text model nvfp4 14.6, video VAE 2.6, audio VAE 0.6, two Turbo adapters 1.8 each |
| LTX-2.5 distilled | `Lightricks/LTX-2.5` at `69ecadd4` (terms must be accepted on Hugging Face) | transformer int8 20.0, text model int8 14.3, video VAE 1.4, audio VAE 0.3, 2x upscaler 0.9 |

The file names are the constants at the top of `video/models.py`, below `diffusion_models`, `text_encoders`, `vae`,
`loras` and `latent_upscale_models`.

MiniMax-H3's licence leaves out the US, EU, UK and South Korea unless MiniMax gives permission, and asks for a paid
licence for commercial use.

## Measured on this GB10

2026-12-29, 5-second clips from the same two photos, with the webui loaded and idle. "Cold" includes starting the engine and
loading the model.

| Model and setting | 1024×1024 | 1344×800 (LTX 1344×832) | 1280×1280 |
| --- | --- | --- | --- |
| MiniMax-H3 Fast (8 steps) | 8 min 5 s cold | 6 min 14 s | not run |
| MiniMax-H3 Fast with Speed-up | 4 min 7 s cold | not run | not run |
| MiniMax-H3 Fastest (4 steps) | 3 min 32 s | not run | 6 min 47 s |
| LTX-2.5 | 2 min 0 s cold | 1 min 57 s | 2 min 40 s |

- **Pictures.** H3 kept reflections and small details right and moved more of the scene (clouds, light). LTX followed the
  prompt as well, is softer close up, and lost the reflection in a window.
- **Speed-up** is the engine's sparse attention (`BlockSparseAttention`, `sol-attn`, tau 1.3). The first fifth of the schedule,
  the sound and the start picture stay exact. The clip was as sharp as the exact one, but not identical, so it is off by default.
  The engine's int8 attention is not used: it does not support this H3 file.
- **Long clips.** One 10-second H3 clip at 1312×800 in 4 steps turned the whole scene on its side, with Speed-up (6 min 15 s) and
  without it (9 min 23 s) alike. The same prompt and seed at 800×480 stayed level. Other seeds and 8 steps were not tried at that size.
- **Sound** follows the prompt: "quiet room" gave -55 dB, a storm -10 dB.
- **Memory.** With room to spare the engine keeps the text model loaded and takes about 40 GB. It leaves 20 GB to other programs
  (`VIDEO_KEEP_FREE_GB`; with its own default of 8 GB the idle webui was pushed into swap). With 24 to 27 GB left
  for the engine, H3 was no slower and LTX about a fifth slower. Below 44 GB free the service leaves less than that, and below
  32 GB it refuses the video with a message.

## API

`GET /video/v1/models`, `GET /video/v1/jobs`, `POST /video/v1/jobs`, `POST /video/v1/jobs/{id}/cancel`,
`POST /video/v1/unload`. The fields are those of `VideoRequest` in
`video/models.py`; `GET /video/v1/models` gives each model's limits. Errors are `{"error": "text for the user"}`.
