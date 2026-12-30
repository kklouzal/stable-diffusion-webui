# Image to video

The webui turns one picture and a prompt into a short video with sound, through the same API as its pictures. Videos and
pictures share one queue for the GPU. The controller's **img2vid** tab uses it.

## API

| Route | Purpose |
| --- | --- |
| `GET /sdapi/v1/video/models` | The models, with their limits and settings. Also has the engine started, because a video is probably wanted soon |
| `POST /sdapi/v1/video/jobs` | Queues a video: the fields of `VideoRequest` in `modules/video/models.py`, `start_image` and optionally `end_image` as base64 |
| `GET /sdapi/v1/video/jobs` | The jobs since the start (the newest 50) with their progress, and the engine's state |
| `POST /sdapi/v1/video/jobs/{id}/cancel` | Cancels a waiting or running job |
| `GET /sdapi/v1/video/jobs/{id}/file` | The finished video |
| `POST /sdapi/v1/video/unload` | Stops the engine now, which returns its memory |

A refused request gives 400, 404 or 409 with the reason for the user in `detail`.

**One GPU, one turn.** A picture (also upscaling and training) and a video never run at the same time; each gets its turn in
the order it came (`gpu_turn` in `modules/call_queue.py`). While a picture waits, `/sdapi/v1/progress` has "Waiting for a video
to finish" as its `textinfo`. Settings can be changed during a video, but not while a picture waits for it: like a running
picture, a waiting one holds up settings changes and whatever else takes `queue_lock`. An interrupt ends a waiting picture only
when its turn comes.

Videos go to `outputs/img2vid-videos/<day>/` as H.264 MP4 with AAC sound, each with a `.json` of the settings that made it.

Settings, under "Video" and "Paths for saving": `video_engine_idle_minutes` (10), `video_keep_free_gb` (20) and
`outdir_img2vid_videos`.

## Parts

| File | Purpose |
| --- | --- |
| `modules/video/models.py` | What each model can do, checks of a request, and the engine graph made of it |
| `modules/video/service.py` | The routes and the queue |
| `modules/video/engine.py` | Starts, feeds and stops the engine |
| `modules/video/speed/` | The engine's one custom node: GPU kernels and other replacements for its slow parts, see [Speed](#speed) |
| `docker/requirements-video-engine.txt`, `check-video-packages.py` | The packages that only the engine needs, and the build's check that they fit the rest of the image |

The engine is ComfyUI at the commit pinned in the `Dockerfile` (`repositories/ComfyUI`), without its web page. It listens on a
free port of 127.0.0.1, which with host networking other programs on the GB10 can reach too. The webui runs it as a child process for two reasons: it needs newer versions of some packages than the
webui, and its end returns all of its memory. It starts when someone opens the tab, and stops ten minutes after the last video.
A crash of the engine fails its job, not the webui, and when the machine runs out of memory the system ends the engine first.

## Models

Files are read from `models/Video`, on the host `/models/local/stable-diffusion/Video`. A model whose files are missing is listed as not downloaded.

| Model | Source | Files (GiB) |
| --- | --- | --- |
| MiniMax-H3 | `Comfy-Org/MiniMax-H3` at `7361244d` | transformer int8 19.5, text model nvfp4 14.6, video VAE 2.6, audio VAE 0.6, two Turbo adapters 1.8 each |
| LTX-2.5 distilled | `Lightricks/LTX-2.5` at `69ecadd4` (terms must be accepted on Hugging Face) | transformer int8 20.0, text model int8 14.3, video VAE 1.4, audio VAE 0.3, 2x upscaler 0.9 |

The file names are the constants at the top of `modules/video/models.py`, below `diffusion_models`, `text_encoders`, `vae`,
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
  (`video_keep_free_gb`; with its own default of 8 GB the idle webui was pushed into swap). With 24 to 27 GB left
  for the engine, H3 was no slower and LTX about a fifth slower. Below 44 GB free it leaves less than that, and below
  32 GB the video is refused with a message.
