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
free port of 127.0.0.1, which with host networking other programs on the GB10 can reach too. The webui runs it as a child
process for two reasons: it needs newer versions of some packages than the webui, and its end returns all of its memory. It starts when someone opens the tab, and stops ten minutes after the last video.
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

## Speed

`modules/video/speed` replaces the slow parts of the engine's model code. A replacement is only in when its result is the same bit
for bit, or when it differs from exact maths (fp32, no int8 rounding) by no more than the engine's own version does. The number
of steps, the resolution and the models are untouched. `SPEED_OFF=attention,ltx` in the engine's environment leaves parts out,
for comparisons.

| Part | What it does |
| --- | --- |
| `ltx.py`, `h3.py`, `weights.py`, `norms.py` | The transformer blocks in fused passes: norm, modulation, rotation and int8 rounding in one, and a matrix product that adds its gated result to the stream itself |
| `attention.py` | Dense attention for the head size of both models |
| `decoder.py`, `early.py` | LTX's video decoder over the whole clip instead of overlapping tiles: nothing is decoded twice and there are no seams |
| `h3_decoder.py`, `sound.py` | H3's video decoder with exact instead of int8 attention, and the activation of both sound decoders |
| `memory.py`, `reader.py` | Model files go from disk to the GPU at the disk's full speed; copies avoid page faults; the free memory counts the file cache |
| `writer.py` | The file is written while the clip is still being decoded |

The kernels are CUDA sources in `modules/video/speed/kernels`, built by the image's `video-kernels` stage into `kernels.so`.

When less memory is left for the engine than LTX's decoder needs in one piece, it decodes in the engine's tiles. The same seed then
gives slightly different pictures.

## Measured on this GB10

2026-12-30, through this API with a picture model not loaded and 35 GB left to other programs. 5-second clips from two photos.
"Before" is the engine without `modules/video/speed`, on the same day.

| Model and setting | Size | Time | Before |
| --- | --- | --- | --- |
| LTX-2.5, first video (engine ready) | 1024×1024 | 43 to 45 s | 135 s |
| LTX-2.5, next video with another prompt | 1024×1024 | 39 to 41 s | not run |
| LTX-2.5 | 1280×1280 | 1 min 42 s | 2 min 38 s |
| LTX-2.5 with an end picture | 1280×1280 | 3 min 25 s | not run |
| LTX-2.5, 10 seconds | 1024×1024 | 2 min 16 s | not run |
| MiniMax-H3 Fast (8 steps), first or next video | 1024×1024 | 4 min 42 s to 4 min 50 s | 6 min 18 s |
| MiniMax-H3 Fast | 1280×1280 | 9 min 56 s | not run |
| MiniMax-H3 Fastest (4 steps) with Speed-up and an end picture | 800×800 | 1 min 14 s | not run |
| MiniMax-H3 Best, 4 seconds | 640×640 | 2 min 15 s | not run |

What the clips look like was judged on 2026-12-29:

- **Pictures.** H3 kept reflections and small details right and moved more of the scene (clouds, light). LTX followed the
  prompt as well, is softer close up, and lost the reflection in a window.
- **Speed-up** is the engine's sparse attention (`BlockSparseAttention`, `sol-attn`, tau 1.3). The first fifth of the schedule,
  the sound and the start picture stay exact. The clip was as sharp as the exact one, but not identical, so it is off by default.
- **Long clips.** One 10-second H3 clip at 1312×800 in 4 steps turned the whole scene on its side, with Speed-up (6 min 15 s) and
  without it (9 min 23 s) alike. The same prompt and seed at 800×480 stayed level. Other seeds and 8 steps were not tried at that size.
- **Sound** follows the prompt: "quiet room" gave -55 dB, a storm -10 dB.
- **Memory.** The engine leaves 20 GB to other programs (`video_keep_free_gb`; with its own default of 8 GB the idle webui was
  pushed into swap). With only about 24 GB for the engine, LTX took 82 s instead of 45 s. Below 44 GB free it leaves less than the
  20 GB, and below 32 GB the video is refused with a message.
