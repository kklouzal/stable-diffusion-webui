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
| MiniMax-H3 | `Comfy-Org/MiniMax-H3` at `7361244d`; the [adapter for Speed-up](#speed-up) `lightx2v/Minimax-h3-Turbo-SLA` at `b4cd4113` (Apache-2.0) | transformer int8 19.5, [text model](#minimax-h3s-text-model) nvfp4 15.1, video VAE 2.6, audio VAE 0.6, three Turbo adapters 1.8 each, latent upscaler 0.6 |
| LTX-2.5 distilled | `Lightricks/LTX-2.5` at `69ecadd4` (terms must be accepted on Hugging Face) | transformer int8 20.0, text model int8 14.3, video VAE 1.4, audio VAE 0.3, 2x upscaler 0.9 |

The file names are the constants at the top of `modules/video/models.py`, below `diffusion_models`, `text_encoders`, `vae`,
`loras` and `latent_upscale_models`.

### MiniMax-H3's text model

MiniMax-H3 reads the prompt and the pictures with the first 50 layers of an unmodified Qwen3-VL-32B-Instruct. Here they are
those of an uncensored one, `llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic` at `c44b949b` (Apache-2.0), which is also
what the GGUF files of `webmp3/Sakura-MiniMax-H3-Uncensored-GGUF` hold; the engine cannot read those. The two models differ in nine
of 1,058 tensors, the attention outputs of layers 31 to 39. `gb10/h3-text-encoder.py` fetches these nine and puts them, not
quantized, into Comfy-Org's file `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, which is not needed afterwards:

```bash
gb10/h3-text-encoder.py qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors qwen3vl_32b_minimax_h3_uncensored_nvfp4_awq.safetensors
```

Compared on 2026-12-31 with Comfy-Org's file, eight pairs of clips (640×640, 4 s, Fast, two pictures, four prompts, two seeds):

- The clips are other takes of the same scene, closer to each other than two seeds are (likeness 0.62 to 0.98 against 0.46 to 0.58).
  Sharpness, movement, sound, faithfulness to the start picture and time are the same within what a seed changes.
- What the video model gets to read does change: by 5 to 8 % for the words and 9 to 13 % for the picture (median per token), where the
  quantization changes 1 %. Single tokens change a lot, one of the boat picture to 52 times its size. No clip showed it. If a
  picture ever comes out strangely, compare with Comfy-Org's file first.
- That the first file refused or toned down anything was not seen, here or by the makers of the GGUF files: what a clip can show
  is up to the video model. Clips of people were not compared.

MiniMax-H3's licence leaves out the US, EU, UK and South Korea unless MiniMax gives permission, and asks for a paid
licence for commercial use.

## Speed

`modules/video/speed` replaces the slow parts of the engine's model code. A replacement is only in when its result is the same bit
for bit, or when it differs from exact maths (fp32, no int8 rounding) by no more than the engine's own version does; the one exception is
[H3's decoder](#minimax-h3s-decoder), which differs a little more. The number
of steps, the resolution and the models are untouched, unless one of the three switches of MiniMax-H3 is on: [Speed-up](#speed-up),
[EasyCache](#easycache) or [Small first](#small-first). `SPEED_OFF=attention,ltx` in the engine's environment leaves parts out, for comparisons.

| Part | What it does |
| --- | --- |
| `ltx.py`, `h3.py`, `weights.py`, `norms.py` | The transformer blocks in fused passes: norm, modulation, rotation and int8 rounding in one, and a matrix product that adds its gated result to the stream itself |
| `attention.py` | Dense attention for the head size of both models |
| `kernels/att8.cu`, `packed.h` | H3's attention from 4,096 tokens on, in int8: the product before it writes queries, keys and values the way it reads them |
| `sparse.py`, `kernels/plan.cu` | [Speed-up](#speed-up), only when a request asks for it |
| `decoder.py`, `early.py` | LTX's video decoder over the whole clip instead of overlapping tiles: nothing is decoded twice and there are no seams |
| `h3_decoder.py` | [H3's video decoder](#minimax-h3s-decoder) with exact instead of int8 attention, and most of its overlapping tiles computed once |
| `sound.py` | The activation of both sound decoders |
| `text.py`, `kernels/text.cu` | H3's text model multiplies with its NVFP4 weights as they are stored, instead of unpacking them to fp32 first |
| `memory.py`, `reader.py` | Model files go from disk to the GPU at the disk's full speed; copies avoid page faults; the free memory counts the file cache |
| `writer.py` | The file is written while the clip is still being decoded, from pictures that leave the GPU with 8 bits |
| `steps.py` | [EasyCache](#easycache), only when a request asks for it |

The kernels are CUDA sources in `modules/video/speed/kernels`, built by the image's `video-kernels` stage into `kernels.so`.

When less memory is left for the engine than LTX's decoder needs in one piece, it decodes in the engine's tiles. The same seed then
gives slightly different pictures.

**Int8 attention.** The GB10's GPU multiplies int8 at twice the rate of bf16 and with less energy per number, and energy is what
limits these kernels: they all run at the chip's 100 W. Queries and keys are first turned by a Hadamard matrix, which leaves
their products as they are and spreads the few large values that would spoil the rounding of the others; each query has a scale of
its own, and so do 64 keys and 64 values of a head. One step at 800×800 differed from exact maths by 0.166, against 0.152 with the bf16
attention before and 0.176 with the engine's own code.

### MiniMax-H3's decoder

The engine cuts a clip into groups of 7 latents, of which two belong to the group before, and each group into tiles of 256×256
pixels that overlap by 64 and more. Every tile goes through all 36 layers by itself, and the pictures are blended: 1.6 to 2 times the work.

- **One state for each token.** After six layers the overlapping parts of the tiles are blended, and from there on each token is computed
  once; only the attention still looks at one tile at a time (the idea of TileShare, arXiv 2610.32233). What a tile would add with less than
  12 % of the weight is left out.
- **Nothing twice between groups.** The first latent of a group only serves as context for the others. From layer 18 on it keeps the keys
  and values that it had in the group before.
- **How close it is.** Measured against tiles that overlap as much as possible, which take several times as long: 40 to 43 dB, the engine's
  tiles 41 to 45 dB. Sharpness, movement and the steps between groups are the same within 2 %.

| Decoding | Tiles, as before | Now |
| --- | --- | --- |
| 800×800, 5 seconds | 9.3 s | 6.3 s |
| 1376×768, 5 seconds | 16.4 s | 10.8 s |
| 1088×608, 10 seconds | 21.1 s | 13.5 s |

## Speed-up

`"sparse": true` (the **Speed-up** switch, MiniMax-H3 only, off by default) lets the attention look closely at only a part of the clip.

- **How.** The video's tokens are put in the order of a Hilbert curve for the call, so that every 64 of them are a compact lump
  of the clip. For each group of 192 tokens and each head, `kernels/plan.cu` finds the fifth of these lumps that matters most
  (`SHARE` in `sparse.py`), anew in every block and step; every other lump counts through its mean.
- **What stays exact.** The sound: its tokens look at everything, and everything looks at them. Clips below 12,288 tokens. The last
  block, whose heads look for single tokens that a mean does not show. And in Fast and Best the first fifth of the schedule, which settles the composition.
- **Fastest has an adapter of its own for it**, lightx2v's Turbo-SLA, which was trained with sparse attention in all four steps. With it all
  steps are sparse, and the schedule (shift 6 instead of 12) and the solver (Euler) are those of its training.
- **How much it changes, in Fast and Best.** One step came out as far from the exact one as with the engine's `sol-attn`, which was used until 2026-12-31, at
  800×800 (0.38, 0.22 and 0.10 against 0.42, 0.22 and 0.11 in steps 2, 4 and 6 of 6), and a third closer at 1024×1024 (0.16 against
  0.24), in 16 % and 12 % less time. A larger share is closer and slower: with 0.3 it is 0.33, 0.19 and 0.08 at 800×800, for 9 % more time.
  The clips are other takes of the same scene.

| A step of MiniMax-H3, 5 seconds | Exact | With Speed-up |
| --- | --- | --- |
| 800×800 | 11.0 s | 7.6 s |
| 1024×1024 | 23.0 s | 13.7 s |

The two adapters of Fastest with Speed-up, 4 steps, 5 seconds at 800×800, seven scenes with three seeds each, 2027-01-01. The ordinary one was
used until then, with its first step exact. All 42 clips kept to the start picture.

| | Ordinary adapter | Turbo-SLA | Difference in a pair |
| --- | --- | --- | --- |
| Time with a new prompt | 43 s | 40 s | |
| Likeness of the fine detail in the first frames to the start picture (1 is the same) | 0.44 | 0.70 | +0.26 ± 0.05 |
| Sharpness | 10.3 | 9.9 | −4 % ± 2 % |
| Movement | 3.6 | 3.9 | +8 % ± 7 % |
| Changes of brightness from frame to frame where nothing moves, of 255 | 0.23 | 0.28 | +20 % ± 10 % |
| Sound level | −33 dB | −40 dB | −7 ± 2 dB |

Without Speed-up the sound was at −43 dB in seven such clips; the ordinary adapter with Speed-up adds a low tone to quiet scenes.

Longer clips gain more:

- **672×992, 10 seconds**, seven scenes: 88 s instead of 101 s, closer to the start picture (+0.34 ± 0.08), and the colours drift less.
- **800×800, 15 seconds**, eight pairs: 135 to 141 s instead of 163 to 165 s. At this length the model easily loses the start picture. With the
  ordinary adapter four of the eight clips did, two of them turned on their side; with Turbo-SLA two did, and none was turned.

## Small first

`"small_first": true` (the **Small first** switch, MiniMax-H3 only, off by default) makes all steps at 0.625 of each side, enlarges the
result with a latent upscaler (`LBH-123-AI/Minimax_h3_latent_Upscaler`, Apache-2.0, also in Comfy-Org's repository) and makes the last
three eighths of the steps again at full size, with new noise. The prompt is read once, beside the pictures at the small size.

- **From 1 million pixels on.** The request's `small_first` comes back as `false` for smaller videos, which are made as usual. A small
  stage of 512×512 lost the start picture in one of five clips; with 640×640 all five kept to it.
- **The same seed gives another clip** than without the switch.
- **In Fastest with Speed-up** it takes the ordinary adapter. The one made for Speed-up lost the start picture in one of seven clips when its first
  step was small.
- **Letting the clip grow in the middle of one run** instead, without new noise, was tried on 2026-12-31: 72 s instead of 97 s (Fast, 6 steps, with Speed-up,
  1024×1024), but fine waves came out as a visible grid in one of seven clips.

Measured on 2026-12-31, with 8 steps in Fast and when the prompt was still read twice; both ways take about 10 seconds less now.

| MiniMax-H3, 5 seconds, the same picture, prompt and seed | Time | Without | Sharpness | Without | Movement | Without |
| --- | --- | --- | --- | --- | --- | --- |
| Fast, 1024×1024, street | 142 s | 224 s | 13.3 | 11.2 | 1.4 | 1.5 |
| Fast, 1024×1024, portrait | 139 s | 212 s | 5.5 | 5.1 | 4.9 | 6.0 |
| Fast, 1024×1024, sign | 138 s | 215 s | 4.3 | 3.6 | 9.1 | 10.1 |
| Fast, 1024×1024, boat | 143 s | 206 s | 6.3 | 7.0 | 6.6 | 10.1 |
| Fast, 1024×1024, cat | 143 s | 206 s | 5.8 | 4.1 | 5.0 | 0.8 |
| Fast, 1376×768, street | 147 s | 204 s | 6.4 | 5.3 | 9.4 | 9.8 |
| Fast, 1280×1280, portrait | 275 s | 406 s | 4.5 | 3.8 | 5.3 | 5.6 |
| Best, 1024×1024, boat | 329 s | 477 s | 7.6 | 7.1 | 4.5 | 12.0 |
| Fastest (4 steps), 1024×1024, street | 96 s | 109 s | 13.3 | 11.3 | 1.7 | 1.8 |

- **What changes.** All but one of the clips were sharper, all kept to the start picture as well as without, and lettering stayed legible.
  Eight of the nine moved less: by 2 to 18 %, the boat by a third in Fast and by two thirds in Best. The sound was between 2 dB quieter and
  6 dB louder; its highest tones were 3 to 5 dB weaker in four clips and as strong or stronger in five.
- An end picture works with it, and so do the other two switches.

## EasyCache

`"easycache": true` (the **EasyCache** switch, MiniMax-H3 only, off by default) leaves out sampling steps. Which and how many is
decided at every step of every video, in `modules/video/speed/steps.py`; there is nothing to set.

- **The rule.** At each step the model predicts the finished clip. A step is left out while the change expected since the last
  prediction made, for the pictures and for the sound, stays within the mode's limit (`easycache_limit`: 0.2 in Fast and Fastest, 0.15
  in Best). The first two steps and the last are always made. The sound counts for more the fewer steps are left.
- **What takes the step's place** is the last prediction, moved on by the part of its last change that has been carrying on.
- **Why this rule.** Clips made without one chosen step differed from the full clip by about the change that step would have brought.
  Early steps move the picture most; leaving out late ones costs movement and makes the sound quieter.

Measured on 2026-12-30 with 5-second clips from two photos, before the int8 attention and with the engine's `sol-attn` as Speed-up; a
step takes less time now, what is left out is the same. The time is that of all steps together. The yardstick is what a few steps
more or fewer change anyway: likeness is the mean SSIM of the frames (1 is identical) to the clip with all steps.

| MiniMax-H3 | Left out | Time | Without | Likeness | Likeness of another number of steps |
| --- | --- | --- | --- | --- | --- |
| Fast, 640×640, three clips | 1, 1 and 2 of 8 | 53, 54 and 47 s | 61 s | 0.97, 0.95, 0.93 | 7 steps: 0.83, 0.78, 0.90; 9 steps: 0.76, 0.81, 0.92 |
| Fast, 1024×1024 | 2 of 8 | 196 s | 262 s | 0.98 | not run |
| Fast with Speed-up, 1024×1024 | 2 of 8 | 146 s | 182 s | 0.98 | 6 steps, 146 s: 0.95 |
| Fast, 12 steps, 640×640 | 3 of 12 | 68 s | 93 s | 0.94 | 8 steps: 0.71 |
| Best, 640×640, three clips | 7 of 20 | 98 to 99 s | 151 s | 0.95, 0.91, 0.96 | 22 steps: 0.85, 0.90, 0.94 |
| Best, 12 steps, 640×640, two clips | 2 and 1 of 12 | 76 and 84 s | 90 s | 0.97, 0.97 | not run |
| Best, 50 steps, 640×640 | 30 of 50 | 151 s | 375 s | 0.95 | 46 steps: 0.96 |

- The clips were as sharp as the full ones (within 1.5 %). Movement was within about 3 %, except in two Fast clips: 9 % less in the one
  at 640×640 with two steps left out, as with 7 steps, and 14 % less with Speed-up, in a clip in which little moves. The sound came out up to 1.2 dB quieter, and 2 dB in the clip with 12 Fast steps.
- 50 steps with EasyCache take as long as 20 without, and that clip was sharper and moved more. Only one clip was tried.
- With few steps there is little to leave out: none of the 4 steps of Fastest, and of the 6 steps of Fast one in three clips and none in
  six (2027-01-01, three scenes each at 800×800, at 1024×1024, and there with the other two switches).
- LTX-2.5 has no such switch: 8 of its 11 steps are cheap, and leaving out one of the 3 large ones cost sharpness and movement.
- The engine's own `EasyCache` node looks only at how much the picture changes, for one fixed threshold; it was not used because it
  does not protect the late steps, on which the sound depends.

## Measured on this GB10

LTX-2.5 on 2026-12-30, through this API with a picture model not loaded and 35 GB left to other programs; "before" is the engine
without `modules/video/speed`, on the same day. 5-second clips.

| Model and setting | Size | Time | Before |
| --- | --- | --- | --- |
| LTX-2.5, first video (engine ready) | 1024×1024 | 43 to 45 s | 135 s |
| LTX-2.5, next video with another prompt | 1024×1024 | 39 to 41 s | not run |
| LTX-2.5 | 1280×1280 | 1 min 42 s | 2 min 38 s |
| LTX-2.5 with an end picture | 1280×1280 | 3 min 25 s | not run |
| LTX-2.5, 10 seconds | 1024×1024 | 2 min 16 s | not run |

MiniMax-H3 on 2027-01-01, with the same code outside the webui, the models already read and a new prompt; the first video after a pause takes
longer. 5-second clips unless it says otherwise. "Before" is the image of 2026-12-31, `controller-c3b8d08e`; without `modules/video/speed` the first row took 6 min 18 s.

| MiniMax-H3 | Size | Time | Before |
| --- | --- | --- | --- |
| Fast (6 steps) | 1024×1024 | 2 min 33 s | not run |
| Fast, Speed-up | 1024×1024 | 1 min 55 s | not run |
| Fast, Small first | 1024×1024 | 1 min 59 s | not run |
| Fast, Speed-up and Small first | 1024×1024 | 1 min 26 s | 1 min 37 s |
| Fast, Speed-up and Small first, 10 seconds | 832×1248 | 3 min 9 s | 3 min 36 s |
| Fast | 800×800 | 1 min 16 s | not run |
| Fast, Speed-up | 800×800 | 1 min 2 s | not run |
| Fast, 8 steps | 1024×1024 | 3 min 19 s | 3 min 26 s to 3 min 44 s |
| Fast, 8 steps, Speed-up | 1024×1024 | 2 min 20 s | 2 min 36 s |
| Fast, 8 steps, Small first | 1024×1024 | 2 min 10 s | 2 min 18 s to 2 min 23 s |
| Fast, 8 steps, all three switches | 1024×1024 | 1 min 23 s | 1 min 42 s |
| Fast, 8 steps | 1280×1280 | 6 min 42 s | 6 min 46 s |
| Fast, 8 steps, Small first | 1280×1280 | 4 min 10 s | 4 min 35 s |
| Fastest (4 steps) | 1024×1024 | 1 min 49 s | 1 min 49 s |
| Fastest, Speed-up | 1024×1024 | 1 min 10 s | not run |
| Fastest, Small first | 1024×1024 | 1 min 24 s | 1 min 36 s |
| Fastest, Speed-up and Small first | 1024×1024 | 1 min 4 s | not run |
| Fastest, Speed-up | 800×800 | 40 s | 46 s |
| Fastest, Speed-up, 10 seconds | 672×992 | 1 min 28 s | 1 min 54 s |
| Fastest, Speed-up, 15 seconds | 800×800 | 2 min 15 s | 2 min 57 s |
| Fastest, 6 steps | 800×800 | 1 min 16 s | 1 min 17 s |
| Fastest, 6 steps, Speed-up | 800×800 | 58 s | 1 min 7 s to 1 min 9 s |
| Best (20 steps) | 1024×1024 | not run | 7 min 57 s |
| Best, Small first | 1024×1024 | 5 min 16 s | 5 min 29 s |
| Best, 10 seconds, Speed-up and EasyCache | 1088×608 | 5 min 28 s (6 steps left out) | 4 min 54 s (another picture, 8 steps left out) |

**Fast makes 6 steps, not the 8 its adapter was trained with, since 2027-01-01.** In seven scenes (5 seconds at 800×800 with Speed-up, one seed)
that took 62 s instead of 77 s. Sharpness was 0.98 ± 0.015 of that with 8 steps, movement 1.00 ± 0.02, the sound 0.2 ± 0.4 dB quieter;
flicker (1.05 ± 0.10) was within the spread, and the jump where groups of frames meet was 1.20 ± 0.08 times as large, which could not be seen.

What the clips look like was judged on 2026-12-29:

- **Pictures.** H3 kept reflections and small details right and moved more of the scene (clouds, light). LTX followed the
  prompt as well, is softer close up, and lost the reflection in a window.
- **Long clips.** One 10-second H3 clip at 1312×800 in 4 steps turned the whole scene on its side, with Speed-up (6 min 15 s) and
  without it (9 min 23 s) alike. The same prompt and seed at 800×480 stayed level. Other seeds and 8 steps were not tried at that size.
- **Sound** follows the prompt: "quiet room" gave -55 dB, a storm -10 dB.
- **Memory.** The engine leaves 20 GB to other programs (`video_keep_free_gb`; with its own default of 8 GB the idle webui was
  pushed into swap). With only about 24 GB for the engine, LTX took 82 s instead of 45 s. Below 44 GB free it leaves less than the
  20 GB, and below 32 GB the video is refused with a message.
