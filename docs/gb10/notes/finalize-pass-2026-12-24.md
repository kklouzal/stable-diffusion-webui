# Finalize pass — 2026-12-24

## Scope

The user asked for an end-to-end pass over the source: dead code, duplication, performance, and anything that harms image
quality or speed.

- **Base.** `a3087a8a`, the deployed source.
- **Method.** Six read-only area audits, fixes with a test that fails on the old source, an independent review, and a second
  read of the files the audits had skipped. Then the GPU part, with production stopped by the owner's order: timings of the
  old and the new source on whole requests at 1024² and 1280², image comparisons, and every CUDA test.
- **Evidence.** `~/audit-artifacts/a1111-finalize-20261224/`: `ledger.md`, `REVIEW.md`, `areas/*.md`. Ids such as GPU-01
  refer to the area reports.

## Changes that alter images

| What | Before | Now |
|---|---|---|
| Multi-sampler stage whose first step is under 3% of its second | DPM++ 2M SDE amplified the first step's noise and broke the image | the stage is respaced from the hand-over sigma; every other stage keeps its exact schedule |
| Restart as a chain stage that is not the last | ran down to sigma 0 before handing over | ends at the sigma it hands over |
| LCM with a refiner | switched at step 0 | switches at the requested fraction |
| img2img on SD1, SD2, SD3 | latent drawn from an unseeded generator, so a repeat gave another image | posterior mean, as SDXL already did |
| ControlNet `softedge_anyline` | the edge map alone | edge map and line art |
| ControlNet `seg_anime_face` | a map with a short side of 512 | a map of the image's size |
| Dynamic Thresholding with separate channels off | one scale for the whole batch | one scale per image; a batch of one is unchanged |
| LoHa on 3x3 convolutions, SD3 LoRAs in diffusers naming | failed the request, or were applied in part | applied |
| Checkpoint merges in fp16 or bf16 | rounded after each operation | rounded once |
| ControlNet with a start or end inside the run | acted one step late; wrong in chains that mix samplers with one and two calls per step | acts on the requested step |
| PAG with SANF on steps that skip the negative prompt | PAG was dropped on those steps | PAG applies |
| Any LoRA | merged onto weights already rounded to bf16, one adapter after the other | merged as one sum onto the checkpoint's own precision, then rounded once |

On SDXL the first row occurs for "Multi: oi" at 23 steps, and for chains such as Exponential then Align Your Steps at 20
steps with the switch at 9. Two seeds each of six stages just above the limit gave clean images with and without
respacing, so the limit stays at 3%.

## Requests that behave differently

- Unknown scheduler and hires sampler names, and scheduler names in the wrong letter case, answer 400. They used to run
  Automatic. `null`, `""`, names, labels and aliases work as before.
- txt2img refuses `firstpass_image` with 422. It failed during sampling before.
- Hires infotext replays through the API. `/sdapi/v1/generation/last` also records `inpainting_fill`, `mask_round` and the
  token merging ratios.
- A request interrupted before its first image returns no images instead of an error.
- ControlNet and Ultimate Upscale name more settings in the infotext when they are not the default.

## Speed and size

Whole requests over HTTP, one server at a time in the order old, new, new, old. "Saved recipe" is the owner's last request
(img2img, 17 steps, PAG with SANF, 16 LoRAs) with a neutral prompt.

| Request | Before | Now | |
|---|---:|---:|---|
| txt2img 1024² | 3.93 s | 3.69 s | -6.0%, same pixels |
| txt2img 1280² | 6.47 s | 6.02 s | -7.0%, same pixels |
| Saved recipe 1024² | 7.59 s | 7.24 s | -4.6% |
| Saved recipe 1280² | 12.56 s | 11.77 s | -6.2% |
| Saved recipe with depth ControlNet 1024² | 9.94 s | 9.65 s | -2.9% |
| Saved recipe with depth ControlNet 1280² | 16.48 s | 15.62 s | -5.2% |
| Saved recipe with TeaCache 1024² | 9.18 s | 7.32 s | -20% |
| Saved recipe with TeaCache 1280² | 15.02 s | 12.00 s | -20% |

The first six rows were measured on `4d4e2b0f`, before the last graph and TeaCache changes. In the saved recipe the pixels
differ because of the LoRA, PAG and ControlNet corrections above.

| Other | Before | Now |
|---|---:|---:|
| Server ready after a start | 21-23 s | 10-12 s |
| First request with 16 LoRAs, saved recipe | 40.7 s | 14.0 s |
| PNG encoding of a 1280² API image, 10 cores | 76-101 ms | 11 ms, same pixels, 1-8% larger |
| Counting a ControlNet hint's colours, 1280² | 22-45 ms | 3-13 ms |
| Image size | 26.8 GB | 26.0 GB |

Where the time went:

- **Loading.** CUDA copies a memory-mapped file at 0.2 GB/s on this machine when the tensor needs no dtype conversion, whether
  the file is cached or not. Checkpoints and LoRAs are now read into owned memory. LoRAs still come over the 2.5 GbE link the
  first time they are used.
- **LoRA merging.** Plain LoRAs of a layer are joined into one matrix product: 5.0 to 2.0 s for 16. This replaces the fused
  update kernel described in [STATUS.md](../STATUS.md), which is gone.
- **UNet, bit for bit the same.** The upsample no longer goes through fp32, the convolution bias is added in the layout copies,
  small shapes use the tuned kernels too, and the feed-forward runs in parts of at least 700 rows. The parts match the whole
  call for all 1,572 shapes from 512² to 2048² with one, two and four rows.
- **CUDA graphs.** A new size or prompt length used to cost 0.4-1.4 s on its first request and gained about 1.4% after that, so
  it paid off after 17 repeats. A graph is now captured on a thread's second call of a setup, and the first request costs
  0.05-0.17 s more.
- **TeaCache with PAG.** PAG repeated the negative prompt's rows for nothing. The hidden pass now runs the prompt rows and uses
  its cache exactly when the main pass does. On the saved recipe the default threshold never reuses a step, so TeaCache gains
  nothing there; thresholds of 0.6 and above are faster and visibly spoil flat areas.
- **Warm-up.** The start-up replay covers 1280x1280 as well as 1024x1024.

The fast PNG mode replaces the rejection of D-06 and D-09 in the
[2026-10-09 pass](correctness-quality-speed-pass-2026-10-09.md): that trial used compression level 6 with adaptive filters.
An app change no longer repeats the dependency install or the repository clones when the image is built.

## Other fixes

- **Checkpoints.** SDXL v-prediction, inpainting and refiner checkpoints load; their configs did not fit the installed sgm.
  unCLIP-L finds its CLIP statistics. Switching checkpoints leaves no LoRA weights behind.
- **Deploy.** `gb10/run.sh` no longer removes production when docker fails to answer, and checks for a taken port before the
  stop when that is possible.
- **Tuned kernels.** Startup reports when the runtime is not one they are validated for, which used to turn them off silently.
  Triton's FP fusion setting is pinned.
- **CUDA graphs.** When the only graph in the cache failed, PyTorch refused every later capture and left the thread on the
  capture stream. The cache now starts a new memory pool.
- **Removed.** The instruct-pix2pix copy of `LatentDiffusion`, unused SD3 classes and transformer options, sampler arguments
  no sampler takes, the extension patchers' upgrade path from deploy10, one unreferenced benchmark.

## Open

- **ControlNet weights in NHWC (GPU-05).** Storing them like the UNet's made the ControlNet requests 1.1-1.9% faster and changed
  the pixels. A variant that also keeps the tuned decoder join was not measured to the end, so neither is in.
- **NaNs in checkpoints.** `test2`, `test` and `MM_R2` hold NaN in the last CLIP-L layer. SDXL reads the layer before it. Only
  the option `sdxl_clip_l_skip` with clip skip 1 would use the broken one.
- **Memory.** LoRAs on an fp32 checkpoint keep fp32 backups, twice the size of before.
