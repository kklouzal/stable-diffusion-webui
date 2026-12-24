# Finalize pass — 2026-12-24

## Scope

The user asked for an end-to-end pass over the source: dead code, duplication, performance, and anything that harms image
quality or speed.

- **Base.** `a3087a8a`, the deployed source.
- **Method.** Six read-only area audits, fixes with a test that fails on the old source, one independent review, then a second
  read of the files the audits had skipped.
- **CPU only.** No generation, GPU benchmark or deploy was part of this pass. Speed claims below are CPU measurements.
- **Evidence.** `~/audit-artifacts/a1111-finalize-20261224/`: `ledger.md`, `REVIEW.md`, `areas/*.md`. Ids such as GPU-01
  refer to the area reports.

## Changes that alter images

| What | Before | Now |
|---|---|---|
| Multi-sampler stage whose first step is under 3% of its second | DPM++ 2M/3M SDE amplified the first step's noise ("Multi: oi2" at 10 steps) | the stage is respaced from the hand-over sigma; every other stage keeps its exact schedule |
| Restart as a chain stage that is not the last | ran down to sigma 0 before handing over | ends at the sigma it hands over |
| LCM with a refiner | switched at step 0 | switches at the requested fraction |
| img2img on SD1, SD2, SD3 | latent drawn from an unseeded generator, so a repeat gave another image | posterior mean, as SDXL already did |
| ControlNet `softedge_anyline` | the edge map alone | edge map and line art |
| ControlNet `seg_anime_face` | a map with a short side of 512 | a map of the image's size |
| Dynamic Thresholding with separate channels off | one scale for the whole batch | one scale per image; a batch of one is unchanged |
| LoHa on 3x3 convolutions, SD3 LoRAs in diffusers naming | failed the request, or were applied in part | applied |
| Checkpoint merges in fp16 or bf16 | rounded after each operation | rounded once |

## Requests that behave differently

- Unknown scheduler and hires sampler names, and scheduler names in the wrong letter case, answer 400. They used to run
  Automatic. `null`, `""`, names, labels and aliases work as before.
- txt2img refuses `firstpass_image` with 422. It failed during sampling before.
- Hires infotext replays through the API. `/sdapi/v1/generation/last` also records `inpainting_fill`, `mask_round` and the
  token merging ratios.
- A request interrupted before its first image returns no images instead of an error.
- ControlNet and Ultimate Upscale name more settings in the infotext when they are not the default.

## Speed and size

| What | Before | Now |
|---|---:|---:|
| PNG encoding of a 1280² API image, 10 cores | 76-101 ms | 11 ms, same pixels, 1-8% larger |
| Parsing 14 LoRA files | 8.0 s | 3.4 s, identical factors |
| Counting a ControlNet hint's colours, 1280² | 22-45 ms | 3-13 ms |
| Image size | 26.8 GB | 26.0 GB |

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
- **Removed.** The instruct-pix2pix copy of `LatentDiffusion`, unused SD3 classes and transformer options, sampler arguments
  no sampler takes, the extension patchers' upgrade path from deploy10, one unreferenced benchmark.

## Open

- **Needs a GPU comparison:** the UNet upsample in bf16 (GPU-01, estimated 58 ms per request), folding the convolution
  bias (GPU-02, 150-200 ms), SiLU and token copies for small shapes (GPU-03), chunked feed-forward (GPU-04), whether CUDA graphs
  pay off (GPU-06), checkpoint reads on several threads (MODEL-08), the 14-24 s "apply weights" at startup (BUILD-10). The
  near-flat stage fix and Dynamic Thresholding were not run on CUDA.
- **Owner decisions:** the ControlNet weight layout (GPU-05, part of the parked NHWC work); ControlNet's start and end act
  one step late (EXT-02); SANF drops PAG on steps that skip the negative prompt (EXT-11); LoRA merges are rounded to bf16 twice
  (MODEL-12).
