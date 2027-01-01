# STATUS

## Mission

Run AUTOMATIC1111 as a GB10-native appliance, an API and the page to use it with, on the NVIDIA NGC PyTorch base. That means:

- keep the repo reviewable
- keep the NGC-tuned framework stack protected
- keep the host-mounted user-data layout intact

## Production (checked 2027-01-01)

- `gb10-a1111-latest` runs image `f944bb57e11b`, tagged `local/gb10-a1111:controller-5ba2c269`: source `5ba2c269` on
  digest-pinned NGC PyTorch 26.11, deployed 2027-01-01. It makes pictures and videos behind one API and one queue
  ([VIDEO.md](VIDEO.md)), and since 2026-12-30 it also runs the page people use them with
  ([CONTROLLER.md](CONTROLLER.md)).
- The page was a project of its own before, run by the host's user service `a1111-controller.service`. The service is
  disabled; its checkout and its saved data are still there. The data was copied to `/opt/gb10/stable-diffusion/Controller`, and
  its thumbnails to `/opt/gb10/stable-diffusion/GalleryThumbnails`. `/opt/gb10/stable-diffusion/Gallery` is a link to the pictures,
  mounted read-only.
- MiniMax-H3 needs one more file since 2026-12-31, `latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors`, for
  [Small first](VIDEO.md#small-first), and another since 2027-01-01,
  `loras/minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_comfyui_bf16.safetensors`, for Fastest with [Speed-up](VIDEO.md#speed-up).
- Rollback image: `local/gb10-a1111:controller-c3b8d08e`; run `gb10/run.sh` with that `IMAGE_TAG`. Its MiniMax-H3 videos take longer
  ([times](VIDEO.md#measured-on-this-gb10)), and Fast makes 8 steps unless told otherwise.
- Before it: `local/gb10-a1111:controller-28f04ce4`. Its MiniMax-H3 videos take longer still, its Speed-up is the engine's, and it has no
  Small first.
- Before it: `local/gb10-a1111:controller-46616155`. It and all older ones look for
  Comfy-Org's text model of MiniMax-H3, which was deleted on 2026-12-31 for [an uncensored one](VIDEO.md#minimax-h3s-text-model): they
  list MiniMax-H3 as not downloaded until `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` is fetched again.
- Before it: `local/gb10-a1111:controller-ee82df8c`, without [EasyCache](VIDEO.md#easycache) for videos.
- Before it: `local/gb10-a1111:controller-4ad0383e`, whose page cannot delete finished videos, and
  `local/gb10-a1111:controller-532dcf29`. That one's page does not wait for a loading A1111, and it makes the gallery thumbnails again.
- Before it: `local/gb10-a1111:video-2a71370e`, without the page. After `gb10/run.sh`, run
  `systemctl --user enable --now a1111-controller.service`; the old page starts with its data of 2026-12-30. The owned extensions
  are the same in all of them. Older: `local/gb10-a1111:nhwc-f5ef3647`, without video too; the old page's img2vid tab does not work
  with it.
- To get only the old GroupNorm path, set `OPENCLAW_NHWC_GROUPNORM=off` instead ([layout retry](notes/layout-retry-2026-12-29.md)).
- The tag `local/gb10-a1111:latest`, the default of `gb10/build.sh` and `gb10/run.sh`, names the deployed image.
- Branch `latest` is at the deployed commit plus documentation and a corrected page test.
- **After a restart** the first two or three videos take longer (65 s, then 50 s, then 38 s for LTX at 1024×1024): loading the
  webui breaks up the machine's memory, and the system needs a while to put it together again.

## October 10 deployment (historical)

- **Deployed image.** `gb10-a1111-latest` ran `local/gb10-a1111:deploy13-ab236f9b`, then tagged `latest` (image ID
  `sha256:b0cb1162aefd...`, labelled). It was deployed 2026-10-10 from `ab236f9b`, which adds
  [pass 2](notes/correctness-quality-speed-pass-2-2026-10-10.md) to deploy11/12's
  [2026-10-09 pass](notes/correctness-quality-speed-pass-2026-10-09.md).
- **Live verification** (the operator's latest img2img, neutral prompt):
  - The startup warm-up replayed it in 80 s.
  - The first request then took 10.42 s, where a first request after a restart used to take 80-100 s.
  - Median 10.38 s against 11.36 s on deploy12.
  - The pixels are identical to deploy12: the layout kernels are exact, and the owner kept the established look.
  - No tracebacks.
  - `cudnn.benchmark` is off; the controller setting was changed at the owner's request.
- **Builds.** `gb10/build.sh` and `gb10/run.sh` from this checkout (branch `latest`). System-Statistics' Rebuild and
  Recreate buttons run the same scripts; Recreate waits up to 2400 s.

The images of that period (`deploy5` to `deploy13`) and the `pre-ngc-26.11-refresh` rollback image are no longer on the
host.

## Current defaults

- **Base image.** `nvcr.io/nvidia/pytorch:26.11-py3`, built by digest (`sha256:0d31ce7e80cd...`).
  NGC provides PyTorch 2.15, CUDA 13.5, Triton 3.9 and MSLK 1.3 (details in [README.md](README.md)).
- **Protected packages.** The deployed image verified 210 protected distributions and the floors and dependency
  constraints for the 51 released stock wheels in `docker/base-released-packages.txt`.
- **Launch flags.** The launcher's API-only defaults are used, including `--opt-channelslast`, `--dtype bfloat16` and
  `--precision autocast` ([launch/README.md](launch/README.md#launch-flags)).
- **run.sh runtime defaults.**
  - SDPA backend order `cudnn,flash,efficient,math`
  - UNet CUDA graphs on (cache 8)
  - VAE decode CUDA graphs on (cache 4)
  - compile caches under `/opt/gb10/stable-diffusion/Caches/compile`, namespaced by the image stack and the driver
  - app caches under `/opt/gb10/stable-diffusion/Caches/app`, torch.hub downloads under `/models/local/torch` and
    Hugging Face caches under `/models/hf`
  - `PYTORCH_ALLOC_CONF=expandable_segments:True`
  - `OPENCLAW_GN_FAST_TRANSPOSE=1`, `OPENCLAW_LAYOUT_FOLDS=1` (exact GroupNorm layout kernels)
  - `OPENCLAW_NHWC_GROUPNORM=all` (channels-last GroupNorm kernels, [layout retry](notes/layout-retry-2026-12-29.md))
  - `OPENCLAW_WARMUP=generation-last` (replays the last generation once per common size after a start)
- **Text encoders** run in fp32 (autocast off, IEEE matmul); the UNet and VAE stay bf16.
- **NHWC GroupNorm kernels** can be switched at runtime (`/sdapi/v1/openclaw/nhwc-groupnorm`). TeaCache is off by default.
- **Build CPU placement.** Builds run in `gb10build.slice` (performance cores 5-9,15-19). No CPU is boot-isolated any
  more; if one of those were, `gb10/build.sh` would use the default efficiency-core placement.

## Persistent host surfaces

The host root `/opt/gb10/stable-diffusion` carries config, extensions, outputs and app and compile caches.
Model payloads and downloads live in the central stores under `/models/`. See the
[launch mount table](launch/README.md#host-mounts) for paths and alias behavior.

The host root also has directories that run.sh does not mount. They are leftovers from earlier layouts, and nothing in
the container reads them:

- `cache`, `Cache`, `ExtensionPatchBackups`, `Extensions.quarantine`, `Repositories`, `runtime-notes`

## Owned extension posture

- Seven extensions are owned source under `extensions/`: ControlNet, Incantations, TeaCache, the model converter and
  three `openclaw-*` helpers. They carry upstream provenance and license copies.
- `gb10/run.sh` mirrors them into the host `Extensions/` on every deploy. The image does not contain them.
- Fixes to PAG/SEG/CFG-combiner/Dynamic Thresholding, ControlNet and TeaCache are made here. They are never made in an
  untracked host checkout.
- Three third-party extensions stay host-installed and deploy-patched: MultiDiffusion, Ultimate Upscale and
  detail-daemon. See [EXTENSIONS.md](EXTENSIONS.md).

## Generation performance audit on NGC 26.11

Four stabilized complete-response timings per image and workload compared the deployed runtime with an exact
work-elimination candidate. Both used the production CPU affinity, pinned package set and identical fixed seeds.
The saved-workflow replay used neutral prompt text and a disposable server. All compared decoded pixels matched.

| Workload | Deployed median | Candidate median |
| --- | ---: | ---: |
| Saved-settings 1280² img2img | 12.063 s | 12.505 s |
| Plain 1024² txt2img | 4.285 s | 4.297 s |
| Plain 1024² img2img with a fresh init encode | 4.631 s | 4.631 s |

The candidate removed redundant LoRA identity-loop overhead, single-clause CFG gathers, unused img2img pixel
preparation, a canonical VAE batch copy, and discarded CFG work during PAG SANF. Complete response times supported
retaining the deployed implementation. A separate bit-exact GEGLU launch sweep showed shape-dependent native kernel
gains of up to 4.8%. That small local gain remains unqualified at the whole-request level, so the deployed GEGLU
launch parameters are retained.

The corrected CUDA profiles show matrix multiplication, fused GEGLU, attention, convolution and large elementwise
operations. The saved preset's separate PAG denoising pass accounted for about four seconds in the extension timing.
Changing the guidance recipe or reducing steps requires a separate fixed-seed quality comparison. Raw samples,
traces, exactness checks and rejected variants are recorded under
`~/audit-artifacts/a1111-performance-20261202/`.

### Follow-up with the 17-LoRA workflow

Six balanced pairs per fixture measured the complete HTTP response on the pinned GB10 stack. The saved-workflow
tests used neutral prompt text and a fixed seed. The steady SiLU comparisons used separate warmed CUDA graphs for
each variant. The fresh-capture comparison cleared both graph caches before each arm, with the model and compiled
kernels already loaded. Decoded pixels matched in every pair.

| Workload | Change | Reference median | Candidate median |
| --- | --- | ---: | ---: |
| Plain 1024² txt2img | Tiled BF16 SiLU | 4.529 s | 4.368 s |
| Plain 1024² txt2img with fresh CUDA graphs | Tiled BF16 SiLU | 5.392 s | 5.114 s |
| 1280² img2img with 17 LoRAs and depth ControlNet | Tiled BF16 SiLU | 12.885 s | 12.639 s |
| 1280² img2img with 17 LoRAs, TeaCache and PAG, with ControlNet disabled | Reuse the same step's encoder output | 11.959 s | 10.280 s |
| 1280² img2img reapplying 17 LoRAs with depth ControlNet | Fuse FP32 delta scaling and accumulation | 27.016 s | 25.925 s |

The SiLU specialization uses the validated Torch, Triton, CUDA toolkit and GB10 combination. It preserves the
channels-last output of the existing ATen fold. The TeaCache change shares encoder work within one denoiser step.
PAG keeps its own TeaCache decision, and GPU allocator peak increased by about 66 MiB in the measured fixture.
The LoRA trial removed the active stack before each request and kept the parsed adapters and base-weight backups
resident. The fused update performs both FP32 multiplications and the ordered addition with their original rounding.
The first-use LoRA backup-copy experiment had mixed request timings and was reverted. The standard launch already
loads LoRA tensors on the CPU, so the separate staging experiment for GPU-first loads was outside that configuration.
The paired samples, input hashes and native checks are in `~/audit-artifacts/a1111-goal-20261203/`.

### Follow-up with the 23-LoRA workflow

Six complete-response pairs replayed the 1280² depth-ControlNet request with the current 23 adapters. Both arms
kept the parsed adapters and base-weight backups resident and reapplied the stack before generation. The median
went from 29.775 s to 18.825 s. Adapter publication went from 17.242 s to 6.336 s. Every paired image matched
pixel for pixel. The transfer window retains each source until its CUDA copy completes and drains before publication.

The tiled BF16 timestep add uses the existing GroupNorm input layout. Six warm pairs on the same workflow went
from a 12.523 s median to 12.478 s with identical pixels. The plain 1024² fixture and its fresh-graph-capture
variant also matched pixel for pixel. Their latency differences were smaller and varied by pair.

With the checkpoint already loaded and its LoRA base backups cleared, six pairs on the same workflow reached
a 31.387 s median from 72.658 s under host memory pressure. Adapter publication went from 52.278 s to 10.887 s.
Every pair matched pixel for pixel. When large GPU-to-CPU backups are repeatedly slow, the runtime prepares the
pages of each private CPU destination before the copy. The backups stay in ordinary pageable memory. Requests
that reuse the applied stack skip backup creation.

The SDXL ControlNet decoder writes the skip residual directly into its concatenation output when the tensors have
the validated BF16 layouts. Six warm pairs at each resolution gave **12.462 → 12.413 s** at 1280² and
**7.668 → 7.651 s** at 1024². All paired pixels matched. The requests kept the same 23-LoRA depth-ControlNet recipe.

## Open items

1. The owner items the cleanup pass deferred are listed in [notes/cleanup-pass-2026-10-09.md](notes/cleanup-pass-2026-10-09.md).
2. Owner decisions on host leftovers: the directories listed above that run.sh does not mount, and the quarantine copy
   `Extensions.quarantine/20260503-194044/sd-webui-prompt-all-in-one`.
3. Adopt or replace the third-party extensions, starting with MultiDiffusion and detail-daemon (EXTENSIONS.md).

The API has no authentication by design: it is a local container on a trusted LAN.

History before 2026-10 lives in git and in [notes/](notes/README.md).
