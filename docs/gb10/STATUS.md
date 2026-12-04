# STATUS

## Mission

Run AUTOMATIC1111 as a GB10-native, API-only appliance on the NVIDIA NGC PyTorch base. That means:

- keep the repo reviewable
- keep the NGC-tuned framework stack protected
- keep the host-mounted user-data layout intact

## Production (checked 2026-12-03)

- `gb10-a1111-latest` runs image `50856d1eac0a` (source `f44fad5d`, also tagged `local/gb10-a1111:latest`)
  on digest-pinned NGC PyTorch 26.11. The image inherits NVIDIA's MSLK wheel.
- The current container's saved img2img warm-up succeeded in 103.1 seconds. The container has 25 mounted paths.
  The December 2 base refresh smoke test covered API, model, extension, CUDA, MXFP8 and NVFP4 checks.
- The API reported 11 models and loaded `MM_R2_FIX.safetensors` with `sdxl_vae.safetensors`. Both quantized
  storage options were disabled in the current settings.
- Rollback image `local/gb10-a1111:pre-ngc-26.11-refresh` points to `b0cb1162aefd`. Restore it with
  `IMAGE_TAG=local/gb10-a1111:pre-ngc-26.11-refresh gb10/run.sh`. See the
  [refresh procedure](../../README.md#refresh-the-ngc-base-and-application-dependencies).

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

### Local image tags recorded on October 10

The table records the tags from that deployment period. Images before deploy11 predate the provenance labels, so
for them also set `A1111_COMMIT_HASH` and `A1111_VERSION_TAG` to the image's commit and that commit's
`git describe --tags`
([launch/README.md](launch/README.md#deploy-gb10runsh)).

| Tag | Image ID | Contents |
|---|---|---|
| `deploy13-ab236f9b` (= `latest`) | `b0cb1162aefd` | production: pass 2 (layout kernels, warm-up, lifecycle fixes) |
| `deploy12-b3c13fe2` | `002d2994ac8c` | deploy11's code, rebuilt at the docs commit |
| `deploy11-739bc58b` | `66ba864d7c5d` | the 2026-10-09 correctness, quality and speed pass |
| `deploy10-c22a9794` | `c4dcc49691e9` | the 2026-10-09 cleanup pass on top of deploy9 |
| `deploy9-75a94f59` | `2708c45d4d9d` | correctness audit + performance pass 2 |
| `deploy8-2b5e4039` | `e4501073fe84` | correctness audit plus its follow-ups (image-URL byte/pixel budgets, atomic patchers, sampler-registry publication) |
| `deploy7-490eac83` | `db2612552043` | correctness audit, first deploy (live-verified in the audit note) |
| `deploy5-293d3e2c` | `59626c7c24bc` | [2026-10-06 static performance pass](notes/performance-static-pass-2026-10-06.md) |
| `pre-perf-20261006` | `7f954f2fc0fc` | the 2026-09-27 deploy4 build, before the performance passes |

## Current defaults

- **Base image.** `nvcr.io/nvidia/pytorch:26.11-py3`, built by digest (`sha256:0d31ce7e80cd...`).
  NGC provides PyTorch 2.15, CUDA 13.5, Triton 3.9 and MSLK 1.3 (details in [README.md](README.md)).
- **Protected packages.** The deployed image verified 215 protected distributions and the floors and dependency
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
  - `OPENCLAW_WARMUP=generation-last` (replays the last generation once after a start)
- **Text encoders** run in fp32 (autocast off, IEEE matmul); the UNet and VAE stay bf16.
- **NHWC GroupNorm kernels** are off (`/sdapi/v1/openclaw/nhwc-groupnorm`). TeaCache is off by default.
- **Build CPU placement.** Builds run in `gb10build.slice` (performance cores 5-9,15-19) once those CPUs are no longer
  boot-isolated with `isolcpus=domain`. Until then they use the default efficiency-core placement.

## Persistent host surfaces

The host root `/opt/gb10/stable-diffusion` carries config, extensions, outputs and app and compile caches.
Model payloads and downloads live in the central stores under `/models/`. See the
[launch mount table](launch/README.md#host-mounts) for paths and alias behavior.

The host root also has directories that run.sh does not mount. They are leftovers from earlier layouts, and nothing in
the container reads them:

- `BSRGAN`, `cache`, `Cache`, `ControlNet`, `deepbooru`, `ExtensionPatchBackups`, `Extensions.quarantine`, `LDSR`
- `RealESRGAN`, `Repositories`, `runtime-notes`, `ScuNET`, `Stable-diffusion`, `SwinIR`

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

## Parked work

- **NHWC GroupNorm Triton kernels** were 21-30% faster per request. The code and the runtime switch are kept, with the
  switch off.
- **All-NCHW layout** (no `--opt-channelslast`) was 8.5-16% faster.
- Both hard-locked the host under sustained load on 2026-10-07. Keep `--opt-channelslast` on and the NHWC switch off
  until the host is stable under sustained GPU load. The retry protocol is under "Re-evaluating the layout work" in
  [performance pass 2](notes/performance-pass-2-2026-10-07.md).

## Open items

1. The owner items the cleanup pass deferred are listed in [notes/cleanup-pass-2026-10-09.md](notes/cleanup-pass-2026-10-09.md).
2. Owner decisions on host leftovers: the directories listed above that run.sh does not mount, and the quarantine copy
   `Extensions.quarantine/20260503-194044/sd-webui-prompt-all-in-one`.
3. Adopt or replace the third-party extensions, starting with MultiDiffusion and detail-daemon (EXTENSIONS.md).
4. The VAE-only layout re-evaluation (NHWC GroupNorm or an NCHW VAE), deferred by the owner on 2026-10-09; see
   [notes/correctness-quality-speed-pass-2026-10-09.md](notes/correctness-quality-speed-pass-2026-10-09.md).

The API has no authentication by design: it is a local container on a trusted LAN.

History before 2026-10 lives in git and in [notes/](notes/README.md).
