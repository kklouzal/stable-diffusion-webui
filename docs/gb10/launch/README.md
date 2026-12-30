# Launch / runtime operations

The scripts are the authority for these defaults, overrides and deployment steps.

## Container defaults

`gb10/run.sh` starts the container with these settings:

- image `local/gb10-a1111:latest` and container name `gb10-a1111-latest`
- host data root `/opt/gb10/stable-diffusion`
- central model root `/models/local/stable-diffusion`
- `--network host`, so the API is at `http://<GB10-LAN-IP>:7860/sdapi/v1/...`
  and the controller page at `http://<GB10-LAN-IP>:8871`
- `--gpus all`, `--ipc host` and `--init`
- `--cpuset-cpus 5-9,15-19`, the performance cores
- `--restart unless-stopped`
- `--log-opt max-size=50m --log-opt max-file=3`: the newest 150 MB of the log are kept

## Build: `gb10/build.sh`

```bash
gb10/build.sh
```

The script reads these environment overrides:

- `DOCKERFILE`
- `BASE_IMAGE`, default `nvcr.io/nvidia/pytorch:26.11-py3`. The `Dockerfile` has the same default.
- `REFRESH_DEPENDENCIES=1` reruns the wheel-builder stage when rebuilding on the same base digest.
- `IMAGE_TAG`, default `local/gb10-a1111:latest`
- `BUILDKIT_PROGRESS`, default `plain`
- `CACHE_FROM`, default `IMAGE_TAG`. When that image exists, it is passed as `--cache-from`.
- `BUILD_CGROUP_PARENT`, default `gb10build.slice`, the systemd unit in `gb10/gb10build.slice`.
  - BuildKit steps run in that slice unless its CPUs are boot-isolated (`isolcpus=domain`).
  - If the slice is not active, the build fails. Set it empty to build with the default CPU placement.

BuildKit is always on: a `DOCKER_BUILDKIT` other than `1` is overridden with a warning. The build always runs with
`--pull` and runs through `sudo docker`.

The build records its provenance as OCI labels on the image, which `gb10/run.sh` reads:

| Label | Value |
|---|---|
| `org.opencontainers.image.revision` | `git rev-parse HEAD` of the checkout, with `-dirty` when what the build reads has uncommitted or untracked (not ignored) changes: the paths `.dockerignore` allows (read as literal paths), `.dockerignore` and the Dockerfile. A Dockerfile outside the checkout always counts as dirty |
| `org.opencontainers.image.version` | `git describe --tags` of the checkout: the infotext `Version` |
| `org.opencontainers.image.base.name` / `.base.digest` | the base image and its registry digest (`docker buildx imagetools inspect`) |

The build uses the base image by that digest, so the label names exactly the base it was built from. A failing `git`
command or an unresolvable digest fails the build. Images built before these labels (deploy10 and older) have none,
and they inherit NGC's `org.opencontainers.image.version` (`24.04`), which is not this fork's version.

## Deploy: `gb10/run.sh`

```bash
gb10/run.sh
IMAGE_TAG=local/gb10-a1111:<tag> gb10/run.sh   # deploy or roll back to another image
```

`run.sh` keeps the stopped container for rollback until the new one passes its health checks. A failed cutover
restores the previous container and exits non-zero (see "Order of operations").

Its first line names the deploy log, `${HOST_ROOT}/deploy-logs/run-<UTC timestamp>-<PID>.log` (owned by the invoking user).
All of run.sh's output, stdout and stderr, goes to the caller's stdout and to that log. run.sh ignores SIGHUP and
SIGPIPE, and the log's `tee` keeps writing the file when the caller's pipe closes. A deploy whose terminal or caller
goes away (an SSH drop, a caller killed on its timeout) therefore still finishes, or rolls back, and the log holds the
whole run.

Environment overrides:

| Variable | Default | Effect |
|---|---|---|
| `IMAGE_TAG` | `local/gb10-a1111:latest` | image to run |
| `CONTAINER_NAME` | `gb10-a1111-latest` | container to replace |
| `HOST_ROOT` | `/opt/gb10/stable-diffusion` | host data root |
| `MODEL_HOST_ROOT` | `/models/local/stable-diffusion` | checkpoint, VAE, LoRA, and other model directories |
| `HF_MODEL_ROOT` | `/models/hf` | Hugging Face hub, module, and Xet caches |
| `TORCH_MODEL_ROOT` | `/models/local/torch` | torch.hub and torchvision model cache |
| `PORT` | `7860` | passed as `A1111_PORT` to the launcher |
| `CONTROLLER_PORT` | `8871` | port of the controller page, passed as `A1111_CONTROLLER_PORT` |
| `OUTPUTS_TARGET` | `/mnt/nas-warehouse/StableDiffusion/Outputs` | target of the `${HOST_ROOT}/Outputs` symlink. run.sh creates the link and fails if it points elsewhere |
| `DOCKER_BIN` | `/usr/bin/docker` | docker binary |
| `CPUSET_CPUS` | `5-9,15-19` | `--cpuset-cpus` |
| `COMMANDLINE_ARGS` | empty | replaces the launcher's default flags (see [Launch flags](#launch-flags)) |
| `OPENCLAW_SDPA_BACKEND` | `cudnn,flash,efficient,math` | SDPA backend priority |
| `OPENCLAW_CUDA_GRAPHS` | `1` | UNet CUDA graphs, captured on the second call of a setup (size, prompt length, options) |
| `OPENCLAW_CUDA_GRAPH_CACHE_MAX` | `8` | UNet graph cache size |
| `OPENCLAW_VAE_DECODE_GRAPHS` | `1` | VAE decode CUDA graphs, captured on the second decode of a setup |
| `OPENCLAW_VAE_DECODE_GRAPH_CACHE_MAX` | `4` | VAE decode graph cache size |
| `OPENCLAW_GN_FAST_TRANSPOSE` | `1` | Use the tiled, bit-exact NHWC -> NCHW copy for eligible CUDA GroupNorm inputs and retain their NCHW reduction. A value of `0` passes the input through to ATen, which can select a different layout and reduction on NGC 26.11. |
| `OPENCLAW_LAYOUT_FOLDS` | `1` | elementwise ops write the layout their consumer reads, saving its copy (`modules/openclaw_layout_folds.py`; same default in the code, `0` disables) |
| `OPENCLAW_NHWC_GROUPNORM` | `all` | GroupNorm kernels that read and write the channels-last layout (`modules/openclaw_nhwc_groupnorm.py`): 6-7% faster requests. `off`, which is the default in the code, restores the NCHW GroupNorm path and its pixels |
| `OPENCLAW_WARMUP` | `generation-last` | after startup, replay the last generation in the background, once per common size, so the first production requests are warm (`off` disables; the image default is `off`). See [Startup warm-up](#startup-warm-up) |
| `OPENCLAW_FUSED_GEGLU` | unset (on) | `0` restores the unfused GEGLU feed-forward (`modules/openclaw_fused_geglu.py`; same output) |
| `OPENCLAW_GENERATION_PROFILE_CACHE_MAX` | unset (`16`) | sigma schedules kept per process |
| `OPENCLAW_TORCHAO_CACHE_MAX_BYTES` | unset (256 GiB) | size limit of the on-disk cache of quantized weights; the oldest files not in use are deleted beyond it |
| `OPENCLAW_TORCHAO_CACHE_QUOTA_DRY_RUN` | unset (off) | `1` logs what that limit would delete, and deletes nothing |
| `PYTORCH_ALLOC_CONF` | `expandable_segments:True` | CUDA caching-allocator config: same speed and output, lower reserved peak |
| `OPENCLAW_COMPILE_CACHE_ROOT` | `${HOST_ROOT}/Caches/compile` | host root of the Inductor, Triton and CUDA kernel caches |
| `OPENCLAW_COMPILE_CACHE_NAMESPACE` | image torch/Triton/CUDA versions + host driver version | cache namespace. App-only deploys reuse warm caches |
| `A1111_COMMIT_HASH` | the image's `org.opencontainers.image.revision` label | reported commit. Required for an image without labels |
| `A1111_VERSION_TAG` | the image's `org.opencontainers.image.version` label | the infotext `Version` (the image has no `.git`). Required for an image without labels |
| `STOP_TIMEOUT` | `120` | seconds `docker stop` waits after SIGTERM before it kills the old container |
| `READY_TIMEOUT` | `900` | seconds the new container gets to answer `/sdapi/v1/progress` (the API serves once the startup model is loaded) |
| `EXPECTED_SCRIPTS` | the owned and host-installed extensions' scripts | passed to `gb10/smoke-test.sh` |
| `WARMUP_TIMEOUT` | `900` | seconds `gb10/smoke-test.sh` waits for the startup warm-up to finish |

The image does not contain the owned extensions: run.sh installs those of the checkout it runs from. To roll back to an
older image, check out the commit in its `org.opencontainers.image.revision` label first.

An image built before the provenance labels (deploy10 and older) needs `A1111_COMMIT_HASH` and `A1111_VERSION_TAG`
set to the commit it was built from and that commit's `git describe --tags`. Without them run.sh stops before it
touches production.

Order of operations:

1. Create the host directories, the `Outputs` symlink and the `config/` files. Check runtime access to the central
   model directories and aliases, to `Gallery` (reading) and to `GalleryThumbnails` (writing).
2. Discover the owned extensions under `extensions/`.
3. Run the checks that can fail without touching production:
   - no `${CONTAINER_NAME}-previous` container is left from an unfinished deploy
   - `curl` and `gb10/smoke-test.sh` are available
   - resolve the image ID once; every later step uses the ID, not the tag
   - read the version from the image labels (or the two variables above)
   - resolve the compile-cache namespace (this reads the host driver version and runs the image once with
     `--network none`)
   - create the namespace directories and check that UID 2323 can write them
   - rehearse the third-party extension patchers on a scratch copy
   - back up the owned extension sources on the host, without their `data/`, `annotator/downloads/` and `models/`

   A failure here leaves the running container untouched.
4. Stop the old container (`docker stop -t ${STOP_TIMEOUT}`) and rename it `${CONTAINER_NAME}-previous`.
5. Mirror each owned extension into `${HOST_ROOT}/Extensions/<name>` with `rsync --delete`. rsync compares size and
   mtime, not checksums. These subtrees survive the mirror (`P` filters):
   - `data/` (openclaw-multi-sampler's saved chains)
   - `annotator/downloads/` (ControlNet preprocessor weights)
   - `models/` (ControlNet models)
6. Patch the host-installed third-party extensions in place: `gb10/patch-*.py`, built on the `gb10/patchlib.py`
   contract. Each patcher accepts a pristine upstream file or an already-patched one, and fails on anything else.
7. Set runtime ownership on the app-owned extension, config, app-cache and `Controller` directories, then start the new
   container from the image ID. Model-store provisioning and ownership belong to the store operator.
8. Wait until the new container answers `/sdapi/v1/progress` (`READY_TIMEOUT`), then run `gb10/smoke-test.sh`. A
   container that exits or restarts fails at once. The API answers while the startup warm-up runs; the smoke test
   first waits for the warm-up to finish (`WARMUP_TIMEOUT`), because its precision-map check takes the generation lock.
   A failed or skipped warm-up is printed as a warning and does not fail the deploy.
9. On success, remove `${CONTAINER_NAME}-previous`.

Any failure or interruption (Ctrl-C, SIGTERM) after step 4 rolls back:
- print the new container's last 200 log lines, then stop and remove it
- restore the owned extension sources from the backup, and remove an owned extension that this deploy added
- rename `${CONTAINER_NAME}-previous` back, start it, and wait until it answers
- exit non-zero

The rollback runs every step even when one fails: it names each failed step, then reports that the rollback did not
complete. It ignores SIGINT and SIGTERM, and so do the commands it runs: a second Ctrl-C does not stop it.

The rollback restores the previous container itself: the same image ID, environment and mounts. It leaves the
third-party patches applied, because every patcher accepts its patched text. It does not move tags: after a failed
`build.sh && run.sh`, `IMAGE_TAG` still names the failed image, and run.sh prints the `docker tag` command that points
it back. A deploy with no running container (first deploy or recreate) has nothing to roll back to. In that case it
removes the failed container and exits non-zero.

run.sh never deletes an owned extension that was removed from the checkout. Remove its host copy by hand.

`gb10/smoke-test.sh` (overrides `CONTAINER_NAME`, `PORT`, `CONTROLLER_PORT`, `DOCKER_BIN`, `BASE_URL`, `EXPECTED_SCRIPTS`,
`WARMUP_TIMEOUT`) first waits until `/sdapi/v1/openclaw/warmup` is no longer `pending` or `running` and prints its
outcome, then checks the running container in four parts (without the page or the video engine for an older image that lacks them):
- GET requests to `/sdapi/v1/progress`, `/sd-models`, `/scripts`, `/openclaw/precision-map` and
  `/openclaw/vae-decode-graphs`. Every name in `EXPECTED_SCRIPTS` (comma-separated, as `/sdapi/v1/scripts` lists it,
  in txt2img or img2img) must be loaded. The default lists ControlNet, Incantations, Dynamic Thresholding, TeaCache, the
  two openclaw scripts, Tiled Diffusion, Tiled VAE, Ultimate SD upscale and Detail Daemon.
- the controller page: it must open, and must get an answer from A1111
- the video engine: asked for its models, the webui must start it and have it set up the usual one, which takes no GPU memory;
  then the engine is stopped again. With too little free memory for a video this is only a warning
- a `docker exec` check that fails when torch in the container cannot use CUDA, checks the imports, and runs one small
  TorchAO MXFP8 and one NVFP4 `Linear` on the GPU. It runs as UID/GID 2323, so the kernels it compiles into the
  mounted compile cache stay writable by the app

The script generates no images.

`gb10/stop.sh` stops the container (`docker stop -t ${STOP_TIMEOUT}`, default 120 s) and removes it.

## Startup warm-up

After a (re)start the first production img2img took about 100 s instead of 13 s: cuDNN/cuBLAS first use and autotuning
per shape, ControlNet and annotator loads, LoRA loads and merges, CUDA graph captures. With
`OPENCLAW_WARMUP=generation-last` (run.sh's default; the code default is `off`), the server replays the last completed
generation (`/sdapi/v1/generation/last`, see [generation-last-api.md](../generation-last-api.md)) once per size, in a
background thread started after the API is set up (`modules/openclaw_warmup.py`). It holds the generation lock like any
generation and releases it between the sizes, so a request arriving meanwhile waits for one replay at most.
`/sdapi/v1/progress` answers throughout and shows the task id `openclaw-warmup`. Any other value of `OPENCLAW_WARMUP` stops the server at startup.

What is replayed: the stored request (sampler, scheduler, steps, CFG, denoising, seed, init image, ControlNet units
and images, every always-on script's arguments, override settings), with:
- the prompt `warm-up` followed by the stored LoRA tags (the snapshot keeps no prompt text), an empty negative prompt
  and no styles. A prompt longer than one 75-token chunk has a longer conditioning, so shape-keyed work (UNet CUDA
  graphs) may still be done by the first real request.
- the sizes 1024x1024 and 1280x1280, after the init image's own size for img2img; no hires pass (the snapshot keeps no
  size).

The warm-up writes nothing: no images (`save_images` off; `save_init_img` and ControlNet's detected-map autosave
overridden off; Multi-Sampler snapshots off), no generation-last record, and no option change (its override settings
are restored afterwards, whatever the stored request said). The one file it rewrites is A1111's prompt-history
`params.txt` inside the container (not mounted). A stored request that ran a selectable script (`script_name`, e.g.
Ultimate SD upscale) is not replayed, since such scripts save images on their own; neither is a missing or
non-replayable snapshot (state `skipped`). The warm-up's diagnostics stay the "last generation" ones of
`/sdapi/v1/openclaw/generation-diagnostics` until the first real request.

`GET /sdapi/v1/openclaw/warmup` returns `{mode, state, started_at, finished_at, seconds, error, request}`; `state` is
`off`, `pending` (waiting for the lock), `running`, `succeeded`, `failed` or `skipped`. A failure is logged with its
traceback (`*** OpenClaw warm-up failed ...`) and never affects later requests.

## Launch flags

Inside the image, the entrypoint drops to user `a1111` and runs `docker/supervise.py`, which starts the launcher
(`docker/launch-a1111.sh`) and the controller page ([CONTROLLER.md](../CONTROLLER.md#how-it-runs)). The launcher
runs `python launch.py --skip-prepare-environment --skip-python-version-check`. Those two flags are accepted no-ops now
that the bootstrap is gone. A1111 itself appends `COMMANDLINE_ARGS` to its arguments (`modules/paths_internal.py`).

Startup fails when torch cannot use a CUDA device, unless `--use-cpu all`, `--use-ipex` or `--skip-torch-cuda-test` is
given (`modules/initialize.py`). A container started without `--gpus` therefore exits instead of serving on the CPU.

When `COMMANDLINE_ARGS` is empty (run.sh's default), the launcher uses:

```
--listen --port ${A1111_PORT} --no-hashing --disable-console-progressbars --api --nowebui --opt-sdp-attention --opt-channelslast --dtype bfloat16 --precision autocast --enable-insecure-extension-access
```

A non-empty `COMMANDLINE_ARGS` replaces this whole list. It must keep `--nowebui --api`: without `--nowebui`,
`webui.py` exits ("The browser UI has been removed ..."), and `--restart unless-stopped` then restarts the container in
a loop.

Keep `--opt-channelslast`: all-NCHW is slower in every block since the layout kernels
([layout retry](../notes/layout-retry-2026-12-29.md)).

## Host mounts

These direct bind mounts use the host paths below. Relative container paths are under
`/opt/stable-diffusion-webui`.

| Host source | Container destination |
|---|---|
| `${MODEL_HOST_ROOT}/BLIP`, `CLIP`, `Codeformer`, `GFPGAN`, `karlo`, `torch_deepdanbooru`, `VAE`, `VAE-approx` | same name under `models/`. `karlo` may stay empty: the image ships the statistics unCLIP-L needs in `configs/karlo` |
| `${MODEL_HOST_ROOT}/Hypernetworks` | `models/hypernetworks` |
| `${MODEL_HOST_ROOT}/Lora` | `models/Lora` |
| `${MODEL_HOST_ROOT}/Video` | `models/Video` ([image to video](../VIDEO.md)) |
| `${MODEL_HOST_ROOT}/RealESGRAN` | `models/ESRGAN` |
| `${MODEL_HOST_ROOT}/Embeddings` | `embeddings` |
| `${MODEL_HOST_ROOT}/Models` | `models/Stable-diffusion` |
| `${MODEL_HOST_ROOT}/controlnet/models` | `extensions/sd-webui-controlnet/models` |
| `${MODEL_HOST_ROOT}/controlnet/annotator-downloads` | `extensions/sd-webui-controlnet/annotator/downloads` |
| `${HF_MODEL_ROOT}` | `/models/hf` (`hub`, `modules`, and `xet` caches) |
| `${TORCH_MODEL_ROOT}` | `/models/local/torch` (`TORCH_HOME`) |
| `/models/remote/StableDiffusion` | `/models/remote/StableDiffusion` (read-only) |
| `${HOST_ROOT}/Extensions` | `extensions` |
| `${HOST_ROOT}/Outputs` | `outputs` |
| `${HOST_ROOT}/Caches/app` | `cache` |
| `${HOST_ROOT}/Controller` | `controller/state` |
| `${HOST_ROOT}/Gallery` | `gallery/pictures` (read-only) |
| `${HOST_ROOT}/GalleryThumbnails` | `gallery/thumbnails` |
| `${OPENCLAW_COMPILE_CACHE_ROOT}` | `cache/compile` (nested inside the `cache` mount) |
| `${HOST_ROOT}/config/config.json` | `config.json` |
| `${HOST_ROOT}/config/styles.csv` | `styles.csv` |
| `${HOST_ROOT}/config/generation-last` | `generation-last` (`GENERATION_LAST_DIR`, see [generation-last-api.md](../generation-last-api.md)) |

`${HOST_ROOT}/Outputs` links to `${OUTPUTS_TARGET}`. `Gallery` and `GalleryThumbnails` may be links too; run.sh never changes
anything behind `Gallery`, and without that entry it mounts neither. The central model store can use aliases into the read-only remote
model store. On the GB10, `Embeddings`, `Hypernetworks`, and `Lora` use those aliases.

Anything written outside the mounts, including `tmp/`, is lost when the container is replaced. A bare container
defaults its Hugging Face and torch.hub downloads to app cache.
