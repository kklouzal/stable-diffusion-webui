# Stable Diffusion web UI: GB10 API fork

This is a fork of [AUTOMATIC1111/stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui),
branched from upstream `dev` at `1937682a` (2026-03-02). It runs in a Docker image on an NVIDIA GB10 (aarch64, NVIDIA
NGC PyTorch base). The HTTP API (`/sdapi/v1/*`, plus this fork's `/sdapi/v1/openclaw/*` routes) listens on port 7860, and
the page to use it with, [the controller](docs/gb10/CONTROLLER.md), on port 8871. Upstream's Gradio UI is gone.

## Build

```bash
gb10/build.sh
```

This builds `local/gb10-a1111:latest` from this checkout with the [Dockerfile](Dockerfile), using `sudo docker build`
with BuildKit. The base image is `nvcr.io/nvidia/pytorch:26.11-py3`. BuildKit steps run in the `gb10build.slice`
systemd unit. If that unit is not installed, set `BUILD_CGROUP_PARENT=`.

The build context is an allowlist ([.dockerignore](.dockerignore)): only the runtime source goes into the image. Tests,
docs, `gb10/` and the owned extensions under `extensions/` do not.

## Refresh the NGC base and application dependencies

1. Check the [NVIDIA PyTorch release notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/index.html)
   and the NGC image manifest for the newest release with a Linux arm64 image. Verify CUDA initialization and a GPU
   operation on the GB10 with the installed host driver before deploying it.
2. Build under a new local tag with the selected `BASE_IMAGE`. The script pulls the selected base and pins its registry
   digest in the build. A new base digest reruns dependency resolution. For a package-only refresh on the same digest,
   set `REFRESH_DEPENDENCIES=1` to rerun the wheel-builder stage.
3. Check `BUILD_MANIFEST.txt` and `PROTECTED_PACKAGES.json` in `/opt/stable-diffusion-webui` in the candidate. The build
   keeps the new base's inherited packages at their exact versions. It resolves compatible A1111 dependencies and the
   reviewed stock wheels in [docker/base-released-packages.txt](docker/base-released-packages.txt). Their NGC versions
   are minimums. The wheel install uses `--no-deps`, and the build fails on unexpected changes to protected packages or
   violated constraints. See the [dependency policy](docs/gb10/README.md#python-dependency-posture) for inherited MSLK
   and resolver details.
4. Requalify the tuned kernels. `modules/openclaw_gb10_triton.py` names the exact Torch, CUDA, Triton and libdevice builds
   they were validated on. On any other build they stand aside: output stays correct, requests get slower, and the server
   prints a line at startup. Update the pins in the candidate source and run the kernels' CUDA tests on the GB10: they
   skip while the pins do not match. Keep the new pins only if every bit-exact check passes.
5. Deploy the candidate tag with `gb10/run.sh`. The script uses the existing host-mounted data, checks API readiness and
   runs the smoke test. If cutover fails, it restores the previous container. Confirm that the startup warm-up
   succeeded when a saved generation is available for replay. Keep a separate tag for the previous image, and
   promote the candidate to `latest` after verification. When adopting the base as the build default, update both
   `Dockerfile` and `gb10/build.sh`.

```bash
base=nvcr.io/nvidia/pytorch:YY.MM-py3
candidate=local/gb10-a1111:refresh-$(date -u +%Y%m%dT%H%M%SZ)
rollback="${candidate}-previous"

docker buildx imagetools inspect "$base"
sudo docker run --rm --gpus all --entrypoint python "$base" -c \
  'import torch; print(torch.cuda.get_device_name()); x = torch.ones((128, 128), device="cuda", dtype=torch.bfloat16); assert (x @ x)[0, 0].item() == 128'

previous_image=$(sudo docker inspect --format '{{.Image}}' gb10-a1111-latest)
sudo docker tag "$previous_image" "$rollback"
BASE_IMAGE="$base" IMAGE_TAG="$candidate" gb10/build.sh
# Review the build reports and confirm GB10 GPU compatibility before cutover.
IMAGE_TAG="$candidate" gb10/run.sh
# After verifying the deployment:
sudo docker tag "$candidate" local/gb10-a1111:latest
```

Run each command after the preceding step succeeds. See the [launch runbook](docs/gb10/launch/README.md)
for preflight, warm-up, smoke-test and rollback details. To restore the saved image after a successful cutover,
run `IMAGE_TAG="$rollback" gb10/run.sh`.

## Deploy

```bash
gb10/run.sh                                                  # deploy local/gb10-a1111:latest
IMAGE_TAG=local/gb10-a1111:<tag> gb10/run.sh                 # deploy (or roll back to) another tag
```

The image does not contain the owned extensions: `run.sh` installs those of the checkout it runs from. To roll back to
an older image, check out the commit in its `org.opencontainers.image.revision` label first.

`run.sh` does all of its checks before it removes the running container, so a failed check leaves production running.
The checks cover the image, the host driver, the compile-cache namespace and a rehearsal of the extension patchers.
After the checks it:

- replaces the container `gb10-a1111-latest`
- bind-mounts the host data under `/opt/gb10/stable-diffusion`
- mirrors the owned extensions (`extensions/*`) into the host `Extensions/` directory
- patches the host-installed third-party extensions with `gb10/patch-*.py`
- starts A1111 and the controller page with host networking and `--gpus all`; the page's gallery is mounted read-only

`gb10/smoke-test.sh` checks a running container, the page included, without generating anything. `gb10/stop.sh` removes the container.

## Test

Use the image built from the checkout under test. Its Python packages and companion repositories match the deployed
runtime. The core suite works without GPU access and skips CUDA-specific tests. To run those checks on the GB10,
pass `--gpus all` to the test container. The tests of the third-party extension patchers copy the extensions installed
on the host; without the `/opt/gb10` mount they are skipped.

This runs the core suite, the tests that need the video engine and each owned extension suite in pytest processes of
their own. Test tooling stays in the throwaway container, and the mounted sources remain read-only.

```bash
image=local/gb10-a1111:test
IMAGE_TAG="$image" gb10/build.sh

app=/opt/stable-diffusion-webui
mounts=()
for path in test extensions docker gb10 tools docs patches README.md pyproject.toml Dockerfile .dockerignore; do
  mounts+=(--mount "type=bind,source=$PWD/$path,target=$app/$path,readonly")
done
host_extensions=/opt/gb10/stable-diffusion/Extensions
mounts+=(--mount "type=bind,source=$host_extensions,target=$host_extensions,readonly")
docker run --rm --user 2323:2323 --env HOME=/home/a1111 --entrypoint bash "${mounts[@]}" "$image" -ec '
  python -m pip install --no-deps --target /tmp/test-tools pytest pytest-base-url pluggy iniconfig
  export PYTHONPATH=/tmp/test-tools
  export COMMANDLINE_ARGS="--no-download-sd-model --controlnet-annotator-models-path /tmp/controlnet-annotator-models"
  python -m pytest -p no:cacheprovider test
  PYTHONPATH="$PYTHONPATH:$PWD/repositories/ComfyUI/packages:$PWD/repositories/ComfyUI" \
    python -m pytest -p no:cacheprovider test/test_video_speed_{grow,decoder,writer,text}.py
  for suite in extensions/*/tests; do
    python -m pytest -p no:cacheprovider "$suite"
  done
'
```

Tests in `test/live` require `--base-url http://<host>:<port>`. They submit generation requests and change
settings, so use an isolated test server.

## Documentation

- [docs/gb10/README.md](docs/gb10/README.md): architecture, image layout and dependency policy
- [docs/gb10/launch/README.md](docs/gb10/launch/README.md): operations (script overrides, launch flags, host mounts)
- [docs/gb10/STATUS.md](docs/gb10/STATUS.md): what is deployed, rollback images and open items
- [docs/gb10/CONTROLLER.md](docs/gb10/CONTROLLER.md): the controller page
- [docs/gb10/EXTENSIONS.md](docs/gb10/EXTENSIONS.md): owned and third-party extensions
- [docs/gb10/notes/](docs/gb10/notes/README.md): dated records of audits, performance passes and cleanups

## Differences from upstream

Removed:

- **Upstream's browser UI.** Gradio and its front end are gone; the controller page takes their place. `webui.py` exits unless it is started with `--nowebui`; the
  image launcher's default flags include `--nowebui --api`.
- **The upstream bootstrap.** That covers `prepare_environment`, `webui.sh`, `webui-user.*` and the `.bat` launchers.
  The image owns its Python environment. Bootstrap flags such as `--skip-prepare-environment` are still accepted and
  do nothing.
- **The LDSR upscaler.** Its `ldsr_*` options and `--ldsr-models-path` are still registered and do nothing.
- **Alt-Diffusion checkpoints**, **macOS/MPS and Ascend NPU support**, and **ngrok**.

Added:

- GB10 runtime work: CUDA graphs, TorchAO weight quantization, conditioning and artifact caches, and diagnostics routes.
- Owned extensions: vendored ControlNet, Incantations and TeaCache, plus the `openclaw-*` extensions.

## Credits

Licenses for borrowed code are in [html/licenses.html](html/licenses.html). The full license of this project is in
[LICENSE.txt](LICENSE.txt).

- Stable Diffusion - https://github.com/Stability-AI/stablediffusion, https://github.com/CompVis/taming-transformers, https://github.com/mcmonkey4eva/sd3-ref
- k-diffusion - https://github.com/crowsonkb/k-diffusion.git
- Spandrel - https://github.com/chaiNNer-org/spandrel implementing
  - GFPGAN - https://github.com/TencentARC/GFPGAN.git
  - CodeFormer - https://github.com/sczhou/CodeFormer
  - ESRGAN - https://github.com/xinntao/ESRGAN
  - SwinIR - https://github.com/JingyunLiang/SwinIR
  - Swin2SR - https://github.com/mv-lab/swin2sr
- MiDaS - https://github.com/isl-org/MiDaS
- Ideas for optimizations - https://github.com/basujindal/stable-diffusion
- Cross Attention layer optimization - Doggettx - https://github.com/Doggettx/stable-diffusion, original idea for prompt editing.
- Cross Attention layer optimization - InvokeAI, lstein - https://github.com/invoke-ai/InvokeAI (originally http://github.com/lstein/stable-diffusion)
- Sub-quadratic Cross Attention layer optimization - Alex Birch (https://github.com/Birch-san/diffusers/pull/1), Amin Rezaei (https://github.com/AminRezaei0x443/memory-efficient-attention)
- Textual Inversion - Rinon Gal - https://github.com/rinongal/textual_inversion (we're not using his code, but we are using his ideas).
- Idea for SD upscale - https://github.com/jquesnelle/txt2imghd
- Noise generation for outpainting mk2 - https://github.com/parlance-zz/g-diffuser-bot
- CLIP interrogator idea and borrowing some code - https://github.com/pharmapsychotic/clip-interrogator
- Idea for Composable Diffusion - https://github.com/energy-based-model/Compositional-Visual-Generation-with-Composable-Diffusion-Models-PyTorch
- DeepDanbooru - interrogator for anime diffusers https://github.com/KichangKim/DeepDanbooru
- Sampling in float32 precision from a float16 UNet - marunine for the idea, Birch-san for the example Diffusers implementation (https://github.com/Birch-san/diffusers-play/tree/92feee6)
- Instruct pix2pix - Tim Brooks (star), Aleksander Holynski (star), Alexei A. Efros (no star) - https://github.com/timothybrooks/instruct-pix2pix
- Security advice - RyotaK
- UniPC sampler - Wenliang Zhao - https://github.com/wl-zhao/UniPC
- TAESD - Ollin Boer Bohan - https://github.com/madebyollin/taesd
- LyCORIS - KohakuBlueleaf
- Restart sampling - lambertae - https://github.com/Newbeeer/diffusion_restart_sampling
- Hypertile - tfernd - https://github.com/tfernd/HyperTile
- Initial Gradio script - posted on 4chan by an Anonymous user. Thank you Anonymous user.
- (You)
