# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.11-py3
ARG PYTHON_VERSION=3.12
ARG STABLE_DIFFUSION_REPO=https://github.com/w-e-w/stablediffusion.git
ARG STABLE_DIFFUSION_COMMIT=cf1d67a6fd5ea1aa600c4df58e5b47da45f6bdbf
ARG GENERATIVE_MODELS_REPO=https://github.com/Stability-AI/generative-models.git
ARG GENERATIVE_MODELS_COMMIT=e8cd657656fa5d61688191730d0e03242bf4ed44
ARG K_DIFFUSION_REPO=https://github.com/crowsonkb/k-diffusion.git
ARG K_DIFFUSION_COMMIT=4601bf085320592473f681a62808ed873d17fad5
ARG BLIP_REPO=https://github.com/salesforce/BLIP.git
ARG BLIP_COMMIT=056a169437371659074aa2732649d5de3bffb4a8
ARG DCTORCH_VERSION=0.1.2
ARG CLIP_PACKAGE_URL=https://github.com/openai/CLIP/archive/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6.zip
ARG COMFYUI_REPO=https://github.com/Comfy-Org/ComfyUI.git
ARG COMFYUI_COMMIT=908b255d84823bcd8449ce149bdd1ef3706a6490

FROM ${BASE_IMAGE} AS torch-base

ARG DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION

SHELL ["/bin/bash", "-lc"]
WORKDIR /opt/build

ENV CUDA_HOME=/usr/local/cuda
ENV CUDA_PATH=/usr/local/cuda
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PIP_ROOT_USER_ACTION=ignore
ENV CCACHE_DIR=/root/.cache/ccache
ENV CCACHE_MAXSIZE=50G
ENV CCACHE_COMPILERCHECK=content
ENV CCACHE_SLOPPINESS=time_macros
ENV CCACHE_BASEDIR=/opt/build
ENV CC=gcc
ENV CXX=g++
ENV CUDAHOSTCXX=g++
ENV CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache"
ENV TORCH_CUDA_ARCH_LIST=12.1a
ENV MAX_JOBS=4
ENV CMAKE_BUILD_PARALLEL_LEVEL=4
ENV PATH=/usr/lib/ccache:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# Record the pristine NGC Python package set before this stage installs anything, so the
# protection snapshot can prove no inherited package was replaced by a build step.
RUN python3 - <<'PY' > /opt/build/ngc-pristine-packages.txt
import importlib.metadata as md
from packaging.utils import canonicalize_name

seen = {}
for dist in md.distributions():
    name = dist.metadata.get("Name")
    if name:
        seen.setdefault(canonicalize_name(name.strip()), dist.version)
print("\n".join(f"{name}=={version}" for name, version in sorted(seen.items())))
PY

RUN apt-get update && apt-get install -y --no-install-recommends \
    bc \
    build-essential \
    ca-certificates \
    ccache \
    cmake \
    curl \
    git \
    libgl1 \
    libglib2.0-0 \
    ninja-build \
    patchelf \
    python${PYTHON_VERSION} \
    python${PYTHON_VERSION}-dev \
    python${PYTHON_VERSION}-venv \
    python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python3 \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python \
    && test "$(command -v gcc)" = /usr/lib/ccache/gcc \
    && test "$(command -v g++)" = /usr/lib/ccache/g++ \
    && ccache --version

# Protect every NGC package at its exact version except the reviewed released list,
# which the application resolver may move forward (NGC version is the floor).
COPY docker/base-released-packages.txt /opt/build/base-released-packages.txt
COPY docker/snapshot-base-packages.py /opt/build/snapshot-base-packages.py
RUN python -c 'from importlib.metadata import version; print("NGC MSLK:", version("mslk"))' \
    && python /opt/build/snapshot-base-packages.py --released /opt/build/base-released-packages.txt --pristine /opt/build/ngc-pristine-packages.txt --out-dir /opt/build

FROM torch-base AS repositories

ARG STABLE_DIFFUSION_REPO
ARG STABLE_DIFFUSION_COMMIT
ARG GENERATIVE_MODELS_REPO
ARG GENERATIVE_MODELS_COMMIT
ARG K_DIFFUSION_REPO
ARG K_DIFFUSION_COMMIT
ARG BLIP_REPO
ARG BLIP_COMMIT

COPY patches /opt/build/patches
COPY docker/apply-local-patches.py /opt/build/apply-local-patches.py

# The companion repositories at their pinned commits, patched, without what the app never reads: git data and README
# media (297 of 305 MB). A stage of its own, so an app source change neither clones them again nor needs GitHub.
RUN mkdir -p repositories \
    && cd repositories \
    && git clone --filter=blob:none "${STABLE_DIFFUSION_REPO}" stable-diffusion-stability-ai \
    && git -c advice.detachedHead=false -C stable-diffusion-stability-ai checkout --quiet "${STABLE_DIFFUSION_COMMIT}" \
    && git clone --filter=blob:none "${GENERATIVE_MODELS_REPO}" generative-models \
    && git -c advice.detachedHead=false -C generative-models checkout --quiet "${GENERATIVE_MODELS_COMMIT}" \
    && git clone --filter=blob:none "${K_DIFFUSION_REPO}" k-diffusion \
    && git -c advice.detachedHead=false -C k-diffusion checkout --quiet "${K_DIFFUSION_COMMIT}" \
    && git clone --filter=blob:none "${BLIP_REPO}" BLIP \
    && git -c advice.detachedHead=false -C BLIP checkout --quiet "${BLIP_COMMIT}" \
    && python /opt/build/apply-local-patches.py \
    && rm -r */.git stable-diffusion-stability-ai/assets generative-models/assets BLIP/BLIP.gif BLIP/demo.ipynb

# The engine of image-to-video (modules/video, docs/gb10/VIDEO.md): ComfyUI's model code without its web page, the packages
# that only it needs in a folder that only it sees, and modules/video/speed as its one custom node.
FROM torch-base AS video-engine

ARG COMFYUI_REPO
ARG COMFYUI_COMMIT

COPY docker/requirements-video-engine.txt /opt/build/requirements-video-engine.txt
RUN --mount=type=cache,id=gb10-global-pip,target=/root/.cache/pip,sharing=locked \
    git init -q ComfyUI \
    && cd ComfyUI \
    && git fetch -q --depth 1 "${COMFYUI_REPO}" "${COMFYUI_COMMIT}" \
    && git -c advice.detachedHead=false checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${COMFYUI_COMMIT}" \
    && rm -rf .git tests tests-unit script_examples blueprints docs custom_nodes/* models input output \
    && ln -s ../../../modules/video/speed custom_nodes/gb10_speed \
    && mkdir no-web-page \
    && echo 'No web page here.' > no-web-page/index.html \
    && python -m pip install --no-deps --only-binary :all: --target packages -r /opt/build/requirements-video-engine.txt

FROM torch-base AS video-kernels

COPY modules/video/speed/build.sh speed/
COPY modules/video/speed/kernels speed/kernels
RUN PATH="${CUDA_HOME}/bin:${PATH}" speed/build.sh /opt/build/kernels.so

FROM torch-base AS source

# The build context is an allowlist (.dockerignore), so the app tree holds tracked runtime sources only.
# docker/ and patches/ are build inputs that explicit COPY steps take; drop them from the app tree.
COPY . /opt/build/stable-diffusion-webui
RUN rm -r stable-diffusion-webui/docker stable-diffusion-webui/patches

FROM torch-base AS wheelbuilder

ARG DEBIAN_FRONTEND=noninteractive
ARG CLIP_PACKAGE_URL
ARG DCTORCH_VERSION

WORKDIR /opt/build/stable-diffusion-webui

RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup
ENV CARGO_HOME=/opt/cargo
ENV CARGO_TARGET_DIR=/root/.cache/cargo-target
ENV PATH=/usr/lib/ccache:/opt/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN curl https://sh.rustup.rs -sSf | bash -s -- -y --profile minimal --default-toolchain stable

COPY requirements_versions.txt /opt/build/requirements-image.txt
COPY docker/requirements-sd-webui-controlnet-image.txt /opt/build/requirements-sd-webui-controlnet-image.txt
COPY docker/render-resolved-requirements.py /opt/build/render-resolved-requirements.py
COPY docker/prepare-resolver-input.py /opt/build/prepare-resolver-input.py
COPY docker/create-protected-package-stubs.py /opt/build/create-protected-package-stubs.py
COPY docker/patch-headless-opencv-wheels.py /opt/build/patch-headless-opencv-wheels.py
COPY docker/assert-resolved-package.py /opt/build/assert-resolved-package.py

# Builder-stage wheel doctrine:
# - resolve the full dependency closure once against the inherited NVIDIA package set
# - exclude every protected NVIDIA-provided direct package from the app resolver input and
#   represent the exact NVIDIA versions with resolver stubs; stubs declare only their
#   requirements on released packages, which avoids rejecting internally tested NGC
#   combinations because of stale metadata while still capping released versions
# - released packages resolve to the newest version that satisfies A1111, every stub that
#   declares a requirement on them (requested explicitly), the protected pins, and the NGC floor
# - prebuild wheels for the full resolved closure in this throwaway stage
# - tokenizers follows the current Transformers-compatible range, but must not fall
#   below the known-good GB10 floor or fall back to an sdist/Rust build
# - the legacy browser UI dependency has been moved out of the base image.
#   API/headless builds must resolve and run without the browser UI package.
RUN --mount=type=cache,id=gb10-global-pip,target=/root/.cache/pip,sharing=locked \
    rustc --version \
    && cargo --version \
    && python /opt/build/prepare-resolver-input.py --source /opt/build/requirements-image.txt --target /opt/build/requirements-resolver.txt --wheel-dir /opt/build/resolve-wheel-overrides --include /opt/build/requirements-sd-webui-controlnet-image.txt --protected-constraints-file /opt/build/base-python-protected-constraints.txt \
    && python /opt/build/patch-headless-opencv-wheels.py --requirements /opt/build/requirements-resolver.txt --wheel-dir /opt/build/resolve-wheel-overrides \
    && python /opt/build/create-protected-package-stubs.py --constraints /opt/build/base-python-protected-constraints.txt --wheel-dir /opt/build/protected-resolver-stubs --requirements-out /opt/build/protected-resolver-stubs.txt --released-floors /opt/build/base-python-released-floors.txt --dependents-out /opt/build/protected-resolver-dependents.txt \
    && python -m venv /opt/build/resolver-venv \
    && python -m pip --python /opt/build/resolver-venv install --force-reinstall -c /opt/build/base-python-protected-constraints.txt pip \
    && /opt/build/resolver-venv/bin/python -m pip install --no-deps --no-index -r /opt/build/protected-resolver-stubs.txt \
    && /opt/build/resolver-venv/bin/python -m pip install --dry-run --report /opt/build/report.json -c /opt/build/base-python-protected-constraints.txt -c /opt/build/base-python-released-floors.txt -r /opt/build/requirements-resolver.txt -r /opt/build/protected-resolver-dependents.txt \
    && python /opt/build/assert-resolved-package.py --package transformers --min-version 5.7.0 \
    && python /opt/build/assert-resolved-package.py --package tokenizers --min-version 0.22.2 --require-wheel \
    && python /opt/build/assert-resolved-package.py --package huggingface-hub --min-version 1.13.0 \
    && python /opt/build/assert-resolved-package.py --package mediapipe --absent \
    && python /opt/build/assert-resolved-package.py --package controlnet_aux --min-version 0.0.9 \
    && python /opt/build/assert-resolved-package.py --package depth_anything --min-version 2024.1.22.0 \
    && python /opt/build/assert-resolved-package.py --package depth_anything_v2 --min-version 2024.7.1.0 \
    && python /opt/build/assert-resolved-package.py --package opencv-python --absent \
    && python /opt/build/assert-resolved-package.py --package gradio --absent \
    && python /opt/build/assert-resolved-package.py --package gradio-client --absent \
    && python /opt/build/render-resolved-requirements.py
RUN --mount=type=cache,id=gb10-global-pip,target=/root/.cache/pip,sharing=locked \
    --mount=type=cache,id=gb10-global-ccache,target=/root/.cache/ccache,sharing=locked \
    --mount=type=cache,target=/opt/cargo/registry \
    --mount=type=cache,target=/opt/cargo/git \
    --mount=type=cache,target=/root/.cache/cargo-target \
    ccache --set-config=max_size=${CCACHE_MAXSIZE} \
    && ccache --set-config=compiler_check=${CCACHE_COMPILERCHECK} \
    && ccache --set-config=sloppiness=${CCACHE_SLOPPINESS} \
    && ccache --zero-stats \
    && export MAX_JOBS="$(nproc)" \
    && test "$(command -v gcc)" = /usr/lib/ccache/gcc \
    && test "$(command -v g++)" = /usr/lib/ccache/g++ \
    && printf '[ccache] compiler wrappers: CC=%s CXX=%s CUDAHOSTCXX=%s CMAKE_ARGS=%s\n' "$CC" "$CXX" "$CUDAHOSTCXX" "$CMAKE_ARGS" \
    && python -m pip wheel --no-deps --prefer-binary --find-links=/opt/build/resolve-wheel-overrides --wheel-dir /opt/wheels -r /opt/build/requirements-resolved.txt \
    && for wheel in /opt/build/resolve-wheel-overrides/*.whl; do cmp "${wheel}" "/opt/wheels/${wheel##*/}"; done \
    && test -n "${CLIP_PACKAGE_URL}" \
    && python -m pip wheel --no-deps --no-build-isolation --wheel-dir /opt/wheels "${CLIP_PACKAGE_URL}" \
    && python -m pip wheel --no-deps --wheel-dir /opt/wheels "dctorch==${DCTORCH_VERSION}" \
    && ls -1 /opt/wheels/clip-*.whl /opt/wheels/dctorch-*.whl \
    && ccache --show-stats --verbose



FROM torch-base AS runtime

ARG DEBIAN_FRONTEND=noninteractive
ARG A1111_UID=2323
ARG A1111_GID=2323

WORKDIR /opt/stable-diffusion-webui

RUN apt-get update && apt-get install -y --no-install-recommends \
    gosu \
    util-linux \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid ${A1111_GID} a1111 \
    && useradd --uid ${A1111_UID} --gid ${A1111_GID} --create-home --shell /bin/bash a1111

COPY docker/hf-cache/openai-clip-vit-large-patch14 /opt/gb10/hf-cache/openai-clip-vit-large-patch14
COPY docker/check-protected-stack.py /usr/local/bin/gb10-a1111-check-protected-stack
COPY docker/patch-controlnet-aux-compat.py /usr/local/bin/gb10-a1111-patch-controlnet-aux-compat-v2
COPY docker/patch-kornia-torch-jit-compat.py /usr/local/bin/gb10-a1111-patch-kornia-torch-jit-compat

# Container-owned environment doctrine:
# - do not let upstream webui.sh create/manage its own venv here
# - do not let upstream launch bootstrap replace the CUDA-base + PyTorch package set
# - protect every package inherited from the NVIDIA base image from application deps
#   and fail the build if A1111 requires an incompatible replacement; released packages
#   are replaced only by newer resolved versions whose declared requirements all hold
# - do install the repo-owned A1111 dependency closure from requirements_versions.txt
#   as normal application dependencies; render-resolved-requirements.py already failed the
#   wheelbuilder stage if that resolved closure contained any protected base package
# - install before the app tree arrives, so an app source change does not repeat it, from wheels that are mounted
#   rather than copied into a layer
RUN --mount=type=cache,id=gb10-global-pip,target=/root/.cache/pip,sharing=locked \
    --mount=type=bind,from=wheelbuilder,source=/opt/wheels,target=/opt/build/wheels \
    --mount=type=bind,from=wheelbuilder,source=/opt/build/requirements-resolved.txt,target=/opt/build/requirements-resolved.txt \
    chmod +x /usr/local/bin/gb10-a1111-check-protected-stack /usr/local/bin/gb10-a1111-patch-controlnet-aux-compat-v2 /usr/local/bin/gb10-a1111-patch-kornia-torch-jit-compat \
    && /usr/local/bin/gb10-a1111-check-protected-stack --snapshot /opt/protected-packages-before.json \
    && python -m pip install --break-system-packages --no-deps --no-index --find-links=/opt/build/wheels -r /opt/build/requirements-resolved.txt \
    && python -m pip install --break-system-packages --no-deps --no-index --find-links=/opt/build/wheels /opt/build/wheels/clip-*.whl dctorch \
    && /usr/local/bin/gb10-a1111-patch-controlnet-aux-compat-v2 \
    && /usr/local/bin/gb10-a1111-patch-kornia-torch-jit-compat
# The controller page needs Flask on top; A1111 brings the rest. The check fails the build when they do not fit each other.
COPY docker/requirements-controller.txt /opt/build/requirements-controller.txt
RUN --mount=type=cache,id=gb10-global-pip,target=/root/.cache/pip,sharing=locked \
    python -m pip install --break-system-packages --no-deps --only-binary :all: -r /opt/build/requirements-controller.txt \
    && python -c "import flask, PIL, numpy, requests"
RUN /usr/local/bin/gb10-a1111-check-protected-stack --compare /opt/protected-packages-before.json --released-floors /opt/build/base-python-released-floors.txt --out /opt/stable-diffusion-webui/PROTECTED_PACKAGES.json

COPY docker/requirements-sd-webui-controlnet-image.txt /opt/build/requirements-sd-webui-controlnet-image.txt
COPY docker/render-build-manifest.py /usr/local/bin/gb10-a1111-render-build-manifest
COPY docker/entrypoint.sh /usr/local/bin/gb10-a1111-entrypoint
COPY docker/launch-a1111.sh /usr/local/bin/gb10-a1111-launch
COPY docker/supervise.py /usr/local/bin/gb10-a1111-supervise
COPY --from=repositories --chown=a1111:a1111 /opt/build/repositories /opt/stable-diffusion-webui/repositories
# The check fails the build when a package of the video engine needs something that this image does not have.
COPY --from=video-engine --chown=a1111:a1111 /opt/build/ComfyUI /opt/stable-diffusion-webui/repositories/ComfyUI
COPY docker/check-video-packages.py /opt/build/check-video-packages.py
RUN PYTHONPATH=/opt/stable-diffusion-webui/repositories/ComfyUI/packages python /opt/build/check-video-packages.py /opt/stable-diffusion-webui/repositories/ComfyUI/packages
COPY --from=source --chown=a1111:a1111 /opt/build/stable-diffusion-webui /opt/stable-diffusion-webui
COPY --from=video-kernels --chown=a1111:a1111 /opt/build/kernels.so /opt/stable-diffusion-webui/modules/video/speed/kernels.so

# The runtime user owns the app tree: the copies above arrive owned, and a chown -R would store every file again.
# Precompile the app's bytecode as that user (forced, so no stale bytecode can survive) so the container never
# compiles at start. Timestamp pycs stay valid because nothing modifies these sources after this layer.
RUN chmod +x /usr/local/bin/gb10-a1111-render-build-manifest /usr/local/bin/gb10-a1111-entrypoint /usr/local/bin/gb10-a1111-launch /usr/local/bin/gb10-a1111-supervise \
    && /usr/local/bin/gb10-a1111-render-build-manifest \
    && cd /opt/stable-diffusion-webui \
    && mkdir -p tmp cache models \
    && chown a1111:a1111 . tmp cache models BUILD_MANIFEST.txt BUILD_MANIFEST.json PROTECTED_PACKAGES.json \
    && gosu a1111 python -m compileall -q -f -j 0 --invalidation-mode timestamp webui.py launch.py modules controller scripts repositories extensions-builtin

ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV A1111_HOME=/opt/stable-diffusion-webui
ENV GB10_A1111_CLIP_VIT_LARGE_PATCH14_PATH=/opt/gb10/hf-cache/openai-clip-vit-large-patch14
ENV A1111_RUN_AS_USER=a1111
ENV COMMANDLINE_ARGS=
# stdout is a pipe in the container: unbuffered, log lines reach `docker logs` when written, in order with stderr.
ENV PYTHONUNBUFFERED=1
# Bare containers keep downloaded models in app cache. gb10/run.sh sets the hub and model cache paths to the
# central stores so those weights survive container replacement and can be shared with other deployments.
ENV TORCH_HOME=/opt/stable-diffusion-webui/cache/torch
ENV HF_HOME=/opt/stable-diffusion-webui/cache/huggingface

EXPOSE 7860 8871
ENTRYPOINT ["/usr/local/bin/gb10-a1111-entrypoint"]
