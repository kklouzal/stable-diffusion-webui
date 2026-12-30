#!/usr/bin/env bash
# Builds the image-to-video service (video/) on the NGC PyTorch base the A1111 image uses.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOCKER_BIN="${DOCKER_BIN:-/usr/bin/docker}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.11-py3@sha256:0d31ce7e80cda1b1f07357004530a2f41d6754a6ddae28af508134c63c59fe0b}"

SOURCE_REVISION="$(git -C "${PROJECT_ROOT}" rev-parse HEAD)"
if [[ -n "$(git -C "${PROJECT_ROOT}" status --porcelain -- video)" ]]; then
  SOURCE_REVISION+="-dirty"
fi
IMAGE_TAG="${IMAGE_TAG:-local/gb10-a1111-video:${SOURCE_REVISION:0:8}${SOURCE_REVISION:40}}"

sudo DOCKER_BUILDKIT=1 "${DOCKER_BIN}" build --progress=plain \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  --label "org.opencontainers.image.revision=${SOURCE_REVISION}" \
  --label "org.opencontainers.image.base.name=${BASE_IMAGE%@*}" \
  --label "org.opencontainers.image.base.digest=${BASE_IMAGE#*@}" \
  -t "${IMAGE_TAG}" "${PROJECT_ROOT}/video"
echo "Built ${IMAGE_TAG}"
