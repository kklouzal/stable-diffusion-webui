#!/usr/bin/env bash
# Starts the image-to-video service, replacing the one that runs. A replacement that does not answer is removed and the
# previous container is started again. The service answers on this machine only (the controller is its client), and holds
# no GPU memory until the first video.
set -euo pipefail

DOCKER_BIN="${DOCKER_BIN:-/usr/bin/docker}"
CONTAINER_NAME="${CONTAINER_NAME:-gb10-a1111-video}"
HOST_ROOT="${HOST_ROOT:-/opt/gb10/stable-diffusion}"
VIDEO_MODEL_ROOT="${VIDEO_MODEL_ROOT:-/models/local/stable-diffusion/Video}"
VIDEO_OUTPUT_ROOT="${VIDEO_OUTPUT_ROOT:-${HOST_ROOT}/Outputs/img2vid-videos}"
VIDEO_IDLE_SECONDS="${VIDEO_IDLE_SECONDS:-600}"  # the engine stops after this long without a video
VIDEO_KEEP_FREE_GB="${VIDEO_KEEP_FREE_GB:-20}"   # memory the engine leaves to other programs
PORT="${PORT:-7861}"
CPUSET_CPUS="${CPUSET_CPUS:-5-9,15-19}"
READY_TIMEOUT="${READY_TIMEOUT:-60}"
: "${IMAGE_TAG:?set IMAGE_TAG to an image built by gb10/video-build.sh}"
PREVIOUS_NAME="${CONTAINER_NAME}-previous"

docker_() { sudo "${DOCKER_BIN}" "$@"; }
exists() { [[ -n "$(docker_ ps -aq --filter "name=^/$1\$")" ]]; }

IMAGE_ID="$(docker_ image inspect "${IMAGE_TAG}" --format '{{.Id}}')"
if [[ ! -d "${VIDEO_MODEL_ROOT}" ]]; then
  echo "ERROR: no video models at ${VIDEO_MODEL_ROOT}" >&2
  exit 1
fi
if [[ ! -d "$(dirname "${VIDEO_OUTPUT_ROOT}")" ]]; then
  echo "ERROR: no folder for ${VIDEO_OUTPUT_ROOT} (NAS not mounted?)" >&2
  exit 1
fi
sudo mkdir -p "${VIDEO_OUTPUT_ROOT}"
if ! sudo setpriv --reuid=2323 --regid=2323 --clear-groups test -w "${VIDEO_OUTPUT_ROOT}"; then
  echo "ERROR: ${VIDEO_OUTPUT_ROOT} is not writable by the runtime user 2323" >&2
  exit 1
fi
if exists "${PREVIOUS_NAME}"; then
  echo "ERROR: ${PREVIOUS_NAME} exists: an earlier start did not finish. Restore or remove it first." >&2
  exit 1
fi

replaced=0
if exists "${CONTAINER_NAME}"; then
  docker_ stop -t 30 "${CONTAINER_NAME}" >/dev/null
  docker_ rename "${CONTAINER_NAME}" "${PREVIOUS_NAME}"
  replaced=1
fi
restore() {
  echo "ERROR: ${CONTAINER_NAME} did not start; its last log lines:" >&2
  docker_ logs --tail 50 "${CONTAINER_NAME}" >&2 || true
  docker_ rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  if (( replaced )); then
    docker_ rename "${PREVIOUS_NAME}" "${CONTAINER_NAME}"
    docker_ start "${CONTAINER_NAME}" >/dev/null
    echo "The previous service runs again." >&2
  fi
}
trap restore ERR

# --oom-score-adj: when the machine runs out of memory, this container is killed before the webui or anything else.
docker_ run -d --init --name "${CONTAINER_NAME}" --restart unless-stopped --gpus all --ipc host --oom-score-adj 1000 \
  --cpuset-cpus "${CPUSET_CPUS}" -p "127.0.0.1:${PORT}:7861" \
  --log-opt max-size=20m --log-opt max-file=3 \
  -e "VIDEO_IDLE_SECONDS=${VIDEO_IDLE_SECONDS}" -e "VIDEO_KEEP_FREE_GB=${VIDEO_KEEP_FREE_GB}" \
  -e "TZ=$(cat /etc/timezone 2>/dev/null || echo UTC)" \
  -v "${VIDEO_MODEL_ROOT}:/models:ro" -v "${VIDEO_OUTPUT_ROOT}:/outputs" "${IMAGE_ID}" >/dev/null
curl -fsS --retry "${READY_TIMEOUT}" --retry-delay 1 --retry-all-errors --max-time 5 -o /dev/null "http://127.0.0.1:${PORT}/video/v1/models" 2>/dev/null

trap - ERR
if (( replaced )); then docker_ rm "${PREVIOUS_NAME}" >/dev/null; fi
echo "Started ${CONTAINER_NAME} from ${IMAGE_TAG} on 127.0.0.1:${PORT}"
