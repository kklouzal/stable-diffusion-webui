#!/usr/bin/env bash
# Runs the image-to-video service (video/service.py) beside A1111 and starts it again when it ends, so that neither can
# take the other down. It ends with the container.
set -euo pipefail

# When the machine runs out of memory, the video engine goes before the webui or anything else.
echo 1000 > /proc/self/oom_score_adj

# Packages for these processes only. The allocator setting is meant for A1111: the engine brings its own allocator.
export PYTHONPATH=/opt/video/packages
unset PYTORCH_ALLOC_CONF
if [[ -n "${VIDEO_TZ:-}" ]]; then
  export TZ="${VIDEO_TZ}"  # the output folders are named by the local date
fi

cd /opt/video
while true; do
  status=0
  python service.py || status=$?
  echo "The video service ended with status ${status}; starting it again" >&2
  sleep 5
done
