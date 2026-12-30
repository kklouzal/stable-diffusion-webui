#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-gb10-a1111-latest}"
PORT="${PORT:-7860}"
CONTROLLER_PORT="${CONTROLLER_PORT:-8871}"
DOCKER_BIN="${DOCKER_BIN:-/usr/bin/docker}"
BASE_URL="${BASE_URL:-http://127.0.0.1:${PORT}}"
# Scripts the deployment must load (names as /sdapi/v1/scripts lists them, in txt2img or img2img), comma-separated:
# the owned extensions' and the host-installed third-party ones'. A missing one means an extension failed to load.
EXPECTED_SCRIPTS="${EXPECTED_SCRIPTS:-controlnet,incantations,dynamic thresholding (cfg scale fix),teacache,openclaw multi-sampler,openclaw denoise ramp,tiled diffusion,tiled vae,ultimate sd upscale,detail daemon}"
# Seconds to wait for the startup warm-up (OPENCLAW_WARMUP) to finish: it holds queue_lock, which the precision-map
# check below also takes.
WARMUP_TIMEOUT="${WARMUP_TIMEOUT:-900}"

# The warm-up's outcome is reported, not checked: a failed or skipped warm-up is not a deploy failure (the server's log
# holds the traceback). Only a warm-up still running after WARMUP_TIMEOUT fails, since it blocks every generation.
python3 - "${BASE_URL}" "${WARMUP_TIMEOUT}" <<'PY'
import json
import sys
import time
import urllib.request

url = sys.argv[1].rstrip('/') + '/sdapi/v1/openclaw/warmup'
deadline = time.monotonic() + float(sys.argv[2])
while True:
    with urllib.request.urlopen(url, timeout=30) as response:
        status = json.loads(response.read())
    if status.get('state') not in ('pending', 'running'):
        break
    if time.monotonic() >= deadline:
        raise SystemExit(f'/sdapi/v1/openclaw/warmup: still {status.get("state")} after {sys.argv[2]} s')
    time.sleep(2)
state = status.get('state')
if state in ('failed', 'skipped'):
    print(f'WARNING: /sdapi/v1/openclaw/warmup: {state}: {status.get("error")}', file=sys.stderr)
print(f'/sdapi/v1/openclaw/warmup: {state} (mode={status.get("mode")}, seconds={status.get("seconds")})')
PY

python3 - "${BASE_URL}" "${EXPECTED_SCRIPTS}" <<'PY'
import json
import sys
import urllib.request

base_url = sys.argv[1].rstrip('/')
expected_scripts = {name.strip() for name in sys.argv[2].split(',') if name.strip()}

for path in (
    '/sdapi/v1/progress?skip_current_image=true',
    '/sdapi/v1/sd-models',
    '/sdapi/v1/scripts',
    '/sdapi/v1/openclaw/precision-map',
    '/sdapi/v1/openclaw/vae-decode-graphs',
):
    url = base_url + path
    with urllib.request.urlopen(url, timeout=30) as response:
        body = response.read()
        content_type = response.headers.get('content-type', '')
        if response.status != 200:
            raise SystemExit(f'{path}: HTTP {response.status}')
        if 'application/json' not in content_type:
            raise SystemExit(f'{path}: expected JSON, got {content_type!r}')
        payload = json.loads(body)
    if path.startswith('/sdapi/v1/sd-models'):
        if not isinstance(payload, list):
            raise SystemExit(f'{path}: expected model list')
        print(f'{path}: ok ({len(payload)} models)')
    elif path == '/sdapi/v1/scripts':
        if not isinstance(payload, dict) or not all(isinstance(payload.get(tab), list) for tab in ('txt2img', 'img2img')):
            raise SystemExit(f'{path}: expected txt2img and img2img script lists')
        missing = sorted(expected_scripts - set(payload['txt2img']) - set(payload['img2img']))
        if missing:
            raise SystemExit(f'{path}: expected scripts not loaded: {", ".join(missing)}')
        print(f'{path}: ok ({len(expected_scripts)} expected scripts loaded)')
    elif path.startswith('/sdapi/v1/openclaw/precision-map'):
        summary = payload.get('summary', {}) if isinstance(payload, dict) else {}
        if not isinstance(payload, dict) or not payload.get('ok') or 'checkpoint' not in payload or 'precision' not in summary:
            raise SystemExit(f'{path}: expected initialized precision diagnostics payload')
        print(f'{path}: ok (checkpoint={payload.get("checkpoint", {}).get("title")}, precision={summary.get("precision")})')
    elif path.startswith('/sdapi/v1/openclaw/vae-decode-graphs'):
        if not isinstance(payload, dict) or 'enabled' not in payload or 'cache_size' not in payload:
            raise SystemExit(f'{path}: expected VAE decode graph status payload')
        print(f'{path}: ok (enabled={payload.get("enabled")}, cache_size={payload.get("cache_size")})')
    else:
        print(f'{path}: ok (progress={payload.get("progress")})')
PY

# An older image, deployed to go back, may lack a part; only what the image has is checked.
image_has() {  # $1 path in the app folder
  sudo "${DOCKER_BIN}" exec "${CONTAINER_NAME}" test -e "/opt/stable-diffusion-webui/$1"
}

if image_has controller/app.py; then
  # The page itself, and its answer after it has asked A1111.
  curl -fsS --max-time 30 --retry 10 --retry-connrefused --retry-delay 1 -o /dev/null "http://127.0.0.1:${CONTROLLER_PORT}/"
  curl -fsS --max-time 60 "http://127.0.0.1:${CONTROLLER_PORT}/api/video/options" | grep -q '"ok": *true'
  echo "controller page: ok (port ${CONTROLLER_PORT})"
else
  echo "controller page: not in this image"
fi

# The video engine. Asking for its models has it start and set up the usual one, which takes no GPU memory; then it is
# stopped again.
if image_has modules/video; then
python3 - "${BASE_URL}" <<'PY'
import json
import sys
import time
import urllib.error
import urllib.request

api = sys.argv[1].rstrip('/') + '/sdapi/v1/video/'


def ask(path, method='GET'):
    with urllib.request.urlopen(urllib.request.Request(api + path, method=method), timeout=60) as response:
        return json.loads(response.read())


available = [model['id'] for model in ask('models')['models'] if model['available']]
print(f'/sdapi/v1/video/models: ok (downloaded: {", ".join(available) or "none"})')
deadline = time.monotonic() + 200
while available:
    status = ask('jobs')
    error = status['engine_error']
    if error and error.startswith('Not enough free memory'):
        print(f'WARNING: video engine not checked: {error}', file=sys.stderr)
        break
    if error:
        raise SystemExit(f'video engine: {error}')
    if status['engine_prepared'] or status['loaded_model']:
        print('video engine: ok')
        break
    if time.monotonic() >= deadline:
        print('WARNING: video engine not checked: the GPU was busy all the time', file=sys.stderr)  # a failed start gives an error
        break
    time.sleep(1)
    ask('models')  # it does not start while a picture is made
try:
    ask('unload', 'POST')
except urllib.error.HTTPError as error:
    if error.code != 409:  # somebody is making a video already
        raise
PY
else
  echo "video engine: not in this image"
fi

# As the app's UID/GID: the Triton kernels this check compiles land in the mounted compile cache, which must stay
# writable by the app (a root exec would leave root-owned entries there).
sudo "${DOCKER_BIN}" exec -i -u 2323:2323 "${CONTAINER_NAME}" python - <<'PY'
import importlib.util
import sys

import torch

print(f'python: {sys.version.split()[0]}')
print(f'torch: {torch.__version__} cuda={torch.cuda.is_available()}')
if not torch.cuda.is_available():
    raise SystemExit('torch cannot use a CUDA device in the container (started without --gpus, or a driver problem)')
print(f'cuda device: {torch.cuda.get_device_name(0)}')

required = ['triton', 'transformers', 'torchao', 'mslk']
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f'missing required modules: {", ".join(missing)}')

# torchaudio is intentionally optional/absent for the NGC runtime unless
# a real A1111 or mounted-extension runtime import requirement is discovered.
if importlib.util.find_spec('torchaudio') is not None:
    raise SystemExit('torchaudio is present; NGC lane expects it to stay absent so app deps cannot replace torch')
print('torchaudio optional absent: ok')

optional_absent = [name for name in ['xformers'] if importlib.util.find_spec(name) is None]
if optional_absent:
    print(f'optional absent: {", ".join(optional_absent)}')


from torchao.prototype.mx_formats.inference_workflow import MXDynamicActivationMXWeightConfig, NVFP4DynamicActivationNVFP4WeightConfig
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
from torchao.quantization import quantize_

layer = torch.nn.Linear(1024, 1024, bias=False).cuda().bfloat16().eval()
quantize_(
    layer,
    config=MXDynamicActivationMXWeightConfig(
        activation_dtype=torch.float8_e4m3fn,
        weight_dtype=torch.float8_e4m3fn,
        kernel_preference=KernelPreference.AUTO,
    ),
    filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear),
)
sample = torch.randn(1, 1024, device='cuda', dtype=torch.bfloat16)
out = layer(sample)
torch.cuda.synchronize()
if out.dtype != torch.bfloat16 or not torch.isfinite(out).all():
    raise SystemExit('MXFP8 TorchAO/MSLK smoke failed')
print('mxfp8 torchao/mslk: ok')

nvfp4_layer = torch.nn.Linear(1024, 1024, bias=False).cuda().bfloat16().eval()
quantize_(
    nvfp4_layer,
    config=NVFP4DynamicActivationNVFP4WeightConfig(
        use_dynamic_per_tensor_scale=True,
        use_triton_kernel=True,
    ),
    filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear),
    device=torch.device('cuda'),
)
nvfp4_out = nvfp4_layer(sample)
torch.cuda.synchronize()
if nvfp4_out.dtype != torch.bfloat16 or not torch.isfinite(nvfp4_out).all():
    raise SystemExit('NVFP4 TorchAO/MSLK smoke failed')
print('nvfp4 torchao/mslk: ok')

# A1111 application modules are intentionally not imported here: API and
# sampler/model modules require the normal WebUI bootstrap (opts, model state,
# and hijack setup). Product diagnostics above are exercised through the
# initialized candidate server instead.
print('container dependencies: ok')
PY
