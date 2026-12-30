import os
import re
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("model_dir_state", ["missing", "bare", "mounted"])
def test_entrypoint_preserves_shared_vaeapprox_ownership(tmp_path, model_dir_state):
    app_dir = tmp_path / "app home"
    models_dir = app_dir / "models"
    vae_dir = models_dir / "VAE-approx"
    if model_dir_state != "missing":
        vae_dir.mkdir(parents=True)
        (vae_dir / "weights.pt").write_bytes(b"existing model")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ownership_log = tmp_path / "ownership.log"
    commands = {
        "chown": 'printf "chown %s\\n" "$*" >> "$OWNERSHIP_LOG"',
        "mountpoint": 'exit "$MOUNTPOINT_STATUS"',
        "gosu": 'shift\nexec "$@"',
    }
    for name, script in commands.items():
        path = bin_dir / name
        path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + script + "\n", encoding="utf-8")
        path.chmod(0o755)

    subprocess.run(
        ["bash", "docker/entrypoint.sh", "true"],
        check=True,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "A1111_HOME": str(app_dir),
            "A1111_RUN_AS_USER": "a1111",
            "MOUNTPOINT_STATUS": "0" if model_dir_state == "mounted" else "32",
            "OWNERSHIP_LOG": str(ownership_log),
        },
    )

    assert vae_dir.is_dir()
    assert (models_dir / "ControlNet").is_dir()
    ownership = ownership_log.read_text(encoding="utf-8")
    if model_dir_state == "mounted":
        assert str(vae_dir) not in ownership
        assert (vae_dir / "weights.pt").read_bytes() == b"existing model"
    else:
        assert any(line.startswith("chown -R ") and line.endswith(str(vae_dir)) for line in ownership.splitlines())


@pytest.mark.parametrize("video_service", ["1", "0"])
def test_the_video_service_starts_beside_the_webui(tmp_path, video_service):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    started = tmp_path / "started.log"
    for name, script in {"chown": "exit 0", "mountpoint": "exit 0", "gosu": 'echo "$*" >> "$STARTED"'}.items():
        (bin_dir / name).write_text("#!/usr/bin/env bash\n" + script + "\n", encoding="utf-8")
        (bin_dir / name).chmod(0o755)

    subprocess.run(["bash", "-c", "bash docker/entrypoint.sh; sleep 0.3"], check=True,
                   env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "A1111_HOME": str(tmp_path / "app"), "STARTED": str(started), "VIDEO_SERVICE": video_service})

    expected = {"a1111:a1111 /usr/local/bin/gb10-a1111-launch"}
    if video_service == "1":
        expected.add("a1111:a1111 /usr/local/bin/gb10-a1111-launch-video")
    assert set(started.read_text(encoding="utf-8").splitlines()) == expected


def test_bare_container_start_uses_the_api_only_launcher_default():
    entrypoint = Path("docker/entrypoint.sh").read_text(encoding="utf-8")
    launcher = Path("docker/launch-a1111.sh").read_text(encoding="utf-8")

    # The launcher owns the default flags; the entrypoint must not shadow them with a partial set.
    assert not re.search(r"^\s*(export\s+)?COMMANDLINE_ARGS=", entrypoint, re.MULTILINE)
    default = launcher.split('COMMANDLINE_ARGS="${COMMANDLINE_ARGS:-', 1)[1].split('}"', 1)[0]
    for flag in ("--nowebui", "--api", "--listen", "--dtype bfloat16"):
        assert flag in default


def test_run_sh_leaves_the_default_flags_to_the_image_launcher():
    run = Path("gb10/run.sh").read_text(encoding="utf-8")

    # One copy of the default flag string: run.sh passes an empty override (the launcher default applies, with
    # --port from A1111_PORT) unless the operator sets COMMANDLINE_ARGS.
    assert '-e COMMANDLINE_ARGS="${COMMANDLINE_ARGS:-}"' in run
    assert '-e A1111_PORT="${PORT}"' in run
    assert "--nowebui" not in run


def test_runtime_image_runs_python_unbuffered():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    runtime = dockerfile[dockerfile.index("FROM torch-base AS runtime"):]

    assert "\nENV PYTHONUNBUFFERED=1\n" in runtime
