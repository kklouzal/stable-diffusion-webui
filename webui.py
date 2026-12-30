from __future__ import annotations

from modules import timer
from modules import initialize_util
from modules import initialize

startup_timer = timer.startup_timer
startup_timer.record("launcher")

initialize.imports()


def create_api(app):
    from modules.api.api import Api
    from modules.call_queue import queue_lock

    api = Api(app, queue_lock)
    return api


def api_only():
    from fastapi import FastAPI
    from modules.shared_cmd_options import cmd_opts

    initialize.initialize()

    # Keep API readiness honest: initialize.initialize() starts model loading in
    # the background, so the server can otherwise accept the first generation
    # while checkpoint/VAE weights are still cold. That presents as a long
    # Generate-to-first-step stall. Wait for the configured startup model here
    # unless the operator explicitly requested lazy startup loading.
    from modules import shared, sd_models
    if not shared.cmd_opts.skip_load_model_at_start:
        sd_models.model_data.get_sd_model()
        startup_timer.record("load startup SD model")

    app = FastAPI()
    initialize_util.setup_middleware(app)

    # before_ui callbacks extend the X/Y/Z axis list (Hypertile, Incantations PAG/SEG/DynThres); they must run before
    # create_api(), whose headless script setup snapshots that list into each X/Y/Z runner (xyz_grid Script.ui).
    from modules import script_callbacks
    script_callbacks.before_ui_callback()

    api = create_api(app)
    # Registers GET /sdapi/v1/openclaw/warmup; with OPENCLAW_WARMUP=generation-last, an app_started callback starts the
    # warm-up replay of the last generation (modules/openclaw_warmup.py).
    from modules import openclaw_warmup
    openclaw_warmup.install(api)
    from modules.video import service as video_service
    video_service.install(api)
    script_callbacks.app_started_callback(None, app)

    print(f"Startup time: {startup_timer.summary()}.")
    api.launch(
        server_name=initialize_util.server_name(),
        port=cmd_opts.port if cmd_opts.port else 7861,
        root_path=f"/{cmd_opts.subpath}" if cmd_opts.subpath else ""
    )


def webui():
    raise SystemExit(
        "The browser UI has been removed from this GB10 fork. "
        "Run with --nowebui --api to start the API/headless server."
    )


if __name__ == "__main__":
    from modules.shared_cmd_options import cmd_opts

    if cmd_opts.nowebui:
        api_only()
    else:
        webui()
