from pathlib import Path

COMPILE = "python -m compileall -q -f -j 0 --invalidation-mode timestamp webui.py launch.py modules controller scripts repositories extensions-builtin"


def test_runtime_stage_precompiles_app_bytecode_as_the_runtime_user():
    dockerfile = Path("Dockerfile").read_text(encoding="utf8")
    runtime = dockerfile[dockerfile.index("FROM torch-base AS runtime"):]

    compile_at = runtime.index(COMPILE)
    # Compiled after the app tree and the patched companion repositories arrived, owned by the runtime user ...
    for source in ("--from=source --chown=a1111:a1111 /opt/build/stable-diffusion-webui /opt/stable-diffusion-webui",
                   "--from=repositories --chown=a1111:a1111 /opt/build/repositories /opt/stable-diffusion-webui/repositories"):
        assert runtime.index(f"COPY {source}\n") < compile_at
    # ... from the app root, by that user, so that the pycs need no chown (which would store the whole tree again).
    step = runtime[runtime.rindex("\nRUN ", 0, compile_at):runtime.index("\n\n", compile_at)]
    assert step.index("&& cd /opt/stable-diffusion-webui") < step.index("&& gosu a1111 " + COMPILE)
    assert "&& chown -R" not in runtime
    # Nothing after that layer rewrites app sources (which would invalidate the timestamp pycs).
    assert "RUN " not in runtime[compile_at:]


def test_an_app_source_change_repeats_neither_the_dependency_install_nor_the_clones():
    stages = {}
    for stage in Path("Dockerfile").read_text(encoding="utf8").split("\nFROM ")[1:]:
        stages[stage.split("\n", 1)[0].split(" AS ")[1]] = stage
    assert [name for name, stage in stages.items() if "\nCOPY . " in stage] == ["source"]
    runtime = stages["runtime"]
    assert runtime.index("pip install") < runtime.index("COPY --from=repositories") < runtime.index("COPY --from=source")
