import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "controller"))
import app


_a1111_is_loading = app.a1111_is_loading


@pytest.fixture(autouse=True)
def _a1111_is_loaded(monkeypatch):
    """No test waits for, or connects to, an A1111 on this machine."""
    monkeypatch.setattr(app, "a1111_is_loading", lambda: False)


@pytest.fixture
def really_loading():
    return _a1111_is_loading


@pytest.fixture(autouse=True)
def _isolate_controller_files(monkeypatch, tmp_path_factory):
    """Point every controller state file and the LoRA root at a per-test temp dir.

    Code under test (e.g. the automatic _FIX cleanup after a conversion) reads and rewrites the controller
    state, presets and normalization index; a test must never reach the live state/ directory or LoRA folder.
    """
    root = tmp_path_factory.mktemp("controller-files")
    state_dir = Path(app.STATE_DIR)
    for name, value in list(vars(app).items()):
        if isinstance(value, Path) and name.isupper() and (value == state_dir or state_dir in value.parents):
            monkeypatch.setattr(app, name, root / "state" / value.relative_to(state_dir))
    (root / "state").mkdir(exist_ok=True)
    monkeypatch.setattr(app, "A1111_LORA_ROOT", root / "Lora")
