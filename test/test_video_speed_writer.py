"""The video file that is written while the clip is still being decoded (modules/video/speed/writer.py).  Needs the video engine (repositories/ComfyUI) and its packages on PYTHONPATH,
which takes a pytest process of its own."""
import importlib
import sys
import threading
import types
from fractions import Fraction
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
av = pytest.importorskip("av")
options = pytest.importorskip("comfy.options")
SPEED = Path(__file__).resolve().parents[1] / "modules" / "video" / "speed"


@pytest.fixture(scope="module")
def writer():
    if not (SPEED / "kernels.so").is_file():
        pytest.skip("needs the built kernels")
    options.enable_args_parsing(False)
    if not torch.cuda.is_available():
        importlib.import_module("comfy.cli_args").args.cpu = True
    package = types.ModuleType("speed_files")
    package.__path__ = [str(SPEED)]
    sys.modules["speed_files"] = package
    try:
        yield importlib.import_module("speed_files.writer")
    finally:
        for name in [name for name in sys.modules if name.split(".")[0] == "speed_files"]:
            del sys.modules[name]


def decoded(writer, pictures, path):
    video = writer.InputImpl.VideoFromComponents(writer.Types.VideoComponents(images=pictures, audio=None, frame_rate=Fraction(24)), bit_depth=8, color_space="sRGB")
    video.save_to(str(path), format=writer.Types.VideoContainer.MP4, codec=writer.Types.VideoCodec.H264)
    with av.open(str(path)) as file:
        return torch.stack([torch.from_numpy(frame.to_ndarray(format="rgb24")) for frame in file.decode(video=0)])


def test_pictures_in_8_bits_give_the_file_that_the_engine_makes_of_the_same_pictures(writer, tmp_path):
    torch.manual_seed(1)
    clip = torch.rand(9, 64, 96, 3)
    arriving = writer.Arriving()

    def arrive():
        ready = torch.zeros(9, 64, 96, 3, dtype=torch.uint8)
        for count in (4, 9):
            ready[:count] = (clip[:count] * 255).clamp(0, 255).byte()
            arriving.have(ready, count)

    threading.Timer(0.2, arrive).start()
    assert decoded(writer, arriving, tmp_path / "ready.mp4").equal(decoded(writer, clip, tmp_path / "engine.mp4"))


@pytest.mark.parametrize("whole", [True, False])
def test_a_clip_arrives_group_by_group_and_from_the_engine_if_the_decoder_gave_up(writer, monkeypatch, whole):
    monkeypatch.setattr(writer.decoder, "pictures", lambda *given: None)
    monkeypatch.setattr(writer.decoder, "is_ltx", lambda vae: False)
    parts, seen = torch.rand(3, 7, 8, 8), []
    model = types.SimpleNamespace()

    def decode(latent):
        model.finished_frames(parts[:, :4], 0, 7)
        if whole:
            model.finished_frames(parts[:, 4:], 4, 7)
        return parts.movedim(0, -1)[None]  # what the engine would return

    writer.SpeedVideoFile.decode(None, types.SimpleNamespace(first_stage_model=model, decode=decode), lambda pictures, count: seen.append((pictures, count)))
    assert [count for _, count in seen] == [4, 7] and not hasattr(model, "finished_frames")
    last = seen[-1][0]
    assert last.equal((parts.movedim(0, -1) * 255).byte() if whole else parts.movedim(0, -1))
