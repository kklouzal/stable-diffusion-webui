"""Face restoration: restored faces are quantized like the reference GFPGAN/CodeFormer pipeline (basicsr
`tensor2img`, which rounds), and a restorer whose model cannot be loaded or whose inference fails fails the request
instead of silently returning the unrestored image."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test.helpers import load_source, module, stub_modules

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")


@pytest.fixture()
def fr_utils():
    from modules import cache

    stubs = {
        "modules": module("modules", package=True),
        "modules.shared": module("modules.shared", opts=SimpleNamespace(face_restoration_unload=False, face_restoration_model=None), face_restorers=[]),
        "modules.devices": module("modules.devices", torch_gc=lambda: None, cpu=torch.device("cpu")),
        "modules.cache": cache,
    }
    stubs["modules.face_restoration"] = load_source("modules.face_restoration", "modules/face_restoration.py", stubs)
    return load_source("modules.face_restoration_utils", "modules/face_restoration_utils.py", stubs)


class _FakeFaceHelper:
    def __init__(self, faces):
        self.cropped_faces = faces
        self.restored = []

    def clean_all(self):
        self.cleaned = getattr(self, "cleaned", 0) + 1

    def read_image(self, img):
        self.input_img = np.ascontiguousarray(img)

    def get_face_landmarks_5(self, **kwargs):
        pass

    def align_warp_face(self):
        pass

    def add_restored_face(self, face):
        self.restored.append(face)

    def get_inverse_affine(self, _save_path):
        pass

    def paste_faces_to_input_image(self):
        return self.input_img


def _basicsr_tensor2img(tensor, min_max=(-1, 1)):
    """basicsr.utils.img_util.tensor2img(tensor, rgb2bgr=True, min_max=min_max) for a 1x3xHxW tensor."""
    t = tensor.squeeze(0).float().detach().cpu().clamp_(*min_max)
    t = (t - min_max[0]) / (min_max[1] - min_max[0])
    img = cv2.cvtColor(t.numpy().transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
    return (img * 255.0).round().astype(np.uint8)


def test_restored_face_is_rounded_like_the_reference(fr_utils):
    rng = np.random.default_rng(0)
    restored = torch.from_numpy(rng.uniform(-1.1, 1.1, size=(1, 3, 32, 32)).astype(np.float32))
    helper = _FakeFaceHelper([rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)])
    image = rng.integers(0, 256, size=(40, 48, 3), dtype=np.uint8)

    fr_utils.restore_with_face_helper(image, helper, lambda face: restored.clone(), torch.device("cpu"))

    expected = _basicsr_tensor2img(restored)
    assert helper.restored[0].dtype == np.uint8
    assert np.array_equal(helper.restored[0], expected)
    unit = ((restored.squeeze(0).clamp(-1, 1) + 1) / 2).numpy().transpose(1, 2, 0)
    truncated = (cv2.cvtColor(unit, cv2.COLOR_RGB2BGR) * 255.0).astype(np.uint8)
    assert not np.array_equal(truncated, expected)  # the former truncation is ~0.5 LSB darker on average


def test_unloadable_restorer_fails_instead_of_returning_unrestored(fr_utils, tmp_path):
    class Broken(fr_utils.CommonFaceRestoration):
        def name(self):
            return "Broken"

        def get_device(self):
            return torch.device("cpu")

        def load_net(self):
            raise OSError("missing weights")

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="Unable to load Broken face-restoration model: missing weights"):
        Broken(str(tmp_path)).restore_with_helper(image, lambda face: face)


def test_failed_face_inference_fails_instead_of_pasting_the_unrestored_crop(fr_utils):
    helper = _FakeFaceHelper([np.zeros((8, 8, 3), dtype=np.uint8)])

    def broken(face):
        raise RuntimeError("inference failed")

    with pytest.raises(RuntimeError, match="inference failed"):
        fr_utils.restore_with_face_helper(np.zeros((8, 8, 3), dtype=np.uint8), helper, broken, torch.device("cpu"))
    assert helper.restored == []
    assert helper.cleaned == 2  # before detection and in the finally block



def test_face_restoration_reloads_changed_restorer_and_detection_sources(fr_utils, tmp_path, monkeypatch):
    weights = tmp_path / "restorer.pth"
    detector = tmp_path / "detection_Resnet50_Final.pth"
    parser = tmp_path / "parsing_parsenet.pth"
    for path in (weights, detector, parser):
        path.write_bytes(b"first")

    restorer_loads = []
    helper_loads = []

    def load_spandrel_model(path, **kwargs):
        restorer_loads.append(path.read_bytes())
        return SimpleNamespace(model=torch.nn.Identity(), architecture=SimpleNamespace(id="Test", name="Test"))

    def load_helper(device, root):
        assert root == tmp_path
        helper_loads.append((detector.read_bytes(), parser.read_bytes()))
        return SimpleNamespace(face_det=torch.nn.Identity(), face_parse=torch.nn.Identity())

    monkeypatch.setattr(fr_utils, "create_face_helper", load_helper)
    monkeypatch.setattr(fr_utils, "restore_with_face_helper", lambda image, helper, restore_face, device: image)

    class Restorer(fr_utils.CommonFaceRestoration):
        def get_device(self):
            return torch.device("cpu")

        def load_net(self):
            return self.load_spandrel_net(weights, "Test")

    loader = module("modules.modelloader", load_spandrel_model=load_spandrel_model)
    stubs = {"modules": module("modules", package=True, modelloader=loader), "modules.modelloader": loader}
    restorer = Restorer(str(tmp_path), helper_path=tmp_path)
    with stub_modules(stubs):
        for _ in range(2):
            restorer.restore_with_helper(None, None)
        weights.write_bytes(b"second")
        parser.write_bytes(b"updated")
        restorer.restore_with_helper(None, None)

    assert restorer_loads == [b"first", b"second"]
    assert helper_loads == [(b"first", b"first"), (b"first", b"updated")]


@pytest.mark.parametrize(("expected", "actual"), [("GFPGAN", "CodeFormer"), ("CodeFormer", "GFPGAN")])
def test_wrong_face_architecture_is_rejected_before_publication(fr_utils, tmp_path, monkeypatch, expected, actual):
    # An arbitrary or misleading local filename is allowed; only the loaded descriptor identifies its architecture.
    path = tmp_path / f"{expected}-custom.pth"
    path.touch()
    restorer = fr_utils.CommonFaceRestoration(str(tmp_path))
    monkeypatch.setattr(restorer, "get_device", lambda: torch.device("cpu"))
    descriptor = SimpleNamespace(model=torch.nn.Identity(), architecture=SimpleNamespace(id=actual, name=actual))
    loader = module("modules.modelloader", load_spandrel_model=lambda *args, **kwargs: descriptor)
    stubs = {"modules": module("modules", package=True, modelloader=loader), "modules.modelloader": loader}
    with stub_modules(stubs), pytest.raises(ValueError, match=f"requires {expected}, got {actual}"):
        restorer.load_spandrel_net(path, expected)
    assert restorer._net_key is None
