import ast
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from test.helpers import init_shared, load_source

init_shared()

from modules.textual_inversion import autocrop  # noqa: E402

TRAINING_SCRIPTS = Path("extensions-builtin/postprocessing-for-training/scripts")


@pytest.mark.parametrize("size,crop", [
    ((1200, 1000), (1024, 512)),  # landscape, but less wide than the crop
    ((1000, 1200), (512, 1024)),
    ((561, 1261), (512, 512)),  # 561 * (512 / 561) is just under 512
    ((900, 900), (512, 768)),
    ((1600, 900), (512, 512)),
])
def test_focal_crop_is_filled_by_the_image(size, crop):
    settings = autocrop.Settings(crop_width=crop[0], crop_height=crop[1], corner_points_weight=0.0, entropy_points_weight=1.0, face_points_weight=0.0)

    [result] = autocrop.crop_image(Image.new("RGB", size, (200, 150, 100)), settings)

    assert result.size == crop
    assert (np.asarray(result) == (200, 150, 100)).all()


def test_the_face_detector_gets_opencv_channel_order(monkeypatch):
    seen = []

    class Detector:
        def detect(self, image):
            seen.append(image)
            return 1, None

    monkeypatch.setattr(autocrop.cv2.FaceDetectorYN, "create", lambda *args: Detector())

    assert autocrop.image_face_points(Image.new("RGB", (8, 8), (200, 150, 100)), autocrop.Settings(dnn_model_path="model.onnx")) == []
    assert seen[0][0, 0].tolist() == [100, 150, 200]


@pytest.mark.parametrize("height,pieces", [(1001, 1), (1500, 2)])
def test_split_of_a_barely_oversized_image_is_one_piece(height, pieces):
    split = load_source("split_oversized", TRAINING_SCRIPTS / "postprocessing_split_oversized.py")

    assert [piece.size for piece in split.split_pic(Image.new("RGB", (1000, height)), False, 512, 512, 0.2)] == [(512, 512)] * pieces


def test_face_detection_branch_checks_detection_count_not_array_truthiness():
    source = Path("modules/textual_inversion/autocrop.py").read_text(encoding="utf8")
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "image_face_points")

    bare_faces_checks = [
        node for node in ast.walk(function)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "faces"
    ]
    len_faces_checks = [
        node for node in ast.walk(function)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Call)
        and isinstance(node.test.left.func, ast.Name)
        and node.test.left.func.id == "len"
        and len(node.test.left.args) == 1
        and isinstance(node.test.left.args[0], ast.Name)
        and node.test.left.args[0].id == "faces"
    ]

    assert not bare_faces_checks
    assert len_faces_checks
