import pytest
from PIL import Image

from test.helpers import init_shared

init_shared()

from modules import images  # noqa: E402


@pytest.fixture
def images_module(monkeypatch):
    monkeypatch.setitem(images.opts.data, "upscaler_for_img2img", "None")  # plain LANCZOS resizes, no upscaler model
    return images


def test_resize_image_crop_mode_covers_target_after_fractional_aspect_rounding(images_module):
    src = Image.new('RGB', (2, 3), color=(10, 20, 30))

    result = images_module.resize_image(1, src, 3, 2)

    assert result.size == (3, 2)


def test_resize_image_fill_mode_keeps_nonzero_intermediate_for_extreme_aspect(images_module):
    src = Image.new('RGB', (1, 2), color=(10, 20, 30))

    result = images_module.resize_image(2, src, 1, 1)

    assert result.size == (1, 1)


@pytest.mark.parametrize('height', [3, 5])
@pytest.mark.parametrize('transpose', [False, True])
def test_resize_image_fill_mode_fills_asymmetric_padding(images_module, height, transpose):
    src = Image.new('RGB', (4, 2), color=(10, 20, 30))
    src.paste((40, 20, 30), (2, 0, 4, 2))
    expected = src.resize((4, height), resample=Image.Resampling.NEAREST)

    if transpose:
        src = src.transpose(Image.Transpose.TRANSPOSE)
        expected = expected.transpose(Image.Transpose.TRANSPOSE)

    result = images_module.resize_image(2, src, *expected.size)

    assert result.tobytes() == expected.tobytes()
