"""API image responses, and what the txt2img endpoint refuses."""

import base64
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from test.helpers import init_shared

shared = init_shared()

from modules import sd_models  # noqa: E402,F401  the API module only imports after it
from modules.api import api, models  # noqa: E402


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_png_responses_are_lossless_and_keep_text_metadata(monkeypatch, mode):
    monkeypatch.setitem(shared.opts.data, "samples_format", "png")
    image = Image.effect_noise((96, 64), 50).convert(mode)
    image.info.update({"parameters": "steps: 20", "caf\xe9": "日本", "dpi": (72, 72), 3: "not a text key"})

    with Image.open(io.BytesIO(base64.b64decode(api.encode_pil_to_base64(image)))) as decoded:
        assert (decoded.format, decoded.mode, decoded.tobytes()) == ("PNG", mode, image.tobytes())
        assert decoded.text == {"parameters": "steps: 20", "caf\xe9": "日本"}


def test_firstpass_image_is_refused_before_anything_runs():
    """The generated API model has the field, but txt2img needs a decoded image there: it failed during sampling."""
    with pytest.raises(api.HTTPException) as error:
        api.Api.text2imgapi(SimpleNamespace(), models.StableDiffusionTxt2ImgProcessingAPI(prompt="cat", firstpass_image="aGk="))
    assert error.value.status_code == 422


def test_strings_pass_through_unchanged():
    assert api.encode_pil_to_base64("already-encoded") == "already-encoded"
