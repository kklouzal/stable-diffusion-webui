import base64
from io import BytesIO

from PIL import Image, PngImagePlugin
import requests


def test_simple_upscaling_performed(base_url, img2img_basic_image_base64):
    payload = {
        "resize_mode": 0,
        "show_extras_results": True,
        "gfpgan_visibility": 0,
        "codeformer_visibility": 0,
        "codeformer_weight": 0,
        "upscaling_resize": 2,
        "upscaling_resize_w": 128,
        "upscaling_resize_h": 128,
        "upscaling_crop": True,
        "upscaler_1": "Lanczos",
        "upscaler_2": "None",
        "extras_upscaler_2_visibility": 0,
        "image": img2img_basic_image_base64,
    }
    response = requests.post(f"{base_url}/sdapi/v1/extra-single-image", json=payload, timeout=30)
    assert response.status_code == 200
    encoded = response.json()["image"]
    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
        assert image.size == (128, 128)


def test_png_info_preserves_and_parses_generation_metadata(base_url):
    infotext = "a blue square\nSteps: 4, Sampler: Euler, CFG scale: 7, Seed: 123, Size: 8x8"
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("parameters", infotext)
    metadata.add_text("Author", "PNG info test")
    with BytesIO() as buffer:
        Image.new("RGB", (8, 8), "blue").save(buffer, format="PNG", pnginfo=metadata)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    response = requests.post(f"{base_url}/sdapi/v1/png-info", json={"image": encoded}, timeout=30)
    assert response.status_code == 200
    result = response.json()
    assert result["info"] == infotext
    assert result["items"]["Author"] == "PNG info test"
    assert result["parameters"]["Prompt"] == "a blue square"
    assert result["parameters"]["Seed"] == "123"


def test_interrogate_rejects_unknown_models(base_url, img2img_basic_image_base64):
    payload = {
        "image": img2img_basic_image_base64,
        "model": "unknown-model",
    }
    response = requests.post(f"{base_url}/sdapi/v1/interrogate", json=payload, timeout=30)
    assert response.status_code == 404
    assert response.json()["detail"] == "Model not found"
