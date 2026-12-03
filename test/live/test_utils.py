import pytest
import requests


def test_options_write(base_url):
    url_options = f"{base_url}/sdapi/v1/options"
    response = requests.get(url_options)
    assert response.status_code == 200

    key = "return_mask"
    # The API exposes stored settings; a fresh config omits this registered false default.
    pre_value = response.json().get(key, False)

    try:
        assert requests.post(url_options, json={key: not pre_value}).status_code == 200
        response = requests.get(url_options)
        assert response.status_code == 200
        assert response.json()[key] is (not pre_value)
    finally:
        requests.post(url_options, json={key: pre_value}).raise_for_status()


@pytest.mark.parametrize("url", [
    "sdapi/v1/cmd-flags",
    "sdapi/v1/samplers",
    "sdapi/v1/schedulers",
    "sdapi/v1/upscalers",
    "sdapi/v1/latent-upscale-modes",
    "sdapi/v1/sd-models",
    "sdapi/v1/hypernetworks",
    "sdapi/v1/face-restorers",
    "sdapi/v1/realesrgan-models",
    "sdapi/v1/prompt-styles",
    "sdapi/v1/embeddings",
])
def test_get_api_url(base_url, url):
    assert requests.get(f"{base_url}/{url}").status_code == 200
