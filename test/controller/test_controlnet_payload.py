import pytest

import app


def _payload(extras=None, **parameters):
    return app.build_core_payload({"Prompt": "test", **parameters}, "aW1hZ2U=", extras, save_images=True, send_images=False)


def _controlnet_fields(payload):
    return {key: value for key, value in payload.items() if key.startswith("control_net")}


@pytest.mark.parametrize(("parameters", "weight"), [({"Denoising strength": "0.42"}, 0.42), ({"Denoising strength": "0"}, 0.0), ({}, 0.75)])
def test_image_runs_follow_the_input_depth_at_the_denoising_strength(parameters, weight):
    payload = _payload(**parameters)
    assert payload["denoising_strength"] == weight
    assert _controlnet_fields(payload) == {
        "control_net_enabled": True,
        "control_net_module": app.CONTROLNET_DEPTH_MODULE,
        "control_net_model": app.CONTROLNET_DEPTH_MODEL,
        "control_net_weight": weight,
        "control_net_image": "aW1hZ2U=",
        "control_net_resize_mode": "Crop and Resize",
        "control_net_lowvram": False,
        "control_net_pres": 512,
        "control_net_pthr_a": 0.0,
        "control_net_pthr_b": 0.0,
        "control_net_guidance_start": 0.0,
        "control_net_guidance_end": 1.0,
        "control_net_control_mode": "Balanced",
        "control_net_pixel_perfect": True,
    }
    assert "ControlNet" not in payload.get("alwayson_scripts", {})


def test_no_controlnet_field_is_sent_when_it_is_off_or_there_is_no_input():
    off = app.GenerationExtras.defaults(controlnet_enabled=False)
    assert _controlnet_fields(_payload(off, **{"Denoising strength": "0.42"})) == {}
    assert _controlnet_fields(app.build_txt2img_payload({"Prompt": "test"}, save_images=False, send_images=False)) == {}


@pytest.mark.parametrize(("form", "last", "expected"), [
    ({}, None, True),
    ({}, {"controlnet_enabled": False}, False),
    ({"controlnet_enabled": "false"}, {"controlnet_enabled": True}, False),
    ({"controlnet_enabled": "true"}, {"controlnet_enabled": False}, True),
])
def test_the_switch_comes_from_the_form_then_the_last_settings_and_defaults_to_on(form, last, expected):
    extras = app.GenerationExtras.from_form(form, last)
    assert extras.controlnet_enabled is expected
    assert extras.summary()["controlnet_enabled"] is expected
