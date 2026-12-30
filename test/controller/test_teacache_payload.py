from werkzeug.datastructures import MultiDict

import app


def test_teacache_default_payload_is_disabled_with_extension_defaults():
    assert app.default_teacache_settings() == {
        'enabled': False,
        'threshold': 0.25,
        'max_consecutive': 4,
        'start': 0.35,
        'end': 0.90,
    }

    payload = {}
    app.apply_teacache_payload(payload, app.default_teacache_settings())

    assert payload['alwayson_scripts']['teacache']['args'] == [False, 0.25, 4, 0.35, 0.90]


def test_teacache_enabled_payload_uses_packaged_extension_arg_order():
    payload = app.build_txt2img_payload(
        {'Prompt': 'x', 'Steps': '12', 'Size-1': '512', 'Size-2': '512'},
        app.GenerationExtras.defaults(teacache={
            'enabled': True,
            'threshold': 0.42,
            'max_consecutive': 7,
            'start': 0.2,
            'end': 0.8,
        }),
        save_images=True,
        send_images=False,
    )

    assert payload['alwayson_scripts']['teacache']['args'] == [True, 0.42, 7, 0.2, 0.8]


def test_teacache_normalization_clamps_and_orders_bounds():
    assert app.normalize_teacache_settings({
        'enabled': 'true',
        'threshold': '2',
        'max_consecutive': '999',
        'start': '0.9',
        'end': '0.1',
    }) == {
        'enabled': True,
        'threshold': 1.0,
        'max_consecutive': 150,
        'start': 0.1,
        'end': 0.9,
    }


def test_teacache_form_parsing_uses_false_when_unchecked_and_clamps_values():
    parsed = app.parse_teacache_form(MultiDict({
        'teacache_enabled': 'false',
        'teacache_threshold': '-0.5',
        'teacache_max_consecutive': '-3',
        'teacache_start': '1.4',
        'teacache_end': '0.4',
    }), {'enabled': True})

    assert parsed == {
        'enabled': False,
        'threshold': 0.0,
        'max_consecutive': 0,
        'start': 0.4,
        'end': 1.0,
    }


def test_teacache_settings_summary_keeps_denoise_delta_separate():
    summary = app.summarize_generation_settings(
        {'Prompt': 'x'},
        app.GenerationExtras.defaults(
            denoise_step_delta=0.075,
            teacache={'enabled': True, 'threshold': 0.5, 'max_consecutive': 2, 'start': 0.25, 'end': 0.75},
        ),
    )

    assert summary['denoise_step_delta'] == 0.075
    assert summary['teacache'] == {
        'enabled': True,
        'threshold': 0.5,
        'max_consecutive': 2,
        'start': 0.25,
        'end': 0.75,
    }


def test_denoise_step_delta_clamps_to_packaged_extension_range_and_payload():
    assert app.normalize_denoise_step_delta("0.25") == 0.1
    assert app.normalize_denoise_step_delta("-0.25") == -0.1

    payload = app.build_core_payload(
        {"Prompt": "x", "Denoising strength": "0.7"},
        "image-b64",
        app.GenerationExtras.defaults(denoise_step_delta=0.25),
        save_images=False,
        send_images=False,
    )
    assert payload["alwayson_scripts"]["openclaw denoise ramp"]["args"] == [0.1]


def test_png_import_and_preset_roundtrip_keep_denoise_step_delta():
    settings = app.settings_from_image_parameters({
        "Prompt": "x",
        "Steps": "20",
        "Denoise step delta": "+0.075",
    })
    assert settings["denoise_step_delta"] == 0.075

    parameters = app.parameters_from_settings_summary(settings, {})
    assert parameters["Denoise step delta"] == "0.075"
    assert app.summarize_parameters(parameters)["denoise_step_delta"] == 0.075


def test_png_import_and_preset_roundtrip_keep_teacache_settings():
    settings = app.settings_from_image_parameters({
        "Prompt": "x",
        "Steps": "20",
        "TeaCache threshold": "0.55",
        "TeaCache max consecutive": "3",
        "TeaCache start": "0.2",
        "TeaCache end": "0.7",
    })
    assert settings["teacache"] == {
        "enabled": True,
        "threshold": 0.55,
        "max_consecutive": 3,
        "start": 0.2,
        "end": 0.7,
    }

    parameters = app.parameters_from_settings_summary(settings, {})
    assert parameters["TeaCache threshold"] == "0.55"
    assert parameters["TeaCache max consecutive"] == "3"
    assert parameters["TeaCache start"] == "0.2"
    assert parameters["TeaCache end"] == "0.7"
    assert app.teacache_from_parameters(parameters) == settings["teacache"]


def test_preset_roundtrip_keeps_teacache_zero_and_full_range_values():
    summary = app.summarize_generation_settings(
        {"Prompt": "x"},
        app.GenerationExtras.defaults(teacache={"enabled": True, "threshold": 0.25, "max_consecutive": 0, "start": 0.0, "end": 1.0}),
    )

    parameters = app.parameters_from_settings_summary(summary, {})

    assert parameters["TeaCache threshold"] == "0.25"
    assert parameters["TeaCache max consecutive"] == "0"
    assert parameters["TeaCache start"] == "0.0"
    assert parameters["TeaCache end"] == "1.0"
    assert app.teacache_from_parameters(parameters) == summary["teacache"]



def test_disabled_preset_clears_enabled_teacache_in_fallback_parameters():
    fallback = app.parameters_from_settings_summary({"teacache": {"enabled": True}}, {"Sampler": "Euler"})
    assert app.teacache_from_parameters(fallback)["enabled"]

    unspecified = app.parameters_from_settings_summary({}, fallback)
    disabled = app.parameters_from_settings_summary({"teacache": {"enabled": False}}, fallback)

    assert app.teacache_from_parameters(unspecified)["enabled"]
    assert not app.teacache_from_parameters(disabled)["enabled"]
    assert not any(key.startswith("TeaCache ") for key in disabled)
    assert disabled["Sampler"] == "Euler"
    assert app.teacache_from_parameters(fallback)["enabled"]


def test_teacache_alwayson_key_matches_live_a1111_scripts():
    payload = {}
    app.apply_teacache_payload(payload, {"enabled": True})
    assert "teacache" in payload["alwayson_scripts"]
    assert "TeaCache" not in payload["alwayson_scripts"]
