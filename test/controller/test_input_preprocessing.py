import pytest
from PIL import Image

import app


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("target_width", [5, 7])
def test_resize_and_fill_extends_each_edge_to_the_canvas(transpose, target_width):
    source = Image.new("RGB", (4, 2), "white")
    source.paste("red", (0, 0, 1, 2))
    source.paste("blue", (3, 0, 4, 2))
    expected = Image.new("RGB", (target_width, 2), "white")
    left = target_width // 2 - source.width // 2
    expected.paste("red", (0, 0, left + 1, 2))
    expected.paste("blue", (left + 3, 0, target_width, 2))
    if transpose:
        source = source.transpose(Image.Transpose.TRANSPOSE)
        expected = expected.transpose(Image.Transpose.TRANSPOSE)

    assert app._resize_and_fill(source, *expected.size).tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode, transparent, opaque", [("L", 40, 220), ("RGB", (40, 60, 80), (220, 205, 190))])
def test_flatten_uses_png_transparency_color_key(mode, transparent, opaque):
    source = Image.new(mode, (2, 1))
    source.putdata([transparent, opaque])
    source.info["transparency"] = transparent
    expected_opaque = (opaque, opaque, opaque) if mode == "L" else opaque

    assert list(app._flatten_to_rgb(source, "#112233").getdata()) == [(17, 34, 51), expected_opaque]


def test_flatten_uses_embedded_palette_alpha():
    source = Image.new("P", (2, 1))
    source.putpalette(bytes([255, 0, 0, 0, 10, 20, 30, 255]), rawmode="RGBA")
    source.putdata([0, 1])

    assert list(app._flatten_to_rgb(source, "#112233").getdata()) == [(17, 34, 51), (10, 20, 30)]


def test_dataset_audit_and_prep_preserve_palette_loss_weights(tmp_path):
    source, output = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    image = Image.new("P", (2, 1))
    image.putpalette(bytes([255, 0, 0, 10, 20, 30]))
    image.putdata([0, 1])
    image.save(source / "weighted.png", transparency=bytes([64, 255]))
    Image.new("RGB", (2, 1)).save(source / "opaque.png")

    assert app.inspect_training_dataset(str(source))["alpha_weight_candidates"] == 1
    job = app.dataset_prep_request({"source": str(source), "output": str(output), "mode": "copy", "split_oversized": False})
    app.run_dataset_prep_job(job)
    with Image.open(output / "weighted.png") as prepared:
        assert prepared.mode == "RGBA"
        assert list(prepared.getchannel("A").getdata()) == [64, 255]


@pytest.mark.parametrize("width,expected", [(30, [0, 10, 20]), (300, [i * 290 // 23 for i in range(24)])])
def test_dataset_strip_crops_honor_zero_overlap_and_include_far_edge(width, expected):
    image = Image.new("RGB", (width, 10))
    image.putdata([(x >> 8, x & 255, 0) for _ in range(10) for x in range(width)])
    crops = app.prepared_image_variants(image, "copy", 10, 10, split_oversized=True, overlap=0)
    assert [crop.getpixel((0, 0)) for crop in crops] == [(x >> 8, x & 255, 0) for x in expected]
    assert crops[-1].getpixel((9, 9)) == image.getpixel((width - 1, 9))


def test_16bit_grayscale_edit_preserves_tones_and_full_precision_transparency(monkeypatch):
    from io import BytesIO

    # 32769 and 32768 round to the same 8-bit value; only 32768 is transparent.
    samples = (0, 32769, 32768, 65535)
    raw = BytesIO()
    Image.frombytes("I;16", (4, 1), b"".join(v.to_bytes(2, "little") for v in samples)).save(
        raw, format="PNG", transparency=32768,
    )
    monkeypatch.setattr(app, "img2img_background_color", lambda: "#123456")
    with Image.open(BytesIO(app.edited_input_bytes(raw.getvalue(), app.InputEdit(180.)))) as edited:
        assert list(edited.getdata()) == [(255, 255, 255), (18, 52, 86), (128, 128, 128), (0, 0, 0)]


def test_small_rect_at_bottom_right_always_marks_a_pixel():
    from io import BytesIO

    raw = BytesIO()
    Image.new("RGB", (16, 16)).save(raw, format="PNG")
    inpaint = app.parse_inpaint_request({"inpaint_rect": '{"x":0.998,"y":0.998,"w":0.002,"h":0.002}'})
    with Image.open(BytesIO(app.make_inpaint_mask_bytes(raw.getvalue(), inpaint))) as mask:
        assert mask.getbbox() == (15, 15, 16, 16)


def test_brush_input_preserves_encoded_length_and_mask_pixels():
    from io import BytesIO
    import base64

    stream = BytesIO()
    Image.new("L", (5, 3), 255).save(stream, format="PNG")
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    inpaint = app.parse_inpaint_request({"inpaint_mask_image": f"data:image/png;base64,{encoded}"})
    summary = app.summarize_inpaint_request(inpaint)
    assert summary["mode"] == "brush" and summary["mask_image_bytes_b64"] == len(encoded)
    with Image.open(BytesIO(app.make_inpaint_mask_bytes(stream.getvalue(), inpaint))) as mask:
        assert mask.size == (5, 3) and mask.getextrema() == (255, 255)
