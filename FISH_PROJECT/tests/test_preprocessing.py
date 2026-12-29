"""Tests for image decoding and preprocessing."""
import io

import numpy as np
import pytest
from PIL import Image

from src import preprocessing as pp


def _bytes(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_output_shape_dtype_and_range():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 500, 3), dtype=np.uint8))
    out = pp.preprocess_pil(img)
    assert out.shape == (224, 224, 3) and out.dtype == np.float32
    assert out.min() >= -1.0 and out.max() <= 1.0


def test_scaling_matches_keras_preprocess_input():
    tf = pytest.importorskip("tensorflow")
    arr = np.random.default_rng(1).integers(0, 255, (224, 224, 3)).astype(np.float32)
    expected = tf.keras.applications.mobilenet_v2.preprocess_input(arr.copy())
    assert np.allclose(pp.mobilenet_scale(arr), expected, atol=1e-6)


def test_grayscale_and_rgba_become_rgb():
    gray = Image.new("L", (100, 100), 128)
    rgba = Image.new("RGBA", (100, 100), (255, 0, 0, 0))  # fully transparent
    assert pp.decode_image(_bytes(gray)).mode == "RGB"
    out = pp.decode_image(_bytes(rgba))
    assert out.mode == "RGB" and out.getpixel((0, 0)) == (255, 255, 255)  # flattened on white


def test_invalid_inputs_raise_clear_errors():
    with pytest.raises(pp.InvalidImageError):
        pp.decode_image(b"")
    with pytest.raises(pp.InvalidImageError):
        pp.decode_image(b"this is not an image")
    with pytest.raises(pp.InvalidImageError):
        pp.decode_image(_bytes(Image.new("RGB", (10, 10))))  # too small
    with pytest.raises(pp.InvalidImageError):
        pp.validate_extension("photo.gif")


@pytest.mark.parametrize("name", ["a.jpg", "a.JPEG", "a.png", "a.webp"])
def test_supported_extensions_accepted(name):
    pp.validate_extension(name)


def test_webp_roundtrip():
    img = Image.new("RGB", (80, 80), (10, 120, 200))
    assert pp.preprocess_bytes(_bytes(img, "WEBP")).shape == (224, 224, 3)
