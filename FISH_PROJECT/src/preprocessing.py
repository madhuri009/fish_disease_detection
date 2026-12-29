"""Image loading, validation, and preprocessing for MobileNetV2.

Pipeline for one image:
    bytes/path --Pillow decode--> RGB --OpenCV resize 224x224--> float32
    --scale to [-1, 1]--> model input

Why these settings are required
-------------------------------
* 224x224x3: the input size MobileNetV2's ImageNet weights were trained with.
* RGB order: Pillow gives RGB (OpenCV's own imread gives BGR, which would
  silently swap colour channels and hurt the features).
* [-1, 1] scaling (x / 127.5 - 1): this is exactly what
  tf.keras.applications.mobilenet_v2.preprocess_input does. The pretrained
  weights expect it; any other scaling shifts every feature.
Training, evaluation, and the app all call the SAME functions below, so they
can never disagree.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src import config


class InvalidImageError(ValueError):
    """Raised when an image cannot be used (bad format, corrupt, too small...)."""


def validate_extension(filename: str) -> None:
    ext = Path(filename).suffix.lower()
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported file type '{ext or '(none)'}'. "
            f"Allowed: {', '.join(sorted(config.SUPPORTED_EXTENSIONS))}"
        )


def decode_image(data: bytes) -> Image.Image:
    """Decode bytes into an RGB PIL image (EXIF-rotated, alpha flattened on white)."""
    if not data:
        raise InvalidImageError("The file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidImageError(f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()  # full decode so truncated files fail here, not later
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGBA")
                background = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(background, img)
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
            Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"The file could not be decoded as an image ({exc}).") from exc
    if min(rgb.size) < config.MIN_IMAGE_SIDE:
        raise InvalidImageError(
            f"Image is too small ({rgb.size[0]}x{rgb.size[1]} px); "
            f"minimum side is {config.MIN_IMAGE_SIDE} px."
        )
    return rgb


def load_image(path: str | Path) -> Image.Image:
    """Load an image file from disk as an RGB PIL image."""
    path = Path(path)
    validate_extension(path.name)
    return decode_image(path.read_bytes())


def resize_image(img: Image.Image, size=config.IMAGE_SIZE) -> np.ndarray:
    """Resize an RGB PIL image to `size` (w, h) with OpenCV; returns uint8 HxWx3."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return cv2.resize(arr, size, interpolation=cv2.INTER_AREA)


def mobilenet_scale(arr: np.ndarray) -> np.ndarray:
    """Scale pixel values 0..255 -> -1..1 (same as keras mobilenet_v2.preprocess_input)."""
    return arr.astype(np.float32) / 127.5 - 1.0


def preprocess_pil(img: Image.Image) -> np.ndarray:
    """PIL image -> float32 array (224, 224, 3) in [-1, 1], ready for MobileNetV2."""
    return mobilenet_scale(resize_image(img))


def preprocess_path(path: str | Path) -> np.ndarray:
    return preprocess_pil(load_image(path))


def preprocess_bytes(data: bytes) -> np.ndarray:
    return preprocess_pil(decode_image(data))
