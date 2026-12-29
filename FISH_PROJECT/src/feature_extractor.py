"""MobileNetV2 (ImageNet-pretrained) used as a FIXED feature extractor.

The network is NOT trained or fine-tuned here and was NOT trained to diagnose
fish diseases: it only turns an image into a 1280-number description (global
average of the last convolutional feature map). PCA + SVM then learn the fish
classes from those numbers.

TensorFlow is imported lazily so that modules which do not need it (dataset
inspection, tests of preprocessing) stay fast.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from src import config
from src.preprocessing import InvalidImageError, load_image, preprocess_pil, resize_image

FEATURE_DIM = 1280  # MobileNetV2 (alpha=1.0) output channels


def _weights_setting() -> str | None:
    """'imagenet' normally. Set env FISH_WEIGHTS=none ONLY for offline code tests."""
    return None if os.environ.get("FISH_WEIGHTS", "imagenet").lower() == "none" else "imagenet"


class FeatureExtractor:
    """Wraps MobileNetV2. Build ONCE, reuse for many images."""

    def __init__(self, weights: str | None = None, use_env: bool = True,
                 backbone: str = "MobileNetV2"):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        weights = _weights_setting() if use_env and weights is None else weights
        self._tf = tf
        self.weights = weights
        self.backbone = backbone
        if weights is None:  # offline code tests only: make the random network reproducible
            tf.keras.utils.set_random_seed(config.SEED)
        h, w = config.IMAGE_SIZE[1], config.IMAGE_SIZE[0]
        constructors = {
            "MobileNetV2": tf.keras.applications.MobileNetV2,
            "EfficientNetB0": tf.keras.applications.EfficientNetB0,
        }
        if backbone not in constructors:
            raise ValueError(f"Unsupported CNN backbone: {backbone}")
        self.base = constructors[backbone](include_top=False, weights=weights,
                                           input_shape=(h, w, 3))
        self.base.trainable = False
        pooled = tf.keras.layers.GlobalAveragePooling2D()(self.base.output)
        self.pooled_model = tf.keras.Model(self.base.input, pooled)

    # -- batches of already-preprocessed arrays -------------------------------
    def features_from_array(self, batch: np.ndarray) -> np.ndarray:
        """batch: (N, 224, 224, 3) -> pooled backbone features."""
        if batch.ndim != 4 or batch.shape[1:] != (config.IMAGE_SIZE[1], config.IMAGE_SIZE[0], 3):
            raise ValueError(f"Expected (N, 224, 224, 3) batch, got {batch.shape}")
        return self.pooled_model.predict(batch, verbose=0)

    def preprocess_pil(self, image):
        """Prepare pixels for this backbone's ImageNet input convention."""
        if self.backbone == "MobileNetV2":
            return preprocess_pil(image)
        # Keras EfficientNetB0 includes its own rescaling and normalization.
        return resize_image(image).astype(np.float32)

    def feature_maps_from_array(self, batch: np.ndarray) -> np.ndarray:
        """batch -> last conv feature maps (N, 7, 7, 1280); used by explainability."""
        return self.base(batch, training=False).numpy()

    # -- many files ------------------------------------------------------------
    def features_from_paths(self, paths: list[Path], batch_size: int = config.FEATURE_BATCH_SIZE,
                            progress: bool = True, augmentation: str | None = None):
        """Extract features for image files. Returns (features, ok_mask, failures).

        Unreadable files are skipped: ok_mask[i] is False and a message is added
        to `failures`; they are never silently replaced.
        """
        feats = np.zeros((len(paths), FEATURE_DIM), dtype=np.float32)
        ok = np.zeros(len(paths), dtype=bool)
        failures: list[tuple[Path, str]] = []
        batch, batch_idx = [], []

        def flush():
            if batch:
                feats[batch_idx] = self.features_from_array(np.stack(batch))
                ok[batch_idx] = True
                batch.clear()
                batch_idx.clear()

        for i, p in enumerate(paths):
            try:
                pixels = self.preprocess_pil(load_image(p))
                if augmentation == "horizontal_flip":
                    pixels = np.flip(pixels, axis=1).copy()
                elif augmentation is not None:
                    raise ValueError(f"Unsupported augmentation: {augmentation}")
                batch.append(pixels)
                batch_idx.append(i)
            except (InvalidImageError, OSError) as exc:
                failures.append((Path(p), str(exc)))
            if len(batch) == batch_size:
                flush()
                if progress:
                    print(f"  features: {i + 1}/{len(paths)}", end="\r", flush=True)
        flush()
        if progress:
            print(f"  features: {len(paths)}/{len(paths)} done      ")
        return feats[ok], ok, failures


def cached_features(extractor: FeatureExtractor, paths: list[Path], cache_name: str,
                    augmentation: str | None = None):
    """Extract features, reusing a cache file if the image list is unchanged.

    The cache stores relative paths + file sizes + the weights setting, so it is
    rebuilt automatically when images or settings change. Returns (features, ok_mask).
    """
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = config.CACHE_DIR / f"{cache_name}.npz"
    keys = np.array([f"{Path(p).relative_to(config.ROOT_DIR)}|{Path(p).stat().st_size}"
                     for p in paths] + [f"weights={extractor.weights}",
                                       f"backbone={extractor.backbone}",
                                       f"augmentation={augmentation}"])
    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=False)
        if np.array_equal(data["keys"], keys):
            print(f"  using cached features: {cache_file.name}")
            return data["features"], data["ok"]
    feats, ok, failures = extractor.features_from_paths(paths, augmentation=augmentation)
    for p, msg in failures:
        print(f"  SKIPPED unreadable file: {p} ({msg})")
    np.savez_compressed(cache_file, keys=keys, features=feats, ok=ok)
    return feats, ok
