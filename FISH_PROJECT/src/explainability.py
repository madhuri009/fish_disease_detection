"""Optional visual explanation: a class-evidence heat-map.

IMPORTANT LIMITS (also shown in the app)
* The classifier is an SVM, which has no gradients, so classic Grad-CAM cannot
  be applied directly. Instead we use the CAM form of Grad-CAM on a LINEAR
  SURROGATE: score = (centroid of predicted class - average class centroid) .
  standardised(global-average-pooled features). For global average pooling +
  linear score, Grad-CAM's channel weights are exactly these coefficients.
* The map shows where the CNN features resemble the predicted class's typical
  features. It is NOT proof of disease and NOT the exact SVM decision logic.
  Maps can highlight background, lighting, or water, not only the fish.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from src import config
from src.preprocessing import preprocess_pil


def class_evidence_map(predictor, img: Image.Image, class_index: int) -> np.ndarray:
    """Return a (224, 224) float map in [0, 1] (higher = more class-like features)."""
    x = predictor.extractor.preprocess_pil(img)[None, ...]
    fmap = predictor.extractor.feature_maps_from_array(x)[0]           # (7, 7, 1280)
    centroids = predictor.reference["class_centroids_scaled"]           # (K, 1280)
    direction = centroids[class_index] - centroids.mean(axis=0)
    weights = direction / np.maximum(predictor.scaler.scale_, 1e-6)  # per-channel weights
    cam = np.maximum((fmap * weights).sum(axis=-1), 0.0)                # ReLU
    if cam.max() > 0:
        cam = cam / cam.max()
    return cv2.resize(cam.astype(np.float32), config.IMAGE_SIZE, interpolation=cv2.INTER_CUBIC).clip(0, 1)


def overlay_heatmap(img: Image.Image, cam: np.ndarray, strength: float = 0.45) -> Image.Image:
    """Blend the heat-map over the (resized) image and return a PIL image."""
    base = np.asarray(img.convert("RGB").resize(config.IMAGE_SIZE), dtype=np.uint8)
    colored = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(base, 1 - strength, colored, strength, 0)
    return Image.fromarray(blended)
