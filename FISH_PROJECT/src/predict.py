"""Inference: load the saved artifacts ONCE and classify images.

Nothing is trained here. If model files are missing, a clear error tells the
user to run training first.
"""
from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
from PIL import Image
from sklearn.neighbors import NearestNeighbors

from src import config
from src.feature_extractor import FEATURE_DIM, FeatureExtractor
from src.preprocessing import decode_image, load_image, preprocess_pil, validate_extension
from src.svm_model import predict_with_scores, validate_feature_dimensions

REQUIRED_ARTIFACTS = [config.SCALER_PATH, config.PCA_PATH, config.SVM_PATH,
                      config.REFERENCE_PATH, config.CLASS_NAMES_PATH, config.METADATA_PATH]


class ModelNotTrainedError(FileNotFoundError):
    """Raised when saved model files do not exist yet."""


def missing_artifacts() -> list:
    return [p for p in REQUIRED_ARTIFACTS if not p.exists()]


class FishDiseasePredictor:
    """Image -> selected pretrained CNN -> scaler -> PCA -> SVM."""

    def __init__(self, extractor: FeatureExtractor | None = None):
        missing = missing_artifacts()
        if missing:
            raise ModelNotTrainedError(
                "The trained model files were not found, so predictions are not possible yet.\n"
                "Train the model first with:  python main.py train\n"
                "Missing: " + ", ".join(p.name for p in missing))
        self.scaler = joblib.load(config.SCALER_PATH)
        self.pca = joblib.load(config.PCA_PATH)
        self.svm = joblib.load(config.SVM_PATH)
        self.reference = joblib.load(config.REFERENCE_PATH)
        self.class_names = json.loads(config.CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        self.metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
        if not hasattr(self.svm, "predict_proba"):
            raise ValueError("Saved SVM has no probability support; retrain the model.")
        if len(self.class_names) != len(self.svm.classes_):
            raise ValueError("class_names.json does not match the number of SVM classes.")
        validate_feature_dimensions(self.scaler, self.pca, self.svm,
                                    expected_feature_dim=FEATURE_DIM)
        self.extractor = extractor or FeatureExtractor(backbone=self.metadata["cnn"]["name"])
        if self.metadata["cnn"]["weights"] != self.extractor.weights:
            raise ValueError("CNN weights differ from those used in training.")
        if self.metadata["cnn"]["name"] != self.extractor.backbone:
            raise ValueError("CNN backbone differs from the one used in training.")
        self._nn = NearestNeighbors(n_neighbors=1).fit(self.reference["train_reduced"])

    @property
    def model_version(self) -> str:
        return self.metadata["model_version"]

    def predict_pil(self, img: Image.Image) -> dict:
        x = self.extractor.preprocess_pil(img)[None, ...]
        feats = self.extractor.features_from_array(x)
        predicted, probabilities, reduced = predict_with_scores(
            self.scaler, self.pca, self.svm, feats)
        proba = probabilities[0]
        class_index = int(predicted[0])
        score_index = int(np.flatnonzero(self.svm.classes_ == class_index)[0])
        confidence = float(proba[score_index])
        nn_dist = float(self._nn.kneighbors(reduced)[0][0, 0])

        warnings = []
        if confidence < self.reference["confidence_threshold"]:
            warnings.append(
                f"Low confidence ({confidence:.0%}). The model is uncertain; "
                "the image may be unclear or may show something it was not trained on.")
        if nn_dist > self.reference["ood_threshold"]:
            warnings.append(
                "This image looks unusually different from the training images "
                "(different species, lighting, background, or not a fish). The result may be "
                "unreliable. This check is only a heuristic and cannot guarantee that unknown "
                "diseases or unusual images are detected.")
        return {
            "class_index": class_index,
            "class_name": self.class_names[class_index],
            "confidence": confidence,
            "probabilities": {self.class_names[int(c)]: float(p)
                              for c, p in zip(self.svm.classes_, proba)},
            "nn_distance": nn_dist,
            "ood_threshold": float(self.reference["ood_threshold"]),
            "warnings": warnings,
            "model_version": self.model_version,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

    def predict_bytes(self, data: bytes, filename: str | None = None) -> dict:
        if filename:
            validate_extension(filename)
        return self.predict_pil(decode_image(data))

    def predict_path(self, path) -> dict:
        return self.predict_pil(load_image(path))
