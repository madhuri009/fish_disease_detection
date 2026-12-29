"""Tests for dimension checks, class-name consistency, model loading, predictions."""
import json

import joblib
import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src import predict as predict_module
from src.svm_model import ArtifactMismatchError, predict_with_scores, validate_feature_dimensions


@pytest.fixture()
def fitted_trio():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 20)).astype(np.float32)
    y = np.repeat([0, 1, 2], 20)
    x[y == 1] += 2
    x[y == 2] -= 2
    scaler = StandardScaler().fit(x)
    pca = PCA(n_components=5, random_state=0).fit(scaler.transform(x))
    svm = SVC(probability=True, random_state=0).fit(pca.transform(scaler.transform(x)), y)
    return scaler, pca, svm, x, y


def test_dimensions_ok_and_probabilities_valid(fitted_trio):
    scaler, pca, svm, x, y = fitted_trio
    validate_feature_dimensions(scaler, pca, svm, x)
    pred, proba, reduced = predict_with_scores(scaler, pca, svm, x)
    assert proba.shape == (60, 3) and reduced.shape == (60, 5)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (pred == y).mean() > 0.9


def test_svm_decision_prediction_is_not_replaced_by_probability_argmax(fitted_trio):
    scaler, pca, _, x, _ = fitted_trio

    class ConflictingClassifier:
        classes_ = np.array([0, 1, 2])
        n_features_in_ = 5

        def predict(self, features):
            return np.ones(len(features), dtype=int)

        def predict_proba(self, features):
            return np.tile([0.9, 0.05, 0.05], (len(features), 1))

    pred, proba, _ = predict_with_scores(scaler, pca, ConflictingClassifier(), x)

    assert np.all(pred == 1)
    assert np.all(np.argmax(proba, axis=1) == 0)


def test_wrong_feature_length_is_rejected(fitted_trio):
    scaler, pca, svm, x, _ = fitted_trio
    with pytest.raises(ArtifactMismatchError):
        validate_feature_dimensions(scaler, pca, svm, x[:, :10])


def test_pca_svm_mismatch_is_rejected(fitted_trio):
    scaler, pca, svm, x, y = fitted_trio
    other_pca = PCA(n_components=3).fit(scaler.transform(x))
    with pytest.raises(ArtifactMismatchError):
        validate_feature_dimensions(scaler, other_pca, svm)


def test_missing_model_files_give_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(predict_module, "REQUIRED_ARTIFACTS", [tmp_path / "svm_model.joblib"])
    with pytest.raises(predict_module.ModelNotTrainedError) as err:
        predict_module.FishDiseasePredictor()
    assert "python main.py train" in str(err.value)


needs_model = pytest.mark.skipif(bool(predict_module.missing_artifacts()),
                                 reason="model not trained yet (run: python main.py train)")


@needs_model
def test_saved_class_names_are_consistent():
    from src.dataset_loader import get_class_names
    names = json.loads(config.CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    meta = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    svm = joblib.load(config.SVM_PATH)
    assert names == meta["class_names"] == get_class_names()
    assert list(svm.classes_) == list(range(len(names)))


@needs_model
def test_saved_models_load_and_predict():
    pytest.importorskip("tensorflow")
    from src.dataset_loader import get_class_names
    predictor = predict_module.FishDiseasePredictor()
    folder = config.TRAIN_DIR / get_class_names()[0]
    image_path = sorted(folder.glob("*.jpg"))[0]
    result = predictor.predict_path(image_path)
    assert result["class_name"] in predictor.class_names
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6
    assert 0.0 <= result["confidence"] <= 1.0
