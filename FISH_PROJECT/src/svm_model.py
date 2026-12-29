"""SVM training, validation-based tuning, and inference helpers.

Model selection rule: the configuration with the best macro-F1 on the
VALIDATION subset wins (accuracy breaks ties). The Test folder is never used here.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC

from src import config
from src.pca_model import fit_pca


class ArtifactMismatchError(ValueError):
    """Saved scaler / PCA / SVM do not fit together or do not fit the features."""


# --------------------------------------------------------------------------
# Tuning
# --------------------------------------------------------------------------
def _svm_param_grid() -> list[dict]:
    grid = []
    for kernel in config.SVM_KERNELS:
        for c in config.SVM_C_CANDIDATES:
            if kernel == "linear":
                grid.append({"kernel": "linear", "C": c, "gamma": "scale"})
            else:
                for gamma in config.SVM_GAMMA_CANDIDATES:
                    grid.append({"kernel": "rbf", "C": c, "gamma": gamma})
    return grid


def _fit_eval(x_tr, y_tr, x_val, y_val, params):
    svm = SVC(class_weight="balanced", random_state=config.SEED, **params)
    svm.fit(x_tr, y_tr)
    pred = svm.predict(x_val)
    return (f1_score(y_val, pred, average="macro", zero_division=0),
            accuracy_score(y_val, pred))


def tune_svm(x_train, y_train, x_val, y_val, pca_variances=None):
    """Grid search on validation data.

    `x_*` are already standardised features. For every PCA variance level the PCA
    is fitted on x_train only, then every SVM setting is trained on the reduced
    train features and scored on the reduced validation features.
    Also tunes a no-PCA baseline (pca_variance=None) for comparison.
    Returns a list of result dicts (best first).
    """
    results = []
    variances = list(pca_variances if pca_variances is not None
                     else config.PCA_VARIANCE_CANDIDATES) + [None]
    grid = _svm_param_grid()
    for variance in variances:
        if variance is None:
            xt, xv, n_comp = x_train, x_val, x_train.shape[1]
        else:
            pca = fit_pca(x_train, variance)
            xt, xv, n_comp = pca.transform(x_train), pca.transform(x_val), pca.n_components_
        for params in grid:
            f1, acc = _fit_eval(xt, y_train, xv, y_val, params)
            results.append({"pca_variance": variance, "n_components": int(n_comp),
                            **params, "val_macro_f1": float(f1), "val_accuracy": float(acc)})
        print(f"  tuned PCA variance={variance}: best val macro-F1 so far "
              f"{max(r['val_macro_f1'] for r in results):.4f}")
    results.sort(key=lambda r: (r["val_macro_f1"], r["val_accuracy"]), reverse=True)
    return results


def best_result(results: list[dict], with_pca: bool) -> dict:
    """Best config among PCA runs (with_pca=True) or the no-PCA baseline."""
    pool = [r for r in results if (r["pca_variance"] is not None) == with_pca]
    return pool[0]


def svm_params_from_result(result: dict) -> dict:
    return {"kernel": result["kernel"], "C": result["C"], "gamma": result["gamma"]}


# --------------------------------------------------------------------------
# Final model
# --------------------------------------------------------------------------
def fit_final_svm(x_train, y_train, params: dict, probability: bool = True) -> SVC:
    """Fit the chosen SVM. probability=True adds Platt-scaled class probabilities."""
    svm = SVC(class_weight="balanced", probability=probability,
              random_state=config.SEED, **params)
    return svm.fit(x_train, y_train)


def build_reference_stats(x_train_scaled, x_train_reduced, y_train, x_val_reduced,
                          class_names: list[str]) -> dict:
    """Statistics used at inference for warnings and the evidence map.

    * ood_threshold: 99th percentile of the distance from each VALIDATION image to
      its nearest TRAIN image (in PCA space). New images farther than this are
      "unusually different from the training data". A heuristic only.
    * class_centroids_scaled: mean standardised feature vector per class
      (used by the explanation heat-map).
    """
    nn = NearestNeighbors(n_neighbors=1).fit(x_train_reduced)
    val_dist = nn.kneighbors(x_val_reduced)[0][:, 0]
    centroids = np.stack([x_train_scaled[y_train == k].mean(axis=0)
                          for k in range(len(class_names))])
    return {
        "train_reduced": x_train_reduced.astype(np.float32),
        "ood_threshold": float(np.percentile(val_dist, config.OOD_PERCENTILE)),
        "ood_percentile": config.OOD_PERCENTILE,
        "val_nn_distance_median": float(np.median(val_dist)),
        "class_centroids_scaled": centroids.astype(np.float32),
        "confidence_threshold": config.LOW_CONFIDENCE_THRESHOLD,
        "class_names": list(class_names),
    }


def save_svm(svm, path=config.SVM_PATH) -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(svm, path)


# --------------------------------------------------------------------------
# Inference helpers
# --------------------------------------------------------------------------
def validate_feature_dimensions(scaler, pca, svm, features: np.ndarray | None = None,
                                expected_feature_dim: int | None = None) -> None:
    """Check that features -> scaler -> PCA -> SVM dimensions all line up."""
    n_in = getattr(scaler, "n_features_in_", None)
    if features is not None and features.shape[-1] != n_in:
        raise ArtifactMismatchError(
            f"Feature vector has {features.shape[-1]} values but the scaler expects {n_in}.")
    if expected_feature_dim is not None and n_in != expected_feature_dim:
        raise ArtifactMismatchError(
            f"Scaler expects {n_in} features but the extractor produces {expected_feature_dim}.")
    if getattr(pca, "n_features_in_", None) != n_in:
        raise ArtifactMismatchError(
            f"PCA expects {pca.n_features_in_} inputs but the scaler outputs {n_in}.")
    if getattr(svm, "n_features_in_", None) != pca.n_components_:
        raise ArtifactMismatchError(
            f"SVM expects {svm.n_features_in_} inputs but PCA outputs {pca.n_components_}.")


def predict_with_scores(scaler, pca, svm, features: np.ndarray):
    """features (N, 1280) -> (class_indices, probabilities (N, K), reduced (N, d)).

    The predicted class follows the SVM decision function. Probability estimates
    are returned separately because their argmax can disagree with that decision.
    """
    validate_feature_dimensions(scaler, pca, svm, features)
    reduced = pca.transform(scaler.transform(features))
    proba = svm.predict_proba(reduced)
    return svm.predict(reduced), proba, reduced
