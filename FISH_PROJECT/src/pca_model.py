"""Feature scaling + PCA (always fitted on TRAINING features only)."""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import config


def fit_scaler(x_train: np.ndarray) -> StandardScaler:
    """Standardise each of the 1280 features (mean 0, std 1) using train data only."""
    return StandardScaler().fit(x_train)


def fit_pca(x_train_scaled: np.ndarray, variance: float,
            seed: int = config.SEED) -> PCA:
    """Keep as many components as needed to explain `variance` of the train variance."""
    pca = PCA(n_components=variance, svd_solver="full", random_state=seed)
    return pca.fit(x_train_scaled)


class IdentityProjection:
    """Projection-compatible pass-through used when validation selects no PCA."""

    def fit(self, x: np.ndarray):
        self.n_features_in_ = x.shape[1]
        self.n_components_ = x.shape[1]
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {x.shape[1]}.")
        return x


def fit_projection(x_train_scaled: np.ndarray, variance: float | None):
    """Fit PCA when selected, otherwise return a validated identity projection."""
    if variance is None:
        return IdentityProjection().fit(x_train_scaled)
    return fit_pca(x_train_scaled, variance)


def save_transformers(scaler, pca) -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, config.SCALER_PATH)
    joblib.dump(pca, config.PCA_PATH)


def load_transformers():
    return joblib.load(config.SCALER_PATH), joblib.load(config.PCA_PATH)
