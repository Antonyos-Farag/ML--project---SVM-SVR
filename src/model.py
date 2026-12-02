"""SVR model definition, training, and persistence.

The model is a scikit-learn Pipeline:

    StandardScaler  ->  SVR(kernel="rbf", C=1, epsilon=0.02, gamma="scale")

Scaling matters for RBF SVR: the kernel measures Euclidean distance, so
features on different scales would distort the geometry.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.config import MIN_SURGE, MODEL_PATH, SVR_PARAMS


def build_svr_pipeline(**overrides) -> Pipeline:
    """Build the StandardScaler + SVR pipeline.

    Any keyword overrides SVR hyperparameters, which is how the tuning sweep
    reuses this exact same construction.
    """
    params = {**SVR_PARAMS, **overrides}
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svr", SVR(**params)),
        ]
    )


def build_linear_baseline() -> Pipeline:
    """The LinearRegression baseline from the notebook, also scaled."""
    from sklearn.linear_model import LinearRegression

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lin", LinearRegression()),
        ]
    )


def fit_model(model: Pipeline, X, y, verbose: bool = True) -> tuple[Pipeline, float]:
    """Fit a model and return (fitted_model, elapsed_seconds)."""
    t0 = time.time()
    model.fit(X, y)
    elapsed = time.time() - t0
    if verbose:
        print(f"Model trained on {len(X):,} rows in {elapsed:.1f} seconds")
    return model, elapsed


def predict_surge(model: Pipeline, X, min_surge: float = MIN_SURGE) -> np.ndarray:
    """Predict and clip to the valid surge range [1.0, +inf).

    A surge multiplier below 1.0 is not meaningful, so predictions are clipped
    exactly as in the notebook: `np.clip(model.predict(X), 1.0, None)`.
    """
    return np.clip(model.predict(X), min_surge, None)


def save_model(model: Pipeline, path: str | Path = MODEL_PATH) -> Path:
    """Persist the fitted pipeline with joblib, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: str | Path = MODEL_PATH) -> Pipeline:
    """Load a previously saved pipeline."""
    return joblib.load(path)
