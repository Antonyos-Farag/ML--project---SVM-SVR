"""Evaluation metrics used throughout the project.

Four regression metrics plus a custom "accuracy within tolerance" measure:

    MSE / RMSE / MAE  -> lower is better
    R2                -> higher is better (1.0 = perfect)
    accuracy@5%       -> share of predictions within 5% of the true value
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_metrics(y_true, y_pred) -> dict[str, float]:
    """Return the four regression metrics as a dictionary.

    Identical to the notebook's `get_metrics`.
    """
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def regression_accuracy(y_true, y_pred, tolerance: float = 0.05) -> float:
    """Share of predictions within `tolerance` relative error of the truth.

    Identical to the notebook's `regression_accuracy`.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    percentage_error = np.abs((y_true - y_pred) / y_true)
    return float((percentage_error <= tolerance).mean())


def metrics_frame(scores: dict[str, dict[str, float]]):
    """Turn a {name: metrics} mapping into a rounded DataFrame."""
    import pandas as pd

    return pd.DataFrame(scores).T
