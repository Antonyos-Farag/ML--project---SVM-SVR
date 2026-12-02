"""Hyperparameter sweep for SVR.

Reproduces the notebook's 3x3 grid over C and epsilon, evaluated on a
time-based validation slice carved from the training period.
"""

from __future__ import annotations

from itertools import product

import pandas as pd

from src.config import FEATURES, TARGET, TUNING_GRID
from src.metrics import get_metrics
from src.model import build_svr_pipeline, predict_surge
from src.splits import train_val_split


def run_tuning_sweep(
    train: pd.DataFrame,
    features: list[str] | None = None,
    target: str = TARGET,
    grid: dict | None = None,
    sample_rows: int = 8_000,
    random_state: int = 0,
) -> pd.DataFrame:
    """Run the C x epsilon grid and return results sorted by R2 (desc)."""
    features = features or FEATURES
    grid = grid or TUNING_GRID

    fit_part, val_part, _ = train_val_split(train)
    fit_part = fit_part.sample(sample_rows, random_state=random_state)

    rows = []
    for C, eps in product(grid["C"], grid["epsilon"]):
        model = build_svr_pipeline(C=C, epsilon=eps)
        model.fit(fit_part[features], fit_part[target])
        scores = get_metrics(
            val_part[target],
            predict_surge(model, val_part[features]),
        )
        rows.append({"C": C, "epsilon": eps, **scores})

    return pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
