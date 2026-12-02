"""Data loading and preprocessing.

Every transformation here mirrors the original notebook cell-for-cell:

    df["timestamp"] = pd.to_datetime(df["hour"], errors="coerce")
    df = df[df["timestamp"] >= "2023-01-01"].copy()
    df["temp_c"] = df["temp"] - 273.15
    df["demand_supply_ratio"] = df["demand"] / df["supply"]
    df["log_demand"] = np.log1p(df["demand"])
    df["log_supply"] = np.log1p(df["supply"])
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df = df.drop(columns=["hour", "temp", "is_rainy", "weather_main"])
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PATH, DATA_START_DATE


def load_raw_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV exactly as the notebook does."""
    return pd.read_csv(path)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps from the notebook, in order."""
    df = df.copy()

    df["timestamp"] = pd.to_datetime(df["hour"], errors="coerce")
    df = df[df["timestamp"] >= DATA_START_DATE].copy()

    df["temp_c"] = df["temp"] - 273.15
    df["demand_supply_ratio"] = df["demand"] / df["supply"]
    df["log_demand"] = np.log1p(df["demand"])
    df["log_supply"] = np.log1p(df["supply"])
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df = df.drop(
        columns=["hour", "temp", "is_rainy", "weather_main"],
        errors="ignore",
    )
    return df


def load_and_prepare(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and return the fully engineered dataframe."""
    return engineer_features(load_raw_data(path))


def split_features_target(
    df: pd.DataFrame,
    features: list[str] | None = None,
    target: str | None = None,
):
    """Return X, y using the configured (or supplied) feature list and target."""
    from src.config import FEATURES, TARGET

    features = features or FEATURES
    target = target or TARGET
    return df[features], df[target]
