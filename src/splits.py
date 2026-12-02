"""Time-based train/test splitting.

The notebook splits on *unique hours*, not rows, so every row from a given
hour lands entirely in train or entirely in test. This prevents the same
timestamp leaking across the split.

    hours = np.sort(df["timestamp"].unique())
    cut   = hours[int(len(hours) * 0.8)]
    train = df[df["timestamp"] <  cut]
    test  = df[df["timestamp"] >= cut]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, TEST_SIZE


def time_based_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    timestamp_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split into (train, test, cutoff) using the notebook's exact rule."""
    hours = np.sort(df[timestamp_col].unique())
    cut = pd.Timestamp(hours[int(len(hours) * (1 - test_size))])
    train = df[df[timestamp_col] < cut]
    test = df[df[timestamp_col] >= cut]
    return train, test, cut


def train_val_split(
    train: pd.DataFrame,
    test_size: float = TEST_SIZE,
    timestamp_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Inner split used for the hyperparameter sweep in the notebook."""
    hours = np.sort(train[timestamp_col].unique())
    cut = pd.Timestamp(hours[int(len(hours) * (1 - test_size))])
    return train[train[timestamp_col] < cut], train[train[timestamp_col] >= cut], cut


def sample_fit_rows(
    train: pd.DataFrame,
    n: int = 8_000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Reproduce `train.sample(8000, random_state=0)` used by tuning/FAST_MODE."""
    return train.sample(n, random_state=random_state)
