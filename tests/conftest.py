"""Shared pytest fixtures."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_and_prepare


@pytest.fixture(scope="session")
def prepared_df():
    """The fully engineered dataframe, loaded once per test session."""
    return load_and_prepare()


@pytest.fixture(scope="session")
def split_data(prepared_df):
    """Train/test split and feature matrices."""
    from src.data import split_features_target
    from src.splits import time_based_split

    train, test, cut = time_based_split(prepared_df)
    X_train, y_train = split_features_target(train)
    X_test, y_test = split_features_target(test)
    return {
        "train": train,
        "test": test,
        "cut": cut,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
