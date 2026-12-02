"""Tests for data loading and feature engineering."""

import numpy as np
import pandas as pd

from src.config import DATA_START_DATE, FEATURES, TARGET
from src.data import engineer_features


def test_raw_data_loads(prepared_df):
    assert len(prepared_df) > 0


def test_only_2023_window_is_used(prepared_df):
    assert prepared_df["timestamp"].min() >= pd.Timestamp(DATA_START_DATE)


def test_all_features_and_target_exist(prepared_df):
    for column in FEATURES + [TARGET]:
        assert column in prepared_df.columns


def test_dropped_columns_are_gone(prepared_df):
    for column in ["hour", "temp", "is_rainy", "weather_main"]:
        assert column not in prepared_df.columns


def test_temp_c_conversion(prepared_df):
    # January temperatures in Celsius should be cold, never Kelvin
    assert prepared_df["temp_c"].max() < 100


def test_log_features_are_log1p(prepared_df):
    expected = np.log1p(prepared_df["demand"])
    pd.testing.assert_series_equal(
        prepared_df["log_demand"].reset_index(drop=True),
        expected.reset_index(drop=True),
        check_names=False,
    )


def test_is_weekend_is_binary(prepared_df):
    assert set(prepared_df["is_weekend"].unique()) <= {0, 1}


def test_demand_supply_ratio_matches_raw(prepared_df):
    expected = prepared_df["demand"] / prepared_df["supply"]
    np.testing.assert_allclose(prepared_df["demand_supply_ratio"], expected)


def test_no_nulls_in_features(prepared_df):
    assert not prepared_df[FEATURES].isna().any().any()


def test_engineer_features_is_deterministic():
    from src.data import load_raw_data

    raw = load_raw_data()
    first = engineer_features(raw)
    second = engineer_features(raw)
    pd.testing.assert_frame_equal(first, second)


def test_supply_is_strictly_positive(prepared_df):
    assert (prepared_df["supply"] > 0).all()
