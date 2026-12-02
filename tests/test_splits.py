"""Tests for the time-based split logic."""

import pandas as pd

from src.splits import time_based_split, train_val_split


def test_split_sizes_sum_to_total(prepared_df):
    train, test, _ = time_based_split(prepared_df)
    assert len(train) + len(test) == len(prepared_df)


def test_no_time_overlap(prepared_df):
    train, test, _ = time_based_split(prepared_df)
    assert train["timestamp"].max() < test["timestamp"].min()


def test_test_is_last_20_percent_of_hours(prepared_df):
    train, test, _ = time_based_split(prepared_df)
    total_hours = prepared_df["timestamp"].nunique()
    expected_test_hours = total_hours - int(total_hours * 0.8)
    assert test["timestamp"].nunique() == expected_test_hours


def test_cutoff_is_a_timestamp(prepared_df):
    _, _, cut = time_based_split(prepared_df)
    assert isinstance(cut, pd.Timestamp)


def test_inner_validation_split_preserves_order(prepared_df):
    train, _, _ = time_based_split(prepared_df)
    fit_part, val_part, _ = train_val_split(train)
    assert fit_part["timestamp"].max() < val_part["timestamp"].min()
    assert len(fit_part) + len(val_part) == len(train)
