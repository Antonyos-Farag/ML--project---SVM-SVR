"""Tests for metrics and prediction clipping."""

import numpy as np
import pytest

from src.metrics import get_metrics, regression_accuracy
from src.model import build_linear_baseline, build_svr_pipeline, predict_surge


def test_get_metrics_keys():
    metrics = get_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert set(metrics) == {"MSE", "RMSE", "MAE", "R2"}


def test_perfect_predictions_score_perfectly():
    y = np.array([1.0, 1.5, 2.0, 1.2])
    metrics = get_metrics(y, y)
    assert metrics["MSE"] == pytest.approx(0.0)
    assert metrics["MAE"] == pytest.approx(0.0)
    assert metrics["R2"] == pytest.approx(1.0)


def test_rmse_is_sqrt_of_mse():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 1.9, 3.2])
    metrics = get_metrics(y_true, y_pred)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(metrics["MSE"]))


def test_regression_accuracy_all_within_tolerance():
    y = np.array([1.0, 2.0, 3.0])
    assert regression_accuracy(y, y, tolerance=0.05) == pytest.approx(1.0)


def test_regression_accuracy_counts_relative_errors():
    y_true = np.array([1.0, 2.0])
    y_pred = np.array([1.0, 3.0])  # second row is 50% off
    assert regression_accuracy(y_true, y_pred, tolerance=0.05) == pytest.approx(0.5)


def test_predict_surge_never_goes_below_one():
    model = build_linear_baseline()
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([-5.0, -4.0, -3.0])
    model.fit(X, y)
    predictions = predict_surge(model, X)
    assert (predictions >= 1.0).all()


def test_pipeline_has_scaler_then_svr():
    pipeline = build_svr_pipeline()
    assert list(pipeline.named_steps) == ["scaler", "svr"]
    assert pipeline.named_steps["svr"].kernel == "rbf"


def test_svr_hyperparameters_match_notebook():
    svr = build_svr_pipeline().named_steps["svr"]
    assert svr.C == 1
    assert svr.epsilon == 0.02
    assert svr.gamma == "scale"


def test_overrides_apply():
    svr = build_svr_pipeline(C=5, epsilon=0.01).named_steps["svr"]
    assert svr.C == 5
    assert svr.epsilon == 0.01
