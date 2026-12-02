"""End-to-end training pipeline.

One function runs the entire project: load -> split -> baselines -> SVR ->
evaluate -> plots -> save model + scores. The CLI (`scripts/train.py`) is a
thin wrapper around `run_pipeline`.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import (
    ACCURACY_TOLERANCE,
    DATA_PATH,
    FAST_MODE_ROWS,
    FEATURES,
    MODEL_PATH,
    RESULTS_DIR,
    TARGET,
)
from src.data import load_and_prepare, split_features_target
from src.evaluate import (
    accuracy_summary,
    compute_baselines,
    plot_correlation_heatmap,
    plot_demand_supply_relationship,
    plot_error_distribution,
    plot_model_comparison,
    plot_predictions_vs_actual,
    plot_target_distribution,
    save_scores,
)
from src.metrics import get_metrics, metrics_frame
from src.model import build_svr_pipeline, fit_model, predict_surge, save_model
from src.splits import time_based_split


def run_pipeline(
    data_path: str | Path = DATA_PATH,
    fast_mode: bool = False,
    save_artifacts: bool = True,
    make_plots: bool = True,
    verbose: bool = True,
) -> dict:
    """Run the full pipeline and return a results dictionary.

    Parameters
    ----------
    data_path : path to the raw CSV
    fast_mode : if True, fit SVR on a 8,000-row subsample (notebook's FAST_MODE)
    save_artifacts : persist model + score CSV
    make_plots : render all figures into docs/images/
    """
    df = load_and_prepare(data_path)
    train, test, cut = time_based_split(df)
    X_train, y_train = split_features_target(train)
    X_test, y_test = split_features_target(test)

    if verbose:
        print(f"Dataset: {len(df):,} rows | {df['timestamp'].min()} -> {df['timestamp'].max()}")
        print(f"Train: {X_train.shape} | Test: {X_test.shape} | cutoff: {cut}")
        print(f"Train period: {train['timestamp'].min()} -> {train['timestamp'].max()}")
        print(f"Test  period: {test['timestamp'].min()} -> {test['timestamp'].max()}")

    # --- sanity checks from the notebook -----------------------------------
    assert df["timestamp"].notna().all(), "Some timestamps failed to parse"
    assert (df["supply"] > 0).all(), "supply must be > 0 (ratio divides by it)"
    assert train["timestamp"].max() < test["timestamp"].min(), "train/test overlap"
    assert not X_train.isna().any().any() and not X_test.isna().any().any(), "NaNs in features"

    scores = compute_baselines(X_train, y_train, X_test, y_test, predict_surge)

    if fast_mode:
        fit_rows = train.sample(FAST_MODE_ROWS, random_state=0)
        X_fit, y_fit = fit_rows[FEATURES], fit_rows[TARGET]
    else:
        X_fit, y_fit = X_train, y_train

    svr = build_svr_pipeline()
    svr, train_seconds = fit_model(svr, X_fit, y_fit, verbose=verbose)

    train_pred = predict_surge(svr, X_train)
    test_pred = predict_surge(svr, X_test)

    scores["SVR | train"] = get_metrics(y_train, train_pred)
    scores["SVR | test"] = get_metrics(y_test, test_pred)

    acc = accuracy_summary(y_train, train_pred, y_test, test_pred, ACCURACY_TOLERANCE)
    results_table = metrics_frame(scores)

    if verbose:
        print("\n" + results_table.round(4).to_string())
        ratio = scores["SVR | test"]["MSE"] / scores["Mean baseline | test"]["MSE"]
        print(f"\nSVR test MSE is {ratio:.1%} of the baseline's test MSE")
        gap = scores["SVR | train"]["R2"] - scores["SVR | test"]["R2"]
        print(f"Gap between train and test R2: {gap:+.4f}")
        print(f"SVR train accuracy within 5%: {acc['train_accuracy']:.2%}")
        print(f"SVR test accuracy within 5%:  {acc['test_accuracy']:.2%}")

    artifacts = {}
    if save_artifacts:
        model_path = save_model(svr, MODEL_PATH)
        scores_path = save_scores(scores)
        artifacts["model"] = str(model_path)
        artifacts["scores"] = str(scores_path)

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        summary = {
            "rows": int(len(df)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "cutoff": str(cut),
            "train_seconds": round(train_seconds, 2),
            "fast_mode": fast_mode,
            "features": FEATURES,
            "target": TARGET,
            "metrics": {k: {m: round(v, 6) for m, v in vals.items()} for k, vals in scores.items()},
            "accuracy_within_5pct": {k: round(v, 6) for k, v in acc.items()},
        }
        summary_path = RESULTS_DIR / "training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2))
        artifacts["summary"] = str(summary_path)

    if make_plots:
        artifacts["plots"] = [
            str(plot_predictions_vs_actual(y_test, test_pred)),
            str(plot_error_distribution(y_test, test_pred)),
            str(plot_model_comparison(scores)),
            str(plot_target_distribution(df, TARGET)),
            str(plot_demand_supply_relationship(df)),
            str(plot_correlation_heatmap(df)),
        ]

    return {
        "scores": scores,
        "table": results_table,
        "accuracy": acc,
        "train_seconds": train_seconds,
        "model": svr,
        "artifacts": artifacts,
        "df": df,
        "train": train,
        "test": test,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "test_predictions": test_pred,
    }
