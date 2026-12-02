"""Evaluation helpers: baselines, score tables, and plot generation.

All figures are written to `docs/images/` and all tables to `docs/results/`
so the README and documentation can reference them.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering: no display required

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import IMAGES_DIR, RESULTS_DIR
from src.metrics import get_metrics, metrics_frame, regression_accuracy

# Consistent visual style for every chart in the project
sns.set_theme(style="whitegrid", context="talk")
PALETTE = {"svr": "#2563eb", "baseline": "#94a3b8", "linear": "#f59e0b"}


def compute_baselines(X_train, y_train, X_test, y_test, predict_fn) -> dict:
    """Mean baseline and LinearRegression baseline, exactly as the notebook."""
    from src.model import build_linear_baseline

    mean_train_pred = np.full(len(y_train), y_train.mean())
    mean_test_pred = np.full(len(y_test), y_train.mean())

    scores = {
        "Mean baseline | train": get_metrics(y_train, mean_train_pred),
        "Mean baseline | test": get_metrics(y_test, mean_test_pred),
    }

    lin = build_linear_baseline()
    lin.fit(X_train, y_train)
    scores["LinReg | train"] = get_metrics(y_train, predict_fn(lin, X_train))
    scores["LinReg | test"] = get_metrics(y_test, predict_fn(lin, X_test))
    return scores


def save_scores(scores: dict, filename: str = "model_scores.csv") -> Path:
    """Save the full metric table to docs/results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    metrics_frame(scores).round(6).to_csv(path)
    return path


def plot_predictions_vs_actual(y_true, y_pred, path: Path | None = None) -> Path:
    """Scatter of predicted vs actual surge plus the perfect-prediction line."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = path or IMAGES_DIR / "svr_predictions_vs_actual.png"

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_true, y_pred, s=6, alpha=0.25, color=PALETTE["svr"], edgecolor="none")
    lims = [1.0, max(float(np.max(y_true)), float(np.max(y_pred)))]
    ax.plot(lims, lims, "r--", linewidth=2, label="Perfect prediction")
    ax.set_xlabel("Actual surge multiplier")
    ax.set_ylabel("Predicted surge multiplier")
    ax.set_title("SVR: Predicted vs Actual (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_error_distribution(y_true, y_pred, path: Path | None = None) -> Path:
    """Histogram of residuals (actual - predicted)."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = path or IMAGES_DIR / "svr_error_distribution.png"

    errors = np.asarray(y_true) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(errors, bins=60, color=PALETTE["svr"], alpha=0.85, edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=2)
    ax.set_xlabel("Error (actual − predicted)")
    ax.set_ylabel("Number of rows")
    ax.set_title("SVR: Error Distribution (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_model_comparison(scores: dict, path: Path | None = None) -> Path:
    """Bar chart comparing test R2 across baseline, linear, and SVR."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = path or IMAGES_DIR / "model_comparison_r2.png"

    names, values, colors = [], [], []
    for key in ["Mean baseline | test", "LinReg | test", "SVR | test"]:
        if key not in scores:
            continue
        names.append(key.split(" |")[0])
        values.append(scores[key]["R2"])
        colors.append(
            PALETTE["svr"] if key.startswith("SVR")
            else PALETTE["linear"] if key.startswith("LinReg")
            else PALETTE["baseline"]
        )

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(names, values, color=colors, width=0.55)
    ax.set_ylabel("R² on test set")
    ax.set_title("Model Comparison: R² (higher is better)")
    ax.set_ylim(min(0, min(values) - 0.05), 1.02)
    for bar, value in zip(bars, values, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{value:.4f}",
            ha="center",
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_target_distribution(df, target: str, path: Path | None = None) -> Path:
    """Distribution of the surge multiplier target."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = path or IMAGES_DIR / "target_distribution.png"

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(df[target], bins=60, color=PALETTE["svr"], alpha=0.85, edgecolor="white")
    ax.set_xlabel("Surge multiplier")
    ax.set_ylabel("Number of rows")
    ax.set_title("Target Distribution: Surge Multiplier")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_demand_supply_relationship(df, path: Path | None = None) -> Path:
    """Scatter: demand/supply ratio vs surge, coloured by rain."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = path or IMAGES_DIR / "demand_supply_vs_surge.png"

    sample = df.sample(min(8_000, len(df)), random_state=0)
    fig, ax = plt.subplots(figsize=(8, 6))
    for rain_value, label, color in [(0, "Clear", "#f59e0b"), (1, "Rain", "#2563eb")]:
        subset = sample[sample["rain"] == rain_value]
        ax.scatter(
            subset["demand_supply_ratio"],
            subset["surge_multiplier_noisy"],
            s=8,
            alpha=0.3,
            label=label,
            color=color,
            edgecolor="none",
        )
    ax.set_xlabel("Demand / supply ratio")
    ax.set_ylabel("Surge multiplier")
    ax.set_title("Demand–Supply Ratio vs Surge")
    ax.legend(title="Weather")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_correlation_heatmap(df, path: Path | None = None) -> Path:
    """Correlation heatmap of numeric features and target."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = path or IMAGES_DIR / "correlation_heatmap.png"

    cols = [
        "demand", "supply", "rain", "temp_c", "demand_supply_ratio",
        "log_demand", "log_supply", "hour_of_day", "day_of_week",
        "is_weekend", "surge_multiplier_noisy",
    ]
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                annot_kws={"size": 9}, square=True, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def accuracy_summary(y_train, train_pred, y_test, test_pred, tolerance: float = 0.05) -> dict:
    """Train/test 'within tolerance' accuracy, as in the notebook."""
    return {
        "train_accuracy": regression_accuracy(y_train, train_pred, tolerance),
        "test_accuracy": regression_accuracy(y_test, test_pred, tolerance),
    }
