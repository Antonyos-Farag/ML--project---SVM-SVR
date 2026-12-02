#!/usr/bin/env python3
"""Generate the visual learning guide: diagrams + graphs from your real data.

This script does NOT modify the original notebook or any source code.
It only reads the dataset and saved model, and writes images/docs.

Usage:
    python scripts/build_visual_guide.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

from src.config import DATA_PATH, FEATURES, MODEL_PATH, TARGET
from src.data import load_and_prepare
from src.metrics import get_metrics
from src.model import load_model, predict_surge
from src.splits import time_based_split

OUT = Path(__file__).resolve().parents[1] / "docs" / "visual-guide" / "images"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2563eb"
ORANGE = "#f59e0b"
GREEN = "#16a34a"
RED = "#dc2626"
SLATE = "#475569"
LIGHT = "#e2e8f0"

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cbd5e1",
    "axes.titleweight": "bold",
    "font.size": 12,
})


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {name}")
    return path


def box(ax, x, y, w, h, text, color=BLUE, fontsize=12):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=2, edgecolor=color, facecolor=color + "18",
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color="#0f172a")


def arrow(ax, x1, y1, x2, y2, color=SLATE):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>" if False else "- |>", color=color, lw=2))


# ---------------------------------------------------------------------------
# 01 — Pipeline overview diagram
# ---------------------------------------------------------------------------
def diagram_pipeline():
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5); ax.axis("off")
    steps = [
        ("1\nLoad CSV", BLUE),
        ("2\nEngineer\nfeatures", BLUE),
        ("3\nTime-based\nsplit", ORANGE),
        ("4\nScale +\ntrain SVR", GREEN),
        ("5\nEvaluate\n+ save", GREEN),
    ]
    x = 0.2
    for i, (label, color) in enumerate(steps):
        box(ax, x, 1.5, 2.1, 2, label, color=color, fontsize=13)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.55, 2.5), xytext=(x + 2.15, 2.5),
                        arrowprops=dict(arrowstyle="- |>", color=SLATE, lw=2.5))
        x += 2.55
    ax.set_title("Your project pipeline: from CSV to a saved surge-pricing model",
                 fontsize=16, pad=15)
    return save(fig, "01_pipeline_overview.png")


# ---------------------------------------------------------------------------
# 02 — Train/test split diagram
# ---------------------------------------------------------------------------
def diagram_split(df):
    train, test, cut = time_based_split(df)
    fig, ax = plt.subplots(figsize=(12, 3.8))
    start = df["timestamp"].min(); end = df["timestamp"].max()
    total = (end - start).total_seconds()
    cut_pos = (cut - start).total_seconds() / total

    ax.barh([0], [cut_pos], color=BLUE, height=0.5, label=f"Train ({len(train):,} rows)")
    ax.barh([0], [1 - cut_pos], left=[cut_pos], color=ORANGE, height=0.5,
            label=f"Test ({len(test):,} rows)")
    ax.axvline(cut_pos, color=RED, linestyle="--", linewidth=2)
    ax.text(cut_pos, 0.42, f"cutoff\n{cut:%b %d, %H:%M}", ha="center", color=RED,
            fontweight="bold", fontsize=11)
    ax.text(cut_pos / 2, 0, f"TRAIN\n{len(train):,} rows", ha="center", va="center",
            color="white", fontweight="bold", fontsize=14)
    ax.text(cut_pos + (1 - cut_pos) / 2, 0, f"TEST\n{len(test):,} rows", ha="center",
            va="center", color="white", fontweight="bold", fontsize=14)
    ax.set_xlim(0, 1); ax.set_yticks([])
    ax.set_xticks([0, cut_pos, 1])
    ax.set_xticklabels([f"{start:%b %d}", f"{cut:%b %d}", f"{end:%b %d}"])
    ax.set_title("Time-based split: train on the past, test on the future", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=2, frameon=False)
    return save(fig, "02_train_test_split.png")


# ---------------------------------------------------------------------------
# 03 — Feature engineering diagram
# ---------------------------------------------------------------------------
def diagram_features():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12); ax.set_ylim(0, 10); ax.axis("off")
    raw = [("demand", 8.4), ("supply", 7.0), ("temp (K)", 5.6),
           ("rain", 4.2), ("day_of_week", 2.8), ("hour", 1.4)]
    engineered = [
        ("demand_supply_ratio = demand / supply", 8.4),
        ("log_demand, log_supply = log1p(...)", 7.0),
        ("temp_c = temp − 273.15", 5.6),
        ("rain  (unchanged)", 4.2),
        ("is_weekend = day_of_week >= 5", 2.8),
        ("timestamp = to_datetime(hour)", 1.4),
    ]
    for label, y in raw:
        box(ax, 0.3, y, 3.0, 0.9, label, color=SLATE, fontsize=12)
    for label, y in engineered:
        box(ax, 7.4, y, 4.3, 0.9, label, color=BLUE, fontsize=11)
    for (_, y1), (_, y2) in zip(raw, engineered):
        ax.annotate("", xy=(7.35, y2 + 0.45), xytext=(3.35, y1 + 0.45),
                    arrowprops=dict(arrowstyle="- |>", color=ORANGE, lw=2))
    ax.text(1.8, 9.7, "RAW COLUMNS", ha="center", fontweight="bold", color=SLATE, fontsize=14)
    ax.text(9.55, 9.7, "MODEL FEATURES", ha="center", fontweight="bold", color=BLUE, fontsize=14)
    ax.set_title("Feature engineering: turning raw columns into model inputs", pad=10)
    return save(fig, "03_feature_engineering.png")


# ---------------------------------------------------------------------------
# 04 — SVR epsilon tube diagram
# ---------------------------------------------------------------------------
def diagram_svr_tube():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 10, 60)
    y = 0.12 * x + 0.4 * np.sin(x) + rng.normal(0, 0.12, len(x))
    coef = np.polyfit(x, y, 3)
    xs = np.linspace(0, 10, 200)
    ys = np.polyval(coef, xs)
    eps = 0.22

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(xs, ys, color=BLUE, linewidth=3, label="SVR prediction function")
    ax.fill_between(xs, ys - eps, ys + eps, color=BLUE, alpha=0.15,
                    label=f"ε-tube (ε = {eps})")
    ax.plot(xs, ys + eps, "--", color=BLUE, linewidth=1.2)
    ax.plot(xs, ys - eps, "--", color=BLUE, linewidth=1.2)
    ax.scatter(x, y, s=45, color=SLATE, alpha=0.7, zorder=3, label="Training rows")
    outside = np.abs(y - np.polyval(coef, x)) > eps
    ax.scatter(x[outside], y[outside], s=130, facecolor="none", edgecolor=RED,
               linewidth=2, zorder=4, label="Errors outside the tube")
    ax.set_xlabel("Feature value")
    ax.set_ylabel("Surge multiplier")
    ax.set_title("SVR: the ε-insensitive tube ignores small errors")
    ax.legend(loc="upper left", frameon=True)
    return save(fig, "04_svr_epsilon_tube.png")


# ---------------------------------------------------------------------------
# 05 — Hyperparameter explanation
# ---------------------------------------------------------------------------
def diagram_hyperparameters():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # epsilon
    ax = axes[0]
    xs = np.linspace(-3, 3, 200)
    for eps, c in [(0.1, GREEN), (0.4, ORANGE), (0.8, RED)]:
        loss = np.maximum(0, np.abs(xs) - eps)
        ax.plot(xs, loss, linewidth=2.5, color=c, label=f"ε = {eps}")
    ax.set_title("Epsilon (ε): tolerance width")
    ax.set_xlabel("Error"); ax.set_ylabel("Loss")
    ax.legend(frameon=False)

    # C
    ax = axes[1]
    errors = np.linspace(0, 2, 200)
    for cval, col in [(0.1, GREEN), (1, ORANGE), (10, RED)]:
        ax.plot(errors, cval * errors, linewidth=2.5, color=col, label=f"C = {cval}")
    ax.set_title("C: penalty for errors outside tube")
    ax.set_xlabel("Error outside tube"); ax.set_ylabel("Penalty")
    ax.legend(frameon=False)

    # gamma
    ax = axes[2]
    d = np.linspace(0, 5, 200)
    for gamma, col in [(0.1, GREEN), (0.5, ORANGE), (2.0, RED)]:
        ax.plot(d, np.exp(-gamma * d ** 2), linewidth=2.5, color=col,
                label=f"γ = {gamma}")
    ax.set_title("Gamma (γ): reach of each point")
    ax.set_xlabel("Distance between points"); ax.set_ylabel("Kernel similarity")
    ax.legend(frameon=False)

    fig.suptitle("How your three SVR hyperparameters behave", fontsize=17,
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    return save(fig, "05_svr_hyperparameters.png")


# ---------------------------------------------------------------------------
# 06 — RBF kernel intuition
# ---------------------------------------------------------------------------
def diagram_rbf_kernel():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    rng = np.random.default_rng(0)
    inner = rng.normal(0, 0.6, (80, 2))
    angles = rng.uniform(0, 2 * np.pi, 80)
    outer = np.column_stack([3 * np.cos(angles), 3 * np.sin(angles)])
    ax.scatter(inner[:, 0], inner[:, 1], color=BLUE, label="Class A", s=45)
    ax.scatter(outer[:, 0], outer[:, 1], color=ORANGE, label="Class B", s=45)
    ax.set_title("Original space: not linearly separable")
    ax.legend(frameon=False)

    ax = axes[1]
    r_inner = np.linalg.norm(inner, axis=1)
    r_outer = np.linalg.norm(outer, axis=1)
    ax.scatter(r_inner, np.zeros_like(r_inner), color=BLUE, s=45, label="Class A")
    ax.scatter(r_outer, np.zeros_like(r_outer), color=ORANGE, s=45, label="Class B")
    ax.axvline(2, color=RED, linestyle="--", linewidth=2, label="Simple threshold")
    ax.set_yticks([])
    ax.set_xlabel("Distance from centre")
    ax.set_title("After RBF feature mapping: separable")
    ax.legend(frameon=False)
    fig.suptitle("The kernel idea: measure similarity instead of drawing straight lines",
                 fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save(fig, "06_rbf_kernel_idea.png")


# ---------------------------------------------------------------------------
# 07 — Prediction flow diagram
# ---------------------------------------------------------------------------
def diagram_prediction_flow():
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5); ax.axis("off")
    steps = [
        ("Raw inputs\ndemand, supply\ntemp, rain, day", SLATE),
        ("Engineered\n6 features", BLUE),
        ("StandardScaler\n(mean=0, std=1)", BLUE),
        ("SVR\nRBF kernel", GREEN),
        ("np.clip(·, 1.0, ∞)\nsurge ≥ 1.0", ORANGE),
    ]
    x = 0.2
    for i, (label, color) in enumerate(steps):
        box(ax, x, 1.3, 2.15, 2.2, label, color=color, fontsize=11)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.55, 2.4), xytext=(x + 2.2, 2.4),
                        arrowprops=dict(arrowstyle="- |>", color=SLATE, lw=2.5))
        x += 2.55
    ax.set_title("What happens when you call predict_surge(model, X)", fontsize=16, pad=15)
    return save(fig, "07_prediction_flow.png")


# ---------------------------------------------------------------------------
# 08 — Target distribution
# ---------------------------------------------------------------------------
def plot_target(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(df[TARGET], bins=60, color=BLUE, edgecolor="white")
    axes[0].axvline(df[TARGET].mean(), color=RED, linestyle="--", linewidth=2,
                    label=f"Mean = {df[TARGET].mean():.3f}")
    axes[0].set_title("Distribution of surge multiplier")
    axes[0].set_xlabel("Surge multiplier"); axes[0].set_ylabel("Rows")
    axes[0].legend(frameon=False)

    share = (df[TARGET] == 1.0).mean()
    axes[1].pie([share, 1 - share], labels=[f"No surge (1.0)\n{share:.1%}",
                                            f"Surge (> 1.0)\n{1-share:.1%}"],
                colors=[LIGHT, BLUE], startangle=90, textprops={"fontsize": 13},
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title("How often does surge happen?")
    fig.tight_layout()
    return save(fig, "08_target_distribution.png")


# ---------------------------------------------------------------------------
# 09 — Correlation heatmap
# ---------------------------------------------------------------------------
def plot_correlation(df):
    cols = ["demand", "supply", "rain", "temp_c", "demand_supply_ratio",
            "log_demand", "log_supply", "hour_of_day", "day_of_week",
            "is_weekend", TARGET]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, ax=ax, annot_kws={"size": 9})
    ax.set_title("Correlation heatmap: what moves with surge?", pad=14)
    fig.tight_layout()
    return save(fig, "09_correlation_heatmap.png")


# ---------------------------------------------------------------------------
# 10 — Demand/supply vs surge
# ---------------------------------------------------------------------------
def plot_ratio_vs_surge(df):
    sample = df.sample(min(8000, len(df)), random_state=0)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for value, label, color in [(0, "Clear", ORANGE), (1, "Rain", BLUE)]:
        subset = sample[sample["rain"] == value]
        ax.scatter(subset["demand_supply_ratio"], subset[TARGET], s=12, alpha=0.3,
                   color=color, label=label, edgecolor="none")
    ax.set_xlabel("Demand / supply ratio")
    ax.set_ylabel("Surge multiplier")
    ax.set_title("Demand–supply ratio vs surge, coloured by weather")
    ax.legend(title="Weather", frameon=True)
    fig.tight_layout()
    return save(fig, "10_demand_supply_vs_surge.png")


# ---------------------------------------------------------------------------
# 11 — Feature relationships (boxplots)
# ---------------------------------------------------------------------------
def plot_feature_effects(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.boxplot(data=df, x="rain", y=TARGET, ax=axes[0], hue="rain",
                palette=[ORANGE, BLUE], legend=False)
    axes[0].set_title("Surge by rain")
    axes[0].set_xticklabels(["Clear", "Rain"])

    sns.boxplot(data=df, x="is_weekend", y=TARGET, ax=axes[1], hue="is_weekend",
                palette=[SLATE, GREEN], legend=False)
    axes[1].set_title("Surge by weekend")
    axes[1].set_xticklabels(["Weekday", "Weekend"])

    df = df.copy()
    df["temp_bin"] = pd.cut(df["temp_c"], bins=5)
    sns.boxplot(data=df, x="temp_bin", y=TARGET, ax=axes[2], color=BLUE)
    axes[2].set_title("Surge by temperature band")
    axes[2].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return save(fig, "11_feature_effects.png")


# ---------------------------------------------------------------------------
# 12 — Hourly pattern
# ---------------------------------------------------------------------------
def plot_hourly_pattern(df):
    hourly = df.groupby("hour_of_day")[TARGET].mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(hourly.index, hourly.values, marker="o", color=BLUE, linewidth=2.5)
    ax.fill_between(hourly.index, hourly.values, alpha=0.15, color=BLUE)
    ax.set_xticks(range(0, 24))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average surge multiplier")
    ax.set_title("Average surge by hour of day")
    fig.tight_layout()
    return save(fig, "12_hourly_pattern.png")


# ---------------------------------------------------------------------------
# 13 — Predicted vs actual
# ---------------------------------------------------------------------------
def plot_pred_vs_actual(y_test, pred):
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.scatter(y_test, pred, s=8, alpha=0.25, color=BLUE, edgecolor="none")
    lims = [1.0, max(float(np.max(y_test)), float(np.max(pred)))]
    ax.plot(lims, lims, "r--", linewidth=2.5, label="Perfect prediction")
    ax.set_xlabel("Actual surge multiplier")
    ax.set_ylabel("Predicted surge multiplier")
    ax.set_title("SVR: predicted vs actual (test set)")
    ax.legend(frameon=True)
    fig.tight_layout()
    return save(fig, "13_svr_predictions_vs_actual.png")


# ---------------------------------------------------------------------------
# 14 — Error distribution
# ---------------------------------------------------------------------------
def plot_errors(y_test, pred):
    errors = np.asarray(y_test) - np.asarray(pred)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].hist(errors, bins=60, color=BLUE, edgecolor="white")
    axes[0].axvline(0, color=RED, linestyle="--", linewidth=2)
    axes[0].set_title("Error distribution (test set)")
    axes[0].set_xlabel("Actual − predicted")
    axes[0].set_ylabel("Rows")

    within = np.abs(errors / np.asarray(y_test)) <= 0.05
    axes[1].pie([within.mean(), 1 - within.mean()],
                labels=[f"Within ±5%\n{within.mean():.2%}",
                        f"Outside ±5%\n{1-within.mean():.2%}"],
                colors=[GREEN, LIGHT], startangle=90,
                textprops={"fontsize": 13},
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title("How many predictions are within 5%?")
    fig.tight_layout()
    return save(fig, "14_error_distribution.png")


# ---------------------------------------------------------------------------
# 15 — Model comparison
# ---------------------------------------------------------------------------
def plot_model_comparison(scores):
    names = ["Mean baseline", "Linear Regression", "SVR (RBF)"]
    keys = ["Mean baseline | test", "LinReg | test", "SVR | test"]
    r2 = [scores[k]["R2"] for k in keys]
    rmse = [scores[k]["RMSE"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    bars = axes[0].bar(names, r2, color=[SLATE, ORANGE, BLUE], width=0.55)
    axes[0].set_ylim(min(0, min(r2) - 0.05), 1.05)
    axes[0].set_title("R² on test set (higher is better)")
    axes[0].set_ylabel("R²")
    for bar, value in zip(bars, r2, strict=False):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                     f"{value:.4f}", ha="center", fontweight="bold")

    bars = axes[1].bar(names, rmse, color=[SLATE, ORANGE, BLUE], width=0.55)
    axes[1].set_title("RMSE on test set (lower is better)")
    axes[1].set_ylabel("RMSE")
    for bar, value in zip(bars, rmse, strict=False):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                     f"{value:.4f}", ha="center", fontweight="bold")
    fig.tight_layout()
    return save(fig, "15_model_comparison.png")


# ---------------------------------------------------------------------------
# 16 — Tuning heatmap
# ---------------------------------------------------------------------------
def plot_tuning(tuning_csv: Path):
    tuning = pd.read_csv(tuning_csv)
    pivot = tuning.pivot(index="C", columns="epsilon", values="R2")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": "Validation R²"})
    ax.set_title("Hyperparameter sweep: validation R²", pad=12)
    ax.set_xlabel("Epsilon (ε)")
    ax.set_ylabel("C")
    fig.tight_layout()
    return save(fig, "16_tuning_heatmap.png")


# ---------------------------------------------------------------------------
# 17 — Surge curve
# ---------------------------------------------------------------------------
def plot_surge_curve(model):
    supply = 5
    demands = np.arange(1, 10)
    rows = pd.DataFrame({
        "demand_supply_ratio": demands / supply,
        "rain": 0,
        "temp_c": 15.0,
        "log_demand": np.log1p(demands),
        "log_supply": np.log1p(supply),
        "is_weekend": 0,
    })[FEATURES]
    preds = predict_surge(model, rows)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(demands / supply, preds, marker="o", linewidth=3, color=BLUE, markersize=9)
    for x, y in zip(demands / supply, preds, strict=False):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("Demand / supply ratio")
    ax.set_ylabel("Predicted surge multiplier")
    ax.set_title("How predicted surge rises with demand (supply fixed at 5, clear weather)")
    ax.set_xticks(demands / supply)
    fig.tight_layout()
    return save(fig, "17_surge_curve.png")


def main():
    print("Loading data and model...")
    df = load_and_prepare(DATA_PATH)
    model = load_model(MODEL_PATH)
    train, test, _ = time_based_split(df)
    X_test = test[FEATURES]
    y_test = test[TARGET]
    pred = predict_surge(model, X_test)

    scores = {
        "Mean baseline | test": {"R2": -0.000038, "RMSE": 0.14737},
        "LinReg | test": {"R2": 0.89193, "RMSE": 0.048446},
        "SVR | test": get_metrics(y_test, pred),
    }

    print("Drawing diagrams...")
    diagram_pipeline()
    diagram_split(df)
    diagram_features()
    diagram_svr_tube()
    diagram_hyperparameters()
    diagram_rbf_kernel()
    diagram_prediction_flow()

    print("Plotting your data...")
    plot_target(df)
    plot_correlation(df)
    plot_ratio_vs_surge(df)
    plot_feature_effects(df)
    plot_hourly_pattern(df)

    print("Plotting model results...")
    plot_pred_vs_actual(y_test, pred)
    plot_errors(y_test, pred)
    plot_model_comparison(scores)
    plot_tuning(Path(__file__).resolve().parents[1] / "docs" / "results" / "tuning_results.csv")
    plot_surge_curve(model)

    summary = {
        "rows": int(len(df)),
        "test_metrics": {k: round(v, 6) for k, v in get_metrics(y_test, pred).items()},
        "images": sorted(p.name for p in OUT.glob("*.png")),
    }
    (OUT.parent / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone — {len(summary['images'])} images in {OUT}")


if __name__ == "__main__":
    main()