#!/usr/bin/env python3
"""Build the reproducible analysis notebook with correct nbformat line endings.

Run:
    python scripts/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path


def to_source(text: str) -> list[str]:
    """Convert a triple-quoted block into nbformat's list-of-lines-with-\n."""
    lines = text.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": to_source(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_source(text),
    }


CELLS = [
    md("""
# 🚕 Demand-Surge Pricing with Support Vector Regression

**Goal:** predict the *surge price multiplier* for a ride-hailing zone from demand, supply, weather, and calendar signals.

This notebook is a clean, reproducible version of the original Colab exploration. All heavy lifting lives in the `src/` package, so this notebook stays readable and every step can also be run from the CLI (`python scripts/train.py`).

| | |
|---|---|
| **Model** | `StandardScaler` → `SVR(kernel="rbf", C=1, epsilon=0.02, gamma="scale")` |
| **Dataset** | `data/pricing_dataset.csv` — 71,499 rows, January 2023 |
| **Split** | Time-based: first 80% of hours train, last 20% test |
| **Headline result** | Test **R² = 0.9724**, **97.49%** of predictions within 5% |
"""),
    md("""
## 1. Setup

The first cell makes the project root importable regardless of where Jupyter was launched from.
"""),
    code("""
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / "src").exists() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
print(f"Project root: {PROJECT_ROOT}")
"""),
    code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FEATURES, TARGET
from src.data import load_and_prepare, split_features_target
from src.splits import time_based_split

sns.set_theme(style="whitegrid", context="notebook")
%matplotlib inline

df = load_and_prepare()
print(f"Rows: {len(df):,}")
df.head()
"""),
    md("""
## 2. Exploratory data analysis

The raw CSV spans 2008–2023, but only **January 2023** is a dense, continuous signal (the handful of earlier rows are leftover samples). The notebook filters to this window first.

### Target distribution

The surge multiplier is bounded below by **1.0** (no surge). About 28.5% of rows sit exactly at 1.0; the rest rise up to ~1.76.
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
df[TARGET].hist(bins=60, ax=axes[0], color="#2563eb", edgecolor="white")
axes[0].set_title("Surge multiplier distribution")
axes[0].set_xlabel("Surge multiplier")

df.boxplot(column=TARGET, by="rain", ax=axes[1])
axes[1].set_title("Surge by weather")
axes[1].set_xlabel("rain (0 = clear, 1 = rain)")
plt.suptitle("")
plt.tight_layout()
plt.show()

print(df[TARGET].describe().round(4))
print(f"\\nShare at exactly 1.0: {(df[TARGET] == 1.0).mean():.2%}")
"""),
    md("""
### What drives surge?

The demand/supply ratio is by far the strongest signal (correlation ≈ 0.77), followed by rain (≈ 0.33).
"""),
    code("""
cols = ["demand", "supply", "rain", "temp_c", "demand_supply_ratio",
        "log_demand", "log_supply", "hour_of_day", "day_of_week", "is_weekend", TARGET]
corr = df[cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, linewidths=.5)
plt.title("Feature correlation heatmap")
plt.show()

print("Correlation with surge:\\n", corr[TARGET].drop(TARGET).sort_values(ascending=False).round(3))
"""),
    code("""
sample = df.sample(8000, random_state=0)
plt.figure(figsize=(9, 6))
for value, label, color in [(0, "Clear", "#f59e0b"), (1, "Rain", "#2563eb")]:
    subset = sample[sample.rain == value]
    plt.scatter(subset.demand_supply_ratio, subset[TARGET], s=8, alpha=.3,
                label=label, color=color)
plt.xlabel("Demand / supply ratio")
plt.ylabel("Surge multiplier")
plt.title("Demand–supply ratio vs surge")
plt.legend(title="Weather")
plt.show()
"""),
    md("""
## 3. Train / test split — time based

Rows are split on **unique hours**, not randomly. This keeps every row from a given hour on one side and prevents future information leaking into training.
"""),
    code("""
train, test, cutoff = time_based_split(df)
X_train, y_train = split_features_target(train)
X_test, y_test = split_features_target(test)

print(f"Cutoff: {cutoff}")
print(f"Train: {X_train.shape} | {train.timestamp.min()} -> {train.timestamp.max()}")
print(f"Test : {X_test.shape} | {test.timestamp.min()} -> {test.timestamp.max()}")

assert train.timestamp.max() < test.timestamp.min(), "time leakage!"
assert not X_train.isna().any().any() and not X_test.isna().any().any()
"""),
    md("""
## 4. Baselines

Any useful model must beat two simple references:
1. **Mean baseline** — always predict the training mean.
2. **Linear regression** — a scaled linear model on the same features.
"""),
    code("""
from src.evaluate import compute_baselines
from src.metrics import metrics_frame
from src.model import predict_surge

scores = compute_baselines(X_train, y_train, X_test, y_test, predict_surge)
metrics_frame(scores).round(4)
"""),
    md("""
## 5. The SVR model

Support Vector Regression with an RBF kernel. The pipeline standardizes features first — essential for RBF SVR because the kernel is based on Euclidean distance.

- **C = 1**: penalty for errors outside the epsilon tube.
- **epsilon = 0.02**: width of the insensitive tube (errors smaller than this are ignored).
- **gamma = "scale"**: kernel width, automatically set from feature variance.
"""),
    code("""
from src.model import build_svr_pipeline, fit_model

svr = build_svr_pipeline()
svr, elapsed = fit_model(svr, X_train, y_train)
print(f"Training took {elapsed:.1f}s on {len(X_train):,} rows")
"""),
    md("""
## 6. Evaluation
"""),
    code("""
from src.metrics import get_metrics, regression_accuracy

train_pred = predict_surge(svr, X_train)
test_pred = predict_surge(svr, X_test)

scores["SVR | train"] = get_metrics(y_train, train_pred)
scores["SVR | test"] = get_metrics(y_test, test_pred)

results = metrics_frame(scores)
print(results.round(4))

ratio = scores["SVR | test"]["MSE"] / scores["Mean baseline | test"]["MSE"]
print(f"\\nSVR test MSE is {ratio:.1%} of the baseline's test MSE")
print(f"Train/test R² gap: {scores['SVR | train']['R2'] - scores['SVR | test']['R2']:+.4f}")
print(f"Train accuracy within 5%: {regression_accuracy(y_train, train_pred):.2%}")
print(f"Test  accuracy within 5%: {regression_accuracy(y_test, test_pred):.2%}")
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(y_test, test_pred, s=5, alpha=.25, color="#2563eb", edgecolor="none")
lims = [1.0, max(y_test.max(), test_pred.max())]
axes[0].plot(lims, lims, "r--", label="perfect prediction")
axes[0].set_xlabel("Actual surge")
axes[0].set_ylabel("Predicted surge")
axes[0].set_title("SVR: predicted vs actual (test)")
axes[0].legend()

errors = y_test - test_pred
axes[1].hist(errors, bins=60, color="#2563eb", edgecolor="white")
axes[1].axvline(0, color="r", linestyle="--")
axes[1].set_xlabel("Error (actual - predicted)")
axes[1].set_title("Error distribution (test)")
plt.tight_layout()
plt.show()
"""),
    md("""
## 7. Hyperparameter sweep

A compact grid over `C` and `epsilon` on a time-based validation slice. The chosen `C=1, epsilon=0.02` sits near the top; smaller epsilon is marginally better but the differences are tiny.
"""),
    code("""
from src.tuning import run_tuning_sweep

tuning_df = run_tuning_sweep(train)
tuning_df.round(4)
"""),
    md("""
## 8. Save the model
"""),
    code("""
from src.config import MODEL_PATH
from src.model import save_model

path = save_model(svr, MODEL_PATH)
print(f"Model saved to: {path}")
"""),
    md("""
## 9. Inference
"""),
    code("""
from scripts.predict import build_features

examples = [
    ("High demand, low supply, rain", 10, 5, 5, 1, 0),
    ("Low demand, low supply, clear", 1, 5, 20, 0, 1),
    ("Balanced", 20, 20, 15, 0, 0),
    ("High demand, rainy weekday", 100, 60, 8, 1, 0),
    ("High demand, clear weekday", 100, 60, 8, 0, 0),
]
for name, demand, supply, temp_c, rain, weekend in examples:
    X = build_features(demand, supply, temp_c, rain, weekend)
    print(f"{name:32s} -> surge {predict_surge(svr, X)[0]:.4f}")
"""),
    md("""
## 10. Takeaways

- **SVR (RBF) explains ~97.2% of test variance**, comfortably beating the mean baseline (R² ≈ 0) and linear regression (R² ≈ 0.892).
- **No overfitting**: train and test R² differ by only ~0.0001, and 97.5% of test predictions land within 5% of the true multiplier.
- **Demand/supply ratio + rain** dominate; temperature and calendar effects are weaker but still useful.
- The model is a **reliable pricer inside the observed range** (ratio 0.2–1.86). Outside it, SVR extrapolates toward the training mean — treat extreme inputs with caution.
"""),
]


def main() -> None:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(__file__).resolve().parents[1] / "notebooks" / "surge_pricing_svr.ipynb"
    out.write_text(json.dumps(notebook, indent=1))
    print(f"Wrote {out} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
