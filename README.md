<div align="center">

# 🚕 Surge Pricing Prediction with SVR

**Predicting ride-hailing surge multipliers from demand, supply, weather, and calendar signals using Support Vector Regression.**

[![CI](https://github.com/Antonyos-Farag/ML--project---SVM-SVR/actions/workflows/ci.yml/badge.svg)](https://github.com/Antonyos-Farag/ML--project---SVM-SVR/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVR%20(RBF)-orange)
![R²](https://img.shields.io/badge/test%20R%C2%B2-0.9724-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

</div>

---

## 📌 Overview

This project builds a **Support Vector Regression (SVR)** model that predicts the **surge price multiplier** for a ride-hailing zone, using only information available at prediction time:

- **Demand vs supply** in the zone
- **Weather** (rain, temperature)
- **Calendar** (hour of day, day of week, weekend)

It started as a Google Colab notebook and is packaged here as a reproducible, tested Python project with a CLI, an interactive Streamlit demo, and full documentation.

### ✨ Highlights

| | |
|---|---|
| 🎯 **Test R²** | **0.9724** — explains ~97.2% of surge variation |
| 📏 **Within-5% accuracy** | **97.49%** of test predictions |
| 🧠 **Model** | `StandardScaler` → `SVR(kernel="rbf", C=1, epsilon=0.02, gamma="scale")` |
| 🗂️ **Dataset** | 71,499 rows · January 2023 · 257 zones · 6 features |
| 🔁 **Reproducible** | One command retrains everything: `python scripts/train.py` |
| 🧪 **Tested** | 27 automated tests + CI on Python 3.10/3.11/3.12 |

---

## 📊 Results

The SVR model is compared against two baselines on a **time-based holdout** (the last 20% of hours):

| Model | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Mean baseline | 0.0217 | 0.1474 | 0.1187 | −0.0000 |
| Linear Regression | 0.0023 | 0.0484 | 0.0376 | 0.8919 |
| **SVR (RBF)** | **0.0006** | **0.0245** | **0.0196** | **0.9724** |

- SVR's test MSE is only **2.8%** of the mean baseline's.
- Train/test R² gap is **−0.0001** → no meaningful overfitting.
- **97.51%** of train and **97.49%** of test predictions are within ±5% of the actual multiplier.

### Predicted vs actual

![Predicted vs actual](docs/images/svr_predictions_vs_actual.png)

### Model comparison

![Model comparison](docs/images/model_comparison_r2.png)

### Error distribution

![Error distribution](docs/images/svr_error_distribution.png)

---

## 🗂️ Project structure

```text
ML--project---SVM-SVR/
├── data/
│   └── pricing_dataset.csv          # Raw dataset (71,534 rows)
├── notebooks/
│   ├── surge_pricing_svr.ipynb      # Clean, executed analysis notebook
│   └── original/
│       └── ML_Project_colab_original.ipynb   # Original Colab, preserved
├── src/                             # Reusable package
│   ├── config.py                    # Paths, features, hyperparameters
│   ├── data.py                      # Loading + feature engineering
│   ├── splits.py                    # Time-based train/test splitting
│   ├── model.py                     # SVR pipeline, prediction, persistence
│   ├── metrics.py                   # MSE/RMSE/MAE/R² + accuracy@5%
│   ├── tuning.py                    # C × epsilon sweep
│   ├── evaluate.py                  # Baselines, scores, figures
│   └── pipeline.py                  # End-to-end orchestration
├── scripts/
│   ├── train.py                     # Train + evaluate + save
│   ├── tune.py                      # Hyperparameter sweep
│   ├── predict.py                   # Single / batch inference
│   └── build_notebook.py            # Rebuild the analysis notebook
├── app/
│   └── streamlit_app.py             # Interactive demo
├── tests/                           # 27 pytest tests
├── docs/
│   ├── METHODOLOGY.md               # Full technical explanation
│   ├── DATA_DICTIONARY.md           # Every column explained
│   ├── MODEL_CARD.md                # Intended use, limits, ethics
│   ├── images/                      # Generated figures
│   └── results/                     # Scores, tuning, training summary
├── models/
│   └── svr_demand_surge_model.joblib
├── .github/workflows/ci.yml         # CI: tests on 3 Python versions
├── requirements.txt
├── pyproject.toml
├── Makefile
└── LICENSE
```

---

## 🚀 Quick start

### 1. Install

```bash
git clone https://github.com/Antonyos-Farag/ML--project---SVM-SVR.git
cd ML--project---SVM-SVR
pip install -r requirements.txt
```

### 2. Train

```bash
python scripts/train.py            # full model (~4 min)
python scripts/train.py --fast     # 8,000-row subsample (~seconds)
```

This loads the data, trains the SVR, evaluates against baselines, renders all figures to `docs/images/`, and saves the model to `models/`.

### 3. Predict

```bash
# single prediction
python scripts/predict.py --demand 10 --supply 5 --temp-c 5 --rain 1 --weekend 0

# batch prediction from a CSV
python scripts/predict.py --input data/new_rows.csv --output predictions.csv
```

### 4. Launch the web app

```bash
streamlit run app/streamlit_app.py
```

### 5. Explore the notebook

```bash
jupyter notebook notebooks/surge_pricing_svr.ipynb
```

### 6. Run tests

```bash
pytest
```

Or use the Makefile: `make install`, `make train`, `make tune`, `make app`, `make test`.

---

## 🧪 Features

| Feature | Description | Why it matters |
|---|---|---|
| `demand_supply_ratio` | `demand / supply` | Strongest signal (corr ≈ 0.77) |
| `rain` | 1 if raining, else 0 | Rain lifts demand (corr ≈ 0.33) |
| `temp_c` | Temperature in °C (`temp − 273.15`) | Comfort affects ride demand |
| `log_demand` | `log1p(demand)` | Tames heavy-tailed demand counts |
| `log_supply` | `log1p(supply)` | Tames heavy-tailed supply counts |
| `is_weekend` | 1 if `day_of_week >= 5` | Weekend vs weekday patterns |

Target: **`surge_multiplier_noisy`** — the multiplier applied to the base fare (1.0 = no surge).

See [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) for every raw and engineered column.

---

## 🧠 Model details

```text
Pipeline(
  StandardScaler(),
  SVR(kernel="rbf", C=1, epsilon=0.02, gamma="scale", cache_size=1000)
)
```

- **Why scaling?** The RBF kernel measures Euclidean distance, so features must share a scale.
- **Why SVR?** Captures non-linear surge dynamics, is robust to outliers, and works well on medium-sized tabular data.
- **Why clip predictions at 1.0?** A surge multiplier cannot be below 1 by definition.

Full explanation of the math and design choices: **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**.

### Hyperparameter sweep

A 3×3 grid over `C ∈ {0.5, 1, 5}` and `epsilon ∈ {0.01, 0.02, 0.05}` confirms the chosen configuration is near-optimal:

| C | epsilon | RMSE | R² |
|---:|---:|---:|---:|
| 5.0 | 0.01 | 0.0250 | 0.9701 |
| 1.0 | 0.01 | 0.0253 | 0.9695 |
| **1.0** | **0.02** | **0.0256** | **0.9687** |
| 5.0 | 0.05 | 0.0328 | 0.9484 |

Run it yourself: `python scripts/tune.py`.

---

## 📈 Figures

| | | | | | | | | | |
|---|---|---|---|---|---|---|---|---|---|
| | **Target distribution** | | | | | | | | |
| ![Target distribution](docs/images/target_distribution.png) | | | | | | | | | |
| **Demand/supply vs surge** | | | **Correlation heatmap** | | | | | | |
| ![Demand/supply vs surge](docs/images/demand_supply_vs_surge.png) | | | ![Correlation heatmap](docs/images/correlation_heatmap.png) | | | | | | |

---

## ⚠️ Limitations

- The model is trained on **January 2023 only**; seasonality beyond one month is untested.
- Predictions are reliable inside the observed demand/supply ratio range (**0.2 – 1.86**). Extreme inputs extrapolate toward the training mean.
- The target is **noisy** (the `_noisy` suffix); part of the remaining error is irreducible.
- This is an educational project, not a production pricing system.

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for intended use and ethical considerations.

---

## 🙏 Acknowledgements

- Original analysis: personal Google Colab notebook, preserved in `notebooks/original/`.
- Built with [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), [Streamlit](https://streamlit.io/), and [Plotly](https://plotly.com/).

## 📄 License

[MIT](LICENSE) © 2026 Antonyos Farag