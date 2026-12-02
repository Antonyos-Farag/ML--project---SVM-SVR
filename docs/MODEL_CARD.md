# 🪪 Model Card — SVR Surge Pricing

## Model details

| | |
|---|---|
| **Name** | `svr_demand_surge_model` |
| **Version** | 1.0.0 |
| **Type** | Support Vector Regression, RBF kernel |
| **Pipeline** | `StandardScaler` → `SVR(kernel="rbf", C=1, epsilon=0.02, gamma="scale")` |
| **Framework** | scikit-learn |
| **Artifact** | `models/svr_demand_surge_model.joblib` |
| **Training rows** | 57,418 |
| **Features** | 6 (see below) |
| **Target** | `surge_multiplier_noisy` |
| **Owner** | Antonyos Farag |

## Intended use

- **Primary:** educational demonstration of an end-to-end regression workflow — data prep, time-based validation, baselines, tuning, evaluation, packaging, and deployment.
- **Secondary:** a reference implementation for demand/supply-driven pricing models.
- **Users:** students, data-science learners, reviewers of this portfolio project.

### Out of scope

- Real-time production fare setting.
- Any use where pricing decisions affect real customers without human review.
- Inputs outside the training distribution (see *Limitations*).

## Features

| Feature | Description |
|---|---|
| `demand_supply_ratio` | `demand / supply` |
| `rain` | 1 if raining, else 0 |
| `temp_c` | Temperature in °C |
| `log_demand` | `log1p(demand)` |
| `log_supply` | `log1p(supply)` |
| `is_weekend` | 1 if Saturday/Sunday (day_of_week >= 5) |

## Training data

- **Source:** `data/pricing_dataset.csv`
- **Window:** 2023-01-01 00:00 → 2023-02-01 00:00
- **Rows:** 71,499 (57,418 train / 14,081 test)
- **Zones:** 257
- **Split:** time-based, last 20% of unique hours held out
- **Target stats:** mean 1.110, std 0.148, min 1.000, max 1.760

## Evaluation

| Metric | Train | Test |
|---|---:|---:|
| MSE | 0.000612 | 0.000599 |
| RMSE | 0.024734 | 0.024484 |
| MAE | 0.019819 | 0.019614 |
| R² | 0.972285 | **0.972398** |
| Within ±5% | 97.51% | **97.49%** |

Baselines: mean predictor (R² ≈ 0) and scaled linear regression (R² = 0.8919).

## Limitations

1. **Single month of data.** Only January 2023 is represented. Seasonal effects (summer, holidays, events) are not learned.
2. **Limited ratio range.** The demand/supply ratio spans 0.2–1.86. Outside this range, SVR predictions revert toward the training mean rather than extrapolating a trend.
3. **Noisy target.** The `_noisy` suffix indicates injected noise; some error is irreducible.
4. **Zone identity is ignored.** `zone_id` is not a feature, so the model cannot learn zone-specific pricing behaviour.
5. **No temporal dynamics.** Each row is independent; the model does not use lagged demand or time-series structure.
6. **Not calibrated for fairness.** Pricing impacts differ across neighbourhoods; no fairness analysis has been performed.

## Ethical considerations

- Surge pricing can disproportionately affect price-sensitive riders. Any real deployment should include **caps, transparency, and human oversight**.
- The model must not be used to set prices in a way that discriminates against protected groups or specific neighbourhoods.
- This repository is a **learning artifact**; treat it accordingly.

## How to retrain

```bash
python scripts/train.py
```

The script is deterministic (`random_state=0`), regenerates all metrics and figures, and overwrites the artifact in `models/`.

## How to use

```python
from src.model import load_model, predict_surge
from scripts.predict import build_features

model = load_model()
X = build_features(demand=10, supply=5, temp_c=5, rain=1, is_weekend=0)
print(predict_surge(model, X)[0])
```