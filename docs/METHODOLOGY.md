# 🔬 Methodology

This document explains **how** the model works and **why** each decision was made, so the project is understandable without reading the code.

---

## 1. Problem framing

Surge pricing raises fares when demand outstrips supply. The goal is to learn the mapping

```text
(demand, supply, weather, calendar)  →  surge_multiplier
```

This is a **supervised regression** problem: the target is a continuous value `>= 1.0`.

### Why SVR?

- The relationship is **non-linear** (surge grows sharply once demand exceeds supply).
- SVR with an **RBF kernel** models arbitrary smooth non-linearities without manual feature crosses.
- It is **robust to outliers** thanks to the epsilon-insensitive loss.
- It performs well on **medium-sized tabular data** (≈57k training rows here).

---

## 2. Preprocessing

| Step | Implementation | Reason |
|---|---|---|
| Parse timestamps | `pd.to_datetime(hour, errors="coerce")` | Enables temporal split and calendar features. |
| Filter to 2023 | `df[df.timestamp >= "2023-01-01"]` | Only January 2023 is a dense signal; older rows are sparse leftovers. |
| Kelvin → Celsius | `temp_c = temp - 273.15` | Human-readable, better conditioned. |
| Demand/supply ratio | `demand / supply` | The single most predictive feature. |
| Log transforms | `log1p(demand)`, `log1p(supply)` | Both counts are heavily right-skewed; logs stabilise variance. |
| Weekend flag | `(day_of_week >= 5).astype(int)` | Captures weekend behaviour. |
| Drop redundant columns | `hour`, `temp`, `is_rainy`, `weather_main` | Avoids leakage/duplication. |

### Feature scaling

`StandardScaler` is fitted **inside the pipeline**, so it is learned only on training data and applied identically at inference. This is critical for RBF SVR: the kernel is

```text
K(x, x') = exp(-γ ||x - x'||²)
```

If one feature were on a much larger scale, it would dominate the distance and distort the kernel.

---

## 3. Train/test split — time based

A random split would leak information: rows from the same hour are highly correlated, and the model would effectively see the future. Instead:

```python
hours = np.sort(df["timestamp"].unique())
cut   = hours[int(len(hours) * 0.8)]
train = df[df["timestamp"] <  cut]
test  = df[df["timestamp"] >= cut]
```

- Split is on **unique hours**, so all zones for an hour stay together.
- **Train:** 2023-01-01 00:00 → 2023-01-25 19:00 (57,418 rows)
- **Test:** 2023-01-25 20:00 → 2023-02-01 00:00 (14,081 rows)
- Assertions guarantee `train.max() < test.min()`.

---

## 4. The SVR model

```
Pipeline([
    ("scaler", StandardScaler()),
    ("svr", SVR(kernel="rbf", C=1, epsilon=0.02, gamma="scale", cache_size=1000)),
])
```

### Hyperparameters

| Parameter | Value | Meaning |
|---|---|---|
| `kernel` | `rbf` | Radial Basis Function kernel; models non-linear relationships. |
| `C` | `1` | Regularisation. Larger C penalises errors outside the tube more heavily (less tolerance, risk of overfitting). |
| `epsilon` | `0.02` | Width of the insensitive tube. Errors inside it cost nothing. |
| `gamma` | `scale` | `1 / (n_features * X.var())`; controls how local each support vector's influence is. |
| `cache_size` | `1000` | MB of kernel cache; speeds up training. |

### The objective

SVR solves

```text
min  ½ ||w||²  +  C Σ (ξᵢ + ξᵢ*)
```

subject to predictions staying within `epsilon` of the target, with slack variables `ξ` for violations. The first term keeps the function flat/simple; the second penalises errors outside the tube. `C` balances the two.

### Prediction clipping

```python
np.clip(model.predict(X), 1.0, None)
```

A surge multiplier below 1.0 is meaningless, so predictions are floored at 1.0.

---

## 5. Evaluation

### Metrics

| Metric | Formula | Interpretation |
|---|---|---|
| MSE | `mean((y - ŷ)²)` | Penalises large errors heavily. |
| RMSE | `sqrt(MSE)` | Same units as the target. |
| MAE | `mean(|y - ŷ|)` | Typical absolute error; robust to outliers. |
| R² | `1 - SS_res / SS_tot` | Share of variance explained; 1.0 is perfect. |
| accuracy@5% | `mean(|y - ŷ| / y <= 0.05)` | Share of predictions within 5% — a business-friendly measure. |

### Baselines

| Model | Test R² | Test RMSE |
|---|---:|---:|
| Mean baseline | −0.0000 | 0.1474 |
| Linear Regression | 0.8919 | 0.0484 |
| **SVR (RBF)** | **0.9724** | **0.0245** |

The SVR's test MSE is **2.8%** of the mean baseline's. Linear regression already captures most of the signal, which confirms the relationship is strong; SVR captures the remaining non-linearity.

### Overfitting check

`R²_train − R²_test = −0.0001`. The gap is essentially zero, so the model generalises to unseen hours.

---

## 6. Hyperparameter tuning

A time-based validation slice is carved from the training period (last 20% of training hours), and a 3×3 grid is evaluated:

| C | epsilon | MSE | RMSE | MAE | R² |
|---:|---:|---:|---:|---:|---:|
| 5.0 | 0.01 | 0.0006 | 0.0250 | 0.0188 | 0.9701 |
| 1.0 | 0.01 | 0.0006 | 0.0253 | 0.0190 | 0.9695 |
| 0.5 | 0.01 | 0.0006 | 0.0254 | 0.0190 | 0.9692 |
| 5.0 | 0.02 | 0.0006 | 0.0254 | 0.0203 | 0.9692 |
| **1.0** | **0.02** | 0.0007 | 0.0256 | 0.0203 | 0.9687 |
| 0.5 | 0.02 | 0.0007 | 0.0257 | 0.0203 | 0.9684 |
| 0.5 | 0.05 | 0.0011 | 0.0324 | 0.0272 | 0.9497 |
| 1.0 | 0.05 | 0.0011 | 0.0326 | 0.0275 | 0.9493 |
| 5.0 | 0.05 | 0.0011 | 0.0328 | 0.0280 | 0.9484 |

**Observations**

- `epsilon = 0.05` is consistently worse — the tube is too wide and ignores real signal.
- `epsilon = 0.01` is marginally best; `C` matters little in that region.
- The notebook's `C=1, epsilon=0.02` is a solid, slightly more regularised choice.

---

## 7. Inference pipeline

```text
raw inputs (demand, supply, temp_c, rain, is_weekend)
    → demand_supply_ratio = demand / supply
    → log_demand = log1p(demand)
    → log_supply = log1p(supply)
    → feature vector [ratio, rain, temp_c, log_demand, log_supply, is_weekend]
    → StandardScaler (fitted on train)
    → SVR
    → clip to [1.0, ∞)
```

---

## 8. Reproducibility

- All random operations use `random_state = 0`.
- All constants live in `src/config.py`.
- `python scripts/train.py` regenerates the model, scores, and every figure.
- The executed notebook `notebooks/surge_pricing_svr.ipynb` is produced by `scripts/build_notebook.py` + `nbconvert --execute`.
- CI runs the test suite on Python 3.10, 3.11, and 3.12 for every push.