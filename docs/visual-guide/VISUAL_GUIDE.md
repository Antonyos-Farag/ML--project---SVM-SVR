# 📊 Visual Guide — Your SVR Surge-Pricing Project

This guide explains **your code** using diagrams and graphs. Every data chart is generated from **your actual dataset and your saved model**. Your notebook is untouched.

**How to read this guide:** start at the top and work down. Each section has one picture, a short explanation, and a small table.

---

## 1. Your project pipeline

![Pipeline overview](images/01_pipeline_overview.png)

Your notebook moves through five stages. Each stage produces something the next stage needs.

| Stage | What happens | Output |
|---|---|---|
| 1. Load CSV | `pd.read_csv("pricing_dataset.csv")` | A dataframe with 71,534 rows |
| 2. Engineer features | Create ratio, logs, Celsius, weekend flag | 6 model-ready features |
| 3. Split by time | First 80% of hours train, last 20% test | `X_train`, `X_test`, `y_train`, `y_test` |
| 4. Scale + train SVR | `StandardScaler` then `SVR(rbf)` | A fitted pipeline |
| 5. Evaluate + save | Metrics, plots, `joblib.dump` | Scores and a `.joblib` file |

---

## 2. The train/test split

![Train/test split](images/02_train_test_split.png)

Your code does not shuffle the data. It draws a line in time and puts everything before it in training and everything after it in testing.

| Set | Rows | Period | Purpose |
|---|---:|---|---|
| Train | 57,418 | Jan 1 → Jan 25, 19:00 | The model learns from these |
| Test | 14,081 | Jan 25, 20:00 → Feb 1 | Used once, to measure real performance |

**Why this matters:** in real life you always predict the future from the past, and this split imitates exactly that.

---

## 3. Feature engineering

![Feature engineering](images/03_feature_engineering.png)

Your raw columns become the six inputs the SVR actually sees.

| Raw column | → | Engineered feature | Formula |
|---|---|---|---|
| `demand`, `supply` | → | `demand_supply_ratio` | `demand / supply` |
| `demand`, `supply` | → | `log_demand`, `log_supply` | `log1p(x) = log(1 + x)` |
| `temp` | → | `temp_c` | `temp − 273.15` |
| `rain` | → | `rain` | unchanged |
| `day_of_week` | → | `is_weekend` | `1` if day ≥ 5, else `0` |
| `hour` | → | `timestamp` | `pd.to_datetime(...)` |

The target — the thing being predicted — is `surge_multiplier_noisy`.

---

## 4. The SVR epsilon tube

![SVR epsilon tube](images/04_svr_epsilon_tube.png)

This is the heart of Support Vector Regression.

- The **blue line** is the function SVR learns.
- The **shaded band** is the epsilon tube (`ε = 0.02` in your model).
- Points **inside** the band contribute **zero loss** — small errors are forgiven.
- Points **outside** the band (red circles) are the ones SVR tries to reduce.

| Idea | Meaning |
|---|---|
| Epsilon (ε) | Width of the "forgiveness" zone |
| Support vectors | The points that actually shape the function |
| Loss | Only errors larger than ε are penalised |

---

## 5. Your three SVR hyperparameters

![SVR hyperparameters](images/05_svr_hyperparameters.png)

| Parameter | Your value | What the curve shows |
|---|---:|---|
| **Epsilon (ε)** | 0.02 | Larger ε = wider forgiveness zone, simpler model |
| **C** | 1 | Larger C = steeper penalty for errors outside the tube |
| **Gamma (γ)** | `"scale"` | Larger γ = each point's influence is more local |

Your tuning grid explored `C ∈ {0.5, 1, 5}` and `ε ∈ {0.01, 0.02, 0.05}`.

---

## 6. The RBF kernel idea

![RBF kernel idea](images/06_rbf_kernel_idea.png)

The left panel shows data that a straight line cannot separate. The RBF kernel measures **similarity by distance**, which makes the pattern separable — as the right panel illustrates.

```text
K(x, x′) = exp(−γ ||x − x′||²)
```

| Distance between points | Kernel value |
|---|---|
| Very close | Near 1 |
| Far apart | Near 0 |

---

## 7. What happens during prediction

![Prediction flow](images/07_prediction_flow.png)

Every call to `predict_surge(model, X)` follows this path:

| Step | Operation |
|---|---|
| 1 | Build the 6 features from raw inputs |
| 2 | Apply the **already-fitted** `StandardScaler` |
| 3 | Run the **already-trained** SVR |
| 4 | Clip the result to `[1.0, ∞)` so surge never goes below 1 |

---

## 8. The target you are predicting

![Target distribution](images/08_target_distribution.png)

| Statistic | Value |
|---|---:|
| Rows | 71,499 |
| Mean surge | 1.110 |
| Minimum | 1.000 |
| Maximum | 1.760 |
| Rows exactly at 1.0 (no surge) | 28.5% |
| Rows above 1.0 (surge) | 71.5% |

The target is bounded below by 1.0, which is exactly why your `predict_surge` clips predictions at 1.0.

---

## 9. Correlation heatmap

![Correlation heatmap](images/09_correlation_heatmap.png)

Correlation ranges from −1 to +1. The closer to +1, the more strongly two columns rise together.

| Feature | Correlation with surge |
|---|---:|
| `demand_supply_ratio` | **0.77** |
| `rain` | **0.33** |
| `demand` | 0.30 |
| `supply` | 0.19 |
| `hour_of_day` | 0.07 |
| `day_of_week` | 0.03 |
| `temp` | ≈ 0.00 |

---

## 10. Demand/supply ratio vs surge

![Demand/supply vs surge](images/10_demand_supply_vs_surge.png)

This is the central relationship in your project.

- As the ratio rises, surge rises.
- **Rain (blue)** generally sits above **clear (orange)** at the same ratio.
- The model learns a smooth version of this cloud of points.

---

## 11. Feature effects

![Feature effects](images/11_feature_effects.png)

| Feature | Pattern |
|---|---|
| Rain | Rainy hours show higher median surge |
| Weekend | Weekend and weekday distributions differ |
| Temperature | Surge varies across temperature bands |

---

## 12. Average surge by hour

![Hourly pattern](images/12_hourly_pattern.png)

The average surge changes across the day, reflecting when demand is strongest relative to supply.

---

## 13. Predicted vs actual

![Predicted vs actual](images/13_svr_predictions_vs_actual.png)

- Each dot is one test row: actual surge (x) vs predicted surge (y).
- The **red dashed line** is perfect prediction.
- Dots hugging the line mean accurate predictions.

---

## 14. Error distribution

![Error distribution](images/14_error_distribution.png)

| Measure | Value |
|---|---:|
| Errors centred near 0 | Yes |
| Predictions within ±5% | **97.49%** |
| Predictions outside ±5% | 2.51% |

---

## 15. Model comparison

![Model comparison](images/15_model_comparison.png)

| Model | R² (higher better) | RMSE (lower better) |
|---|---:|---:|
| Mean baseline | −0.0000 | 0.1474 |
| Linear Regression | 0.8919 | 0.0484 |
| **SVR (RBF)** | **0.9724** | **0.0245** |

SVR explains about **97.2%** of the test-set variation.

---

## 16. Hyperparameter tuning heatmap

![Tuning heatmap](images/16_tuning_heatmap.png)

Each cell is the validation R² for one `(C, epsilon)` pair. Brighter = better.

| Best region | Observation |
|---|---|
| Epsilon = 0.01 | Highest R² values |
| Epsilon = 0.05 | Consistently lower R² |
| C | Small effect once epsilon is fixed |

---

## 17. The learned surge curve

![Surge curve](images/17_surge_curve.png)

This curve comes directly from **your saved model**. Holding supply at 5 and weather clear, demand rises from 1 to 9 and the model predicts the surge multiplier at each step.

| Demand/supply ratio | Predicted surge |
|---:|---:|
| 0.2 | 1.0198 |
| 0.4 | 1.0197 |
| 0.6 | 1.0123 |
| 0.8 | 1.0018 |
| 1.0 | 1.0234 |
| 1.2 | 1.1029 |
| 1.4 | 1.2321 |
| 1.6 | 1.3728 |
| 1.8 | 1.4815 |

The curve is flat at low ratios and steepens as demand approaches and exceeds supply — the model has learned the surge behaviour from your data.

---

## Summary

| Question | Answer |
|---|---|
| What does the model predict? | The surge multiplier |
| What are its inputs? | 6 engineered features |
| What algorithm? | SVR with RBF kernel, inside a scaling pipeline |
| How is it validated? | Time-based 80/20 split |
| How good is it? | R² = 0.9724, RMSE = 0.0245 |
| How often within 5%? | 97.49% of test rows |
| Where is it saved? | `models/svr_demand_surge_model.joblib` |

*Your original notebook remains unchanged at `notebooks/original/ML_Project_colab_original.ipynb`.*