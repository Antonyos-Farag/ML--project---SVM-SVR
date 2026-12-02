# 📖 Data Dictionary

## Raw file

`data/pricing_dataset.csv` — **71,534 rows × 13 columns**, one row per *zone per hour*.

The raw file spans `2008-12-31` to `2023-02-01`, but only January 2023 is a dense continuous signal (71,499 rows). The 35 earlier rows are leftover samples and are removed by the `timestamp >= 2023-01-01` filter.

### Raw columns

| Column | Type | Range / values | Description |
|---|---|---|---|
| `hour` | string (datetime) | `2008-12-31 23:00:00` … `2023-02-01 00:00:00` | Timestamp of the observation. Parsed into `timestamp`. |
| `zone_id` | int | 1 … 265 (257 present) | Identifier of the city zone. |
| `demand` | int | 1 … 699 | Ride requests in the zone during the hour. |
| `supply` | int | 5 … 737 | Available drivers in the zone during the hour. Always > 0. |
| `temp` | float | 270.0 … 305.0 (Kelvin) | Air temperature. Converted to `temp_c`. |
| `rain` | int (0/1) | 0 = clear, 1 = rain | Whether it was raining. |
| `weather_main` | string | `Clear`, `Rain` | Weather category (dropped — redundant with `rain`). |
| `demand_supply_ratio` | float | 0.2 … 1.857 | `demand / supply` (recomputed in the pipeline). |
| `is_rainy` | int (0/1) | 0, 1 | Duplicate of `rain` (dropped). |
| `hour_of_day` | int | 0 … 23 | Hour extracted from the timestamp. |
| `day_of_week` | int | 0 … 6 | Day of week (0 = Monday). |
| `surge_multiplier_noisy` | float | 1.0 … 1.7598 | **Target.** Surge multiplier with noise; 1.0 means no surge. |

### Data quality checks

| Check | Result |
|---|---|
| Missing values | None |
| Duplicate rows | None |
| Invalid timestamps | None |
| `supply <= 0` | None |
| Rows at exactly `surge = 1.0` | 28.54% |

## Engineered columns

Created by `src/data.py::engineer_features`, in this exact order:

| Column | Formula | Rationale |
|---|---|---|
| `timestamp` | `pd.to_datetime(hour, errors="coerce")` | Needed for the time-based split. |
| `temp_c` | `temp - 273.15` | Celsius is human-readable and keeps values near zero-mean. |
| `demand_supply_ratio` | `demand / supply` | The core pricing signal. |
| `log_demand` | `log1p(demand)` | Compresses the heavy right tail (max 699). |
| `log_supply` | `log1p(supply)` | Compresses the heavy right tail (max 737). |
| `is_weekend` | `(day_of_week >= 5).astype(int)` | Weekend/weekday behavioural split. |

Columns dropped before modelling: `hour`, `temp`, `is_rainy`, `weather_main`.

## Feature matrix used by the model

```python
FEATURES = [
    "demand_supply_ratio",
    "rain",
    "temp_c",
    "log_demand",
    "log_supply",
    "is_weekend",
]
TARGET = "surge_multiplier_noisy"
```

## Summary statistics (January 2023 window)

| Statistic | demand | supply | temp_c | surge |
|---|---:|---:|---:|---:|
| count | 71,499 | 71,499 | 71,499 | 71,499 |
| mean | 42.89 | 39.98 | 13.74 | 1.110 |
| std | 73.00 | 66.39 | 10.18 | 0.148 |
| min | 1 | 5 | −3.13 | 1.000 |
| 50% | 6 | 5 | 13.41 | 1.031 |
| max | 699 | 737 | 31.80 | 1.760 |

## Correlations with the target

| Feature | Pearson r |
|---|---:|
| `demand_supply_ratio` | **0.772** |
| `rain` | **0.334** |
| `demand` | 0.304 |
| `supply` | 0.192 |
| `hour_of_day` | 0.066 |
| `day_of_week` | 0.033 |
| `temp` | −0.008 |

![Correlation heatmap](images/correlation_heatmap.png)