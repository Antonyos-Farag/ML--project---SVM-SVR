"""Central configuration: paths, feature list, and model hyperparameters.

Keeping every constant in one place means the notebook, CLI, tests, and web
app all use exactly the same values. Change a value here and it propagates
everywhere.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_PATH = DATA_DIR / "pricing_dataset.csv"

MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "svr_demand_surge_model.joblib"

DOCS_DIR = ROOT_DIR / "docs"
RESULTS_DIR = DOCS_DIR / "results"
IMAGES_DIR = DOCS_DIR / "images"

# ---------------------------------------------------------------------------
# Data window
# ---------------------------------------------------------------------------
# The raw CSV spans 2008-2023, but only January 2023 is a dense, real signal.
# The notebook filters to this window before doing anything else.
DATA_START_DATE = "2023-01-01"

# ---------------------------------------------------------------------------
# Features / target
# ---------------------------------------------------------------------------
FEATURES = [
    "demand_supply_ratio",
    "rain",
    "temp_c",
    "log_demand",
    "log_supply",
    "is_weekend",
]
TARGET = "surge_multiplier_noisy"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 0
TEST_SIZE = 0.2          # last 20% of unique hours -> test set
FAST_MODE_ROWS = 8_000   # subsample used when FAST_MODE=True

# ---------------------------------------------------------------------------
# SVR hyperparameters (identical to the original notebook)
# ---------------------------------------------------------------------------
SVR_PARAMS = {
    "kernel": "rbf",
    "C": 1,
    "epsilon": 0.02,
    "gamma": "scale",
    "cache_size": 1000,
}

# Tuning grid explored in the notebook
TUNING_GRID = {
    "C": [0.5, 1, 5],
    "epsilon": [0.01, 0.02, 0.05],
}

# Regression "accuracy": share of predictions within this relative tolerance
ACCURACY_TOLERANCE = 0.05

# Never predict below 1.0: a surge multiplier cannot be < 1 by definition
MIN_SURGE = 1.0

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
METRIC_NAMES = ["MSE", "RMSE", "MAE", "R2"]
