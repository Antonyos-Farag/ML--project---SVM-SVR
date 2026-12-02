"""Surge pricing prediction with Support Vector Regression.

A clean, reproducible packaging of the original Colab notebook
(`notebooks/original/ML_Project_colab_original.ipynb`).
"""

from src.config import (
    DATA_PATH,
    FEATURES,
    MODEL_PATH,
    RANDOM_STATE,
    SVR_PARAMS,
    TARGET,
)

__all__ = [
    "FEATURES",
    "TARGET",
    "RANDOM_STATE",
    "SVR_PARAMS",
    "DATA_PATH",
    "MODEL_PATH",
]

__version__ = "1.0.0"
