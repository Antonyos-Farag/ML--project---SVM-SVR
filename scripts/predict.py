#!/usr/bin/env python3
"""Predict surge multipliers with the saved model.

Examples:
    # single prediction
    python scripts/predict.py --demand 40 --supply 10 --temp-c 5 --rain 1 --weekend 1

    # batch prediction from a CSV with the required raw columns
    python scripts/predict.py --input data/new_rows.csv --output predictions.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import FEATURES, MODEL_PATH
from src.model import load_model, predict_surge


def build_features(demand: float, supply: float, temp_c: float, rain: int, is_weekend: int) -> pd.DataFrame:
    """Turn raw inputs into the exact feature vector the model expects."""
    if supply <= 0:
        raise ValueError("supply must be > 0")
    row = {
        "demand_supply_ratio": demand / supply,
        "rain": int(rain),
        "temp_c": float(temp_c),
        "log_demand": float(np.log1p(demand)),
        "log_supply": float(np.log1p(supply)),
        "is_weekend": int(is_weekend),
    }
    return pd.DataFrame([row])[FEATURES]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=str, default=str(MODEL_PATH), help="path to the .joblib model")
    parser.add_argument("--input", type=str, default=None, help="CSV of raw rows to score")
    parser.add_argument("--output", type=str, default=None, help="where to write batch predictions")
    parser.add_argument("--demand", type=float, help="demand for a single prediction")
    parser.add_argument("--supply", type=float, help="supply for a single prediction")
    parser.add_argument("--temp-c", type=float, help="temperature in Celsius")
    parser.add_argument("--rain", type=int, choices=[0, 1], help="1 if raining else 0")
    parser.add_argument("--weekend", type=int, choices=[0, 1], help="1 if weekend else 0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model = load_model(args.model)

    if args.input:
        df = pd.read_csv(args.input)
        required = {"demand", "supply", "temp_c", "rain", "is_weekend"}
        missing = required - set(df.columns)
        if missing:
            raise SystemExit(f"Input CSV is missing columns: {sorted(missing)}")
        X = pd.DataFrame({
            "demand_supply_ratio": df["demand"] / df["supply"],
            "rain": df["rain"],
            "temp_c": df["temp_c"],
            "log_demand": np.log1p(df["demand"]),
            "log_supply": np.log1p(df["supply"]),
            "is_weekend": df["is_weekend"],
        })[FEATURES]
        df["predicted_surge"] = predict_surge(model, X)
        out = args.output or "predictions.csv"
        df.to_csv(out, index=False)
        print(f"Wrote {len(df):,} predictions to {out}")
        return 0

    if None in (args.demand, args.supply, args.temp_c, args.rain, args.weekend):
        raise SystemExit("Provide --input, or all of --demand --supply --temp-c --rain --weekend")

    X = build_features(args.demand, args.supply, args.temp_c, args.rain, args.weekend)
    prediction = predict_surge(model, X)[0]
    print(f"Predicted surge multiplier: {prediction:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
