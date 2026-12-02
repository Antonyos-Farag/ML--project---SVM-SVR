#!/usr/bin/env python3
"""Run the SVR hyperparameter sweep (C x epsilon).

Usage:
    python scripts/tune.py
    python scripts/tune.py --output docs/results/tuning_results.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR
from src.data import load_and_prepare
from src.splits import time_based_split
from src.tuning import run_tuning_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=str, default=str(RESULTS_DIR / "tuning_results.csv"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    df = load_and_prepare()
    train, _, _ = time_based_split(df)
    print(f"Running sweep on {len(train):,} training rows...\n")
    results = run_tuning_sweep(train)
    print(results.round(4).to_string(index=False))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
