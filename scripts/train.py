#!/usr/bin/env python3
"""Train the SVR surge-pricing model end to end.

Usage:
    python scripts/train.py                 # full training (notebook default)
    python scripts/train.py --fast          # 8,000-row subsample, quick check
    python scripts/train.py --no-plots      # skip figure generation
    python scripts/train.py --data path.csv # custom dataset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `src` importable when running as a plain script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", action="store_true", help="train on the 8,000-row subsample")
    parser.add_argument("--no-plots", action="store_true", help="skip generating figures")
    parser.add_argument("--data", type=str, default=None, help="path to a CSV (default: data/pricing_dataset.csv)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    kwargs = {"fast_mode": args.fast, "make_plots": not args.no_plots}
    if args.data:
        kwargs["data_path"] = args.data
    results = run_pipeline(**kwargs)
    print("\nArtifacts:")
    for key, value in results["artifacts"].items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
