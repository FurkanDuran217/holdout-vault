"""Measure how often the 95% accuracy interval contains the true accuracy.

Each trial draws a fresh test set of n rows on which a fixed model is right with probability p (its
true accuracy), and asks whether the Wilson interval from `metric_intervals` contains p. A correct 95%
interval does so in about 95% of trials. Coverage is reported with its own Wilson 95% interval.
p = 0.99 at n = 50 is the near-perfect case where a model often gets every row right.

Run: PYTHONPATH=src uv run python benchmark/interval_coverage.py [--trials 2000]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from holdout_vault.core.metrics import metric_intervals

SIZES = [50, 200, 1000]
ACCURACIES = [0.7, 0.9, 0.99]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--out", default="benchmark/results/interval_coverage.json")
    a = ap.parse_args()
    rows = []
    for n in SIZES:
        for p in ACCURACIES:
            rng = np.random.default_rng(1000 * n + round(100 * p))
            covered, widths = 0, []
            for _ in range(a.trials):
                y = pd.Series(rng.integers(0, 2, n).astype(str))
                right = rng.random(n) < p
                pred = np.where(right, y, np.where(y == "1", "0", "1"))
                low, high = metric_intervals(["accuracy"], y, pd.DataFrame({"prediction": pred}))["accuracy"]
                covered += low <= p <= high
                widths.append(high - low)
            lo, hi = wilson(covered, a.trials)
            rows.append(
                {
                    "n": n,
                    "true_accuracy": p,
                    "trials": a.trials,
                    "covered": covered,
                    "coverage": covered / a.trials,
                    "coverage_ci95": [lo, hi],
                    "median_width": float(np.median(widths)),
                }
            )
            print(
                f"n={n:5d} p={p:.2f} covered {covered}/{a.trials} ({covered / a.trials:.1%}, CI {lo:.1%} to {hi:.1%}),"
                f" median width {np.median(widths):.4f}"
            )
    Path(a.out).write_text(json.dumps({"trials": a.trials, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
