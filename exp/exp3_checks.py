"""Experiment 3 checks: interval coverage and jump-test size under an intraday variance pattern."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as c
from src.diagnostics import interval_replication, jump_replication, rejection_share
from src.montecarlo import parallel_map

RESULTS = Path("results")


def interval_checks(paths: int, jobs: int) -> pd.DataFrame:
    """Coverage of zero by the pointwise 95% interval per sampling step, pattern and noise."""
    rows = []
    for step in c.FREQUENCIES:
        for shape in c.CHECK_DIURNAL_SHAPES:
            for noise_std in c.CHECK_NOISE_STDS:
                items = [(i, c.CHECK_INTERVAL_DAYS, step, shape, noise_std) for i in range(paths)]
                z = np.array(parallel_map(interval_replication, items, jobs=jobs))
                rows.append({
                    "check": "interval", "step_seconds": step, "diurnal_shape": shape,
                    "noise_std": noise_std, "replications": paths, "z_mean": z.mean(),
                    "z_std": z.std(), "coverage_95": np.mean(np.abs(z) < c.CONFIDENCE_Z),
                })
    return pd.DataFrame(rows)


def jump_checks(days: int, jobs: int) -> pd.DataFrame:
    """Share of jump-free days flagged by the screening rule per pattern and noise."""
    rows = []
    for shape in c.CHECK_DIURNAL_SHAPES:
        for noise_std in c.CHECK_NOISE_STDS:
            items = [(i, shape, noise_std) for i in range(days)]
            z = np.array(parallel_map(jump_replication, items, jobs=jobs))
            rows.append({
                "check": "jump_test", "step_seconds": c.JUMP_SAMPLING_SECONDS,
                "diurnal_shape": shape, "noise_std": noise_std, "replications": days,
                "z_mean": z.mean(), "z_std": z.std(),
                "rejection_share": rejection_share(z, c.SAMPLE_TRADING_DAYS),
            })
    return pd.DataFrame(rows)


def main() -> None:
    """Run both checks and save one aggregate table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=c.N_JOBS)
    args = parser.parse_args()
    table = pd.concat([
        interval_checks(c.CHECK_INTERVAL_PATHS, args.jobs),
        jump_checks(c.CHECK_JUMP_DAYS, args.jobs),
    ], ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "exp3_checks.csv", index=False, float_format="%.6g")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
