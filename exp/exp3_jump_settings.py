"""Experiment 3 check: detected jump asset-days under alternative settings of the jump test."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import data_loader as dl
from src import config as c
from src import reference
from src.intraday import day_grid, jump_statistic, session_length, universal_threshold
from src.montecarlo import parallel_map

RESULTS = Path("results")


def settings() -> list[tuple[str, dict[str, float]]]:
    """Name and ``jump_statistic`` arguments of the main run and each one-at-a-time change."""
    low, high = c.JUMP_THETA_SENSITIVITY
    return [
        ("main", {}),
        (f"theta={low:g}", {"theta": low}),
        (f"theta={high:g}", {"theta": high}),
        (f"blocks={c.JUMP_BLOCKS_SENSITIVITY}", {"blocks": c.JUMP_BLOCKS_SENSITIVITY}),
        (f"truncation={c.JUMP_TRUNCATION_SENSITIVITY:g}", {"truncation": c.JUMP_TRUNCATION_SENSITIVITY}),
        (f"ratio={c.JUMP_RATIO_SENSITIVITY}", {"ratio": c.JUMP_RATIO_SENSITIVITY}),
    ]


def asset_flags(ticker: str) -> tuple[str, int, list[int]]:
    """Number of days of one asset and its flagged days under every setting."""
    statistics = []
    first_year = max(c.SAMPLE_FIRST_YEAR, c.LATE_START_YEARS.get(ticker, c.SAMPLE_FIRST_YEAR))
    for year in range(first_year, c.SAMPLE_LAST_YEAR + 1):
        packed = dl.load_second_year(ticker, year)
        for position, day in enumerate(packed["day"]):
            first, last = packed["offset"][position], packed["offset"][position + 1]
            grid = day_grid(
                packed["second"][first:last], packed["close"][first:last].astype(float),
                float(packed["first_open"][position]), session_length(int(day)),
            )
            returns = np.diff(grid[:: c.JUMP_SAMPLING_SECONDS])
            statistics.append([jump_statistic(returns, **arguments) for _, arguments in settings()])
    values = np.array(statistics)
    flags = values < -universal_threshold(len(values))
    print(f"{ticker}: {len(values)} days", flush=True)
    return ticker, len(values), flags.sum(axis=0).tolist()


def summarize(results: list[tuple[str, int, list[int]]]) -> pd.DataFrame:
    """Total detected asset-days per setting and their relation to the paper's per-asset counts."""
    names = [name for name, _ in settings()]
    counts = pd.DataFrame({ticker: flags for ticker, _, flags in results}, index=names).T
    published = reference.table5().loc[counts.index, "jump_days"]
    totals = counts.sum().to_numpy()
    return pd.DataFrame({
        "setting": names,
        "jump_asset_days": totals,
        "jump_percent": 100.0 * totals / sum(days for _, days, _ in results),
        "paper_jump_asset_days": int(published.sum()),
        "correlation_with_paper_by_asset": [counts[name].corr(published) for name in names],
        "mean_absolute_difference_by_asset": [(counts[name] - published).abs().mean() for name in names],
    })


def main() -> None:
    """Recompute the screening statistic for every asset-day and save one aggregate table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=c.N_JOBS)
    args = parser.parse_args()
    table = summarize(parallel_map(asset_flags, list(c.ETFS + c.STOCKS), jobs=args.jobs))
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "exp3_jump_settings.csv", index=False, float_format="%.6g")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
