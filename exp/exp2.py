"""Experiment 2: finite-sample performance of MSLE against LE and PALE (Section 5.3, Tables 3 and 4)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src import config as c
from src import reference
from src.montecarlo import NOISE_FREE, parallel_map
from src.noise import SPECIFICATIONS
from src.performance import horizon_designs, performance_path, summarize_errors, tuning_table

RESULTS = Path("results")


def plot_efficiency(table4: pd.DataFrame, path: Path) -> None:
    """Relative efficiency against horizon, one panel per noise specification."""
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    for axis, name in zip(axes.flat, SPECIFICATIONS):
        for std, color in zip(c.PERF_NOISE_STDS, ("C0", "C1", "C2")):
            line = table4[(table4["noise"] == name) & (table4["noise_std"] == std)]
            axis.plot(line["days"], line["re"], "o-", color=color, label=f"std {std:.1e}")
            axis.plot(line["days"], line["paper_re"], "x--", color=color, label=f"paper {std:.1e}")
        axis.axhline(1.0, color="grey", lw=0.8)
        axis.set_title(name)
    for axis in axes[-1]:
        axis.set_xlabel("trading days")
    for axis in axes[:, 0]:
        axis.set_ylabel("MSE(PALE) / MSE(MSLE)")
    axes[0, 0].legend(fontsize=7, ncol=2)
    figure.suptitle("Relative efficiency of MSLE to PALE")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def save_tables(rows: pd.DataFrame, tuning: list[dict], results_dir: Path) -> None:
    """Write the Table 3 and Table 4 comparisons for the horizons finished so far."""
    summary = summarize_errors(rows)
    free = summary[summary["noise"] == NOISE_FREE].drop(columns=["noise", "noise_std"])
    free = free.rename(columns={"rmse_benchmark": "rmse_le", "bias_benchmark": "bias_le"})
    free.merge(reference.table3(), on="days", validate="1:1").to_csv(
        results_dir / "exp2_table3.csv", index=False, float_format="%.6g",
    )
    noisy = summary[summary["noise"] != NOISE_FREE]
    noisy = noisy.rename(columns={"rmse_benchmark": "rmse_pale", "bias_benchmark": "bias_pale"})
    noisy = noisy.merge(reference.table4(), on=["noise", "noise_std", "days"], validate="1:1")
    noisy.to_csv(results_dir / "exp2_table4.csv", index=False, float_format="%.6g")
    pd.DataFrame(tuning).to_csv(results_dir / "exp2_tuning.csv", index=False, float_format="%.6g")
    plot_efficiency(noisy, results_dir / "exp2_relative_efficiency.png")


def run(paths: int, days: tuple[int, ...] = c.PERF_DAYS, results_dir: Path = RESULTS) -> None:
    """Tune, simulate and evaluate every horizon; tables are refreshed after each one."""
    started = time.time()
    results_dir.mkdir(exist_ok=True)
    frames: list[pd.DataFrame] = []
    tuning: list[dict] = []
    runtimes = {}
    for horizon in days:
        begin = time.time()
        designs = horizon_designs(horizon)
        tuning.extend(tuning_table(designs))
        results = parallel_map(performance_path, [(designs, index) for index in range(paths)])
        frames.append(pd.DataFrame([row for path_rows in results for row in path_rows]))
        save_tables(pd.concat(frames, ignore_index=True), tuning, results_dir)
        runtimes[str(horizon)] = round(time.time() - begin, 1)
        metadata = {
            "paths": paths, "days_completed": list(runtimes), "seed": c.SEED,
            "runtime_seconds_by_horizon": runtimes,
            "runtime_seconds": round(time.time() - started, 1),
        }
        (results_dir / "exp2_run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"D={horizon} done in {runtimes[str(horizon)]} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=c.PERF_PATHS, help="Monte Carlo paths")
    parser.add_argument("--days", type=int, nargs="+", default=list(c.PERF_DAYS), help="horizons")
    parser.add_argument("--full", action="store_true", help="run the paper's number of paths")
    arguments = parser.parse_args()
    paths = c.PERF_PATHS_PAPER if arguments.full else arguments.paths
    run(paths, tuple(arguments.days))


if __name__ == "__main__":
    main()
