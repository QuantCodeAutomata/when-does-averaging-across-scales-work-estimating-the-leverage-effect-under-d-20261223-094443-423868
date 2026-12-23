"""Experiment 1: asymptotic normality of standardized errors (Section 5.2, Table 2)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import config as c
from src import reference
from src.clt import SETTINGS, clt_path, standardize, summarize_z
from src.montecarlo import parallel_map

RESULTS = Path("results")


def plot_qq(z: pd.DataFrame, path: Path) -> None:
    """Normal Q-Q plots of MSLE and SALE under both standardizations."""
    figure, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
    for axis, setting in zip(axes.flat, SETTINGS):
        subset = z[(z["setting"] == setting) & (z["estimator"] != "LE")]
        for (estimator, kind), values in subset.groupby(["estimator", "variance"])["z"]:
            ordered = np.sort(values.to_numpy())
            normal = stats.norm.ppf((np.arange(len(ordered)) + 0.5) / len(ordered))
            axis.plot(normal, ordered, lw=1, label=f"{estimator}, {kind}",
                      ls="-" if kind == "infeasible" else "--")
        axis.plot([-4, 4], [-4, 4], color="grey", lw=0.8)
        axis.set_title(setting)
    axes.flat[-1].axis("off")
    axes[0, 0].legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("standard normal quantile")
    for axis in axes[:, 0]:
        axis.set_ylabel("quantile of Z")
    figure.suptitle("Q-Q plots of standardized estimation errors")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def run(paths: int, results_dir: Path = RESULTS) -> pd.DataFrame:
    """Simulate ``paths`` paths and save the Table 2 statistics and Q-Q plots."""
    started = time.time()
    rows = pd.DataFrame(
        [row for path_rows in parallel_map(clt_path, range(paths)) for row in path_rows]
    )
    z = standardize(rows)
    table = summarize_z(z).merge(
        reference.table2(), on=["setting", "estimator", "variance"], how="left", validate="1:1",
    )
    results_dir.mkdir(exist_ok=True)
    table.to_csv(results_dir / "exp1_table2.csv", index=False, float_format="%.4f")
    plot_qq(z, results_dir / "exp1_qq.png")
    metadata = {
        "paths": paths, "observations_per_path": c.SECONDS_PER_DAY * c.CLT_DAYS,
        "noise_std": c.CLT_NOISE_STD, "seed": c.SEED,
        "runtime_seconds": round(time.time() - started, 1),
    }
    (results_dir / "exp1_run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(table.to_string(index=False))
    print(metadata)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=c.CLT_PATHS, help="Monte Carlo paths")
    run(parser.parse_args().paths)


if __name__ == "__main__":
    main()
