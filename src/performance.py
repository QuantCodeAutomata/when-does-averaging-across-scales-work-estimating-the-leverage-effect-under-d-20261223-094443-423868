"""Finite-sample errors of MSLE, all-observation LE and PALE (paper Sections 4.2 and 5.3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src import config as c
from src.estimators import msle, pale, sale
from src.functionals import Functionals
from src.heston import expected_functionals
from src.montecarlo import NOISE_FREE, draw_path
from src.noise import INDEPENDENT, SPECIFICATIONS, autocorrelation
from src.selection import (
    Design,
    NoisyCovariance,
    PaleDesign,
    PaleSelector,
    noise_free_design,
    noisy_design,
    windows_for,
)


@dataclass(frozen=True)
class HorizonDesigns:
    """Tuned estimators of one horizon.

    ``noisy`` maps (noise specification, noise std) to the MSLE and PALE designs.
    """

    days: int
    noise_free: Design
    le_window: int
    noisy: dict[tuple[str, float], tuple[Design, PaleDesign]]


def horizon_designs(days: int) -> HorizonDesigns:
    """Tune MSLE and PALE from the Heston expectations and the true noise autocorrelations."""
    n = c.SECONDS_PER_DAY * days
    horizon = days / c.TRADING_DAYS_PER_YEAR
    delta = horizon / n
    moments = expected_functionals(days)
    functionals = Functionals(moments["i2"], moments["i4"], moments["i6"], moments["q_total"])
    models: dict[tuple[int, bytes], tuple[NoisyCovariance, PaleSelector]] = {}
    noisy = {}
    for name in SPECIFICATIONS:
        spacing = c.PERF_SPACING_INDEPENDENT if name in INDEPENDENT else c.PERF_SPACING_DEPENDENT
        kappa = autocorrelation(name)
        key = (spacing, kappa.tobytes())
        if key not in models:
            models[key] = (NoisyCovariance(n, delta, spacing, kappa), PaleSelector(n, delta, kappa))
        model, selector = models[key]
        for std in c.PERF_NOISE_STDS:
            noisy[name, std] = (
                noisy_design(model, functionals, std**2, horizon),
                selector.design(functionals, std**2, horizon),
            )
    le_window = int(windows_for(n, np.array([1]), c.PERF_WINDOW_CONSTANT)[0])
    return HorizonDesigns(days, noise_free_design(n, horizon, functionals), le_window, noisy)


def _msle_of(y: np.ndarray, delta: float, design: Design) -> float:
    return msle(
        y, delta, design.scales, design.windows, design.extensions, design.weights,
        design.shift, design.kernel, design.theta,
    )


def performance_path(task: tuple[HorizonDesigns, int]) -> list[dict]:
    """Errors of MSLE and the benchmark in every noise setting on one latent path."""
    designs, index = task
    path, noise = draw_path(designs.days, index)
    rows = [{
        "days": designs.days, "noise": NOISE_FREE, "noise_std": 0.0, "truth": path.leverage,
        "msle_error": _msle_of(path.x, path.delta, designs.noise_free) - path.leverage,
        "benchmark_error": sale(path.x, path.delta, 1, designs.le_window) - path.leverage,
    }]
    for (name, std), (design, benchmark) in designs.noisy.items():
        y = path.x + std * noise[name]
        estimate = pale(y, path.delta, benchmark.block, benchmark.window, benchmark.shift)
        rows.append({
            "days": designs.days, "noise": name, "noise_std": std, "truth": path.leverage,
            "msle_error": _msle_of(y, path.delta, design) - path.leverage,
            "benchmark_error": estimate - path.leverage,
        })
    return rows


def summarize_errors(rows: pd.DataFrame) -> pd.DataFrame:
    """RMSE of both estimators and RE = benchmark MSE / MSLE MSE for every setting.

    ``re_std_error`` is the delta-method standard error of RE over paths.
    """
    records = []
    for (days, noise, std), group in rows.groupby(["days", "noise", "noise_std"], sort=False):
        squared_msle = group["msle_error"].to_numpy() ** 2
        squared_bench = group["benchmark_error"].to_numpy() ** 2
        ratio = squared_bench.mean() / squared_msle.mean()
        influence = (squared_bench - ratio * squared_msle) / squared_msle.mean()
        records.append({
            "days": days, "noise": noise, "noise_std": std, "paths": len(group),
            "true_mean": group["truth"].mean(), "true_std": group["truth"].std(),
            "rmse_msle": np.sqrt(squared_msle.mean()),
            "rmse_benchmark": np.sqrt(squared_bench.mean()),
            "bias_msle": group["msle_error"].mean(),
            "bias_benchmark": group["benchmark_error"].mean(),
            "re": ratio, "re_std_error": influence.std(ddof=1) / np.sqrt(len(group)),
        })
    return pd.DataFrame(records)


def tuning_table(designs: HorizonDesigns) -> list[dict]:
    """Selected tuning parameters of one horizon."""
    free = designs.noise_free
    records = [{
        "days": designs.days, "noise": NOISE_FREE, "noise_std": 0.0, "theta": free.theta,
        "weight_on_scale_1": float(free.weights[0]), "number_of_scales": len(free.scales),
        "smallest_scale": int(free.scales.min()), "largest_scale": int(free.scales.max()),
        "model_rmse_msle": float(np.sqrt(free.variance)),
    }]
    for (name, std), (design, benchmark) in designs.noisy.items():
        pale_fields = asdict(benchmark)
        records.append({
            "days": designs.days, "noise": name, "noise_std": std,
            "scale_index_p_star": design.scale_index, "upper_endpoint_r_star": design.endpoint,
            "number_of_scales": len(design.scales), "smallest_scale": int(design.scales.min()),
            "largest_scale": int(design.scales.max()),
            "model_rmse_msle": float(np.sqrt(design.variance)),
            "pale_block": pale_fields["block"], "pale_window": pale_fields["window"],
            "pale_shift": pale_fields["shift"],
            "model_rmse_pale": float(np.sqrt(pale_fields["variance"])),
        })
    return records
