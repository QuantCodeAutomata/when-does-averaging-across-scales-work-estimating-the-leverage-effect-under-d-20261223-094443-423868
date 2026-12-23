"""Finite-sample checks of the empirical interval and jump test on simulated data.

Heston paths with zero leverage (rho = 0) receive a deterministic U-shaped
intraday variance pattern, so the true leverage effect is zero and the paths
have no jumps.
"""

from __future__ import annotations

import numpy as np

from src import config as c
from src.empirical import DayRecord, estimate_period, noise_autocorrelations
from src.functionals import remedi_terms
from src.heston import simulate_path
from src.intraday import jump_statistic, universal_threshold


def diurnal_factor(shape: float) -> np.ndarray:
    """Variance multiplier 1 - shape/12 + shape*(u - 1/2)^2 over one day (mean one)."""
    if not 0 <= shape < 12:
        raise ValueError("shape must lie in [0, 12)")
    u = (np.arange(c.SECONDS_PER_DAY) + 0.5) / c.SECONDS_PER_DAY
    return 1.0 - shape / 12.0 + shape * (u - 0.5) ** 2


def noisy_prices(days: int, shape: float, noise_std: float, index: int) -> np.ndarray:
    """One-second log prices with zero leverage, diurnal variance and i.i.d. Gaussian noise."""
    rng = np.random.default_rng([c.SEED, days, index])
    path = simulate_path(days, rng, rho=0.0)
    increments = np.diff(path.x) * np.tile(np.sqrt(diurnal_factor(shape)), days)
    latent = np.concatenate([[0.0], np.cumsum(increments)])
    return latent + noise_std * rng.standard_normal(len(latent))


def interval_replication(job: tuple[int, int, int, float, float]) -> float:
    """Studentized empirical-pipeline MSLE (truth zero) for (index, days, step, shape, noise)."""
    index, days, step, shape, noise_std = job
    prices = noisy_prices(days, shape, noise_std, index)
    records = []
    for day in range(days):
        start = day * c.SECONDS_PER_DAY
        sampled = prices[start : start + c.SECONDS_PER_DAY + 1 : step]
        sums, counts = remedi_terms(sampled, c.EMPIRICAL_ACF_LAGS)
        records.append(DayRecord(
            day=day, returns={step: np.diff(sampled)}, gamma_sums={step: sums},
            gamma_counts={step: counts}, jump_statistic=0.0, jump_sensitivity=(),
            volume=0.0, trades=0,
        ))
    correlations, spacing = noise_autocorrelations(
        np.stack([record.gamma_sums[step] for record in records]),
        np.stack([record.gamma_counts[step] for record in records]),
    )
    period = estimate_period(records, step, correlations, spacing)
    return period.estimate / period.standard_error


def jump_replication(job: tuple[int, float, float]) -> float:
    """Jump statistic of one jump-free day at 5-second sampling for (index, shape, noise)."""
    index, shape, noise_std = job
    prices = noisy_prices(1, shape, noise_std, index)
    return jump_statistic(np.diff(prices[:: c.JUMP_SAMPLING_SECONDS]))


def rejection_share(statistics: np.ndarray, sample_days: int) -> float:
    """Share of days flagged by the universal threshold of a sample of ``sample_days``."""
    return float(np.mean(np.asarray(statistics) < -universal_threshold(sample_days)))
