"""Empirical pipeline of Section 6: day preparation, jump screening and MSLE per period."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src import config as c
from src.estimators import msle
from src.functionals import Functionals, noisy_functional_terms, remedi_terms
from src.intraday import day_grid, jump_statistic, session_length, universal_threshold
from src.selection import NoisyCovariance, noisy_design


@dataclass
class DayRecord:
    """One asset-day; dictionaries are keyed by the sampling interval in seconds."""

    day: int
    returns: dict[int, np.ndarray]
    gamma_sums: dict[int, np.ndarray]
    gamma_counts: dict[int, np.ndarray]
    jump_statistic: float
    jump_sensitivity: tuple[float, ...]
    volume: float
    trades: int


@dataclass(frozen=True)
class PeriodEstimate:
    """MSLE estimate, model standard error and selected scales of one period."""

    estimate: float
    standard_error: float
    scale_index: int
    endpoint: int
    spacing: int
    noise_variance: float


_MODEL_CACHE: dict[tuple, NoisyCovariance] = {}


def prepare_days(packed: dict[str, np.ndarray]) -> list[DayRecord]:
    """Regular-grid returns, noise autocovariance sums and jump statistic of every day.

    ``packed`` holds one-second trade bars as arrays ``day``, ``offset``,
    ``second``, ``close``, ``first_open``, ``volume`` and ``trades``.
    """
    records = []
    offsets = packed["offset"]
    for position, day in enumerate(packed["day"]):
        first, last = offsets[position], offsets[position + 1]
        grid = day_grid(
            packed["second"][first:last], packed["close"][first:last].astype(float),
            float(packed["first_open"][position]), session_length(int(day)),
        )
        returns, sums, counts = {}, {}, {}
        for step in c.FREQUENCIES:
            sampled = grid[::step]
            returns[step] = np.diff(sampled).astype(np.float32)
            sums[step], counts[step] = remedi_terms(sampled, c.EMPIRICAL_ACF_LAGS)
        coarse = np.diff(grid[:: c.JUMP_SAMPLING_SECONDS])
        records.append(DayRecord(
            day=int(day), returns=returns, gamma_sums=sums, gamma_counts=counts,
            jump_statistic=jump_statistic(coarse),
            jump_sensitivity=tuple(
                jump_statistic(coarse, theta=theta) for theta in c.JUMP_THETA_SENSITIVITY
            ),
            volume=float(packed["volume"][position]), trades=int(packed["trades"][position]),
        ))
    return records


def jump_flags(records: list[DayRecord]) -> np.ndarray:
    """Days whose statistic is below minus the universal threshold of all tested days."""
    threshold = universal_threshold(len(records))
    return np.array([record.jump_statistic < -threshold for record in records], dtype=bool)


def positive_semidefinite(correlations: np.ndarray) -> np.ndarray:
    """Shrink lag-1.. autocorrelations until the implied spectral density is non-negative."""
    frequencies = np.linspace(0.0, np.pi, 721)
    lags = np.arange(1, len(correlations))
    density = 1.0 + 2.0 * np.cos(np.outer(frequencies, lags)) @ correlations[1:]
    low = float(density.min())
    if low >= 0:
        return correlations
    shrunk = correlations.copy()
    shrunk[1:] /= 1.0 - low
    return shrunk


def noise_autocorrelations(sums: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, int]:
    """Noise autocorrelations from daily ReMeDI sums (days x lags) and the spacing d.

    A pooled autocorrelation within ``ACF_SIGNIFICANCE_Z`` day-to-day standard
    errors of zero is set to zero; d = 1 if all of them are zero and 3 otherwise.
    """
    pooled = sums.sum(axis=0) / counts.sum(axis=0)
    lags = sums.shape[1] - 1
    if len(sums) < 2 or pooled[0] <= 0:
        return np.array([1.0]), c.EMPIRICAL_SPACING_INDEPENDENT
    daily = sums / counts
    correlations = np.clip(pooled / pooled[0], -1.0, 1.0)
    residuals = daily - correlations * daily[:, :1]
    errors = residuals.std(axis=0, ddof=1) / np.sqrt(len(daily)) / pooled[0]
    significant = np.abs(correlations) > c.ACF_SIGNIFICANCE_Z * errors
    significant[0] = True
    if not significant[1: lags + 1].any():
        return np.array([1.0]), c.EMPIRICAL_SPACING_INDEPENDENT
    correlations = np.where(significant, correlations, 0.0)
    step = c.EMPIRICAL_KAPPA_STEP
    correlations = np.round(correlations / step) * step
    correlations[0] = 1.0
    return positive_semidefinite(correlations), c.EMPIRICAL_SPACING_DEPENDENT


def estimate_period(
    records: list[DayRecord],
    step: int,
    correlations: np.ndarray,
    spacing: int,
    max_scales: int | None = c.EMPIRICAL_MAX_SCALES,
) -> PeriodEstimate:
    """MSLE of the concatenated intraday returns of ``records`` (Section 6, steps 1-3).

    The noise variance and volatility functionals come from the period alone;
    overnight returns are not used.
    """
    delta = step / (c.TRADING_DAYS_PER_YEAR * c.SECONDS_PER_DAY)
    increments = np.concatenate([record.returns[step] for record in records]).astype(float)
    y = np.concatenate([[0.0], np.cumsum(increments)])
    n = len(increments)
    horizon = n * delta
    lag_zero = sum(record.gamma_sums[step][0] for record in records)
    pairs = sum(record.gamma_counts[step][0] for record in records)
    noise_variance = max(float(lag_zero / pairs), 0.0)

    functionals = Functionals(0.0, 0.0, 0.0, 0.0)
    for record in records:
        day_prices = np.concatenate([[0.0], np.cumsum(record.returns[step].astype(float))])
        functionals = functionals + noisy_functional_terms(
            day_prices, delta, noise_variance, correlations
        )

    key = (n, spacing, tuple(np.round(correlations, 6)))
    if key not in _MODEL_CACHE:
        if len(_MODEL_CACHE) >= c.EMPIRICAL_CACHE_SIZE:
            _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = NoisyCovariance(n, delta, spacing, correlations)
    design = noisy_design(
        _MODEL_CACHE[key], functionals.clipped(), noise_variance, horizon,
        max_scales=max_scales,
    )
    estimate = msle(
        y, delta, design.scales, design.windows, design.extensions, design.weights,
        design.shift, design.kernel,
    )
    return PeriodEstimate(
        estimate=float(estimate), standard_error=float(np.sqrt(max(design.variance, 0.0))),
        scale_index=design.scale_index, endpoint=design.endpoint, spacing=spacing,
        noise_variance=noise_variance,
    )


def period_labels(days: np.ndarray, calendar: np.ndarray, horizon: str) -> np.ndarray:
    """Calendar month (``"M"``) or consecutive five-trading-day block (``"W"``) of each day.

    Five-day blocks are counted on ``calendar``, all trading days of the sample,
    before jump days are removed.
    """
    days = np.asarray(days)
    if horizon == "M":
        return days // 100
    if horizon == "W":
        positions = np.searchsorted(calendar, days)
        if np.any(positions >= len(calendar)) or np.any(calendar[positions] != days):
            raise ValueError("day outside the trading calendar")
        return positions // c.FIVE_DAY_PERIOD
    raise ValueError(f"unknown horizon {horizon!r}")


def trailing_correlations(
    records: list[DayRecord], clean: np.ndarray, end: int, step: int
) -> tuple[np.ndarray, int]:
    """Autocorrelations from the clean days among the 252 trading days ending at ``end``."""
    first = max(0, end + 1 - c.NOISE_ACF_TRAILING_DAYS)
    window = [records[i] for i in range(first, end + 1) if clean[i]]
    if not window:
        return np.array([1.0]), c.EMPIRICAL_SPACING_INDEPENDENT
    sums = np.stack([record.gamma_sums[step] for record in window])
    counts = np.stack([record.gamma_counts[step] for record in window])
    return noise_autocorrelations(sums, counts)


def estimate_asset(
    records: list[DayRecord],
    calendar: np.ndarray,
    steps: tuple[int, ...] = c.FREQUENCIES,
    horizons: tuple[str, ...] = ("M", "W"),
    max_scales: int | None = c.EMPIRICAL_MAX_SCALES,
) -> list[dict]:
    """One row per (horizon, sampling interval, period) over the non-jump days."""
    days = np.array([record.day for record in records])
    clean = ~jump_flags(records)
    rows = []
    for horizon in horizons:
        labels = period_labels(days, calendar, horizon)
        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            used = [records[i] for i in members if clean[i]]
            if not used:
                continue
            for step in steps:
                correlations, spacing = trailing_correlations(records, clean, members[-1], step)
                result = estimate_period(used, step, correlations, spacing, max_scales)
                rows.append({
                    "horizon": horizon, "step": step, "period": int(label),
                    "month": int(days[members[-1]] // 100), "days": len(used),
                    "estimate": result.estimate, "standard_error": result.standard_error,
                    "scale_index": result.scale_index, "endpoint": result.endpoint,
                    "spacing": spacing, "lag1": float(correlations[1]) if len(correlations) > 1 else 0.0,
                })
    return rows
