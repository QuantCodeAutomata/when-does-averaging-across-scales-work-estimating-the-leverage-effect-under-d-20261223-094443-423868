"""Estimators of the volatility functionals and noise autocovariances (paper Section 4.3).

Every ``*_terms`` function works on one regular grid (a day or a whole horizon)
and returns additive pieces, so a multi-day period is obtained by summing them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src import config as c


@dataclass(frozen=True)
class Functionals:
    """Integrated volatility functionals I_{2,T}, I_{4,T}, I_{6,T} and Q_T."""

    i2: float
    i4: float
    i6: float
    q_total: float

    def __add__(self, other: "Functionals") -> "Functionals":
        return Functionals(
            self.i2 + other.i2, self.i4 + other.i4, self.i6 + other.i6, self.q_total + other.q_total
        )

    def clipped(self) -> "Functionals":
        """Non-negative version used in the variance formulas."""
        i2 = max(self.i2, 0.0)
        return Functionals(i2, max(self.i4, 0.0), max(self.i6, 0.0), max(self.q_total, 0.0))


def remedi_terms(y: np.ndarray, lags: int, gap: int = c.REMEDI_GAP) -> tuple[np.ndarray, np.ndarray]:
    """Numerators and counts of the ReMeDI autocovariances at lags 0..``lags``.

    gamma(l) = mean of (y_{i+l} - y_{i+l+gap}) (y_i - y_{i-gap}), Li and Linton (2022).
    """
    y = np.asarray(y, dtype=float)
    sums = np.zeros(lags + 1)
    counts = np.zeros(lags + 1)
    for lag in range(lags + 1):
        size = len(y) - 2 * gap - lag
        if size < 1:
            raise ValueError("series too short for the ReMeDI estimator")
        first = y[gap + lag: gap + lag + size] - y[2 * gap + lag: 2 * gap + lag + size]
        second = y[gap: gap + size] - y[:size]
        sums[lag] = first @ second
        counts[lag] = size
    return sums, counts


def noise_autocovariances(y: np.ndarray, lags: int, gap: int = c.REMEDI_GAP) -> np.ndarray:
    """ReMeDI noise autocovariances at lags 0..``lags``; zero if the variance is not positive."""
    sums, counts = remedi_terms(y, lags, gap)
    gamma = sums / counts
    return gamma if gamma[0] > 0 else np.zeros(lags + 1)


def kappa_of(gamma: np.ndarray) -> tuple[float, np.ndarray]:
    """Noise variance and autocorrelations from autocovariances."""
    variance = float(gamma[0])
    if variance <= 0:
        return 0.0, np.array([1.0])
    kappa = np.clip(gamma / variance, -1.0, 1.0)
    kappa[0] = 1.0
    return variance, kappa


def power_variation_terms(y: np.ndarray, delta: float) -> np.ndarray:
    """I_{2m,T} = Delta^{1-m}/(2m-1)!! sum (Delta_1 X)^{2m}, m = 1, 2, 3 (noise-free data)."""
    squared = np.diff(y) ** 2
    return np.array([
        squared.sum(),
        (squared**2).sum() / (3.0 * delta),
        (squared**3).sum() / (15.0 * delta**2),
    ])


def _vol_of_vol(spot: np.ndarray, price: np.ndarray, error: np.ndarray, span: float) -> float:
    """1/2 sum (V_i + (dX_i)^2/span) ((dV_i)^2 - e_i - e_{i+1}), e_i the error variance of V_i."""
    count = len(spot) - 1
    increments = np.diff(spot) ** 2 - error[:count] - error[1:]
    level = spot[:count] + np.diff(price) ** 2 / span
    return 0.5 * float(level @ increments)


def noise_free_q(y: np.ndarray, delta: float) -> float:
    """Block estimator of Q_T from noise-free prices (Section 4.3), measurement-error corrected."""
    returns = np.diff(y)
    n = len(returns)
    block = int(n**c.Q_BLOCK_EXPONENT)
    window = int(n**c.Q_WINDOW_EXPONENT)
    count = (n - window - 1) // block
    if count < 1:
        raise ValueError("series too short for the Q estimator")
    starts = np.arange(count + 1) * block
    cumulative = np.concatenate([[0.0], np.cumsum(returns**2)])
    spot = (cumulative[starts + 1 + window] - cumulative[starts + 1]) / (window * delta)
    return _vol_of_vol(spot, y[starts], 2.0 * spot**2 / window, block * delta)


def _noise_share(block: int, kappa: np.ndarray) -> float:
    """Var(mean noise of the next block - mean noise of this block) per unit noise variance."""
    lags = np.arange(-(2 * block - 1), 2 * block)
    full = np.concatenate([kappa, [0.0]])
    values = full[np.minimum(np.abs(lags), len(full) - 1)]
    within = np.maximum(block - np.abs(lags), 0)
    across = np.maximum(block - np.abs(np.abs(lags) - block), 0)
    return float((2.0 * within - across) @ values) / block**2


def noisy_functional_terms(
    y: np.ndarray, delta: float, noise_variance: float, kappa: np.ndarray
) -> Functionals:
    """Pre-averaged estimators of I_{2,T}, I_{4,T}, I_{6,T} and Q_T (Section 4.3)."""
    n = len(y) - 1
    block = int(np.sqrt(n))
    if block < 2 or n < 4 * block:
        raise ValueError("series too short for pre-averaging")
    scale = (2.0 * block**2 + 1.0) / (3.0 * block) * delta
    cumulative = np.concatenate([[0.0], np.cumsum(y - y[0])])
    means = (cumulative[block:] - cumulative[:-block]) / block
    u = (means[block:] - means[:-block]) / np.sqrt(scale)
    a = noise_variance * _noise_share(block, kappa) / scale
    horizon = n * delta
    squared = u**2
    fourth = squared**2
    i2 = horizon * np.mean(squared - a)
    i4 = horizon * np.mean(fourth - 6.0 * a * squared + 3.0 * a**2) / 3.0
    i6 = horizon * np.mean(
        fourth * squared - 15.0 * a * fourth + 45.0 * a**2 * squared - 15.0 * a**3
    ) / 15.0
    return Functionals(float(i2), float(i4), float(i6), _noisy_q(means, u, a, block, delta, n))


def _noisy_q(means: np.ndarray, u: np.ndarray, a: float, block: int, delta: float, n: int) -> float:
    """Q_T from the block means; spot variances use nonoverlapping block returns."""
    spacing = int(n**c.Q_NOISY_BLOCK_EXPONENT)
    number = max(2, spacing // block - 1)
    count = (len(u) - number * block) // spacing
    if count < 1:
        return 0.0
    starts = np.arange(count + 1) * spacing
    starts = starts[starts + (number - 1) * block < len(u)]
    offsets = starts[:, None] + np.arange(number)[None, :] * block
    spot = (u[offsets] ** 2 - a).mean(axis=1)
    total = np.maximum(spot, 0.0) + a
    # adjacent pre-averaged returns: price correlation 1/4, noise covariance -a/2
    correlation = (np.maximum(spot, 0.0) / 4.0 - a / 2.0) / total
    error = 2.0 * total**2 * (1.0 + 2.0 * correlation**2) / number
    return _vol_of_vol(spot, means[starts], error, spacing * delta)


def noise_free_functionals(y: np.ndarray, delta: float) -> Functionals:
    """Power variations and the block estimator of Q_T for noise-free prices."""
    i2, i4, i6 = power_variation_terms(y, delta)
    return Functionals(float(i2), float(i4), float(i6), noise_free_q(y, delta))
