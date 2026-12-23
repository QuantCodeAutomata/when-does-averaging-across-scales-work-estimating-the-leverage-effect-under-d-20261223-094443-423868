"""Microstructure noise specifications of paper Section 5.1.

All processes are centred with unit marginal variance; multiply by the noise
standard deviation to obtain the observed noise.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from src import config as c

SPECIFICATIONS = (
    "normal", "uniform", "skew_normal", "ma2_positive", "ma2_negative", "ar1",
)
INDEPENDENT = ("normal", "uniform", "skew_normal")


def _ma2_coefficients(name: str) -> np.ndarray:
    theta = c.NOISE_MA2_POSITIVE if name == "ma2_positive" else c.NOISE_MA2_NEGATIVE
    return np.array([1.0, *theta])


def unit_noise(name: str, size: int, rng: np.random.Generator) -> np.ndarray:
    """``size`` draws of the unit-variance noise process ``name``."""
    if name == "normal":
        return rng.standard_normal(size)
    if name == "uniform":
        return rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size)
    if name == "skew_normal":
        delta = c.NOISE_SKEW_SHAPE / np.sqrt(1.0 + c.NOISE_SKEW_SHAPE**2)
        raw = delta * np.abs(rng.standard_normal(size)) + np.sqrt(1.0 - delta**2) * rng.standard_normal(size)
        mean = delta * np.sqrt(2.0 / np.pi)
        return (raw - mean) / np.sqrt(1.0 - mean**2)
    if name in ("ma2_positive", "ma2_negative"):
        theta = _ma2_coefficients(name)
        shocks = rng.standard_normal(size + 2)
        return np.convolve(shocks, theta, mode="valid") / np.linalg.norm(theta)
    if name == "ar1":
        a = c.NOISE_AR1
        shocks = rng.standard_normal(size) * np.sqrt(1.0 - a**2)
        shocks[0] /= np.sqrt(1.0 - a**2)
        return lfilter([1.0], [1.0, -a], shocks)
    raise ValueError(f"unknown noise specification: {name}")


def autocorrelation(name: str) -> np.ndarray:
    """True autocorrelations at lags 0, 1, ...; lag 0 is 1."""
    if name in INDEPENDENT:
        return np.array([1.0])
    if name in ("ma2_positive", "ma2_negative"):
        theta = _ma2_coefficients(name)
        return np.array([theta[: 3 - h] @ theta[h:] for h in range(3)]) / (theta @ theta)
    if name == "ar1":
        lags = int(np.ceil(np.log(c.NOISE_ACF_TRUNCATION) / np.log(abs(c.NOISE_AR1))))
        return c.NOISE_AR1 ** np.arange(lags)
    raise ValueError(f"unknown noise specification: {name}")


def long_run_variance(acf: np.ndarray) -> float:
    """Phi_1 = sum over all integer lags of the autocorrelation."""
    return float(acf[0] + 2.0 * np.sum(acf[1:]))
