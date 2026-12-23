"""Cleaning, regular-grid sampling and jump screening of intraday prices (Section 6)."""

from __future__ import annotations

import numpy as np
from numba import njit

from src import config as c

CHI2_MEDIAN = 0.45493642311957174  # median of a chi-square(1) variable


@njit(cache=True)
def _window_outliers(price: np.ndarray, half: int, multiple: float) -> np.ndarray:
    n = price.shape[0]
    flags = np.zeros(n, dtype=np.bool_)
    width = 2 * half
    if n <= width:
        return flags
    neighbours = np.empty(width)
    for i in range(n):
        start = min(max(i - half, 0), n - width - 1)
        position = 0
        for j in range(start, start + width + 1):
            if j != i:
                neighbours[position] = price[j]
                position += 1
        ordered = np.sort(neighbours)
        median = 0.5 * (ordered[half - 1] + ordered[half])
        spread = 0.0
        for value in ordered:
            spread += abs(value - median)
        spread /= width
        flags[i] = spread > 0 and abs(price[i] - median) > multiple * spread
    return flags


def outlier_flags(
    price: np.ndarray, half: int = c.OUTLIER_WINDOW // 2,
    multiple: float = c.OUTLIER_MAD_MULTIPLE,
) -> np.ndarray:
    """Rule Q4 of Barndorff-Nielsen et al. (2009).

    Flags prices further than ``multiple`` mean absolute deviations from the
    median of the ``2*half`` neighbouring prices (the price itself excluded).
    """
    return _window_outliers(np.ascontiguousarray(price, dtype=np.float64), half, multiple)


def session_length(day: int) -> int:
    """Seconds in the regular session of ``day`` (yyyymmdd)."""
    return c.HALF_DAY_SECONDS if day in c.EARLY_CLOSE_DAYS else c.SECONDS_PER_DAY


def day_grid(
    second: np.ndarray, close: np.ndarray, first_open: float, length: int
) -> np.ndarray:
    """Previous-tick log prices at seconds 0..``length`` after the open.

    ``second`` and ``close`` describe the one-second trade bars of one day; a bar
    starting at second t is known from second t+1 on.
    """
    if len(second) == 0 or length < 1:
        raise ValueError("empty session")
    inside = second < length
    second = np.asarray(second[inside], dtype=np.int64)
    close = np.asarray(close[inside], dtype=float)
    keep = ~outlier_flags(close)
    second, close = second[keep], close[keep]
    last = np.searchsorted(second, np.arange(length + 1), side="left") - 1
    prices = np.where(last >= 0, close[np.maximum(last, 0)], first_open)
    return np.log(prices)


def _weight_vectors(window: int) -> tuple[np.ndarray, np.ndarray]:
    """g(j/h), j=1..h-1 and its increments for g(x) = min(x, 1-x)."""
    x = np.arange(window + 1) / window
    g = np.minimum(x, 1.0 - x)
    return g[1:-1], np.diff(g)


def _preaveraged_fourth_power(returns: np.ndarray, window: int) -> np.ndarray:
    """Terms Z^4 - 3 Z^2 Yhat + 0.75 Yhat^2 of the Ait-Sahalia-Jacod-Li (2012) power variation."""
    g, dg = _weight_vectors(window)
    z = np.correlate(returns, g, mode="valid")[: len(returns) - window + 1]
    y_hat = np.correlate(returns**2, dg**2, mode="valid")[: len(z)]
    return z**4 - 3.0 * z**2 * y_hat + 0.75 * y_hat**2


def _cross_weights(first: int, second: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum of weight products of two pre-averaged returns for every offset between them."""
    g_first, dg_first = _weight_vectors(first)
    g_second, dg_second = _weight_vectors(second)
    g_first, g_second = np.append(g_first, 0.0), np.append(g_second, 0.0)
    return (
        np.correlate(g_first, g_second, mode="full"),
        np.correlate(dg_first, dg_second, mode="full"),
    )


def _window_constants(window: int) -> tuple[float, float]:
    g, dg = _weight_vectors(window)
    return float(g @ g), float(dg @ dg)


def _truncated_mean(squares: np.ndarray, truncation: float) -> float:
    """Mean of squared Gaussian-like values after removing those above the truncation level."""
    level = truncation**2 * np.median(squares) / CHI2_MEDIAN
    kept = squares[squares <= level]
    return float(kept.mean()) if len(kept) else 0.0


def jump_statistic(
    returns: np.ndarray,
    theta: float = c.JUMP_PREAVERAGING_THETA,
    ratio: int = c.JUMP_SCALE_RATIO,
    blocks: int = c.JUMP_VARIANCE_BLOCKS,
    truncation: float = c.JUMP_TRUNCATION,
) -> float:
    """Studentized Ait-Sahalia-Jacod-Li (2012) statistic of one day.

    Compares the normalized pre-averaged fourth-power variations of windows h
    and ``ratio``*h; it is asymptotically N(0,1) without jumps and diverges to
    minus infinity with jumps. The variance is the exact Gaussian one under
    volatility constant within each of ``blocks`` intraday blocks and i.i.d. noise.
    """
    returns = np.asarray(returns, dtype=float)
    n = len(returns)
    short = max(2, int(theta * np.sqrt(n)))
    long = ratio * short
    if n < 4 * long:
        raise ValueError("series too short for the jump test")
    noise = max(-float(returns[:-1] @ returns[1:]) / (n - 1), 0.0)
    windows = (short, long)
    constants = [_window_constants(window) for window in windows]
    signal_factor = [g - d / 2.0 for g, d in constants]
    terms = [_preaveraged_fourth_power(returns, window) for window in windows]
    normalized = [term.sum() / factor**2 for term, factor in zip(terms, signal_factor)]
    # common normalization by the number of terms of each window length
    normalized = [value / len(term) for value, term in zip(normalized, terms)]
    difference = normalized[1] - normalized[0]

    # jump-robust local variance of returns from truncated squared pre-averaged returns
    preaveraged = np.correlate(returns, _weight_vectors(short)[0], mode="valid")
    edges = np.linspace(0, len(terms[0]), blocks + 1).astype(int)
    sizes = np.diff(edges)
    total = np.array([
        _truncated_mean(preaveraged[a:b] ** 2, truncation) for a, b in zip(edges[:-1], edges[1:])
    ])
    local = np.maximum(total - constants[0][1] * noise, 0.0) / constants[0][0]
    if not np.any(local > 0):
        return 0.0
    variance = 0.0
    pairs = ((0, 0, 1.0), (1, 1, 1.0), (0, 1, -2.0))
    for first, second, sign in pairs:
        price_weights, noise_weights = _cross_weights(windows[first], windows[second])
        signal = [signal_factor[i] * local for i in (first, second)]
        covariance = local[:, None] * price_weights[None, :] + noise * noise_weights[None, :]
        # Cov of Z^4 - 6 a Z^2 for jointly Gaussian pre-averaged returns (Hermite expansion)
        squared = covariance**2
        cross = 24.0 * (squared**2).sum(axis=1) + 72.0 * signal[0] * signal[1] * squared.sum(axis=1)
        norm = signal_factor[first] ** 2 * signal_factor[second] ** 2
        variance += sign * float(sizes @ cross) / norm / (len(terms[first]) * len(terms[second]))
    if variance <= 0:
        return 0.0
    return float(difference / np.sqrt(variance))


def universal_threshold(number_of_tests: int) -> float:
    """sqrt(2 log N) threshold of Bajgrowicz, Scaillet and Treccani (2016)."""
    return float(np.sqrt(2.0 * np.log(max(number_of_tests, 2))))
