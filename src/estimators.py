"""SALE, MSLE, all-observation LE and pre-averaging PALE (paper Section 2.2 and 4.1).

``y`` is always an array of n+1 observed log-prices on a regular grid with
spacing ``delta`` (in years).
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.kernels import linear_segments, window_weights


def central_range(n: int, scale: int, window: int, extension: int, shift: int) -> tuple[int, int]:
    """First and last index of I(H, k, r, s) (empty when last < first)."""
    low = (window + shift) * scale + extension
    high = n - (window + shift + 1) * scale - extension
    return low, high


@njit(cache=True)
def _sale_sum(y: np.ndarray, h: int, k: int, r: int, s: int, segments: np.ndarray) -> float:
    """Sum over central returns of Delta_H y_i * (right window - left window)."""
    n = y.shape[0] - 1
    # cum0[j] = sum of C over j, j-H, j-2H, ...; cum1 the same weighted by j/H.
    cum0 = np.zeros(n + 1)
    cum1 = np.zeros(n + 1)
    for j in range(n + 1):
        value = 0.0
        if r <= j <= n - h - r:
            value = (y[j + h] - y[j]) * (y[j + h + r] - y[j - r])
        cum0[j] = value
        cum1[j] = value * (j / h)
        if j >= h:
            cum0[j] += cum0[j - h]
            cum1[j] += cum1[j - h]
    low = (k + s) * h + r
    high = n - (k + s + 1) * h - r
    total = 0.0
    for i in range(low, high + 1):
        difference = 0.0
        position = i / h
        for row in range(segments.shape[0]):
            first = int(segments[row, 0])
            last = int(segments[row, 1])
            alpha = segments[row, 2]
            beta = segments[row, 3]
            # right window: j = i + (s + l) H
            top = i + (s + last) * h
            bottom = i + (s + first - 1) * h
            sum0 = cum0[top] - cum0[bottom]
            sum1 = cum1[top] - cum1[bottom]
            difference += alpha * sum0 + beta * (sum1 - (position + s) * sum0)
            # left window: j = i - (s + l) H
            top = i - (s + first) * h
            bottom = i - (s + last + 1) * h
            sum0 = cum0[top]
            sum1 = cum1[top]
            if bottom >= 0:
                sum0 -= cum0[bottom]
                sum1 -= cum1[bottom]
            difference -= alpha * sum0 + beta * ((position - s) * sum0 - sum1)
        total += (y[i + h] - y[i]) * difference
    return total


def sale(
    y: np.ndarray,
    delta: float,
    scale: int,
    window: int,
    extension: int = 0,
    shift: int = 0,
    kernel: str = "affine",
    theta: float = 0.0,
) -> float:
    """Subsampling-and-averaging leverage effect estimator S_{H,k}^{r,s,K}(y).

    Parameters are the scale H, window size k, return extension r, window shift
    s and the kernel (see :func:`src.kernels.window_weights`).
    """
    if scale < 1 or window < 1:
        raise ValueError("scale and window must be at least 1")
    if not 0 <= extension < scale or shift < 0 or (extension > 0 and shift < 1):
        raise ValueError("need 0 <= r < H, s >= 0, and s >= 1 when r > 0")
    low, high = central_range(len(y) - 1, scale, window, extension, shift)
    if high < low:
        raise ValueError(f"no central returns at scale {scale} with window {window}")
    segments = linear_segments(window_weights(window, kernel, theta))
    total = _sale_sum(np.ascontiguousarray(y, dtype=np.float64), scale, window, extension, shift, segments)
    return total / (scale * window * scale * delta)


def msle(
    y: np.ndarray,
    delta: float,
    scales: np.ndarray,
    windows: np.ndarray,
    extensions: np.ndarray,
    weights: np.ndarray,
    shift: int = 0,
    kernel: str = "affine",
    theta: float = 0.0,
) -> float:
    """Multi-scale estimator sum_p w_p S_{H_p,k_p}^{r_p,s,K}(y); zero weights are skipped."""
    weights = np.asarray(weights, dtype=float)
    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError("MSLE weights must sum to one")
    total = 0.0
    for scale, window, extension, weight in zip(scales, windows, extensions, weights):
        if weight != 0.0:
            total += weight * sale(y, delta, int(scale), int(window), int(extension), shift, kernel, theta)
    return total


def block_averages(y: np.ndarray, block: int) -> np.ndarray:
    """Averages of nonoverlapping blocks of ``block`` observed log-prices."""
    if block < 1 or len(y) < block:
        raise ValueError("block length must be between 1 and the number of observations")
    count = len(y) // block
    return np.asarray(y[: count * block], dtype=float).reshape(count, block).mean(axis=1)


def pale_correction(block: int) -> float:
    """Factor 3A^2/(2A^2+1) for the variance of block-average returns (Section 4.1)."""
    return 3.0 * block**2 / (2.0 * block**2 + 1.0)


def pale(y: np.ndarray, delta: float, block: int, window: int, shift: int) -> float:
    """Pre-averaging leverage estimator of Ait-Sahalia et al. (2017).

    All-observation LE applied to block averages of length ``block`` with a
    uniform window of ``window`` block returns shifted by ``shift``.
    """
    averaged = block_averages(y, block)
    return pale_correction(block) * sale(averaged, block * delta, 1, window, 0, shift)
