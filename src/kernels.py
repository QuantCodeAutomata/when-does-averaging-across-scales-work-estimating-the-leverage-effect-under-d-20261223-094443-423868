"""Window kernels of the spot variance estimates (paper Section 2.2)."""

from __future__ import annotations

import numpy as np

from src import config as c

TRAPEZOID_NAME = "trapezoid"
AFFINE_NAME = "affine"


def kernel_cdf(u: np.ndarray, kind: str, theta: float = 0.0) -> np.ndarray:
    """Antiderivative ``int_0^u K(t) dt`` for ``u`` in [0, 1].

    ``kind`` is ``"affine"`` for K(u) = 1 + theta*(1 - 2u) (theta = 0 is the
    uniform kernel) or ``"trapezoid"`` for the symmetric trapezoidal kernel of
    Proposition 4.3, K(u) = (16/15) min{16u, 1, 16(1-u)}.
    """
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    if kind == AFFINE_NAME:
        return u + theta * (u - u**2)
    if kind != TRAPEZOID_NAME:
        raise ValueError(f"unknown kernel: {kind}")
    edge = c.TRAPEZOID_EDGE
    height = 1.0 / (1.0 - edge)
    rising = height * u**2 / (2.0 * edge)
    flat = height * (u - edge / 2.0)
    falling = 1.0 - height * (1.0 - u) ** 2 / (2.0 * edge)
    return np.where(u <= edge, rising, np.where(u >= 1.0 - edge, falling, flat))


def window_weights(k: int, kind: str, theta: float = 0.0) -> np.ndarray:
    """Weights K_{l,k} = k * int_{(l-1)/k}^{l/k} K(u) du for l = 1..k; they sum to k."""
    if k < 1:
        raise ValueError("window size k must be at least 1")
    edges = np.arange(k + 1) / k
    return k * np.diff(kernel_cdf(edges, kind, theta))


def linear_segments(weights: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    """Split window weights into runs that are linear in l.

    Returns rows (first l, last l, alpha, beta) with K_{l,k} = alpha + beta*l,
    which lets window sums be evaluated from two cumulative sums.
    """
    weights = np.asarray(weights, dtype=float)
    k = len(weights)
    rows = []
    start = 0
    while start < k:
        if start == k - 1:
            rows.append((start + 1, start + 1, weights[start], 0.0))
            break
        slope = weights[start + 1] - weights[start]
        stop = start + 1
        while stop + 1 < k and abs(weights[stop + 1] - weights[stop] - slope) < tolerance:
            stop += 1
        rows.append((start + 1, stop + 1, weights[start] - slope * (start + 1), slope))
        start = stop + 1
    return np.array(rows, dtype=float)


def tail_integral(u: np.ndarray, kind: str, theta: float = 0.0) -> np.ndarray:
    """F_K(u) = int_u^1 K(v) dv, zero for u > 1."""
    return 1.0 - kernel_cdf(u, kind, theta)
