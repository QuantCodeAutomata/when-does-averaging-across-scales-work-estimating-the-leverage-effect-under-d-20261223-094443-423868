"""Refined covariance Gamma_n^ref of SALE estimators (paper Eq. (4.1)) and the noise-free limit.

The paper writes
Gamma^ref = (I6/T) B0 + Q J^K + (vs^2 I4/T) B1 + (vs^4 I2/T) B2 + vs^6 B3,
with coefficient matrices given in its Supplementary Material. Here B0..B3 are
computed as the exact covariance of the estimators under constant volatility and
stationary Gaussian noise: each estimator is a cubic form in the observations, so
Isserlis' theorem expands the sixth moments into products of return covariances,
using the actual return intervals, windows and summation ranges.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from src import config as c
from src.estimators import central_range
from src.kernels import tail_integral, window_weights


@dataclass(frozen=True)
class Component:
    """One estimator of the covariance matrix.

    ``a`` and ``b`` are the two return intervals (start, end) relative to the
    index, ``weights`` the window weights K_{l,k}, ``low``/``high`` the central
    index range and ``factor`` the constant multiplying the sum.
    """

    scale: int
    window: int
    extension: int
    shift: int
    weights: np.ndarray
    low: int
    high: int
    factor: float
    horizon: float


def sale_component(
    n: int, delta: float, scale: int, window: int, extension: int, shift: int,
    kernel: str, theta: float = 0.0,
) -> Component:
    """Description of S_{H,k}^{r,s,K} on a grid of ``n`` returns with spacing ``delta``."""
    low, high = central_range(n, scale, window, extension, shift)
    return Component(
        scale=scale, window=window, extension=extension, shift=shift,
        weights=window_weights(window, kernel, theta), low=low, high=high,
        factor=1.0 / (scale * window * scale * delta), horizon=window * scale * delta,
    )


@njit(cache=True)
def _lag_value(kappa: np.ndarray, lag: int) -> float:
    lag = abs(lag)
    return kappa[lag] if lag < kappa.shape[0] else 0.0


@njit(cache=True)
def _interval_covariances(
    x1: int, x2: int, y1: int, y2: int, width: int, kappa: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Cov of the returns over [x1, x2] and [d+y1, d+y2] for d in [-width, width].

    Price part in units of sigma^2*delta (overlap length), noise part in units of
    the noise variance.
    """
    price = np.zeros(2 * width + 1)
    noise = np.zeros(2 * width + 1)
    for index in range(2 * width + 1):
        d = index - width
        overlap = min(x2, d + y2) - max(x1, d + y1)
        if overlap > 0:
            price[index] = overlap
        noise[index] = (
            _lag_value(kappa, d + y2 - x2) - _lag_value(kappa, d + y1 - x2)
            - _lag_value(kappa, d + y2 - x1) + _lag_value(kappa, d + y1 - x1)
        )
    return price, noise


@njit(cache=True)
def _count(low_p: int, high_p: int, low_q: int, high_q: int, d: int) -> int:
    """Number of i in [low_p, high_p] with i + d in [low_q, high_q]."""
    return max(0, min(high_p, high_q - d) - max(low_p, low_q - d) + 1)


@njit(cache=True)
def _pair_terms(
    paa, naa, pab, nab, pba, nba, pbb, nbb, width,
    h_p, s_p, weights_p, low_p, high_p,
    h_q, s_q, weights_q, low_q, high_q,
):
    """Sum of the Isserlis pairings, split by the number of noise factors (0..3).

    Writing S = sum_i a_i sum_delta w(delta) a_j b_j with j = i + delta, only
    pairings with every Gaussian covariance crossing the two estimators survive:
    the others contain E[a_j b_j] (constant, while the weights w sum to zero) or
    covariances between disjoint returns.
    """
    totals = np.zeros(4)
    k_p = weights_p.shape[0]
    k_q = weights_q.shape[0]
    bound = 2 * width
    # pairings a_i~a'_i', (a_j, b_j)~(a'_j', b'_j'), with d = i' - i and e = j' - j = d + tau;
    # the window weights are first accumulated by the offset tau = delta_q - delta_p
    offsets = np.zeros(2 * bound + 1)
    for l_p in range(1, k_p + 1):
        for sign_p in (1, -1):
            delta_p = sign_p * (s_p + l_p) * h_p
            for sign_q in (1, -1):
                for l_q in range(1, k_q + 1):
                    tau = sign_q * (s_q + l_q) * h_q - delta_p
                    if -bound <= tau <= bound:
                        offsets[tau + bound] += sign_p * sign_q * weights_p[l_p - 1] * weights_q[l_q - 1]
    active = np.nonzero((paa != 0.0) | (naa != 0.0))[0]
    counts = np.array([_count(low_p, high_p, low_q, high_q, index - width) for index in active])
    for index in range(2 * bound + 1):
        weight = offsets[index]
        if weight == 0.0:
            continue
        tau = index - bound
        for position in range(active.shape[0]):
            x = active[position] + tau
            if x < 0 or x > 2 * width:
                continue
            price_d = paa[active[position]]
            noise_d = naa[active[position]]
            l0 = paa[x] * pbb[x] + pab[x] * pba[x]
            l1 = paa[x] * nbb[x] + naa[x] * pbb[x] + pab[x] * nba[x] + nab[x] * pba[x]
            l2 = naa[x] * nbb[x] + nab[x] * nba[x]
            count = weight * counts[position]
            totals[0] += count * price_d * l0
            totals[1] += count * (price_d * l1 + noise_d * l0)
            totals[2] += count * (price_d * l2 + noise_d * l1)
            totals[3] += count * noise_d * l2
    # pairings linking a_i with the second pair of the other estimator
    for l_p in range(1, k_p + 1):
        for sign_p in (1, -1):
            delta_p = sign_p * (s_p + l_p) * h_p
            if abs(delta_p) > bound:
                continue
            for l_q in range(1, k_q + 1):
                for sign_q in (1, -1):
                    delta_q = sign_q * (s_q + l_q) * h_q
                    if abs(delta_q) > bound:
                        continue
                    weight = sign_p * sign_q * weights_p[l_p - 1] * weights_q[l_q - 1]
                    start = max(delta_p - width, -delta_q - width)
                    stop = min(delta_p + width, -delta_q + width)
                    for d in range(start, stop + 1):
                        third = d + delta_q - delta_p
                        if third < -width or third > width:
                            continue
                        count = weight * _count(low_p, high_p, low_q, high_q, d)
                        if count == 0.0:
                            continue
                        u = d + delta_q + width
                        v = d - delta_p + width
                        z = third + width
                        # T3..T6: (cov of a_i with j'), (cov of j with i'), (cov of j with j')
                        for case in range(4):
                            if case == 0:
                                p1, n1, p2, n2, p3, n3 = paa[u], naa[u], paa[v], naa[v], pbb[z], nbb[z]
                            elif case == 1:
                                p1, n1, p2, n2, p3, n3 = paa[u], naa[u], pba[v], nba[v], pab[z], nab[z]
                            elif case == 2:
                                p1, n1, p2, n2, p3, n3 = pab[u], nab[u], paa[v], naa[v], pba[z], nba[z]
                            else:
                                p1, n1, p2, n2, p3, n3 = pab[u], nab[u], pba[v], nba[v], paa[z], naa[z]
                            totals[0] += count * p1 * p2 * p3
                            totals[1] += count * (n1 * p2 * p3 + p1 * n2 * p3 + p1 * p2 * n3)
                            totals[2] += count * (n1 * n2 * p3 + n1 * p2 * n3 + p1 * n2 * n3)
                            totals[3] += count * n1 * n2 * n3
    return totals


@njit(cache=True)
def _sale_pair(
    h_p, r_p, s_p, weights_p, low_p, high_p,
    h_q, r_q, s_q, weights_q, low_q, high_q, kappa,
):
    width = max(h_p, h_q) + r_p + r_q + kappa.shape[0] + 1
    paa, naa = _interval_covariances(0, h_p, 0, h_q, width, kappa)
    pab, nab = _interval_covariances(0, h_p, -r_q, h_q + r_q, width, kappa)
    pba, nba = _interval_covariances(-r_p, h_p + r_p, 0, h_q, width, kappa)
    pbb, nbb = _interval_covariances(-r_p, h_p + r_p, -r_q, h_q + r_q, width, kappa)
    return _pair_terms(
        paa, naa, pab, nab, pba, nba, pbb, nbb, width,
        h_p, s_p, weights_p, low_p, high_p, h_q, s_q, weights_q, low_q, high_q,
    )


def coefficient_matrices(
    components: list[Component], delta: float, kappa: np.ndarray
) -> np.ndarray:
    """B0, B1, B2, B3 of Eq. (4.1), shape (4, P, P).

    ``kappa`` holds the noise autocorrelations at lags 0, 1, ..., q.
    """
    size = len(components)
    kappa = np.ascontiguousarray(kappa, dtype=np.float64)
    result = np.zeros((4, size, size))
    for p, first in enumerate(components):
        for q in range(p, size):
            second = components[q]
            totals = _sale_pair(
                first.scale, first.extension, first.shift, first.weights, first.low, first.high,
                second.scale, second.extension, second.shift, second.weights,
                second.low, second.high, kappa,
            )
            result[:, p, q] = result[:, q, p] = totals * first.factor * second.factor
    for noise_order in range(4):
        result[noise_order] *= delta ** (3 - noise_order)
    return result


def block_return_covariances(block: int, width: int, kappa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Price (units sigma^2*delta) and noise (units noise variance) covariances
    of consecutive block-average returns at lags -width..width."""
    lags = np.arange(-width - 1, width + 2)
    offsets = np.arange(-(block - 1), block)
    triangle = (block - np.abs(offsets)) / block**2
    full = np.concatenate([np.asarray(kappa, dtype=float), np.zeros(1)])
    index = np.minimum(np.abs(lags[:, None] * block + offsets[None, :]), len(full) - 1)
    mean_cov = full[index] @ triangle
    noise = 2.0 * mean_cov[1:-1] - mean_cov[2:] - mean_cov[:-2]
    price = np.zeros(2 * width + 1)
    price[width] = (2.0 * block**2 + 1.0) / (3.0 * block)
    if width >= 1:
        price[width - 1] = price[width + 1] = (block**2 - 1.0) / (6.0 * block)
    return price, noise


def pale_coefficients(
    n: int, delta: float, block: int, window: int, shift: int, kappa: np.ndarray
) -> tuple[np.ndarray, float]:
    """B0..B3 (length 4) and window length k*A*delta of the PALE variance.

    Uses the same Gaussian expansion as SALE, applied to block-average returns,
    and includes the squared factor 3A^2/(2A^2+1).
    """
    count = (n + 1) // block
    low, high = central_range(count - 1, 1, window, 0, shift)
    if high < low:
        raise ValueError("no central block returns")
    width = 2 + int(np.ceil(len(kappa) / block)) + 1
    price, noise = block_return_covariances(block, width, kappa)
    weights = window_weights(window, "affine", 0.0)
    totals = _pair_terms(
        price, noise, price, noise, price, noise, price, noise, width,
        1, shift, weights, low, high, 1, shift, weights, low, high,
    )
    correction = 3.0 * block**2 / (2.0 * block**2 + 1.0)
    factor = correction / (window * block * delta)
    orders = delta ** (3 - np.arange(4))
    return totals * orders * factor**2, window * block * delta


def jk_matrix(horizons: np.ndarray, kernel: str, theta: float = 0.0) -> np.ndarray:
    """(J^K)_{pq} = 2 int_0^{min(h_p,h_q)} F_K(t/h_p) F_K(t/h_q) dt (Section 4.1)."""
    horizons = np.asarray(horizons, dtype=float)
    ratios, table = _jk_table(kernel, theta)
    smaller = np.minimum.outer(horizons, horizons)
    larger = np.maximum.outer(horizons, horizons)
    return 2.0 * smaller * np.interp(smaller / larger, ratios, table)


@lru_cache(maxsize=32)
def _jk_table(kernel: str, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """int_0^1 F_K(u) F_K(u*ratio) du on a grid of ratios."""
    ratios = np.linspace(0.0, 1.0, 1001)
    u = (np.arange(4000) + 0.5) / 4000
    tail = tail_integral(u, kernel, theta)
    table = np.array([np.mean(tail * tail_integral(u * ratio, kernel, theta)) for ratio in ratios])
    return ratios, table


def refined_covariance(
    coefficients: np.ndarray,
    jk: np.ndarray,
    horizon: float,
    i2: float,
    i4: float,
    i6: float,
    q_total: float,
    noise_variance: float,
) -> np.ndarray:
    """Gamma_n^ref of Eq. (4.1) from B0..B3, J^K and the volatility functionals."""
    return (
        i6 / horizon * coefficients[0]
        + q_total * jk
        + noise_variance * i4 / horizon * coefficients[1]
        + noise_variance**2 * i2 / horizon * coefficients[2]
        + noise_variance**3 * coefficients[3]
    )


def noise_free_matrices(scales: np.ndarray, tau: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """P and V matrices of Eq. (3.4) for the affine kernel K(u) = 1 + theta*(1-2u).

    q_H(t) = K(t/(tau sqrt H))/(tau sqrt H); the integrals are evaluated in
    closed form for the affine kernel.
    """
    scales = np.asarray(scales, dtype=float)
    small = np.minimum.outer(scales, scales)
    large = np.maximum.outer(scales, scales)
    overlap = large * small**2 - (small**3 - small) / 3.0
    a = tau * np.sqrt(small)
    b = tau * np.sqrt(large)
    ratio = a / b
    # int_0^1 K(u) K(ratio u) du
    kk = (1.0 + theta) ** 2 - theta * (1.0 + theta) * (1.0 + ratio) + 4.0 / 3.0 * theta**2 * ratio
    p_matrix = 4.0 * overlap / (small * large) * kk / b
    # F(u) = (1-u)(1-theta u); V = 2 a int_0^1 F(u) F(ratio u) du
    nodes, node_weights = np.polynomial.legendre.leggauss(8)
    u = 0.5 * (nodes + 1.0)
    w = 0.5 * node_weights
    first = (1.0 - u) * (1.0 - theta * u)
    scaled = ratio[..., None] * u
    second = (1.0 - scaled) * (1.0 - theta * scaled)
    v_matrix = 2.0 * a * np.sum(w * first * second, axis=-1)
    return p_matrix, v_matrix


def noise_free_variance(
    weights: np.ndarray, scales: np.ndarray, n: int, horizon: float, i6: float, q_total: float,
    beta_tau: float = c.PERF_WINDOW_CONSTANT, theta: float = 0.0,
) -> float:
    """Sigma^c(pi, K)/sqrt(n) of Theorem 3.1 with beta = 1 and tau = ``beta_tau``."""
    p_matrix, v_matrix = noise_free_matrices(scales, beta_tau, theta)
    weights = np.asarray(weights, dtype=float)
    sigma = i6 * weights @ p_matrix @ weights + horizon * q_total * weights @ v_matrix @ weights
    return float(sigma / np.sqrt(n))
