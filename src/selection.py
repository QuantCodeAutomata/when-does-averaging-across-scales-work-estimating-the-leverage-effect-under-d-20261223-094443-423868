"""Tuning-parameter selection of MSLE and PALE (paper Section 4.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from src import config as c
from src.covariance import (
    coefficient_matrices,
    jk_matrix,
    noise_free_matrices,
    pale_coefficients,
    refined_covariance,
    sale_component,
)
from src.estimators import central_range
from src.functionals import Functionals


@dataclass(frozen=True)
class Design:
    """Scales H_p, windows k_p, extensions r_p and weights of an MSLE estimator."""

    scales: np.ndarray
    windows: np.ndarray
    extensions: np.ndarray
    weights: np.ndarray
    shift: int
    kernel: str
    theta: float
    variance: float  # model variance of the estimator under the tuning inputs
    scale_index: int = 0  # p_* of the noisy selection
    endpoint: int = 0  # R_* of the noisy selection


def windows_for(n: int, scales: np.ndarray, constant: float) -> np.ndarray:
    """k_H = floor(constant * sqrt(n/H))."""
    return np.floor(constant * np.sqrt(n / np.asarray(scales, dtype=float))).astype(int)


def simplex_qp(gamma: np.ndarray) -> np.ndarray:
    """argmin w' Gamma w subject to w >= 0, 1'w = 1.

    With x = s*w, min x'Gamma x + (1'x - 1)^2 over x >= 0 has the same
    normalized solution, which is a non-negative least squares problem.
    """
    size = gamma.shape[0]
    if size == 1:
        return np.ones(1)
    scaled = gamma / np.mean(np.diag(gamma))
    values, vectors = np.linalg.eigh((scaled + scaled.T) / 2.0)
    root = np.sqrt(np.clip(values, 0.0, None))[:, None] * vectors.T
    target = np.zeros(size + 1)
    target[-1] = 1.0
    solution, _ = nnls(np.vstack([root, np.ones((1, size))]), target, maxiter=50 * size)
    weights = solution / solution.sum()
    weights[weights < c.PERF_WEIGHT_PRUNE] = 0.0
    return weights / weights.sum()


def noise_free_profile(largest: int) -> np.ndarray:
    """t_H proportional to H^{-3/2} (M^{-1/2} at H = M) for H = 2..M."""
    scales = np.arange(2, largest + 1, dtype=float)
    profile = scales**-1.5
    profile[-1] = largest**-0.5
    return profile / profile.sum()


def noise_free_design(n: int, horizon: float, functionals: Functionals) -> Design:
    """Sequential selection of the affine kernel and the weight on scales H >= 2."""
    largest = int(c.PERF_NOISE_FREE_M_CONSTANT * np.sqrt(n))
    scales = np.arange(1, largest + 1)
    profile = noise_free_profile(largest)
    raw = np.arange(2, largest + 1, dtype=float) ** -1.5
    raw[-1] = largest**-0.5
    total = raw.sum()
    tau = c.PERF_WINDOW_CONSTANT
    matrices = {theta: noise_free_matrices(scales, tau, theta) for theta in (-1.0, 0.0, 1.0)}

    def covariance(theta: float) -> np.ndarray:
        p_matrix, v_matrix = matrices.get(theta) or noise_free_matrices(scales, tau, theta)
        return functionals.i6 / tau * p_matrix + tau * horizon * functionals.q_total * v_matrix

    def weights_for(lam: float) -> np.ndarray:
        return np.concatenate([[1.0 - lam], lam * profile])

    candidates = []
    for start in (total / (2.0 + total), 0.0):
        weights = weights_for(start)
        low, mid, high = (float(weights @ covariance(t) @ weights) for t in (-1.0, 0.0, 1.0))
        curvature = high + low - 2.0 * mid
        theta = float(np.clip((low - high) / (2.0 * curvature), -1.0, 1.0))
        sigma = covariance(theta)
        a = sigma[0, 0]
        b = float(profile @ sigma[1:, 0])
        cc = float(profile @ sigma[1:, 1:] @ profile)
        lam = float(np.clip((a - b) / (a - 2.0 * b + cc), 0.0, 1.0))
        weights = weights_for(lam)
        candidates.append((float(weights @ sigma @ weights), theta, weights))
    variance, theta, weights = min(candidates, key=lambda item: item[0])
    return Design(
        scales=scales, windows=windows_for(n, scales, tau), extensions=np.zeros(largest, dtype=int),
        weights=weights, shift=0, kernel="affine", theta=theta, variance=variance / np.sqrt(n),
    )


def noisy_scale_parameters(n: int, index: np.ndarray, spacing: int) -> tuple[np.ndarray, ...]:
    """H_p = d*p, k_p = floor(sqrt(n/H_p)), r_p = d*max{1, floor(p/9)}."""
    index = np.asarray(index, dtype=int)
    scales = spacing * index
    windows = windows_for(n, scales, 1.0)
    extensions = spacing * np.maximum(1, index // c.LOWER_FRACTION_DIVISOR)
    return scales, windows, extensions


def admissible_indices(n: int, spacing: int) -> np.ndarray:
    """Indices p >= 3 with k_p >= 1 and at least n/2 central returns."""
    index = np.arange(c.MIN_SCALE_INDEX, n // spacing + 1)
    scales, windows, extensions = noisy_scale_parameters(n, index, spacing)
    low, high = central_range(n, scales, windows, extensions, c.NOISY_WINDOW_SHIFT)
    keep = (windows >= 1) & (high - low + 1 >= c.MIN_CENTRAL_FRACTION * n)
    return index[keep]


class NoisyCovariance:
    """Gamma_n^ref of Eq. (4.1) over scale indices p, with cached coefficients.

    The coefficient matrices depend on n and the noise autocorrelations only,
    so one instance serves every noise level and set of functionals.
    """

    def __init__(self, n: int, delta: float, spacing: int, kappa: np.ndarray) -> None:
        self.n, self.delta, self.spacing = n, delta, spacing
        self.kappa = np.asarray(kappa, dtype=float)
        self.indices = admissible_indices(n, spacing)
        self._diagonal: dict[int, np.ndarray] = {}
        self._blocks: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}

    def components(self, index: np.ndarray) -> list:
        """Covariance descriptions of the SALE estimators at the given indices."""
        scales, windows, extensions = noisy_scale_parameters(self.n, index, self.spacing)
        return [
            sale_component(
                self.n, self.delta, int(h), int(k), int(r), c.NOISY_WINDOW_SHIFT, "trapezoid"
            )
            for h, k, r in zip(scales, windows, extensions)
        ]

    def matrices(self, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(B, J) of the given indices."""
        key = tuple(int(p) for p in index)
        if key not in self._blocks:
            components = self.components(index)
            coefficients = coefficient_matrices(components, self.delta, self.kappa)
            jk = jk_matrix(np.array([item.horizon for item in components]), "trapezoid")
            self._blocks[key] = (coefficients, jk)
        return self._blocks[key]

    def covariance(
        self, index: np.ndarray, functionals: Functionals, noise_variance: float, horizon: float
    ) -> np.ndarray:
        """Gamma_n^ref restricted to ``index``."""
        coefficients, jk = self.matrices(index)
        return refined_covariance(
            coefficients, jk, horizon, functionals.i2, functionals.i4, functionals.i6,
            functionals.q_total, noise_variance,
        )

    def best_index(self, functionals: Functionals, noise_variance: float, horizon: float) -> int:
        """p_*: the admissible index with the smallest (Gamma_n^ref)_pp."""
        best, best_value, rising = 0, np.inf, 0
        for p in self.indices:
            p = int(p)
            if p not in self._diagonal:
                component = self.components([p])[0]
                coefficients = coefficient_matrices([component], self.delta, self.kappa)
                jk = jk_matrix(np.array([component.horizon]), "trapezoid")
                self._diagonal[p] = np.stack([*coefficients[:, 0, 0], jk[0, 0]])
            b0, b1, b2, b3, jk = self._diagonal[p]
            coefficients = np.array([b0, b1, b2, b3])[:, None, None]
            value = float(refined_covariance(
                coefficients, np.array([[jk]]), horizon, functionals.i2, functionals.i4,
                functionals.i6, functionals.q_total, noise_variance,
            )[0, 0])
            if value < best_value:
                best, best_value, rising = p, value, 0
            else:
                rising += 1
                # the diagonal is U-shaped in p; stop well past the minimum
                if rising > max(50, best):
                    break
        if best == 0:
            raise ValueError("no admissible scale index")
        return best


def candidate_grid(indices: np.ndarray, endpoint: int, max_scales: int | None) -> np.ndarray:
    """P(R): admissible p in [ceil(R/9), R], evenly thinned to ``max_scales``."""
    lower = -(-endpoint // c.LOWER_FRACTION_DIVISOR)
    selected = indices[(indices >= lower) & (indices <= endpoint)]
    if max_scales is not None and len(selected) > max_scales:
        positions = np.unique(np.round(np.linspace(0, len(selected) - 1, max_scales)).astype(int))
        selected = selected[positions]
    return selected


def noisy_design(
    model: NoisyCovariance,
    functionals: Functionals,
    noise_variance: float,
    horizon: float,
    max_scales: int | None = None,
) -> Design:
    """p_*, the endpoints R_S and R_B, and the simplex weights of Eq. (4.3)."""
    p_star = model.best_index(functionals, noise_variance, horizon)
    endpoints = {
        max(c.MIN_UPPER_ENDPOINT, 2 * p_star),
        max(c.MIN_UPPER_ENDPOINT, 2 * int(np.floor(p_star**c.UPPER_POWER + 0.5))),
    }
    best = None
    for endpoint in sorted(endpoints):
        index = candidate_grid(model.indices, endpoint, max_scales)
        if len(index) == 0:
            continue
        gamma = model.covariance(index, functionals, noise_variance, horizon)
        weights = simplex_qp(gamma)
        value = float(weights @ gamma @ weights)
        if best is None or value < best[0]:
            best = (value, endpoint, index, weights)
    if best is None:
        raise ValueError("no admissible scales for MSLE")
    value, endpoint, index, weights = best
    scales, windows, extensions = noisy_scale_parameters(model.n, index, model.spacing)
    support = weights > 0
    return Design(
        scales=scales[support], windows=windows[support], extensions=extensions[support],
        weights=weights[support], shift=c.NOISY_WINDOW_SHIFT, kernel="trapezoid", theta=0.0,
        variance=value, scale_index=p_star, endpoint=endpoint,
    )


@dataclass(frozen=True)
class PaleDesign:
    """Block length A, window k (in block returns) and shift s of PALE."""

    block: int
    window: int
    shift: int
    variance: float


class PaleSelector:
    """Block length minimizing the refined PALE variance.

    The paper leaves the block-length rule to its supplement; here A minimizes
    the same Gaussian covariance expansion that Eq. (4.1) applies to SALE.
    """

    def __init__(self, n: int, delta: float, kappa: np.ndarray) -> None:
        self.n, self.delta = n, delta
        self.kappa = np.asarray(kappa, dtype=float)
        # (s - 1) A + 1 > q
        self.dependence = len(self.kappa) - 1
        self._cache: dict[int, tuple[np.ndarray, float, int, int]] = {}

    def _terms(self, block: int) -> tuple[np.ndarray, float, int, int]:
        if block not in self._cache:
            window = int(c.PERF_WINDOW_CONSTANT * np.sqrt(self.n / block))
            shift = 1 if self.dependence == 0 else 2
            coefficients, span = pale_coefficients(
                self.n, self.delta, block, window, shift, self.kappa
            )
            jk = float(jk_matrix(np.array([span]), "affine", 0.0)[0, 0])
            self._cache[block] = (coefficients, jk, window, shift)
        return self._cache[block]

    def variance(
        self, block: int, functionals: Functionals, noise_variance: float, horizon: float
    ) -> float:
        """Refined variance of PALE with block length ``block``."""
        coefficients, jk, _, _ = self._terms(block)
        return float(refined_covariance(
            coefficients[:, None, None], np.array([[jk]]), horizon, functionals.i2,
            functionals.i4, functionals.i6, functionals.q_total, noise_variance,
        )[0, 0])

    def design(
        self, functionals: Functionals, noise_variance: float, horizon: float
    ) -> PaleDesign:
        """Scan block lengths up to n/64 and keep the minimizer."""
        best_block, best_value, rising = 0, np.inf, 0
        for block in range(1, self.n // 64 + 1):
            value = self.variance(block, functionals, noise_variance, horizon)
            if value < best_value:
                best_block, best_value, rising = block, value, 0
            else:
                rising += 1
                if rising > max(50, best_block):
                    break
        _, _, window, shift = self._terms(best_block)
        return PaleDesign(best_block, window, shift, best_value)
