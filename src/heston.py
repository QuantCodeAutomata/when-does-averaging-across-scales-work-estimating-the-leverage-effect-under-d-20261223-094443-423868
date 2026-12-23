"""Heston paths on a regular grid (paper Section 5.1) with the pathwise volatility functionals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from src import config as c


@dataclass(frozen=True)
class HestonPath:
    """Latent log-price ``x`` (length n+1) and the realised functionals of one path."""

    x: np.ndarray
    delta: float
    horizon: float
    i2: float
    i4: float
    i6: float
    q_total: float
    leverage: float


@njit(cache=True)
def _qe_path(
    normals_v: np.ndarray, normals_x: np.ndarray, uniforms: np.ndarray, delta: float,
    mu: float, kappa: float, theta: float, gamma: float, rho: float, x0: float, v0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Andersen (2008) quadratic-exponential scheme with central discretisation."""
    n = normals_v.shape[0]
    x = np.empty(n + 1)
    v = np.empty(n + 1)
    x[0], v[0] = x0, v0
    decay = np.exp(-kappa * delta)
    k0 = -rho * kappa * theta / gamma * delta
    k1 = 0.5 * delta * (kappa * rho / gamma - 0.5) - rho / gamma
    k2 = 0.5 * delta * (kappa * rho / gamma - 0.5) + rho / gamma
    k3 = 0.5 * delta * (1.0 - rho**2)
    for i in range(n):
        current = v[i]
        mean = theta + (current - theta) * decay
        variance = (
            current * gamma**2 * decay / kappa * (1.0 - decay)
            + theta * gamma**2 / (2.0 * kappa) * (1.0 - decay) ** 2
        )
        psi = variance / mean**2
        if psi <= 1.5:
            inverse = 2.0 / psi
            b2 = inverse - 1.0 + np.sqrt(inverse * (inverse - 1.0))
            following = mean / (1.0 + b2) * (np.sqrt(b2) + normals_v[i]) ** 2
        else:
            p = (psi - 1.0) / (psi + 1.0)
            beta = (1.0 - p) / mean
            u = uniforms[i]
            following = 0.0 if u <= p else np.log((1.0 - p) / (1.0 - u)) / beta
        v[i + 1] = following
        x[i + 1] = (
            x[i] + mu * delta + k0 + k1 * current + k2 * following
            + np.sqrt(k3 * (current + following)) * normals_x[i]
        )
    return x, v


def simulate_path(days: int, rng: np.random.Generator, rho: float = c.HESTON_RHO) -> HestonPath:
    """One Heston path over ``days`` trading days with one-second sampling and correlation ``rho``."""
    if days < 1:
        raise ValueError("days must be a positive integer")
    n = c.SECONDS_PER_DAY * days
    horizon = days / c.TRADING_DAYS_PER_YEAR
    delta = horizon / n
    x, v = _qe_path(
        rng.standard_normal(n), rng.standard_normal(n), rng.random(n), delta,
        c.HESTON_MU, c.HESTON_KAPPA, c.HESTON_THETA, c.HESTON_GAMMA, rho,
        c.HESTON_X0, c.HESTON_V0,
    )
    left, right = v[:-1], v[1:]
    i2 = 0.5 * delta * float(np.sum(left + right))
    i4 = 0.5 * delta * float(np.sum(left**2 + right**2))
    i6 = 0.5 * delta * float(np.sum(left**3 + right**3))
    return HestonPath(
        x=x, delta=delta, horizon=horizon, i2=i2, i4=i4, i6=i6,
        q_total=c.HESTON_GAMMA**2 * (1.0 + rho**2) * i4,
        leverage=c.HESTON_GAMMA * rho * i2,
    )


def expected_functionals(days: int, points: int = 2001) -> dict[str, float]:
    """E[I_{2,T}], E[I_{4,T}], E[I_{6,T}] and E[Q_T] from the CIR raw moments.

    V_t = s_t * chi'^2_d(lambda_t), so the moments follow from the cumulants of
    the noncentral chi-square distribution; the time integral uses Simpson's rule.
    """
    horizon = days / c.TRADING_DAYS_PER_YEAR
    times = np.linspace(0.0, horizon, points)
    decay = np.exp(-c.HESTON_KAPPA * times)
    scale = c.HESTON_GAMMA**2 * (1.0 - decay) / (4.0 * c.HESTON_KAPPA)
    degrees = 4.0 * c.HESTON_KAPPA * c.HESTON_THETA / c.HESTON_GAMMA**2
    shift = c.HESTON_V0 * decay  # equals scale * noncentrality
    k1 = degrees * scale + shift
    k2 = 2.0 * degrees * scale**2 + 4.0 * scale * shift
    k3 = 8.0 * degrees * scale**3 + 24.0 * scale**2 * shift
    moments = {"i2": k1, "i4": k2 + k1**2, "i6": k3 + 3.0 * k2 * k1 + k1**3}
    step = horizon / (points - 1)
    simpson = np.ones(points)
    simpson[1:-1:2], simpson[2:-1:2] = 4.0, 2.0
    result = {name: float(step / 3.0 * np.sum(simpson * value)) for name, value in moments.items()}
    result["q_total"] = c.HESTON_GAMMA**2 * (1.0 + c.HESTON_RHO**2) * result["i4"]
    return result
