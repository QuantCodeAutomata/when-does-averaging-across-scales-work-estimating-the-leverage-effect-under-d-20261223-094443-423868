"""Standardized errors of LE, SALE and MSLE (paper Section 5.2, Tables 1 and 2)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from src import config as c
from src.covariance import (
    Component,
    coefficient_matrices,
    jk_matrix,
    noise_free_variance,
    refined_covariance,
    sale_component,
)
from src.estimators import msle
from src.functionals import (
    Functionals,
    kappa_of,
    noise_autocovariances,
    noise_free_functionals,
    noisy_functional_terms,
)
from src.heston import HestonPath
from src.montecarlo import NOISE_FREE, draw_path
from src.noise import INDEPENDENT, SPECIFICATIONS, autocorrelation

SETTINGS = (NOISE_FREE, *SPECIFICATIONS)


@dataclass(frozen=True)
class Scheme:
    """Scales, windows, extensions and weights of one estimator of Table 1."""

    name: str
    scales: np.ndarray
    windows: np.ndarray
    extensions: np.ndarray
    weights: np.ndarray


def _scheme(name: str, scales: np.ndarray, constant: float, extensions: np.ndarray,
            power: float, n: int) -> Scheme:
    weights = np.asarray(scales, dtype=float) ** power
    return Scheme(
        name, scales, np.floor(constant * np.sqrt(n / scales)).astype(int), extensions,
        weights / weights.sum(),
    )


def schemes(setting: str, n: int = c.SECONDS_PER_DAY * c.CLT_DAYS) -> tuple[Scheme, ...]:
    """Estimators of Table 1 for one observation setting."""
    sale_scale = np.array([c.CLT_SALE_SCALE])
    if setting == NOISE_FREE:
        constant = c.CLT_NOISE_FREE_WINDOW_CONSTANT
        scales = np.array(c.CLT_NOISE_FREE_SCALES)
        return (
            _scheme("LE", np.array([1]), constant, np.array([0]), 0.0, n),
            _scheme("SALE", sale_scale, constant, np.array([0]), 0.0, n),
            _scheme("MSLE", scales, constant, np.zeros_like(scales),
                    c.CLT_NOISE_FREE_WEIGHT_POWER, n),
        )
    constant = c.CLT_NOISY_WINDOW_CONSTANT
    if setting in INDEPENDENT:
        scales = np.array(c.CLT_SCALES_INDEPENDENT)
        extensions, sale_extension = scales // 4, c.CLT_SALE_R_INDEPENDENT
    else:
        scales = np.array(c.CLT_SCALES_DEPENDENT)
        extensions, sale_extension = 3 * (2 * scales // 15), c.CLT_SALE_R_DEPENDENT
    return (
        _scheme("SALE", sale_scale, constant, np.array([sale_extension]), 0.0, n),
        _scheme("MSLE", scales, constant, extensions, 1.0, n),
    )


def estimated_lags(setting: str) -> int:
    """Lags through which the noise autocovariances are estimated."""
    if setting == "ar1":
        return c.CLT_AR1_ACF_LAG
    return c.CLT_INDEPENDENT_ACF_LAG if setting in INDEPENDENT else c.CLT_MA_ACF_LAG


@lru_cache(maxsize=None)
def _components(setting: str, name: str, n: int, delta: float) -> tuple[tuple[Component, ...], np.ndarray]:
    scheme = next(item for item in schemes(setting, n) if item.name == name)
    components = tuple(
        sale_component(n, delta, int(h), int(k), int(r), c.NOISY_WINDOW_SHIFT, "trapezoid")
        for h, k, r in zip(scheme.scales, scheme.windows, scheme.extensions)
    )
    return components, jk_matrix(np.array([item.horizon for item in components]), "trapezoid")


def noisy_variance(
    setting: str, scheme: Scheme, n: int, delta: float, functionals: Functionals,
    noise_variance: float, kappa: np.ndarray,
) -> float:
    """w' Gamma_n^ref w of Eq. (4.1); the diagonal entry for SALE."""
    components, jk = _components(setting, scheme.name, n, delta)
    coefficients = coefficient_matrices(list(components), delta, kappa)
    gamma = refined_covariance(
        coefficients, jk, n * delta, functionals.i2, functionals.i4, functionals.i6,
        functionals.q_total, noise_variance,
    )
    return float(scheme.weights @ gamma @ scheme.weights)


def _noise_free_rows(path: HestonPath) -> list[dict]:
    n = len(path.x) - 1
    estimate = noise_free_functionals(path.x, path.delta).clipped()
    rows = []
    for scheme in schemes(NOISE_FREE, n):
        value = msle(path.x, path.delta, scheme.scales, scheme.windows, scheme.extensions,
                     scheme.weights)
        variances = [
            noise_free_variance(scheme.weights, scheme.scales, n, path.horizon, i6, q,
                                c.CLT_NOISE_FREE_WINDOW_CONSTANT)
            for i6, q in ((path.i6, path.q_total), (estimate.i6, estimate.q_total))
        ]
        rows.append(_row(NOISE_FREE, scheme.name, value - path.leverage, *variances))
    return rows


def _noisy_rows(setting: str, path: HestonPath, y: np.ndarray) -> list[dict]:
    n = len(y) - 1
    variance_true = c.CLT_NOISE_STD**2
    truth = Functionals(path.i2, path.i4, path.i6, path.q_total)
    variance_hat, kappa_hat = kappa_of(noise_autocovariances(y, estimated_lags(setting)))
    estimate = noisy_functional_terms(y, path.delta, variance_hat, kappa_hat).clipped()
    rows = []
    for scheme in schemes(setting, n):
        value = msle(y, path.delta, scheme.scales, scheme.windows, scheme.extensions,
                     scheme.weights, c.NOISY_WINDOW_SHIFT, "trapezoid")
        infeasible = noisy_variance(setting, scheme, n, path.delta, truth, variance_true,
                                    autocorrelation(setting))
        feasible = noisy_variance(setting, scheme, n, path.delta, estimate, variance_hat,
                                  kappa_hat)
        rows.append(_row(setting, scheme.name, value - path.leverage, infeasible, feasible))
    return rows


def _row(setting: str, estimator: str, error: float, infeasible: float, feasible: float) -> dict:
    return {
        "setting": setting, "estimator": estimator, "error": error,
        "variance_infeasible": infeasible, "variance_feasible": feasible,
    }


def clt_path(index: int) -> list[dict]:
    """Errors and variances of every setting and estimator on simulated path ``index``."""
    path, noise = draw_path(c.CLT_DAYS, index)
    rows = _noise_free_rows(path)
    for setting in SPECIFICATIONS:
        rows.extend(_noisy_rows(setting, path, path.x + c.CLT_NOISE_STD * noise[setting]))
    return rows


def standardize(rows: pd.DataFrame) -> pd.DataFrame:
    """Z = error / sqrt(V_n) under the infeasible and feasible variances."""
    frames = []
    for kind in ("infeasible", "feasible"):
        variance = rows[f"variance_{kind}"]
        if not (variance > 0).all():
            raise ValueError(f"non-positive {kind} variance")
        frames.append(pd.DataFrame({
            "setting": rows["setting"], "estimator": rows["estimator"], "variance": kind,
            "z": rows["error"] / np.sqrt(variance),
        }))
    return pd.concat(frames, ignore_index=True)


def summarize_z(z: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard deviation and quartiles of Z (the columns of Table 2)."""
    grouped = z.groupby(["setting", "estimator", "variance"], sort=False)["z"]
    summary = grouped.agg(mean="mean", std="std", count="count")
    for name, level in (("q1", 0.25), ("q2", 0.5), ("q3", 0.75)):
        summary[name] = grouped.quantile(level)
    return summary.reset_index()
