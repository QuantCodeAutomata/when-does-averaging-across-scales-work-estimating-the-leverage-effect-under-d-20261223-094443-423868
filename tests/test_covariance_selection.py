"""Refined covariance approximation and tuning selection (paper Sections 4.1 and 4.2)."""

import numpy as np
import pytest

from src import selection
from src.covariance import (
    coefficient_matrices,
    jk_matrix,
    noise_free_matrices,
    noise_free_variance,
    refined_covariance,
    sale_component,
)
from src.estimators import sale
from src.functionals import Functionals
from src.heston import expected_functionals
from src.noise import unit_noise


def expected(days):
    values = expected_functionals(days)
    return Functionals(values["i2"], values["i4"], values["i6"], values["q_total"])


@pytest.mark.parametrize("noise", ["normal", "ar1"])
def test_gamma_matches_monte_carlo_variance_under_constant_volatility(noise):
    n, sigma, noise_std = 1500, 0.2, 1e-3
    delta = (1 / 252) / n
    kappa = np.array([1.0]) if noise == "normal" else 0.7 ** np.arange(30)
    component = sale_component(n, delta, 6, 10, 1, 2, "trapezoid")
    coefficients = coefficient_matrices([component], delta, kappa)
    # constant volatility: no spot variance movement, so the Q term is absent
    horizon = n * delta
    model = refined_covariance(
        coefficients, np.zeros((1, 1)), horizon, sigma**2 * horizon, sigma**4 * horizon,
        sigma**6 * horizon, 0.0, noise_std**2,
    )[0, 0]
    rng = np.random.default_rng(5)
    values = []
    for _ in range(3000):
        x = np.concatenate([[0.0], np.cumsum(rng.standard_normal(n))]) * sigma * np.sqrt(delta)
        y = x + noise_std * unit_noise(noise, n + 1, rng)
        values.append(sale(y, delta, 6, 10, 1, 2, "trapezoid"))
    assert np.var(values) == pytest.approx(model, rel=0.1)


def test_jk_matrix_of_uniform_kernel_has_the_closed_form():
    horizons = np.array([1.0, 2.0])
    matrix = jk_matrix(horizons, "affine", 0.0)
    # F(u) = 1 - u: 2 int_0^h (1 - t/h)(1 - t/h') dt = h - h^2/(3 h') for h <= h'
    assert matrix[0, 0] == pytest.approx(2 / 3, rel=1e-4)
    assert matrix[0, 1] == pytest.approx(1 - 1 / 6, rel=1e-4)
    assert matrix == pytest.approx(matrix.T)


def test_noise_free_variance_of_le_is_the_paper_value():
    i6, q_total, horizon, n = 2e-6, 3e-5, 1 / 252, 23400
    value = noise_free_variance(np.array([1.0]), np.array([1]), n, horizon, i6, q_total)
    assert value == pytest.approx((4 * i6 + 2 / 3 * horizon * q_total) / np.sqrt(n))
    p_matrix, v_matrix = noise_free_matrices(np.arange(1, 8), 1.0, 0.4)
    assert p_matrix == pytest.approx(p_matrix.T)
    assert np.linalg.eigvalsh(v_matrix).min() > -1e-10


def test_simplex_qp_solves_a_known_problem():
    weights = selection.simplex_qp(np.diag([1.0, 2.0, 4.0]))
    assert weights == pytest.approx(np.array([4, 2, 1]) / 7, abs=1e-8)
    correlated = selection.simplex_qp(np.array([[1.0, 1.5], [1.5, 4.0]]))
    assert correlated == pytest.approx([1.0, 0.0], abs=1e-8)


def test_noise_free_design_beats_all_observation_le():
    functionals, horizon, n = expected(1), 1 / 252, 23400
    design = selection.noise_free_design(n, horizon, functionals)
    le = noise_free_variance(np.array([1.0]), np.array([1]), n, horizon, functionals.i6,
                             functionals.q_total)
    assert design.weights.sum() == pytest.approx(1.0)
    assert np.all(design.weights >= 0)
    assert -1 <= design.theta <= 1
    assert design.variance < le
    assert len(design.scales) == int(np.sqrt(n) / 2)


def test_noisy_design_follows_the_selection_rules():
    n, horizon = 23400, 1 / 252
    model = selection.NoisyCovariance(n, horizon / n, 3, np.array([1.0, 0.3, 0.1]))
    design = selection.noisy_design(model, expected(1), 1e-7, horizon)
    index = design.scales // 3
    assert design.weights.sum() == pytest.approx(1.0)
    assert design.endpoint >= 12
    assert index.min() >= -(-design.endpoint // 9)
    assert index.max() <= design.endpoint
    assert np.all(design.extensions == 3 * np.maximum(1, index // 9))
    assert np.all(design.windows == np.floor(np.sqrt(n / design.scales)))


def test_optimal_scales_grow_with_the_noise_level():
    n, horizon = 23400, 1 / 252
    model = selection.NoisyCovariance(n, horizon / n, 1, np.array([1.0]))
    low = model.best_index(expected(1), 1e-8, horizon)
    high = model.best_index(expected(1), 1e-6, horizon)
    assert high > low
    pale = selection.PaleSelector(n, horizon / n, np.array([1.0]))
    assert pale.design(expected(1), 1e-6, horizon).block > pale.design(expected(1), 1e-8, horizon).block
