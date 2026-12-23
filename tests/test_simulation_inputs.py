"""Heston paths, noise processes and feasible-inference estimators."""

import numpy as np
import pytest

from src.functionals import (
    Functionals,
    kappa_of,
    noise_autocovariances,
    noise_free_functionals,
    noisy_functional_terms,
)
from src.heston import expected_functionals, simulate_path
from src.noise import SPECIFICATIONS, autocorrelation, long_run_variance, unit_noise


@pytest.mark.parametrize("name", SPECIFICATIONS)
def test_noise_has_unit_variance_and_stated_autocorrelations(name):
    draws = unit_noise(name, 400_000, np.random.default_rng(1))
    assert draws.mean() == pytest.approx(0.0, abs=0.02)
    assert draws.var() == pytest.approx(1.0, abs=0.02)
    acf = autocorrelation(name)
    for lag in range(1, 4):
        sample = np.mean(draws[lag:] * draws[:-lag])
        assert sample == pytest.approx(acf[lag] if lag < len(acf) else 0.0, abs=0.02)


def test_long_run_variance_of_ma2_matches_the_paper():
    assert long_run_variance(autocorrelation("ma2_positive")) == pytest.approx(2.78, abs=0.005)
    assert long_run_variance(autocorrelation("ma2_negative")) == pytest.approx(0.37, abs=0.005)


def test_heston_functionals_agree_with_their_expectations():
    paths = [simulate_path(2, np.random.default_rng(seed)) for seed in range(400)]
    expected = expected_functionals(2)
    for name in ("i2", "i4", "i6", "q_total"):
        values = np.array([getattr(path, name) for path in paths])
        standard_error = values.std() / np.sqrt(len(values))
        assert abs(values.mean() - expected[name]) < 4 * standard_error
    assert all(path.leverage == pytest.approx(0.5 * -0.7 * path.i2) for path in paths)


def test_remedi_recovers_ar1_autocovariances():
    rng = np.random.default_rng(2)
    path = simulate_path(1, rng)
    noisy = path.x + 1e-3 * unit_noise("ar1", len(path.x), rng)
    variance, kappa = kappa_of(noise_autocovariances(noisy, 3))
    assert variance == pytest.approx(1e-6, rel=0.1)
    assert kappa[1:] == pytest.approx([0.7, 0.49, 0.343], abs=0.06)


def test_noise_free_functionals_are_close_to_the_truth():
    ratios = []
    for seed in range(60):
        path = simulate_path(1, np.random.default_rng(seed))
        estimate = noise_free_functionals(path.x, path.delta)
        ratios.append([estimate.i2 / path.i2, estimate.i4 / path.i4, estimate.i6 / path.i6,
                       estimate.q_total / path.q_total])
    mean = np.mean(ratios, axis=0)
    assert mean[:3] == pytest.approx(1.0, abs=0.05)
    assert mean[3] == pytest.approx(1.0, abs=0.6)


def test_preaveraged_functionals_remove_the_noise_bias():
    ratios = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        path = simulate_path(1, rng)
        noisy = path.x + 1e-3 * unit_noise("normal", len(path.x), rng)
        estimate = noisy_functional_terms(noisy, path.delta, 1e-6, np.array([1.0]))
        ratios.append([estimate.i2 / path.i2, estimate.i4 / path.i4])
    assert np.mean(ratios, axis=0) == pytest.approx(1.0, abs=0.15)


def test_functionals_add_and_clip():
    total = Functionals(1.0, 2.0, 3.0, -1.0) + Functionals(1.0, 1.0, 1.0, 0.5)
    assert (total.i2, total.i4, total.i6, total.q_total) == (2.0, 3.0, 4.0, -0.5)
    assert total.clipped().q_total == 0.0


def test_preaveraged_vol_of_vol_estimator_is_centred_on_the_target():
    # spot variance 0.4 + 0.25 B_t over T = 1, so that Q_T = 0.25**2 * int V_t dt; the long
    # horizon makes the variance increments large relative to their estimation error
    n, delta, vol_of_variance = 23400, 1.0 / 23400, 0.25
    estimates, targets = [], []
    for seed in range(500):
        rng = np.random.default_rng(seed)
        variance = np.abs(0.4 + vol_of_variance * np.sqrt(delta) * np.cumsum(rng.standard_normal(n)))
        price = np.concatenate([[0.0], np.cumsum(np.sqrt(variance * delta) * rng.standard_normal(n))])
        noisy = price + 1e-3 * rng.standard_normal(n + 1)
        estimates.append(noisy_functional_terms(noisy, delta, 1e-6, np.array([1.0])).q_total)
        targets.append(vol_of_variance**2 * variance.sum() * delta)
    assert np.mean(estimates) / np.mean(targets) == pytest.approx(1.0, abs=0.3)


def test_noisy_functionals_are_finite_for_flat_prices_without_noise() -> None:
    prices = np.zeros(23_401)
    prices[10_000:] = 0.001
    result = noisy_functional_terms(prices, 1.0 / (252 * 23_400), 0.0, np.array([1.0]))
    assert np.isfinite([result.i2, result.i4, result.i6, result.q_total]).all()
