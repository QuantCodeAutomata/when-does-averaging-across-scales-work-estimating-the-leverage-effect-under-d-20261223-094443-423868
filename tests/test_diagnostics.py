"""Tests of the simulated checks of the empirical interval and jump test."""

import numpy as np
import pytest

from src import config as c
from src.diagnostics import diurnal_factor, noisy_prices, rejection_share
from src.heston import simulate_path


def test_diurnal_factor_is_u_shaped_with_unit_mean() -> None:
    factor = diurnal_factor(6.0)
    assert factor.mean() == pytest.approx(1.0, abs=1e-8)
    assert factor[0] > factor[len(factor) // 2] < factor[-1]
    assert np.all(diurnal_factor(0.0) == 1.0)


def test_diurnal_factor_rejects_shape_with_negative_variance() -> None:
    with pytest.raises(ValueError):
        diurnal_factor(12.0)


def test_noisy_prices_are_reproducible_and_sized_by_horizon() -> None:
    first = noisy_prices(2, 6.0, 1e-4, 3)
    assert len(first) == 2 * c.SECONDS_PER_DAY + 1
    assert np.array_equal(first, noisy_prices(2, 6.0, 1e-4, 3))


def test_correlation_argument_sets_the_target_leverage() -> None:
    zero = simulate_path(1, np.random.default_rng(1), rho=0.0)
    default = simulate_path(1, np.random.default_rng(1))
    assert zero.leverage == 0.0
    assert default.leverage == pytest.approx(c.HESTON_GAMMA * c.HESTON_RHO * default.i2)


def test_rejection_share_uses_the_left_tail_only() -> None:
    assert rejection_share(np.array([-10.0, 10.0, 0.0, 0.0]), 2516) == 0.25
