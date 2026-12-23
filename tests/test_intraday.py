"""Cleaning, grid sampling and jump screening."""

import numpy as np
import pytest

from src.intraday import day_grid, jump_statistic, outlier_flags, universal_threshold


def _noisy_returns(seed: int, size: int = 4680) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = 3e-5 * rng.standard_normal(size + 1)
    return 1e-4 * rng.standard_normal(size) + np.diff(noise)


def test_outlier_rule_flags_only_the_spike() -> None:
    rng = np.random.default_rng(1)
    price = 100.0 + 0.01 * rng.standard_normal(500)
    price[250] = 101.0
    assert np.flatnonzero(outlier_flags(price)).tolist() == [250]


def test_day_grid_uses_only_completed_bars() -> None:
    second = np.array([0, 3])
    close = np.array([101.0, 102.0])
    grid = np.exp(day_grid(second, close, first_open=100.0, length=6))
    np.testing.assert_allclose(grid, [100.0, 101.0, 101.0, 101.0, 102.0, 102.0, 102.0])


def test_day_grid_rejects_empty_session() -> None:
    with pytest.raises(ValueError):
        day_grid(np.array([]), np.array([]), 100.0, 10)


def test_jump_statistic_separates_jump_days() -> None:
    threshold = universal_threshold(2516)
    clean = [jump_statistic(_noisy_returns(seed)) for seed in range(40)]
    jumps = []
    for seed in range(40):
        returns = _noisy_returns(seed)
        returns[2000] += 0.005
        jumps.append(jump_statistic(returns))
    assert np.mean(np.array(clean) < -threshold) <= 0.05
    assert np.mean(np.array(jumps) < -threshold) >= 0.9


def test_universal_threshold_grows_with_number_of_tests() -> None:
    assert universal_threshold(100) < universal_threshold(2516)
    assert universal_threshold(2516) == pytest.approx(np.sqrt(2 * np.log(2516)))
