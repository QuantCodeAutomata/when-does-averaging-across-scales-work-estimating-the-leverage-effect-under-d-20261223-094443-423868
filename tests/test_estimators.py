"""Kernels and the SALE, MSLE, LE and PALE estimators."""

import numpy as np
import pytest

from src.estimators import block_averages, central_range, msle, pale, pale_correction, sale
from src.heston import simulate_path
from src.kernels import linear_segments, window_weights


def direct_sale(y, delta, scale, window, extension, shift, weights):
    """Literal transcription of the SALE definition (paper Section 2.2)."""
    n = len(y) - 1

    def product(j):
        return (y[j + scale] - y[j]) * (y[j + scale + extension] - y[j - extension])

    total = 0.0
    low, high = central_range(n, scale, window, extension, shift)
    for i in range(low, high + 1):
        right = sum(weights[l - 1] * product(i + (shift + l) * scale) for l in range(1, window + 1))
        left = sum(weights[l - 1] * product(i - (shift + l) * scale) for l in range(1, window + 1))
        total += (y[i + scale] - y[i]) * (right - left) / (window * scale * delta)
    return total / scale


@pytest.mark.parametrize("kernel,theta", [("affine", 0.0), ("affine", 0.6), ("trapezoid", 0.0)])
@pytest.mark.parametrize("window", [1, 2, 7, 40])
def test_window_weights_sum_to_window_and_are_reconstructed_by_segments(kernel, theta, window):
    weights = window_weights(window, kernel, theta)
    assert weights.sum() == pytest.approx(window)
    rebuilt = np.zeros(window)
    for first, last, alpha, beta in linear_segments(weights):
        lags = np.arange(int(first), int(last) + 1)
        rebuilt[lags - 1] = alpha + beta * lags
    assert rebuilt == pytest.approx(weights)


@pytest.mark.parametrize(
    "scale,window,extension,shift,kernel",
    [(1, 5, 0, 0, "affine"), (3, 4, 0, 0, "affine"), (5, 20, 2, 2, "trapezoid"), (4, 1, 1, 1, "affine")],
)
def test_sale_matches_the_definition(scale, window, extension, shift, kernel):
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.standard_normal(401)) * 1e-3
    expected = direct_sale(
        y, 0.01, scale, window, extension, shift, window_weights(window, kernel)
    )
    assert sale(y, 0.01, scale, window, extension, shift, kernel) == pytest.approx(expected, rel=1e-8)


def test_msle_is_the_weighted_sum_of_sale_estimators():
    y = np.cumsum(np.random.default_rng(2).standard_normal(2001)) * 1e-3
    scales, windows, extensions = np.array([1, 2, 4]), np.array([20, 15, 10]), np.zeros(3, dtype=int)
    weights = np.array([0.5, 0.0, 0.5])
    expected = 0.5 * sale(y, 1e-3, 1, 20) + 0.5 * sale(y, 1e-3, 4, 10)
    assert msle(y, 1e-3, scales, windows, extensions, weights) == pytest.approx(expected)
    with pytest.raises(ValueError):
        msle(y, 1e-3, scales, windows, extensions, np.array([0.5, 0.0, 0.4]))


def test_sale_reverses_sign_under_price_reflection():
    y = np.cumsum(np.random.default_rng(3).standard_normal(1001))
    assert sale(-y, 1e-3, 2, 10) == pytest.approx(-sale(y, 1e-3, 2, 10))


def test_sale_has_no_contribution_without_full_windows():
    with pytest.raises(ValueError):
        sale(np.zeros(21), 1.0, 2, 10)
    with pytest.raises(ValueError):
        sale(np.zeros(100), 1.0, 2, 5, extension=2, shift=1)
    with pytest.raises(ValueError):
        sale(np.zeros(100), 1.0, 2, 5, extension=1, shift=0)


def test_pale_is_corrected_le_on_block_averages():
    y = np.cumsum(np.random.default_rng(4).standard_normal(3001)) * 1e-3
    expected = pale_correction(10) * sale(block_averages(y, 10), 10 * 1e-4, 1, 12, 0, 1)
    assert pale(y, 1e-4, 10, 12, 1) == pytest.approx(expected)
    assert pale_correction(1) == pytest.approx(1.0)
    assert block_averages(np.arange(10.0), 3) == pytest.approx([1.0, 4.0, 7.0])


def test_estimators_are_negative_on_average_under_negative_leverage():
    values = []
    for seed in range(40):
        path = simulate_path(5, np.random.default_rng(seed))
        values.append(sale(path.x, path.delta, 15, 40) - path.leverage)
        assert path.leverage < 0
    values = np.array(values)
    assert abs(values.mean()) < 4 * values.std() / np.sqrt(len(values))
