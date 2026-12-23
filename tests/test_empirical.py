"""Empirical pipeline: periods, noise autocorrelations, jump flags and MSLE per period."""

import numpy as np
import pytest

from data.data_loader import pack_days, session_bars
from src import config as c
from src import empirical
from src.functionals import remedi_terms


def _records(days: int, noise_std: float = 3e-5, seed: int = 0) -> list[empirical.DayRecord]:
    rng = np.random.default_rng(seed)
    records = []
    for day in range(days):
        price = np.cumsum(np.concatenate([[0.0], 6e-5 * rng.standard_normal(c.SECONDS_PER_DAY)]))
        observed = price + noise_std * rng.standard_normal(price.size)
        returns, sums, counts = {}, {}, {}
        for step in c.FREQUENCIES:
            sampled = observed[::step]
            returns[step] = np.diff(sampled).astype(np.float32)
            sums[step], counts[step] = remedi_terms(sampled, c.EMPIRICAL_ACF_LAGS)
        records.append(empirical.DayRecord(
            day=20230102 + day, returns=returns, gamma_sums=sums, gamma_counts=counts,
            jump_statistic=0.0, jump_sensitivity=(0.0, 0.0), volume=1.0, trades=1,
        ))
    return records


def test_five_day_periods_are_counted_on_the_full_calendar() -> None:
    calendar = np.arange(20230101, 20230112)
    days = calendar[[0, 1, 4, 5, 10]]
    assert empirical.period_labels(days, calendar, "W").tolist() == [0, 0, 0, 1, 2]
    assert empirical.period_labels(days, calendar, "M").tolist() == [202301] * 5


def test_period_labels_reject_unknown_day_and_horizon() -> None:
    calendar = np.arange(20230101, 20230106)
    with pytest.raises(ValueError):
        empirical.period_labels(np.array([20230201]), calendar, "W")
    with pytest.raises(ValueError):
        empirical.period_labels(calendar, calendar, "Q")


def test_noise_autocorrelations_vanish_for_white_noise_returns() -> None:
    records = _records(20, noise_std=0.0)
    sums = np.stack([record.gamma_sums[1] for record in records])
    counts = np.stack([record.gamma_counts[1] for record in records])
    correlations, spacing = empirical.noise_autocorrelations(sums, counts)
    assert correlations.tolist() == [1.0]
    assert spacing == c.EMPIRICAL_SPACING_INDEPENDENT


def test_noise_autocorrelations_detect_moving_average_noise() -> None:
    rng = np.random.default_rng(3)
    sums, counts = [], []
    for _ in range(20):
        shocks = rng.standard_normal(20002)
        noise = 3e-4 * (shocks[2:] + 0.7 * shocks[1:-1])
        total, pairs = remedi_terms(noise, c.EMPIRICAL_ACF_LAGS)
        sums.append(total)
        counts.append(pairs)
    correlations, spacing = empirical.noise_autocorrelations(np.stack(sums), np.stack(counts))
    assert spacing == c.EMPIRICAL_SPACING_DEPENDENT
    assert correlations[1] == pytest.approx(0.7 / 1.49, abs=0.1)


def test_projection_makes_the_spectral_density_non_negative() -> None:
    projected = empirical.positive_semidefinite(np.array([1.0, 0.8]))
    frequencies = np.linspace(0, np.pi, 200)
    assert np.all(1 + 2 * projected[1] * np.cos(frequencies) >= -1e-9)


def test_jump_flags_use_the_universal_threshold() -> None:
    records = _records(3)
    records[1].jump_statistic = -10.0
    records[2].jump_statistic = 10.0
    assert empirical.jump_flags(records).tolist() == [False, True, False]


def test_trailing_correlations_ignore_later_days() -> None:
    records = _records(6)
    clean = np.ones(6, dtype=bool)
    before = empirical.trailing_correlations(records, clean, 2, 1)
    for record in records[3:]:
        record.gamma_sums[1] = record.gamma_sums[1] * 50
    after = empirical.trailing_correlations(records, clean, 2, 1)
    np.testing.assert_array_equal(before[0], after[0])
    assert before[1] == after[1]


def test_estimate_asset_returns_one_row_per_period_and_frequency() -> None:
    records = _records(10)
    calendar = np.array([record.day for record in records])
    rows = empirical.estimate_asset(records, calendar)
    assert len(rows) == 2 * (1 + 2)
    for row in rows:
        assert np.isfinite(row["estimate"])
        assert row["standard_error"] > 0


def test_session_bars_keeps_regular_hours_only() -> None:
    stamp = lambda text: int(np.datetime64(text, "ms").astype(np.int64))
    results = [
        {"t": stamp("2023-01-03T14:29:59"), "o": 1.0, "c": 1.0, "v": 1, "n": 1},
        {"t": stamp("2023-01-03T14:30:00"), "o": 2.0, "c": 3.0, "v": 5, "n": 2},
        {"t": stamp("2023-01-03T21:00:00"), "o": 4.0, "c": 4.0, "v": 1, "n": 1},
    ]
    packed = pack_days(session_bars(results))
    assert packed["day"].tolist() == [20230103]
    assert packed["second"].tolist() == [0]
    assert packed["trades"].tolist() == [2]


@pytest.mark.market_data
def test_market_slice_runs_through_the_empirical_pipeline(market_slice) -> None:
    calendar = market_slice["SPY"]["day"]
    for ticker, packed in market_slice.items():
        records = empirical.prepare_days(packed)
        assert 18 <= len(records) <= 23
        assert all(len(record.returns[1]) == c.SECONDS_PER_DAY for record in records)
        assert all(len(record.returns[5]) == c.SECONDS_PER_DAY // 5 for record in records)
        assert empirical.jump_flags(records).mean() < 0.3
        rows = empirical.estimate_asset(records, calendar, steps=(5,), horizons=("M",))
        assert len(rows) == 1
        assert rows[0]["standard_error"] > 0
        assert abs(rows[0]["estimate"]) < 1.0, ticker
