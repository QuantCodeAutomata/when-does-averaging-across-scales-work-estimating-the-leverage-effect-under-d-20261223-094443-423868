"""Shared fixtures: a reduced slice of the empirical data, loaded once per session."""

from __future__ import annotations

import os

import numpy as np
import pytest
from dotenv import load_dotenv

from data import data_loader as dl
from src import config as c

TEST_TICKERS = ("SPY", "CLX")


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker of tests that need market data."""
    config.addinivalue_line("markers", "market_data: needs the market-data API keys")


@pytest.fixture(scope="session")
def market_slice(request: pytest.FixtureRequest) -> dict[str, dict[str, np.ndarray]]:
    """One month of one-second bars for two assets, cached in the pytest cache."""
    load_dotenv()
    for name in ("MASSIVE_API_KEY", "DATALOADER_API_KEY"):
        if not os.environ.get(name):
            pytest.skip(f"{name} is not set")
    cache = request.config.cache.mkdir("market_slice")
    month = f"{c.SAMPLE_LAST_YEAR}-{c.TEST_EMPIRICAL_MONTH:02d}"
    packed = {}
    for ticker in TEST_TICKERS:
        path = cache / f"{ticker}_{month}.npz"
        if not path.exists():
            bars = dl.fetch_second_bars(ticker, f"{month}-01", f"{month}-31")
            np.savez_compressed(path, **dl.pack_days(bars))
        with np.load(path) as stored:
            packed[ticker] = {name: stored[name] for name in stored.files}
    return packed
