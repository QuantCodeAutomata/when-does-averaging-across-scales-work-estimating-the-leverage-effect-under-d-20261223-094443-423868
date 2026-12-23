"""Shared simulation inputs of the two Monte Carlo experiments (paper Section 5.1)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Iterable

import numpy as np

from src import config as c
from src.heston import HestonPath, simulate_path
from src.noise import SPECIFICATIONS, unit_noise

NOISE_FREE = "noise_free"


def draw_path(days: int, index: int) -> tuple[HestonPath, dict[str, np.ndarray]]:
    """Latent path ``index`` of horizon ``days`` and its unit-variance noise draws.

    The same latent path and noise draws are reused across noise specifications
    and levels, and each path has its own reproducible random stream.
    """
    streams = np.random.SeedSequence([c.SEED, days, index]).spawn(1 + len(SPECIFICATIONS))
    path = simulate_path(days, np.random.default_rng(streams[0]))
    noise = {
        name: unit_noise(name, len(path.x), np.random.default_rng(stream))
        for name, stream in zip(SPECIFICATIONS, streams[1:])
    }
    return path, noise


def parallel_map(function: Callable, items: Iterable, jobs: int = c.N_JOBS) -> list:
    """``function`` over ``items`` in worker processes, preserving the order."""
    items = list(items)
    if jobs <= 1:
        return [function(item) for item in items]
    chunk = max(1, len(items) // (jobs * 16))
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(function, items, chunksize=chunk))
