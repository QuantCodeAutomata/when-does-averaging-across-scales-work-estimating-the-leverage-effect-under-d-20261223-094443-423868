# Guide to this repository

Implements Xiong, Chen and Wang, "When Does Averaging Across Scales Work?
Estimating the Leverage Effect under Dependent Noise" (arXiv:2505.08654v4):
SALE, MSLE, LE and PALE estimators, the refined covariance (Eq. 4.1), tuning of
Section 4.2, the simulations of Sections 5.2-5.3 and the empirical study of
Section 6.

## Layout

- `src/config.py`: every parameter, as module-level variables.
- `src/kernels.py`, `estimators.py`: kernels and SALE/MSLE/LE/PALE.
- `src/covariance.py`, `selection.py`: refined covariance, scale and weight selection.
- `src/functionals.py`: volatility functionals and noise autocovariances (Section 4.3).
- `src/heston.py`, `noise.py`, `montecarlo.py`: shared simulation inputs.
- `src/clt.py`, `performance.py`: Monte Carlo experiments 1 and 2.
- `src/intraday.py`, `empirical.py`: cleaning, jump screening, per-period MSLE.
- `src/diagnostics.py`: interval and jump-test checks on simulated data.
- `src/reference.py`: the paper's reported values, for comparison only.
- `exp/`: scripts that call `src/`. `data/data_loader.py`: the only market-data code.
- `results/`: aggregate tables, static figures, `RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"
python -m pytest
python -m exp.exp1
python -m exp.exp2                 # --full: the paper's number of paths
python -m exp.exp3                 # --full: no cap on the number of scales
python -m exp.exp3_checks
python -m exp.exp3_jump_settings
```

## Conventions

- Parameters live only in `src/config.py`, each with its meaning and source.
- Market data is loaded only through `data/`; caches go to the system temporary
  directory. Downloaded data and series derived from it are never committed;
  `results/` holds only aggregate tables (no date- or bar-indexed rows) and
  `.png`/`.pdf` figures.
- Tests run on synthetic inputs; tests marked `market_data` use a small cached
  slice and are skipped without API keys.
- API keys only in an uncommitted `.env` (see `.env.example`).
- A rerun overwrites the files in `results/`; the numbers and verdicts in
  `results/RESULTS.md` must then be checked and updated by hand.
