# When Does Averaging Across Scales Work? Estimating the Leverage Effect under Dependent Noise

Ziyang Xiong, Zhao Chen and Christina Dan Wang (arXiv:2505.08654v4, 2026).
<https://arxiv.org/abs/2505.08654>

Replication of the SALE and MSLE leverage-effect estimators, their refined
covariance approximation (Section 4), the Monte Carlo studies of Sections 5.2
and 5.3 and the empirical study of Section 6. Results, verdicts and the
differences from the paper are in [results/RESULTS.md](results/RESULTS.md).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in the two API keys
```

The keys are needed only for the empirical study and the market-data test. The
two Monte Carlo experiments use simulated data only.

## Tests

```bash
python -m pytest -m "not market_data"   # synthetic inputs, no API calls
python -m pytest                        # also loads a small slice of market data
```

## Experiments

Run from the repository root. Each command overwrites its files in `results/`;
the numbers and verdicts in `results/RESULTS.md` are then updated by hand.

```bash
python -m exp.exp1                 # asymptotic normality of standardized errors, Table 2
python -m exp.exp2                 # finite-sample MSE against LE and PALE, Tables 3 and 4
python -m exp.exp3                 # empirical study, Table 5 and Figures 2-4
python -m exp.exp3_checks          # interval coverage and jump-test size on simulated data
python -m exp.exp3_jump_settings   # detected jump days under other jump-test settings
```

`bash reproduce.sh` runs the tests and all five commands.

Options:

- `exp.exp1 --paths N` and `exp.exp2 --paths N --days 1 5` run smaller designs.
- `exp.exp2 --full` uses the paper's number of paths (the default already does).
- `exp.exp3 --tickers SPY AAPL --first-year 2023 --last-year 2023` runs a slice.
- `exp.exp3 --full` removes the cap of 40 scales in the weight optimization.

`exp.exp3` downloads one-second bars of 30 assets over 2014-2023 (about 15
minutes and 1.6 GB in the system temporary directory, outside the repository)
and then takes about 55 minutes on 4 CPUs.

## Layout

| Path | Content |
|---|---|
| `src/` | estimators, kernels, covariance, tuning, simulation and empirical pipeline; all parameters in `src/config.py` |
| `exp/` | experiment scripts |
| `data/data_loader.py` | market data (Massive one-second bars, QuantX Dataloader daily bars) |
| `tests/` | pytest suite |
| `results/` | summary tables, figures and `RESULTS.md` |
