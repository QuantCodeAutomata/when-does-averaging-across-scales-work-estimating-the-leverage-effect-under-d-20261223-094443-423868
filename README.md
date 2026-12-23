# When Does Averaging Across Scales Work? Estimating the Leverage Effect under Dependent Noise

Ziyang Xiong, Zhao Chen and Christina Dan Wang (arXiv:2505.08654v4, 2026).
<https://arxiv.org/abs/2505.08654>

Replication of the SALE and MSLE leverage-effect estimators, their refined
covariance approximation, the Monte Carlo studies of Sections 5.2 and 5.3 and
the empirical study of Section 6.

## Run

```bash
python -m pytest -m "not market_data"
python -m exp.exp1   # asymptotic normality, Table 2
python -m exp.exp2   # finite-sample MSE, Tables 3 and 4
```
