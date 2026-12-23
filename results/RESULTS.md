# Replication results

**When Does Averaging Across Scales Work? Estimating the Leverage Effect under Dependent Noise**
Ziyang Xiong, Zhao Chen and Christina Dan Wang (arXiv:2505.08654v4, 2026), <https://arxiv.org/abs/2505.08654>

Every number below comes from the files in `results/`. Verdicts: **R** reproduced (within 10% of the
paper's value with the same sign; for means and medians of Z, whose paper values are near zero, a
difference of at most 0.1 of the unit standard deviation), **N** not reproduced (opposite sign, more
than 50% away, or a qualitative result that does not hold), **P** partially reproduced (otherwise).

## Monte Carlo Experiment 1: Asymptotic normality of standardized errors for LE, SALE and MSLE under the Heston model with six noise specifications

Section 5.2 and Tables 1-2: 5,000 Heston paths of one day with 23,400 one-second observations,
noise-free prices and six noise specifications with standard deviation 0.001. Files:
`results/exp1_table2.csv`, `results/exp1_run.json`, `results/exp1_qq.png`.
**Infeasible standardization** (this replication / paper; verdicts for mean, std, Q1, Q2, Q3)

| Noise | Estimator | Mean | Std | Q1 | Q2 | Q3 | Verdicts |
|---|---|---|---|---|---|---|---|
| noise-free | LE | 0.025 / 0.001 | 1.011 / 1.001 | -0.664 / -0.657 | 0.038 / 0.013 | 0.696 / 0.669 | R R R R R |
| noise-free | SALE | 0.022 / -0.007 | 0.986 / 0.981 | -0.642 / -0.663 | 0.040 / 0.010 | 0.690 / 0.657 | R R R R R |
| noise-free | MSLE | 0.029 / -0.003 | 1.003 / 1.003 | -0.656 / -0.669 | 0.030 / 0.010 | 0.695 / 0.659 | R R R R R |
| normal | SALE | 0.009 / 0.021 | 0.986 / 0.985 | -0.640 / -0.621 | 0.000 / 0.040 | 0.663 / 0.673 | R R R R R |
| normal | MSLE | 0.001 / 0.016 | 1.014 / 0.989 | -0.660 / -0.625 | 0.009 / 0.024 | 0.652 / 0.688 | R R R R R |
| uniform | SALE | 0.013 / -0.011 | 0.979 / 1.001 | -0.650 / -0.687 | 0.019 / -0.010 | 0.676 / 0.663 | R R R R R |
| uniform | MSLE | 0.022 / 0.026 | 0.996 / 0.971 | -0.630 / -0.602 | 0.022 / 0.052 | 0.684 / 0.666 | R R R R R |
| skew-normal | SALE | 0.019 / 0.001 | 1.005 / 1.002 | -0.633 / -0.655 | 0.023 / 0.001 | 0.684 / 0.672 | R R R R R |
| skew-normal | MSLE | 0.034 / 0.021 | 0.987 / 0.983 | -0.607 / -0.608 | 0.066 / 0.039 | 0.676 / 0.673 | R R R R R |
| MA(2), theta1=0.7 | SALE | -0.008 / 0.002 | 0.999 / 0.987 | -0.672 / -0.648 | -0.011 / -0.001 | 0.659 / 0.643 | R R R R R |
| MA(2), theta1=0.7 | MSLE | 0.014 / 0.017 | 0.978 / 0.994 | -0.628 / -0.623 | 0.018 / -0.014 | 0.666 / 0.694 | R R R R R |
| MA(2), theta1=-0.7 | SALE | 0.013 / -0.012 | 0.987 / 0.976 | -0.649 / -0.673 | 0.009 / -0.001 | 0.692 / 0.635 | R R R R R |
| MA(2), theta1=-0.7 | MSLE | 0.021 / 0.012 | 0.976 / 1.001 | -0.618 / -0.641 | 0.039 / 0.020 | 0.655 / 0.660 | R R R R R |
| AR(1) | SALE | 0.007 / 0.007 | 0.985 / 1.026 | -0.642 / -0.672 | 0.007 / -0.018 | 0.667 / 0.690 | R R R R R |
| AR(1) | MSLE | 0.030 / -0.014 | 0.985 / 0.996 | -0.621 / -0.670 | 0.023 / 0.012 | 0.689 / 0.634 | R R R R R |

**Feasible standardization** (this replication / paper; verdicts for mean, std, Q1, Q2, Q3)

| Noise | Estimator | Mean | Std | Q1 | Q2 | Q3 | Verdicts |
|---|---|---|---|---|---|---|---|
| noise-free | LE | 0.025 / 0.002 | 1.012 / 1.001 | -0.664 / -0.656 | 0.038 / 0.013 | 0.699 / 0.675 | R R R R R |
| noise-free | SALE | 0.022 / -0.007 | 0.987 / 0.982 | -0.639 / -0.664 | 0.040 / 0.010 | 0.691 / 0.665 | R R R R R |
| noise-free | MSLE | 0.029 / -0.003 | 1.004 / 1.004 | -0.659 / -0.666 | 0.031 / 0.010 | 0.699 / 0.660 | R R R R R |
| normal | SALE | 0.008 / 0.020 | 0.985 / 0.986 | -0.645 / -0.620 | 0.000 / 0.038 | 0.667 / 0.681 | R R R R R |
| normal | MSLE | 0.010 / 0.025 | 1.027 / 0.964 | -0.664 / -0.602 | 0.010 / 0.024 | 0.670 / 0.678 | R R P R R |
| uniform | SALE | 0.012 / -0.012 | 0.979 / 1.003 | -0.650 / -0.693 | 0.019 / -0.010 | 0.679 / 0.658 | R R R R R |
| uniform | MSLE | 0.032 / 0.037 | 1.010 / 0.947 | -0.632 / -0.585 | 0.024 / 0.052 | 0.702 / 0.661 | R R R R R |
| skew-normal | SALE | 0.020 / 0.002 | 1.003 / 1.001 | -0.638 / -0.661 | 0.023 / 0.001 | 0.686 / 0.672 | R R R R R |
| skew-normal | MSLE | 0.045 / 0.028 | 0.999 / 0.959 | -0.621 / -0.596 | 0.066 / 0.036 | 0.702 / 0.662 | R R R R R |
| MA(2), theta1=0.7 | SALE | -0.008 / 0.002 | 0.997 / 0.988 | -0.671 / -0.647 | -0.012 / -0.001 | 0.665 / 0.645 | R R R R R |
| MA(2), theta1=0.7 | MSLE | 0.019 / 0.021 | 0.987 / 0.984 | -0.627 / -0.616 | 0.018 / -0.013 | 0.672 / 0.689 | R R R R R |
| MA(2), theta1=-0.7 | SALE | 0.013 / -0.012 | 0.987 / 0.975 | -0.657 / -0.676 | 0.009 / -0.001 | 0.698 / 0.642 | R R R R R |
| MA(2), theta1=-0.7 | MSLE | 0.030 / 0.019 | 0.979 / 0.977 | -0.627 / -0.619 | 0.039 / 0.020 | 0.674 / 0.651 | R R R R R |
| AR(1) | SALE | 0.010 / 0.007 | 0.993 / 1.038 | -0.656 / -0.693 | 0.007 / -0.019 | 0.679 / 0.697 | R N R R R |
| AR(1) | MSLE | 0.035 / -0.013 | 1.042 / 1.042 | -0.660 / -0.704 | 0.024 / 0.013 | 0.733 / 0.669 | R R R R R |

Findings. The standardized errors are close to N(0,1) in all settings. Under independent and MA(2)
noise the standard deviations lie between 0.976 and 1.027, and replacing the true inputs by
estimates changes each of them by less than 0.03, as the paper states (**R**). Of the 150 statistics,
148 are reproduced, one partially (the lower quartile of the feasible MSLE under normal noise) and one
not: the feasible standard deviation of SALE under AR(1) noise is 0.993 here, while the paper reports
1.038, slightly above one. That statement holds for MSLE (1.042, **R**) but not for SALE (**N**). The
change from infeasible to feasible standardization for this estimator (+0.008) is close to the paper's
(+0.012); the difference lies in the infeasible value (0.985 against 1.026), whose cause was not
identified.

## Monte Carlo Experiment 2: Finite-sample MSE comparison of MSLE versus all-observation LE and pre-averaging PALE

Section 5.3 and Tables 3-4: 1,000 Heston paths per setting over D trading days, noise standard
deviations 1e-4, 10^-3.5 and 1e-3, tuning of Section 4.2 from the Heston expectations and the true
noise autocorrelations. Files: `results/exp2_table3.csv`, `results/exp2_table4.csv`,
`results/exp2_tuning.csv`, `results/exp2_run.json`, `results/exp2_relative_efficiency.png`.
**Table 3** (this replication / paper)

| D | True mean | True std | RMSE MSLE | RMSE LE | RE | Verdicts |
|---|---|---|---|---|---|---|
| 1 | -2.81e-05 / -2.78e-05 | 3.65e-06 / 3.56e-06 | 2.62e-05 / 2.58e-05 | 3.1e-05 / 3.07e-05 | 1.40 / 1.41 | R R R R R |
| 5 | -0.000144 / -0.000148 | 3.79e-05 / 3.84e-05 | 4.86e-05 / 4.74e-05 | 5.53e-05 / 5.62e-05 | 1.29 / 1.41 | R R R R R |
| 10 | -0.000302 / -0.00031 | 0.000106 / 0.000111 | 7.1e-05 / 6.8e-05 | 8.2e-05 / 7.64e-05 | 1.33 / 1.26 | R R R R R |
| 22 | -0.000733 / -0.000737 | 0.000339 / 0.000348 | 0.000113 / 0.00012 | 0.000133 / 0.000135 | 1.39 / 1.27 | R R R R R |

**Table 4**: relative efficiency PALE MSE / MSLE MSE (this replication / paper, verdict)

| Noise | varsigma | D=1 | D=5 | D=10 | D=22 |
|---|---|---|---|---|---|
| normal | 1e-4 | 1.49 / 1.44 R | 1.33 / 1.40 R | 1.21 / 1.30 R | 1.24 / 1.42 P |
| normal | 10^-3.5 | 1.55 / 1.62 R | 1.47 / 1.54 R | 1.65 / 1.47 P | 1.40 / 1.27 P |
| normal | 1e-3 | 1.90 / 1.95 R | 1.52 / 1.57 R | 1.54 / 1.52 R | 1.43 / 1.42 R |
| uniform | 1e-4 | 1.59 / 1.41 P | 1.27 / 1.42 P | 1.20 / 1.28 R | 1.26 / 1.24 R |
| uniform | 10^-3.5 | 1.65 / 1.62 R | 1.52 / 1.56 R | 1.53 / 1.52 R | 1.48 / 1.32 P |
| uniform | 1e-3 | 1.85 / 1.93 R | 1.57 / 1.47 R | 1.64 / 1.40 P | 1.49 / 1.30 P |
| skew-normal | 1e-4 | 1.51 / 1.41 R | 1.37 / 1.36 R | 1.26 / 1.27 R | 1.23 / 1.29 R |
| skew-normal | 10^-3.5 | 1.59 / 1.51 R | 1.49 / 1.50 R | 1.53 / 1.47 R | 1.48 / 1.28 P |
| skew-normal | 1e-3 | 1.79 / 1.95 R | 1.54 / 1.55 R | 1.45 / 1.37 R | 1.53 / 1.28 P |
| MA(2), theta1=0.7 | 1e-4 | 1.18 / 1.26 R | 1.14 / 1.17 R | 1.05 / 1.18 P | 0.94 / 0.94 R |
| MA(2), theta1=0.7 | 10^-3.5 | 1.59 / 1.55 R | 1.54 / 1.48 R | 1.42 / 1.42 R | 1.41 / 1.34 R |
| MA(2), theta1=0.7 | 1e-3 | 1.99 / 2.05 R | 1.77 / 1.73 R | 1.65 / 1.66 R | 1.26 / 1.48 P |
| MA(2), theta1=-0.7 | 1e-4 | 0.86 / 0.82 R | 0.85 / 0.75 P | 0.74 / 0.68 R | 0.68 / 0.55 P |
| MA(2), theta1=-0.7 | 10^-3.5 | 1.20 / 1.29 R | 1.04 / 1.03 R | 1.14 / 1.05 R | 0.89 / 0.84 R |
| MA(2), theta1=-0.7 | 1e-3 | 1.43 / 1.64 P | 1.19 / 1.16 R | 1.12 / 1.12 R | 1.12 / 1.05 R |
| AR(1) | 1e-4 | 1.47 / 1.46 R | 1.24 / 1.25 R | 1.13 / 1.24 R | 0.87 / 1.00 P |
| AR(1) | 10^-3.5 | 1.56 / 1.67 R | 1.50 / 1.45 R | 1.45 / 1.56 R | 1.47 / 1.42 R |
| AR(1) | 1e-3 | 2.11 / 2.48 P | 1.60 / 1.61 R | 1.54 / 1.67 R | 1.33 / 1.49 P |

Findings. MSLE has a lower MSE than all-observation LE at all four horizons; the relative
efficiencies are 1.29-1.40, inside the paper's range of 1.26-1.41 (**R**). Against PALE MSLE has the
lower sample MSE in 65 of 72 settings; the paper reports 66 (**N** for the exact count). Five of the
exceptions are the MA(2) noise with theta1 = -0.7, as in the paper, and one is MA(2) with
theta1 = 0.7 at D = 22 and 1e-4 (relative efficiency 0.94 in both). The seventh is AR(1) noise at
D = 22 and 1e-4, with a relative efficiency of 0.87 (Monte Carlo standard error 0.09) against 1.00
in the paper; the cause of this additional exception was not identified. Of the 72 relative efficiencies 54 are reproduced, 18 partially and none differs
materially; the median absolute relative difference is 5.1% (maximum 23.7%, MA(2) with
theta1 = -0.7 at D = 22 and 1e-4: 0.68 against 0.55). Averaged over settings the relative efficiency
falls with the horizon (1.57, 1.39, 1.35 and 1.25 for D = 1, 5, 10 and 22; paper 1.61, 1.39, 1.34
and 1.22), and in 19 of 24 noise-horizon cells it rises monotonically with the noise level (**R** for
the general tendencies the paper describes).
The MA(2) long-run variance of the standardized noise,
Phi_1 = (1+theta1+theta2)^2 / (1+theta1^2+theta2^2) with theta2 = 0.5, is 2.78 for theta1 = 0.7 and
0.37 for theta1 = -0.7, as in the paper, and the selected PALE blocks are shorter for
theta1 = -0.7 in all 12 horizon and noise-level cells (for example 44 against 138 observations at
D = 1 and varsigma = 1e-3; `results/exp2_tuning.csv`) (**R**).

## Empirical study: MSLE estimation of the leverage effect for 15 U.S. ETFs and 15 individual stocks, 2014-2023

Section 6, Table 5 and Figures 2-4: one- and five-second regular-hours returns, jump-day screening,
MSLE over calendar months (M) and consecutive five-trading-day periods (W). The data are one-second
trade aggregates from the Massive REST API (the paper uses NYSE TAQ); daily closes for the
annualized volatility come from the QuantX Dataloader. 2,516 trading days from 2014-01-02 to
2023-12-29, 30 assets, 73,466 asset-days (as in the paper), 36,442 estimates. Files:
`results/exp3_table5.csv`, `results/exp3_intervals.csv`, `results/exp3_run.json`,
`results/exp3_checks.csv`, `results/exp3_jump_settings.csv`, `results/exp3_figure4.png`, `results/exp3_amzn_monthly.png`,
`results/exp3_amzn_five_day.png`.

Columns are this replication / paper; M and W are percentages of negative estimates; verdicts follow
the column order (jump days, observations per day, volatility, M 1s, M 5s, W 1s, W 5s).
| Asset | Jump days | Obs/day | Ann. vol | M 1s | M 5s | W 1s | W 5s | Verdicts |
|---|---|---|---|---|---|---|---|---|
| SPY | 33 / 5 | 425798 / 428321 | 0.176 / 0.175 | 91.7 / 94.2 | 90.0 / 93.3 | 88.3 / 88.1 | 87.7 / 88.3 | N R R R R R R |
| QQQ | 27 / 3 | 215430 / 219580 | 0.216 / 0.215 | 92.5 / 90.8 | 90.8 / 91.7 | 88.9 / 87.5 | 87.5 / 87.3 | N R R R R R R |
| DIA | 46 / 11 | 30250 / 35501 | 0.175 / 0.174 | 90.8 / 89.2 | 88.3 / 89.2 | 83.5 / 82.3 | 85.7 / 82.5 | N P R R R R R |
| IWM | 21 / 5 | 149888 / 153098 | 0.222 / 0.221 | 87.5 / 90.8 | 88.3 / 88.3 | 79.8 / 79.6 | 79.8 / 79.0 | N R R R R R R |
| XLC | 9 / 6 | 27026 / 27626 | 0.243 / 0.242 | 83.3 / 85.0 | 81.7 / 88.3 | 77.1 / 76.3 | 73.1 / 74.3 | P R R R R R R |
| XLY | 33 / 12 | 44663 / 49127 | 0.209 / 0.208 | 87.5 / 91.7 | 92.5 / 95.8 | 78.4 / 80.4 | 78.6 / 79.4 | N R R R R R R |
| XLP | 47 / 21 | 43756 / 45530 | 0.146 / 0.146 | 73.3 / 75.0 | 75.8 / 80.0 | 61.7 / 62.7 | 62.9 / 64.9 | N R R R R R R |
| XLE | 46 / 24 | 109290 / 112759 | 0.300 / 0.298 | 74.2 / 72.5 | 74.2 / 71.7 | 62.1 / 62.5 | 64.1 / 67.3 | N R R R R R R |
| XLF | 28 / 15 | 70633 / 72205 | 0.226 / 0.221 | 88.3 / 84.2 | 84.2 / 83.3 | 71.2 / 71.8 | 72.6 / 71.8 | N R R R R R R |
| XLV | 37 / 19 | 60151 / 63047 | 0.170 / 0.170 | 84.2 / 87.5 | 83.3 / 86.7 | 70.6 / 72.6 | 71.6 / 71.0 | N R R R R R R |
| XLI | 29 / 13 | 62863 / 65217 | 0.197 / 0.196 | 85.8 / 85.0 | 86.7 / 88.3 | 75.2 / 74.4 | 75.6 / 75.4 | N R R R R R R |
| XLB | 49 / 20 | 36184 / 38370 | 0.207 / 0.206 | 80.8 / 84.2 | 81.7 / 81.7 | 69.0 / 72.6 | 67.1 / 69.6 | N R R R R R R |
| XLRE | 37 / 30 | 16877 / 15748 | 0.215 / 0.214 | 72.6 / 72.6 | 72.6 / 71.4 | 64.5 / 63.5 | 64.5 / 63.7 | P R R R R R R |
| XLK | 28 / 7 | 56539 / 60643 | 0.226 / 0.226 | 90.8 / 92.5 | 87.5 / 90.8 | 84.7 / 84.7 | 83.7 / 82.7 | N R R R R R R |
| XLU | 59 / 48 | 64907 / 66683 | 0.191 / 0.191 | 64.2 / 60.0 | 66.7 / 64.2 | 58.5 / 57.3 | 57.5 / 56.3 | P R R R R R R |
| AAPL | 49 / 22 | 362515 / 368263 | 0.284 / 0.284 | 73.3 / 76.7 | 71.7 / 72.5 | 67.7 / 67.5 | 65.9 / 67.5 | N R R R R R R |
| AMC | 158 / 56 | 99836 / 104278 | 1.048 / 1.352 | 53.3 / 53.3 | 49.2 / 50.8 | 48.8 / 44.6 | 45.8 / 46.8 | N R P R R R R |
| AMZN | 33 / 21 | 134316 / 164947 | 0.331 / 0.332 | 74.2 / 75.8 | 78.3 / 75.8 | 67.5 / 65.7 | 66.5 / 66.3 | N P R R R R R |
| CLX | 83 / 70 | 12516 / 16352 | 0.227 / 0.227 | 63.3 / 50.8 | 59.2 / 58.3 | 54.4 / 52.2 | 54.6 / 52.4 | P P R P R R R |
| CPB | 85 / 66 | 16907 / 18902 | 0.237 / 0.236 | 54.2 / 51.7 | 49.2 / 50.8 | 55.2 / 54.2 | 53.0 / 54.4 | P P R R R R R |
| GME | 91 / 52 | 44546 / 51874 | 0.986 / 1.080 | 45.8 / 43.3 | 43.3 / 42.5 | 43.1 / 48.0 | 46.6 / 48.6 | N P R R R P R |
| KO | 64 / 44 | 71462 / 78632 | 0.180 / 0.180 | 67.5 / 67.5 | 65.8 / 61.7 | 54.6 / 56.0 | 55.4 / 58.5 | P R R R R R R |
| MRK | 71 / 52 | 62984 / 68200 | 0.214 / 0.214 | 61.7 / 60.8 | 62.5 / 61.7 | 57.1 / 57.5 | 55.0 / 54.6 | P R R R R R R |
| MSFT | 47 / 16 | 220421 / 231381 | 0.271 / 0.271 | 75.0 / 75.0 | 73.3 / 74.2 | 64.9 / 66.1 | 64.5 / 64.7 | N R R R R R R |
| NVDA | 39 / 30 | 194857 / 204440 | 0.460 / 0.464 | 75.8 / 74.2 | 77.5 / 77.5 | 67.7 / 67.7 | 67.1 / 65.5 | P R R R R R R |
| PEP | 69 / 44 | 36772 / 44764 | 0.184 / 0.184 | 65.0 / 68.3 | 74.2 / 70.0 | 54.0 / 53.2 | 59.7 / 57.1 | N P R R R R R |
| PFE | 74 / 40 | 108746 / 113288 | 0.226 / 0.226 | 60.0 / 59.2 | 59.2 / 63.3 | 54.4 / 56.3 | 55.0 / 55.6 | N R R R R R R |
| PG | 73 / 61 | 54220 / 61423 | 0.182 / 0.182 | 65.0 / 67.5 | 69.2 / 67.5 | 56.9 / 58.7 | 57.7 / 58.3 | P P R R R R R |
| TAP | 106 / 67 | 14593 / 16751 | 0.283 / 0.282 | 56.7 / 59.2 | 60.0 / 58.3 | 54.0 / 50.4 | 52.8 / 52.4 | N P R R R R R |
| TSLA | 32 / 29 | 352049 / 368486 | 0.556 / 0.557 | 75.8 / 74.2 | 71.7 / 72.5 | 63.7 / 63.3 | 62.3 / 61.1 | P R R R R R R |

| Column | R | P | N | Mean here | Mean paper | Mean abs. difference | Correlation across assets |
|---|---|---|---|---|---|---|---|
| jump days | 0 | 10 | 20 | 53.4 | 30.3 | 23.1 | 0.822 |
| observations per day | 22 | 8 | 0 | 106699.8 | 112181.2 | 5556.6 | 0.999 |
| annualized volatility | 29 | 1 | 0 | 0.293 | 0.306 | 0.014 | 0.993 |
| negative share M 1s | 29 | 1 | 0 | 73.8 | 73.8 | 2.4 | 0.974 |
| negative share M 5s | 30 | 0 | 0 | 73.6 | 74.1 | 2.0 | 0.985 |
| negative share W 1s | 29 | 1 | 0 | 65.9 | 65.9 | 1.4 | 0.988 |
| negative share W 5s | 30 | 0 | 0 | 65.8 | 65.9 | 1.3 | 0.991 |

Sign shares and pointwise 95% intervals pooled over assets and periods (percent):

| Horizon | Step (s) | Negative | Includes zero | Below zero | Above zero | Estimates |
|---|---|---|---|---|---|---|
| M | 1 | 73.7 | 40.0 | 48.9 | 11.1 | 3504 |
| M | 5 | 73.5 | 56.9 | 36.8 | 6.3 | 3504 |
| W | 1 | 65.7 | 43.4 | 40.9 | 15.6 | 14717 |
| W | 5 | 65.7 | 56.1 | 32.7 | 11.3 | 14717 |

| Claim of the paper (Section 6) | This replication | Verdict |
|---|---|---|
| 909 jump asset-days (1.2% of 73,466) are excluded | 1,603 (2.18%) | N |
| Most estimates are negative at each frequency and horizon | 65.7%-73.7% negative pooled | R |
| Most 95% intervals include zero, except for monthly 1-second estimates | share including zero: monthly 1-second 40.0%, monthly 5-second 56.9%, five-day 1-second 43.4%, five-day 5-second 56.1% | N (five-day 1-second) |
| GME has more positive than negative monthly 1-second estimates | 45.8% of GME estimates are negative (paper 43.3%) | R |
| AMZN February 2018 and March 2020 monthly 1-second estimates are negative with intervals below zero | both negative, both intervals below zero | R |

Jump screening. The paper does not specify the pre-averaging constant, the local variance or the window
ratio of the jump test. The table changes one of them at a time (`results/exp3_jump_settings.csv`); the
estimates above use the first row (theta = 1, 13 variance blocks, truncation at 4 standard deviations,
window ratio 2).

| Setting | Jump asset-days | Percent | Correlation with the paper's counts by asset | Mean abs. difference by asset |
|---|---|---|---|---|
| main | 1,603 | 2.18 | 0.82 | 23.1 |
| theta = 0.5 | 4,141 | 5.64 | 0.73 | 107.7 |
| theta = 2 | 614 | 0.84 | 0.67 | 13.8 |
| 39 variance blocks | 194 | 0.26 | 0.80 | 23.8 |
| truncation 8 | 201 | 0.27 | 0.65 | 23.6 |
| window ratio 3 | 1,159 | 1.58 | 0.79 | 12.0 |
| paper | 909 | 1.2 | | |

The paper's total lies inside the range of 194 to 4,141 spanned by these settings, and none of them
reproduces both the total and the per-asset counts. Which setting separates this screening from the
paper's was therefore not identified.

Intervals. On simulated data without leverage (`results/exp3_checks.csv`), the 95% interval of the
empirical pipeline covers the truth in 92.5%-94.5% of periods when intraday variance is flat. Under a
U-shaped intraday variance pattern the coverage is 94.0%-96.5% at one-second sampling and
86.5%-88.0% at five seconds. The diurnal pattern therefore narrows the five-second intervals but
does not explain the five-day one-second difference, whose cause was not identified. The same check
flags none of the simulated jump-free days.

## Deviations from the paper

Simulation design
- The paper does not specify the Heston discretization; the quadratic-exponential scheme of Andersen
  (2008) with central discretization is used on the one-second grid.
- The coefficient matrices B0 and B1-B3 of Eq. (4.1) are given in the Supplementary Material of the
  paper, which is not part of this replication. They are computed here as the exact covariance of
  the estimators under constant volatility and stationary Gaussian noise (Isserlis expansion with the
  actual return intervals, windows and summation ranges). The same matrices enter the empirical
  standard errors.
- Feasible inference (Section 4.3): the ReMeDI separation (20), the block and window exponents of the
  Q estimators and the details of the noisy Q estimator are not specified in the paper; adjacent
  spot-variance errors are subtracted in Q. Estimated noise autocovariances use lags 0 (independent),
  2 (MA(2)) and 5 (AR(1)).
- AR(1) autocorrelations below 1e-6 are dropped from the covariance.

Finite-sample comparison
- The PALE block length rule is in the Supplementary Material. Here the block length minimizes the
  PALE variance computed with the same Gaussian expansion as Eq. (4.1); the shift is 1 for
  independent and 2 for dependent noise.
- The noise-free tuning applies the sequential selection of Section 4.2 once, without further
  coordinate descent. Heston expectations are computed from the moments of the CIR variance.
- Weights below 1e-8 of the quadratic program are treated as zero.

Empirical study
- Data: one-second trade aggregates of the Massive REST API (split-adjusted, regular trading hours)
  replace NYSE TAQ trade files. The aggregates are built from eligible trades, so quote-based
  cleaning is not applied; observations per day are their trade counts. Cleaning: regular session
  including early closes, previous-tick sampling on the regular grid, and the outlier rule Q4 of
  Barndorff-Nielsen et al. (2009).
- Daily closes (volatility column) are dividend-adjusted bars of the QuantX Dataloader; QQQ and XLRE
  come from its Yahoo Finance source, all other tickers from Massive.
- The jump test of Ait-Sahalia, Jacod and Li (2012) uses g(x) = min(x, 1-x), power 4, windows h and
  2h with h = theta*sqrt(n), theta = 1, a local variance over 13 intraday blocks truncated at 4
  standard deviations, and the universal threshold sqrt(2 log N) applied to all tested asset-days.
  The paper does not specify these settings.
- Noise autocorrelations are ReMeDI estimates pooled over the trailing 252 clean trading days; an
  autocorrelation within 1.96 day-to-day standard errors of zero is set to zero, the rest are rounded
  to a grid of 0.05 and shrunk until the spectral density is non-negative.
- Overnight returns are not used; a period concatenates the intraday returns of its days.
- Five-day periods are consecutive blocks of the trading calendar starting with the first day of the
  sample, counted before jump days are removed.

## Not reproduced

- The Supplementary Material results (Q-Q plots and further tables of the supplement).
