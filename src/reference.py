"""Values reported in the paper, used only for side-by-side comparison."""

from __future__ import annotations

import pandas as pd

from src import config as c

_STATS = ("mean", "std", "q1", "q2", "q3")

# Table 2: (setting, estimator) -> infeasible then feasible (mean, std, Q1, Q2, Q3).
_TABLE2 = {
    ("noise_free", "LE"): ((0.001, 1.001, -0.657, 0.013, 0.669), (0.002, 1.001, -0.656, 0.013, 0.675)),
    ("noise_free", "SALE"): ((-0.007, 0.981, -0.663, 0.010, 0.657), (-0.007, 0.982, -0.664, 0.010, 0.665)),
    ("noise_free", "MSLE"): ((-0.003, 1.003, -0.669, 0.010, 0.659), (-0.003, 1.004, -0.666, 0.010, 0.660)),
    ("normal", "SALE"): ((0.021, 0.985, -0.621, 0.040, 0.673), (0.020, 0.986, -0.620, 0.038, 0.681)),
    ("normal", "MSLE"): ((0.016, 0.989, -0.625, 0.024, 0.688), (0.025, 0.964, -0.602, 0.024, 0.678)),
    ("uniform", "SALE"): ((-0.011, 1.001, -0.687, -0.010, 0.663), (-0.012, 1.003, -0.693, -0.010, 0.658)),
    ("uniform", "MSLE"): ((0.026, 0.971, -0.602, 0.052, 0.666), (0.037, 0.947, -0.585, 0.052, 0.661)),
    ("skew_normal", "SALE"): ((0.001, 1.002, -0.655, 0.001, 0.672), (0.002, 1.001, -0.661, 0.001, 0.672)),
    ("skew_normal", "MSLE"): ((0.021, 0.983, -0.608, 0.039, 0.673), (0.028, 0.959, -0.596, 0.036, 0.662)),
    ("ma2_positive", "SALE"): ((0.002, 0.987, -0.648, -0.001, 0.643), (0.002, 0.988, -0.647, -0.001, 0.645)),
    ("ma2_positive", "MSLE"): ((0.017, 0.994, -0.623, -0.014, 0.694), (0.021, 0.984, -0.616, -0.013, 0.689)),
    ("ma2_negative", "SALE"): ((-0.012, 0.976, -0.673, -0.001, 0.635), (-0.012, 0.975, -0.676, -0.001, 0.642)),
    ("ma2_negative", "MSLE"): ((0.012, 1.001, -0.641, 0.020, 0.660), (0.019, 0.977, -0.619, 0.020, 0.651)),
    ("ar1", "SALE"): ((0.007, 1.026, -0.672, -0.018, 0.690), (0.007, 1.038, -0.693, -0.019, 0.697)),
    ("ar1", "MSLE"): ((-0.014, 0.996, -0.670, 0.012, 0.634), (-0.013, 1.042, -0.704, 0.013, 0.669)),
}

# Table 3: days -> (true mean, true std, RMSE MSLE, RMSE LE, relative efficiency).
_TABLE3 = {
    1: (-2.78e-5, 3.56e-6, 2.58e-5, 3.07e-5, 1.41),
    5: (-1.48e-4, 3.84e-5, 4.74e-5, 5.62e-5, 1.41),
    10: (-3.10e-4, 1.11e-4, 6.80e-5, 7.64e-5, 1.26),
    22: (-7.37e-4, 3.48e-4, 1.20e-4, 1.35e-4, 1.27),
}

# Table 4: noise -> relative efficiencies by (noise std index, horizon).
_TABLE4 = {
    "normal": ((1.44, 1.40, 1.30, 1.42), (1.62, 1.54, 1.47, 1.27), (1.95, 1.57, 1.52, 1.42)),
    "uniform": ((1.41, 1.42, 1.28, 1.24), (1.62, 1.56, 1.52, 1.32), (1.93, 1.47, 1.40, 1.30)),
    "skew_normal": ((1.41, 1.36, 1.27, 1.29), (1.51, 1.50, 1.47, 1.28), (1.95, 1.55, 1.37, 1.28)),
    "ma2_positive": ((1.26, 1.17, 1.18, 0.94), (1.55, 1.48, 1.42, 1.34), (2.05, 1.73, 1.66, 1.48)),
    "ma2_negative": ((0.82, 0.75, 0.68, 0.55), (1.29, 1.03, 1.05, 0.84), (1.64, 1.16, 1.12, 1.05)),
    "ar1": ((1.46, 1.25, 1.24, 1.00), (1.67, 1.45, 1.56, 1.42), (2.48, 1.61, 1.67, 1.49)),
}

# Table 5: ticker -> (trading days, days with jumps, average daily observations,
# annualized volatility, negative share in percent for M1s, M5s, W1s, W5s).
_TABLE5 = {
    "SPY": (2516, 5, 428321, 0.175, 94.2, 93.3, 88.1, 88.3),
    "QQQ": (2516, 3, 219580, 0.215, 90.8, 91.7, 87.5, 87.3),
    "DIA": (2516, 11, 35501, 0.174, 89.2, 89.2, 82.3, 82.5),
    "IWM": (2516, 5, 153098, 0.221, 90.8, 88.3, 79.6, 79.0),
    "XLC": (1258, 6, 27626, 0.242, 85.0, 88.3, 76.3, 74.3),
    "XLY": (2516, 12, 49127, 0.208, 91.7, 95.8, 80.4, 79.4),
    "XLP": (2516, 21, 45530, 0.146, 75.0, 80.0, 62.7, 64.9),
    "XLE": (2516, 24, 112759, 0.298, 72.5, 71.7, 62.5, 67.3),
    "XLF": (2516, 15, 72205, 0.221, 84.2, 83.3, 71.8, 71.8),
    "XLV": (2516, 19, 63047, 0.170, 87.5, 86.7, 72.6, 71.0),
    "XLI": (2516, 13, 65217, 0.196, 85.0, 88.3, 74.4, 75.4),
    "XLB": (2516, 20, 38370, 0.206, 84.2, 81.7, 72.6, 69.6),
    "XLRE": (1760, 30, 15748, 0.214, 72.6, 71.4, 63.5, 63.7),
    "XLK": (2516, 7, 60643, 0.226, 92.5, 90.8, 84.7, 82.7),
    "XLU": (2516, 48, 66683, 0.191, 60.0, 64.2, 57.3, 56.3),
    "AAPL": (2516, 22, 368263, 0.284, 76.7, 72.5, 67.5, 67.5),
    "AMC": (2516, 56, 104278, 1.352, 53.3, 50.8, 44.6, 46.8),
    "AMZN": (2516, 21, 164947, 0.332, 75.8, 75.8, 65.7, 66.3),
    "CLX": (2516, 70, 16352, 0.227, 50.8, 58.3, 52.2, 52.4),
    "CPB": (2516, 66, 18902, 0.236, 51.7, 50.8, 54.2, 54.4),
    "GME": (2516, 52, 51874, 1.080, 43.3, 42.5, 48.0, 48.6),
    "KO": (2516, 44, 78632, 0.180, 67.5, 61.7, 56.0, 58.5),
    "MRK": (2516, 52, 68200, 0.214, 60.8, 61.7, 57.5, 54.6),
    "MSFT": (2516, 16, 231381, 0.271, 75.0, 74.2, 66.1, 64.7),
    "NVDA": (2516, 30, 204440, 0.464, 74.2, 77.5, 67.7, 65.5),
    "PEP": (2516, 44, 44764, 0.184, 68.3, 70.0, 53.2, 57.1),
    "PFE": (2516, 40, 113288, 0.226, 59.2, 63.3, 56.3, 55.6),
    "PG": (2516, 61, 61423, 0.182, 67.5, 67.5, 58.7, 58.3),
    "TAP": (2516, 67, 16751, 0.282, 59.2, 58.3, 50.4, 52.4),
    "TSLA": (2516, 29, 368486, 0.557, 74.2, 72.5, 63.3, 61.1),
}

TABLE5_COLUMNS = (
    "trading_days", "jump_days", "avg_daily_observations", "annualized_volatility",
    "negative_m_1s", "negative_m_5s", "negative_w_1s", "negative_w_5s",
)


def table2() -> pd.DataFrame:
    """Table 2 in long form: setting, estimator, variance and the five statistics."""
    rows = [
        {"setting": setting, "estimator": estimator, "variance": kind,
         **{f"paper_{name}": value for name, value in zip(_STATS, values)}}
        for (setting, estimator), both in _TABLE2.items()
        for kind, values in zip(("infeasible", "feasible"), both)
    ]
    return pd.DataFrame(rows)


def table3() -> pd.DataFrame:
    """Table 3, one row per horizon."""
    columns = ["paper_true_mean", "paper_true_std", "paper_rmse_msle", "paper_rmse_le", "paper_re"]
    return pd.DataFrame(
        [[days, *values] for days, values in _TABLE3.items()], columns=["days", *columns],
    )


def table4() -> pd.DataFrame:
    """Table 4, one row per (noise, noise std, horizon)."""
    rows = [
        {"noise": noise, "noise_std": c.PERF_NOISE_STDS[i], "days": days, "paper_re": value}
        for noise, by_std in _TABLE4.items()
        for i, by_days in enumerate(by_std)
        for days, value in zip(c.PERF_DAYS, by_days)
    ]
    return pd.DataFrame(rows)


def table5() -> pd.DataFrame:
    """Table 5, one row per ticker."""
    return pd.DataFrame.from_dict(_TABLE5, orient="index", columns=list(TABLE5_COLUMNS))
