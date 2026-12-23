"""Experiment 3: MSLE estimates of the leverage effect for 30 U.S. assets (Section 6, Table 5, Figures 2-4)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader as dl
from src import config as c
from src import empirical, reference
from src.intraday import universal_threshold
from src.montecarlo import parallel_map

RESULTS = Path("results")
SERIES_DIR = dl.CACHE_DIR / "estimates"  # per-period estimates stay outside the repository
NEGATIVE_COLUMNS = {("M", 1): "negative_m_1s", ("M", 5): "negative_m_5s",
                    ("W", 1): "negative_w_1s", ("W", 5): "negative_w_5s"}


def sample_years(ticker: str, first_year: int, last_year: int) -> range:
    """Calendar years of one asset inside the sample."""
    return range(max(first_year, c.LATE_START_YEARS.get(ticker, first_year)), last_year + 1)


def process_asset(job: tuple[str, int, int, np.ndarray, int | None]) -> tuple[dict, list[dict]]:
    """Summary statistics and per-period estimates of one asset."""
    ticker, first_year, last_year, calendar, max_scales = job
    records: list[empirical.DayRecord] = []
    for year in sample_years(ticker, first_year, last_year):
        records.extend(empirical.prepare_days(dl.load_second_year(ticker, year)))
    rows = empirical.estimate_asset(records, calendar, max_scales=max_scales)
    flags = empirical.jump_flags(records)
    threshold = universal_threshold(len(records))
    sensitivity = np.array([record.jump_sensitivity for record in records])
    summary = {
        "ticker": ticker,
        "group": "ETF" if ticker in c.ETFS else "stock",
        "trading_days": len(records),
        "jump_days": int(flags.sum()),
        "avg_daily_observations": float(np.mean([record.trades for record in records])),
        "avg_daily_volume": float(np.mean([record.volume for record in records])),
    }
    for column, theta in enumerate(c.JUMP_THETA_SENSITIVITY):
        summary[f"jump_days_theta_{theta:g}"] = int((sensitivity[:, column] < -threshold).sum())
    print(f"{ticker}: {len(records)} days, {summary['jump_days']} jump days, {len(rows)} estimates", flush=True)
    return summary, [{"ticker": ticker, **row} for row in rows]


def annualized_volatility(closes: pd.DataFrame) -> pd.Series:
    """Standard deviation of daily close-to-close log returns times sqrt(252), per ticker."""
    ordered = closes.sort_values(["ticker", "date"])
    returns = np.log(ordered["close"]).groupby(ordered["ticker"]).diff()
    return returns.groupby(ordered["ticker"]).std() * np.sqrt(c.TRADING_DAYS_PER_YEAR)


def asset_table(summaries: list[dict], estimates: pd.DataFrame, volatility: pd.Series) -> pd.DataFrame:
    """Table 5: per-asset statistics and percentages of negative estimates next to the paper's."""
    table = pd.DataFrame(summaries).set_index("ticker")
    table["annualized_volatility"] = volatility.reindex(table.index)
    negative = estimates.assign(negative=estimates["estimate"] < 0)
    for (horizon, step), column in NEGATIVE_COLUMNS.items():
        part = negative[(negative["horizon"] == horizon) & (negative["step"] == step)]
        table[column] = 100.0 * part.groupby("ticker")["negative"].mean()
    paper = reference.table5().add_prefix("paper_")
    return table.join(paper, how="left").rename_axis("ticker").reset_index()


def interval_table(estimates: pd.DataFrame) -> pd.DataFrame:
    """Sign and pointwise 95% interval shares pooled over assets and periods."""
    half = c.CONFIDENCE_Z * estimates["standard_error"]
    flagged = estimates.assign(
        negative=estimates["estimate"] < 0,
        includes_zero=estimates["estimate"].abs() <= half,
        below_zero=estimates["estimate"] + half < 0,
        above_zero=estimates["estimate"] - half > 0,
    )
    grouped = flagged.groupby(["horizon", "step"])
    table = 100.0 * grouped[["negative", "includes_zero", "below_zero", "above_zero"]].mean()
    table.columns = [f"percent_{name}" for name in table.columns]
    table["estimates"] = grouped.size()
    table["median_scale_index"] = grouped["scale_index"].median()
    table["percent_spacing_3"] = 100.0 * grouped["spacing"].apply(lambda d: (d == 3).mean())
    return table.reset_index()


def episode_flags(estimates: pd.DataFrame) -> dict[str, dict[str, bool]]:
    """Whether the AMZN monthly 1-second estimate of the highlighted months is below zero."""
    part = estimates[(estimates["ticker"] == "AMZN") & (estimates["horizon"] == "M") & (estimates["step"] == 1)]
    flags = {}
    for month in c.AMZN_EPISODES:
        row = part[part["period"] == int(month.replace("-", ""))]
        if len(row) != 1:
            continue
        estimate, error = row["estimate"].iloc[0], row["standard_error"].iloc[0]
        flags[month] = {
            "negative": bool(estimate < 0),
            "interval_below_zero": bool(estimate + c.CONFIDENCE_Z * error < 0),
        }
    return flags


def plot_asset(estimates: pd.DataFrame, ticker: str, horizon: str, path: Path) -> None:
    """Estimates with pointwise 95% intervals over time, one panel per sampling interval."""
    part = estimates[(estimates["ticker"] == ticker) & (estimates["horizon"] == horizon)]
    figure, axes = plt.subplots(len(c.FREQUENCIES), 1, figsize=(12, 7), sharex=True, squeeze=False)
    for axis, step in zip(axes[:, 0], c.FREQUENCIES):
        line = part[part["step"] == step].sort_values("period")
        dates = pd.to_datetime(line["month"].astype(str), format="%Y%m")
        if horizon == "W":
            dates = dates + pd.to_timedelta(line.groupby("month").cumcount() * 6, unit="D")
        half = c.CONFIDENCE_Z * line["standard_error"]
        axis.fill_between(dates, line["estimate"] - half, line["estimate"] + half, alpha=0.3, label="95% interval")
        axis.plot(dates, line["estimate"], lw=0.9, label="MSLE")
        axis.axhline(0.0, color="black", lw=0.7)
        axis.set_title(f"{step}-second returns")
        axis.set_ylabel("leverage effect")
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("date")
    label = "monthly" if horizon == "M" else "five-trading-day"
    figure.suptitle(f"{ticker}: {label} MSLE estimates")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_figure4(table: pd.DataFrame, path: Path) -> None:
    """Stocks by volume and volatility; size = observations, colour = share negative (M, 1-second)."""
    stocks = table[table["group"] == "stock"]
    figure, axis = plt.subplots(figsize=(9, 6))
    sizes = 1500 * stocks["avg_daily_observations"] / stocks["avg_daily_observations"].max()
    points = axis.scatter(stocks["avg_daily_volume"], stocks["annualized_volatility"],
                          s=sizes, c=stocks["negative_m_1s"], cmap="viridis", alpha=0.8)
    for row in stocks.itertuples():
        axis.annotate(row.ticker, (row.avg_daily_volume, row.annualized_volatility), fontsize=8)
    axis.set_xscale("log")
    axis.set_xlabel("average daily volume (shares)")
    axis.set_ylabel("annualized volatility")
    axis.set_title("Individual stocks (circle size: average daily observations)")
    figure.colorbar(points, label="% negative monthly 1-second estimates")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def run(
    tickers: tuple[str, ...] = c.ETFS + c.STOCKS,
    first_year: int = c.SAMPLE_FIRST_YEAR,
    last_year: int = c.SAMPLE_LAST_YEAR,
    results_dir: Path = RESULTS,
    max_scales: int | None = c.EMPIRICAL_MAX_SCALES,
) -> None:
    """Estimate every asset and write Table 5, interval shares and figures."""
    started = time.time()
    results_dir.mkdir(exist_ok=True)
    start, end = f"{first_year}-01-01", f"{last_year}-12-31"
    closes, details = dl.load_daily(list(tickers), start, end)
    calendar = np.unique(np.concatenate([
        dl.load_second_year("SPY", year)["day"] for year in range(first_year, last_year + 1)
    ]))
    jobs = [(ticker, first_year, last_year, calendar, max_scales) for ticker in tickers]
    results = parallel_map(process_asset, jobs)
    summaries = [summary for summary, _ in results]
    estimates = pd.DataFrame([row for _, rows in results for row in rows])
    SERIES_DIR.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(SERIES_DIR / f"estimates_{first_year}_{last_year}.csv.gz", index=False)

    table = asset_table(summaries, estimates, annualized_volatility(closes))
    table.to_csv(results_dir / "exp3_table5.csv", index=False, float_format="%.6g")
    interval_table(estimates).to_csv(results_dir / "exp3_intervals.csv", index=False, float_format="%.6g")
    for horizon, name in (("M", "monthly"), ("W", "five_day")):
        if "AMZN" in tickers:
            plot_asset(estimates, "AMZN", horizon, results_dir / f"exp3_amzn_{name}.png")
    if any(ticker in c.STOCKS for ticker in tickers):
        plot_figure4(table, results_dir / "exp3_figure4.png")
    asset_days = int(table["trading_days"].sum())
    jump_days = int(table["jump_days"].sum())
    metadata = {
        "sample": [start, end],
        "realized_days": [int(calendar.min()), int(calendar.max())],
        "trading_days": int(len(calendar)),
        "assets": len(tickers),
        "asset_days": asset_days,
        "jump_asset_days": jump_days,
        "jump_percent": round(100.0 * jump_days / asset_days, 3),
        "jump_asset_days_by_theta": {
            f"{theta:g}": int(table[f"jump_days_theta_{theta:g}"].sum()) for theta in c.JUMP_THETA_SENSITIVITY
        },
        "estimates": int(len(estimates)),
        "max_scales": max_scales,
        "amzn_episodes": episode_flags(estimates),
        "intraday_source": "Massive REST one-second aggregates (split-adjusted), regular trading hours",
        "daily_source": {item["ticker"]: item.get("data_source") for item in details},
        "runtime_seconds": round(time.time() - started, 1),
    }
    (results_dir / "exp3_run.json").write_text(json.dumps(metadata, indent=2))
    print(table.to_string(index=False))
    print(json.dumps(metadata, indent=2))


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", nargs="+", default=list(c.ETFS + c.STOCKS))
    parser.add_argument("--first-year", type=int, default=c.SAMPLE_FIRST_YEAR)
    parser.add_argument("--last-year", type=int, default=c.SAMPLE_LAST_YEAR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--full", action="store_true", help="use every scale of each interval (slower)")
    args = parser.parse_args()
    max_scales = c.EMPIRICAL_MAX_SCALES_PAPER if args.full else c.EMPIRICAL_MAX_SCALES
    run(tuple(args.tickers), args.first_year, args.last_year, args.results_dir, max_scales)


if __name__ == "__main__":
    main()
