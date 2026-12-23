"""Market data for the empirical study.

One-second trade bars come from the Massive REST API (second aggregates, built
from eligible trades) because the QuantX Dataloader serves no bars finer than one
minute. Daily bars come from the QuantX Dataloader REST API. All downloads are
cached outside the repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import orjson
import requests
from dotenv import load_dotenv

MASSIVE_ROOT = "https://api.massive.com"
DATALOADER_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
CACHE_DIR = Path(tempfile.gettempdir()) / "leverage_msle_cache"
RETRY_STATUSES = {429, 500, 502, 503, 504}
PAGE_LIMIT = 50000
SESSION_OPEN_SECOND = 9 * 3600 + 30 * 60
FULL_SESSION_SECONDS = 23400


class DataError(RuntimeError):
    """A failed request or a response that does not have the documented shape."""


def _require_key(name: str) -> str:
    load_dotenv()
    value = os.environ.get(name)
    if not value:
        raise DataError(f"{name} is not set")
    return value


def _get_with_retry(session: requests.Session, url: str, headers: dict[str, str]) -> dict:
    for attempt in range(6):
        try:
            response = session.get(url, headers=headers, timeout=180)
        except (requests.ConnectionError, requests.Timeout) as error:
            if attempt == 5:
                raise DataError(f"Massive request failed: {type(error).__name__}") from None
            time.sleep(2**attempt)
            continue
        if response.status_code == 200:
            return orjson.loads(response.content)
        if response.status_code not in RETRY_STATUSES or attempt == 5:
            raise DataError(f"Massive HTTP {response.status_code}: {response.text[:200]}")
        time.sleep(float(response.headers.get("Retry-After") or 2**attempt))
    raise DataError("unreachable")


def session_bars(results: list[dict]) -> pd.DataFrame:
    """Regular-hours rows (day, second since 09:30 ET, open, close, volume, trades)."""
    frame = pd.DataFrame.from_records(results, columns=["t", "o", "c", "v", "n"])
    local = pd.to_datetime(frame["t"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    second = local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second - SESSION_OPEN_SECOND
    keep = ((second >= 0) & (second < FULL_SESSION_SECONDS)).to_numpy()
    local = local[keep]
    return pd.DataFrame(
        {
            "day": (local.dt.year * 10000 + local.dt.month * 100 + local.dt.day).to_numpy(np.int32),
            "second": second[keep].to_numpy(np.int32),
            "open": frame["o"].to_numpy(np.float64)[keep],
            "close": frame["c"].to_numpy(np.float64)[keep],
            "volume": frame["v"].to_numpy(np.float64)[keep],
            "trades": frame["n"].fillna(0).to_numpy(np.int64)[keep],
        }
    )


def fetch_second_bars(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Download all regular-hours one-second bars of ``ticker`` in the inclusive window."""
    headers = {"Authorization": f"Bearer {_require_key('MASSIVE_API_KEY')}"}
    url = (
        f"{MASSIVE_ROOT}/v2/aggs/ticker/{ticker}/range/1/second/{start_date}/{end_date}"
        f"?adjusted=true&sort=asc&limit={PAGE_LIMIT}"
    )
    pages: list[pd.DataFrame] = []
    seen: set[str] = set()
    with requests.Session() as session:
        while url:
            if url in seen:
                raise DataError(f"{ticker}: repeated pagination cursor")
            seen.add(url)
            payload = _get_with_retry(session, url, headers)
            if payload.get("status") not in ("OK", "DELAYED"):
                raise DataError(f"{ticker}: unexpected status {payload.get('status')}")
            if payload.get("results"):
                pages.append(session_bars(payload["results"]))
            url = payload.get("next_url")
    if not pages:
        return session_bars([])
    return pd.concat(pages, ignore_index=True)


def pack_days(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compact per-day representation of one-second bars.

    Returns arrays ``day`` (yyyymmdd), ``offset`` (start of each day in the flat
    arrays, length days+1), ``second``, ``close``, ``first_open``, ``volume``
    (shares per day) and ``trades`` (transactions per day).
    """
    days, start = np.unique(bars["day"].to_numpy(), return_index=True)
    offsets = np.append(start, len(bars)).astype(np.int64)
    volume = bars.groupby("day", sort=True)["volume"].sum().to_numpy(np.float64)
    trades = bars.groupby("day", sort=True)["trades"].sum().to_numpy(np.int64)
    return {
        "day": days.astype(np.int32),
        "offset": offsets,
        "second": bars["second"].to_numpy().astype(np.uint16),
        "close": bars["close"].to_numpy().astype(np.float32),
        "first_open": bars["open"].to_numpy()[start].astype(np.float32),
        "volume": volume,
        "trades": trades,
    }


def load_second_year(ticker: str, year: int, end_date: str | None = None) -> dict[str, np.ndarray]:
    """Cached one-second bars of one ticker and calendar year (see :func:`pack_days`).

    ``end_date`` shortens the year (used for reduced test slices).
    """
    start = f"{year}-01-01"
    end = end_date or f"{year}-12-31"
    path = CACHE_DIR / "seconds" / f"{ticker}_{start}_{end}.npz"
    if path.exists():
        with np.load(path) as stored:
            return {name: stored[name] for name in stored.files}
    bounds = pd.date_range(start, end, freq="MS").strftime("%Y-%m-%d").tolist()
    bounds.append((pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    packed = []
    for first, following in zip(bounds[:-1], bounds[1:]):
        last = (pd.Timestamp(following) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        bars = fetch_second_bars(ticker, first, last)
        if len(bars):
            packed.append(pack_days(bars))
    result = concat_packed(packed)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part.npz")
    np.savez_compressed(partial, **result)
    partial.replace(path)
    return result


def concat_packed(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate :func:`pack_days` results of consecutive periods."""
    if not parts:
        return pack_days(session_bars([]))
    result = {
        name: np.concatenate([part[name] for part in parts])
        for name in ("day", "second", "close", "first_open", "volume", "trades")
    }
    shifts = np.cumsum([0] + [len(part["close"]) for part in parts])
    result["offset"] = np.concatenate(
        [part["offset"][:-1] + shift for part, shift in zip(parts, shifts[:-1])] + [shifts[-1:]]
    )
    return result


def load_daily(tickers: list[str], start_date: str, end_date: str) -> tuple[pd.DataFrame, list[dict]]:
    """Dividend-adjusted daily closes and ``ticker_details`` from the QuantX Dataloader."""
    request = {
        "tickers": tickers,
        "timeframe": "1d",
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": True,
        "yahoo_backstop": True,
    }
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    bars_path = CACHE_DIR / "daily" / f"{key}.csv.gz"
    meta_path = bars_path.with_suffix(".json")
    if bars_path.exists() and meta_path.exists():
        return pd.read_csv(bars_path, parse_dates=["date"]), json.loads(meta_path.read_text())
    frames, details = [], []
    for first in range(0, len(tickers), 5):
        batch_frame, batch_details = _dataloader_batch({**request, "tickers": tickers[first:first + 5]})
        frames.append(batch_frame)
        details.extend(batch_details)
    bars = pd.concat(frames, ignore_index=True)
    bars_path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(details, default=str))
    return bars, details


def _dataloader_call(method: str, route: str, body: dict | None = None) -> dict:
    headers = {"Authorization": f"Bearer {_require_key('DATALOADER_API_KEY')}"}
    if route == "/fetch-ohlcvs":
        headers["X-Massive-Api-Key"] = _require_key("MASSIVE_API_KEY")
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(method, DATALOADER_ROOT + route, json=body, headers=headers, timeout=900)
        if response.status_code not in {429, 503, 504} or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        raise DataError(f"Dataloader {route}: HTTP {response.status_code} {response.text[:300]}")
    return orjson.loads(response.content)


def _dataloader_batch(request: dict) -> tuple[pd.DataFrame, list[dict]]:
    result = _dataloader_call("POST", "/fetch-ohlcvs", request)["result"]
    details = result.get("ticker_details") or []
    failed = {d["ticker"]: d["error"].get("message") for d in details if d.get("error")}
    if failed:
        raise DataError(f"Dataloader could not load: {failed}")
    if result.get("data_stored"):
        export = _dataloader_call("POST", "/save-dataframe", {
            "result_id": result["result_id"], "ticker": "batch", "dataset_name": "ohlcv",
            "timeframe": request["timeframe"], "start_date": request["start_date"],
            "end_date": request["end_date"], "file_format": "csv", "data_kind": "ohlcv",
        })
        link = _dataloader_call("GET", f"/artifacts/{export['result']['artifact_id']}/download")
        download = requests.get(link["result"]["url"], timeout=600)
        download.raise_for_status()
        wide = pd.read_csv(pd.io.common.BytesIO(download.content))
    else:
        wide = pd.DataFrame(result["ohlcv_df"]["rows"])
    stamps = pd.to_datetime(wide["timestamp"], utc=True).dt.tz_convert("America/New_York")
    frames = []
    for detail in details:
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        names = (f"{ticker}_close", f"{alias}_close", "close")
        column = next((name for name in names if name in wide.columns), None)
        volume = next((n.replace("close", "volume") for n in names if n in wide.columns), None)
        if column is None:
            raise DataError(f"{ticker}: no close column in the Dataloader answer")
        frame = pd.DataFrame({
            "date": stamps.dt.normalize().dt.tz_localize(None), "ticker": ticker,
            "close": wide[column], "volume": wide[volume],
        })
        frames.append(frame.dropna(subset=["close"]))
    return pd.concat(frames, ignore_index=True), details
