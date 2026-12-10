"""Fetch and cache historical Bitcoin OHLCV market data."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from .config import settings

BINANCE_KLINES_URLS = [
    "https://api.binance.com/api/v3/klines",
    "https://data-api.binance.vision/api/v3/klines",
]
CRYPTOCOMPARE_DAILY_URL = "https://min-api.cryptocompare.com/data/v2/histoday"


def get_cache_path(symbol: str | None = None, interval: str | None = None) -> Path:
    sym = (symbol or settings.symbol).upper()
    itv = (interval or settings.interval).lower()
    settings.ensure_dirs()
    return settings.data_dir / f"{sym}_{itv}.csv"


def _fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    start_ms: Optional[int] = None,
    timeout: int = 15,
) -> pd.DataFrame:
    """Paginate Binance public klines endpoint (no API key required)."""
    # Default start: 2017-08-17 (Binance BTCUSDT listing)
    cursor_ms = start_ms if start_ms is not None else int(datetime(2017, 8, 17, tzinfo=timezone.utc).timestamp() * 1000)
    now_ms = int(time.time() * 1000)

    all_rows: list[list] = []
    last_error: Optional[Exception] = None

    for base_url in BINANCE_KLINES_URLS:
        all_rows.clear()
        current_start = cursor_ms
        try:
            while current_start < now_ms:
                params = {
                    "symbol": symbol,
                    "interval": interval,
                    "startTime": current_start,
                    "limit": 1000,
                }
                resp = requests.get(base_url, params=params, timeout=timeout)
                resp.raise_for_status()
                batch = resp.json()
                if not batch:
                    break
                all_rows.extend(batch)
                last_open_time = int(batch[-1][0])
                if len(batch) < 1000 or last_open_time <= current_start:
                    break
                current_start = last_open_time + 1
                time.sleep(0.1)

            if all_rows:
                break
        except Exception as exc:
            last_error = exc
            continue

    if not all_rows:
        raise RuntimeError(f"Failed to fetch klines from Binance: {last_error}")

    df = pd.DataFrame(
        all_rows,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df = df[["date", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def _fetch_cryptocompare_daily(limit_days: int = 2000, timeout: int = 15) -> pd.DataFrame:
    """Fallback public daily BTC/USD OHLCV fetcher via CryptoCompare."""
    params = {"fsym": "BTC", "tsym": "USD", "limit": min(limit_days, 2000)}
    resp = requests.get(CRYPTOCOMPARE_DAILY_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("Data", {}).get("Data", [])
    if not rows:
        raise RuntimeError("CryptoCompare returned empty data.")

    records = []
    for row in rows:
        if row.get("close", 0) <= 0:
            continue
        records.append(
            {
                "date": datetime.fromtimestamp(row["time"], tz=timezone.utc).replace(tzinfo=None),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volumefrom", 0.0)),
            }
        )
    df = pd.DataFrame(records)
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def fetch_btc_history(
    symbol: str | None = None,
    interval: str | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load BTC historical OHLCV from cache or fetch from public exchange APIs."""
    sym = (symbol or settings.symbol).upper()
    itv = (interval or settings.interval).lower()
    cache_path = get_cache_path(sym, itv)

    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, parse_dates=["date"])
        df = df.sort_values("date").reset_index(drop=True)
        return df

    # Fetch fresh data
    df: Optional[pd.DataFrame] = None
    errors: list[str] = []

    try:
        df = _fetch_binance_klines(symbol=sym, interval=itv)
    except Exception as exc:
        errors.append(f"Binance: {exc}")

    if df is None and itv == "1d":
        try:
            df = _fetch_cryptocompare_daily(limit_days=2000)
        except Exception as exc:
            errors.append(f"CryptoCompare: {exc}")

    if df is None or df.empty:
        if cache_path.exists():
            # Fall back to existing cache if network failed
            df = pd.read_csv(cache_path, parse_dates=["date"])
            return df.sort_values("date").reset_index(drop=True)
        raise RuntimeError("Unable to fetch BTC market data. Errors: " + "; ".join(errors))

    df.to_csv(cache_path, index=False)
    return df
