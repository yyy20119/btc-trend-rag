"""Fetch and cache historical Bitcoin OHLCV market data (incremental by default)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from .config import normalize_interval, settings

BINANCE_KLINES_URLS = [
    "https://api.binance.com/api/v3/klines",
    "https://data-api.binance.vision/api/v3/klines",
]
CRYPTOCOMPARE_DAILY_URL = "https://min-api.cryptocompare.com/data/v2/histoday"
BINANCE_BTC_LISTING_MS = int(datetime(2017, 8, 17, tzinfo=timezone.utc).timestamp() * 1000)


def get_cache_path(symbol: str | None = None, interval: str | None = None) -> Path:
    sym = (symbol or settings.symbol).upper()
    itv = normalize_interval(interval or settings.interval)
    settings.ensure_dirs()
    return settings.data_dir / f"{sym}_{itv}.csv"


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = out[col].astype(float)
    out = out[["date", "open", "high", "low", "close", "volume"]]
    return out.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)


def _merge_ohlcv(existing: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Merge cached rows with newly fetched rows; later rows win on the same date."""
    if existing is None or existing.empty:
        return _normalize_ohlcv(fresh)
    if fresh is None or fresh.empty:
        return _normalize_ohlcv(existing)
    combined = pd.concat([_normalize_ohlcv(existing), _normalize_ohlcv(fresh)], ignore_index=True)
    # keep last occurrence so refreshed/incomplete current candle overwrites cache
    combined = combined.drop_duplicates(subset=["date"], keep="last")
    return combined.sort_values("date").reset_index(drop=True)


def _fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    start_ms: Optional[int] = None,
    timeout: int = 15,
) -> pd.DataFrame:
    """Paginate Binance public klines endpoint (no API key required)."""
    cursor_ms = start_ms if start_ms is not None else BINANCE_BTC_LISTING_MS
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
    return _normalize_ohlcv(df[["date", "open", "high", "low", "close", "volume"]])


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
    return _normalize_ohlcv(pd.DataFrame(records))


def _load_cache(cache_path: Path) -> Optional[pd.DataFrame]:
    if not cache_path.exists():
        return None
    df = pd.read_csv(cache_path, parse_dates=["date"])
    if df.empty:
        return None
    return _normalize_ohlcv(df)


def _incremental_start_ms(cached: pd.DataFrame, interval: str) -> int:
    """Start from the last cached candle so the unfinished current bar can be refreshed."""
    last_ts = pd.Timestamp(cached["date"].iloc[-1]).to_pydatetime()
    # overlap one bar: for daily this rewrites today's incomplete candle
    if interval.endswith("d"):
        start = last_ts
    elif interval.endswith("h"):
        start = last_ts
    else:
        start = last_ts
    start_utc = start.replace(tzinfo=timezone.utc)
    return int(start_utc.timestamp() * 1000)


def _fetch_remote(
    symbol: str,
    interval: str,
    start_ms: Optional[int] = None,
) -> pd.DataFrame:
    errors: list[str] = []
    try:
        return _fetch_binance_klines(symbol=symbol, interval=interval, start_ms=start_ms)
    except Exception as exc:
        errors.append(f"Binance: {exc}")

    # CryptoCompare only supports daily and returns a recent window (not from start_ms).
    # Use it only for full/bootstrap fetches, or as a last-resort recent patch when cache exists.
    if interval == "1d":
        try:
            limit = 2000 if start_ms is None else 30
            return _fetch_cryptocompare_daily(limit_days=limit)
        except Exception as exc:
            errors.append(f"CryptoCompare: {exc}")

    raise RuntimeError("Unable to fetch BTC market data. Errors: " + "; ".join(errors))


def fetch_btc_history(
    symbol: str | None = None,
    interval: str | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load BTC OHLCV from cache, incrementally appending new bars when refreshing.

    - Default (`force_refresh=False`): if cache exists, return it as-is (offline-friendly).
    - `force_refresh=True` with cache: fetch from the last cached date onward, merge, save.
    - No cache / empty cache: full history fetch from listing date (or CryptoCompare fallback).
    """
    sym = (symbol or settings.symbol).upper()
    itv = normalize_interval(interval or settings.interval)
    cache_path = get_cache_path(sym, itv)
    cached = _load_cache(cache_path)

    if cached is not None and not force_refresh:
        return cached

    try:
        if cached is None:
            merged = _fetch_remote(sym, itv, start_ms=None)
        else:
            # Incremental: overlap the last bar so today's unfinished candle gets refreshed.
            start_ms = _incremental_start_ms(cached, itv)
            fresh = _fetch_remote(sym, itv, start_ms=start_ms)
            merged = _merge_ohlcv(cached, fresh)
    except Exception:
        if cached is not None:
            return cached
        raise

    if merged is None or merged.empty:
        if cached is not None:
            return cached
        raise RuntimeError("Unable to fetch BTC market data: empty result.")

    merged = _normalize_ohlcv(merged)
    merged.to_csv(cache_path, index=False)
    return merged
