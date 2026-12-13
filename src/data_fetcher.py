"""Fetch and cache historical Bitcoin OHLCV market data (incremental by default)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from .config import normalize_interval, settings

# Prefer data-api.binance.vision first: api.binance.com often times out / rate-limits in CN
# and an empty/short page was previously treated as end-of-history (e.g. 1h cache stuck in 2019).
BINANCE_KLINES_URLS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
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
    timeout: int = 30,
) -> pd.DataFrame:
    """Paginate Binance public klines endpoint (no API key required).

    Accumulates pages across endpoint failover so a mid-history timeout/empty
    response on one host does not truncate the series.
    """
    cursor_ms = start_ms if start_ms is not None else BINANCE_BTC_LISTING_MS
    now_ms = int(time.time() * 1000)
    # Only treat a short/empty page as EOF when the cursor is already near "now".
    near_now_ms = 2 * 24 * 3600 * 1000

    all_rows: list[list] = []
    last_error: Optional[Exception] = None
    url_count = len(BINANCE_KLINES_URLS)
    url_idx = 0
    failures_at_cursor = 0
    max_failures_at_cursor = max(6, url_count * 3)

    while cursor_ms < now_ms:
        base_url = BINANCE_KLINES_URLS[url_idx]
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor_ms,
            "limit": 1000,
        }
        try:
            resp = requests.get(base_url, params=params, timeout=timeout)
            resp.raise_for_status()
            batch = resp.json()
            if not isinstance(batch, list):
                raise RuntimeError(f"Unexpected Binance payload type: {type(batch)}")
            if not batch:
                raise RuntimeError(f"Empty kline page from {base_url} at cursor={cursor_ms}")

            last_open_time = int(batch[-1][0])
            if last_open_time <= cursor_ms:
                break

            all_rows.extend(batch)
            cursor_ms = last_open_time + 1
            failures_at_cursor = 0

            if len(batch) < 1000:
                # Genuine tail near present; mid-history short pages are treated as transient.
                if now_ms - last_open_time <= near_now_ms:
                    break
                raise RuntimeError(
                    f"Premature short page ({len(batch)}) far from now at {last_open_time}"
                )
            time.sleep(0.05)
        except Exception as exc:
            last_error = exc
            failures_at_cursor += 1
            if failures_at_cursor >= max_failures_at_cursor:
                if all_rows and (now_ms - cursor_ms) <= near_now_ms:
                    break
                raise RuntimeError(
                    f"Failed to fetch klines from Binance near cursor={cursor_ms}: {last_error}"
                ) from last_error
            url_idx = (url_idx + 1) % url_count
            time.sleep(min(2.0, 0.25 * failures_at_cursor))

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
