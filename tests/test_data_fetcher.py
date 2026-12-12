"""Unit tests for incremental OHLCV cache merge (no network)."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src import data_fetcher


def _ohlcv(dates: list[str], close_base: float = 100.0) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(dates):
        c = close_base + i
        rows.append({"date": d, "open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 10.0 + i})
    return pd.DataFrame(rows)


def test_merge_keeps_latest_on_same_date():
    existing = _ohlcv(["2024-01-01", "2024-01-02"], close_base=100)
    fresh = _ohlcv(["2024-01-02", "2024-01-03"], close_base=200)
    merged = data_fetcher._merge_ohlcv(existing, fresh)
    assert list(merged["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-02", "2024-01-03"]
    # overlapping 2024-01-02 should take fresh close (close_base=200 → first row)
    row = merged.loc[merged["date"].dt.strftime("%Y-%m-%d") == "2024-01-02", "close"]
    assert float(row.iloc[0]) == 200.0


def test_incremental_start_ms_uses_last_cached_bar():
    cached = _ohlcv(["2024-01-01", "2024-01-02"])
    cached["date"] = pd.to_datetime(cached["date"])
    start_ms = data_fetcher._incremental_start_ms(cached, "1d")
    expected = int(datetime(2024, 1, 2, tzinfo=timezone.utc).timestamp() * 1000)
    assert start_ms == expected


def test_force_refresh_fetches_from_last_date(tmp_path, monkeypatch):
    cache = tmp_path / "BTCUSDT_1d.csv"
    cached = _ohlcv(["2024-01-01", "2024-01-02"])
    cached.to_csv(cache, index=False)

    captured: dict = {}

    def fake_remote(symbol, interval, start_ms=None):
        captured["start_ms"] = start_ms
        return _ohlcv(["2024-01-02", "2024-01-03", "2024-01-04"], close_base=300)

    monkeypatch.setattr(data_fetcher, "get_cache_path", lambda *a, **k: cache)
    monkeypatch.setattr(data_fetcher, "_fetch_remote", fake_remote)

    out = data_fetcher.fetch_btc_history(force_refresh=True)
    assert captured["start_ms"] == int(datetime(2024, 1, 2, tzinfo=timezone.utc).timestamp() * 1000)
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    row = out.loc[out["date"].dt.strftime("%Y-%m-%d") == "2024-01-02", "close"]
    assert float(row.iloc[0]) == 300.0
    # cache rewritten
    disk = pd.read_csv(cache, parse_dates=["date"])
    assert len(disk) == 4


def test_default_reads_cache_without_network(tmp_path, monkeypatch):
    cache = tmp_path / "BTCUSDT_1d.csv"
    cached = _ohlcv(["2024-01-01", "2024-01-02"])
    cached.to_csv(cache, index=False)

    def boom(*a, **k):
        raise AssertionError("should not hit network")

    monkeypatch.setattr(data_fetcher, "get_cache_path", lambda *a, **k: cache)
    monkeypatch.setattr(data_fetcher, "_fetch_remote", boom)

    out = data_fetcher.fetch_btc_history(force_refresh=False)
    assert len(out) == 2
