"""Smoke tests for multi-interval windowing and index isolation."""

from __future__ import annotations

from pathlib import Path

from src.config import bars_per_day, interval_defaults, normalize_interval
from src.features import build_historical_windows
from src.rag_store import TrendRAGStore
from tests.test_pipeline import _make_synthetic_btc_df


def test_supported_intraday_defaults():
    assert normalize_interval("1h") == "1h"
    assert normalize_interval("15m") == "15m"
    assert bars_per_day("1h") == 24
    assert bars_per_day("15m") == 96
    assert interval_defaults("1h")["window_size"] == 168
    assert interval_defaults("15m")["window_size"] == 192


def test_4h_windows_expose_calendar_horizons():
    # Treat synthetic daily-like rows as 4h bars; need enough length for 42+180.
    df = _make_synthetic_btc_df(n_days=800)
    hist, current = build_historical_windows(
        df,
        window_size=42,
        horizon_days=180,
        stride=6,
        interval="4h",
    )
    assert current.window_size == 42
    assert "4h" in current.summary_text
    assert len(hist) > 10
    assert "7d" in hist[0].future_returns
    assert "14d" in hist[0].future_returns
    assert "30d" in hist[0].future_returns
    assert ":" in current.end_date  # intraday timestamps include HH:MM


def test_1h_and_15m_window_labels():
    # min length must cover window + calendar 30d forward (30 * bars_per_day).
    df_1h = _make_synthetic_btc_df(n_days=1200)
    _, current_1h = build_historical_windows(
        df_1h,
        window_size=168,
        horizon_days=720,
        stride=48,
        interval="1h",
    )
    assert "1h" in current_1h.summary_text
    assert ":" in current_1h.end_date

    df_15m = _make_synthetic_btc_df(n_days=3600)
    _, current_15m = build_historical_windows(
        df_15m,
        window_size=192,
        horizon_days=2880,
        stride=192,
        interval="15m",
    )
    assert "15m" in current_15m.summary_text
    assert ":" in current_15m.end_date


def test_index_paths_isolated_by_interval(tmp_path: Path):
    df = _make_synthetic_btc_df(n_days=400)
    hist, _ = build_historical_windows(df, window_size=30, horizon_days=30, stride=5, interval="1d")
    store = TrendRAGStore(index_dir=tmp_path / "index")
    store.build(hist, window_size=30, horizon_days=30, interval="1d")

    assert store.exists(30, 30, interval="1d")
    assert not store.exists(30, 30, interval="4h")

    hist4, _ = build_historical_windows(df, window_size=42, horizon_days=180, stride=12, interval="4h")
    store.build(hist4, window_size=42, horizon_days=180, interval="4h")
    assert store.exists(42, 180, interval="4h")
    assert (tmp_path / "index" / "btc_4h_w42_h180_meta.json").exists()
    assert (tmp_path / "index" / "btc_1d_w30_h30_meta.json").exists()

    df_1h = _make_synthetic_btc_df(n_days=1200)
    hist1h, _ = build_historical_windows(df_1h, window_size=168, horizon_days=720, stride=48, interval="1h")
    store.build(hist1h, window_size=168, horizon_days=720, interval="1h")
    assert store.exists(168, 720, interval="1h")
    assert (tmp_path / "index" / "btc_1h_w168_h720_meta.json").exists()
