"""End-to-end tests for the BTC Trend RAG pipeline using synthetic market data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.advisor import generate_investment_advice
from src.features import build_historical_windows
from src.rag_store import TrendRAGStore
from src.visualizer import plot_analog_comparison


def _make_synthetic_btc_df(n_days: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    # Synthetic cyclical trend + noise
    t = np.linspace(0, 8 * np.pi, n_days)
    base_curve = 30000.0 + 8000.0 * np.sin(t) + 1500.0 * np.cos(2.3 * t)
    noise = np.cumsum(rng.normal(0, 220, size=n_days))
    close = np.maximum(5000.0, base_curve + noise)
    open_p = close * (1.0 + rng.normal(0, 0.008, size=n_days))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0, 0.015, size=n_days)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0, 0.015, size=n_days)))
    volume = rng.uniform(15000, 60000, size=n_days)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def test_full_rag_pipeline(tmp_path: Path) -> None:
    df = _make_synthetic_btc_df(n_days=360)
    hist_windows, current_window = build_historical_windows(df, window_size=30, horizon_days=30, stride=3)

    assert len(hist_windows) > 50
    assert current_window.window_size == 30
    assert not current_window.future_returns

    store = TrendRAGStore(index_dir=tmp_path / "index")
    store.build(hist_windows, window_size=30, horizon_days=30)

    # Reload from disk to verify persistence
    reloaded = TrendRAGStore(index_dir=tmp_path / "index")
    reloaded.load(window_size=30, horizon_days=30)

    matches = reloaded.retrieve(current_window, top_k=5, min_gap_days=21, use_dtw_rerank=True)
    assert len(matches) == 5
    # Scores should be sorted descending
    scores = [m.combined_score for m in matches]
    assert scores == sorted(scores, reverse=True)

    # Verify advice generation (statistical fallback)
    result = generate_investment_advice(current_window, matches, use_llm=False)
    assert result["mode"] == "statistical_fallback"
    assert "历史走势参考" in result["advice"]
    assert "30d" in result["stats"].horizons

    # Verify chart rendering
    chart_path = plot_analog_comparison(current_window, matches, output_path=tmp_path / "chart.png")
    assert chart_path.exists()
    assert chart_path.stat().st_size > 1000
