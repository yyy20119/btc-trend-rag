"""FAISS coarse candidate search tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import build_historical_windows
from src.rag_store import TrendRAGStore, _dtw_distances, faiss_available


def _make_df(n_days: int = 280) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    t = np.linspace(0, 6 * np.pi, n_days)
    close = np.maximum(8000.0, 28000 + 5000 * np.sin(t) + np.cumsum(rng.normal(0, 180, n_days)))
    open_p = close * (1.0 + rng.normal(0, 0.005, n_days))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0, 0.01, n_days)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0, 0.01, n_days)))
    volume = rng.uniform(10000, 50000, n_days)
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


def test_faiss_wired_on_build_load(tmp_path: Path) -> None:
    df = _make_df()
    hist, current = build_historical_windows(df, window_size=30, horizon_days=30, stride=5)

    store = TrendRAGStore(index_dir=tmp_path / "index")
    store.build(hist, window_size=30, horizon_days=30, interval="1d")

    if faiss_available():
        assert store._faiss_shape is not None
        assert store._faiss_text is not None

    reloaded = TrendRAGStore(index_dir=tmp_path / "index")
    reloaded.load(window_size=30, horizon_days=30, interval="1d")
    matches = reloaded.retrieve(current, top_k=3, min_gap_days=14, use_dtw_rerank=True)
    assert len(matches) == 3
    if faiss_available():
        assert reloaded._candidate_backend == "faiss"


def _reference_dtw(left: np.ndarray, right: np.ndarray) -> float:
    n, m = len(left), len(right)
    table = np.full((n + 1, m + 1), np.inf)
    table[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(float(left[i - 1]) - float(right[j - 1]))
            table[i, j] = cost + min(table[i - 1, j], table[i, j - 1], table[i - 1, j - 1])
    return float(table[n, m] / max(n, m))


def test_batched_dtw_matches_the_pairwise_recurrence():
    rng = np.random.default_rng(0)
    query = rng.normal(size=36)
    rows = rng.normal(size=(6, 36))
    batched = _dtw_distances(query, rows)
    single = [_reference_dtw(query, row) for row in rows]
    assert np.allclose(batched, single)
