"""Visualization utilities: plot current BTC trajectory vs retrieved historical analogs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .config import bars_per_day, normalize_interval, settings
from .features import TrendWindow
from .rag_store import RetrievalMatch

matplotlib.use("Agg")


def _window_label(bar_count: int, interval: str) -> str:
    itv = normalize_interval(interval)
    bpd = bars_per_day(itv)
    if itv == "1d":
        return f"{bar_count}D"
    approx_days = bar_count / bpd
    return f"{bar_count}×{itv}≈{approx_days:.1f}D"


def plot_analog_comparison(
    current: TrendWindow,
    matches: list[RetrievalMatch],
    output_path: Optional[Path] = None,
    interval: str = "1d",
) -> Path:
    """Plot normalized current curve against top-K historical analogs and their forward paths."""
    settings.ensure_dirs()
    itv = normalize_interval(interval)
    # Avoid colons in filenames for intraday end stamps
    safe_end = current.end_date.replace(":", "").replace(" ", "_")
    save_path = output_path or (settings.output_dir / f"btc_rag_{itv}_{safe_end}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=150)

    w_len = len(current.normalized_closes)
    x_hist = np.arange(-(w_len - 1), 1)  # -(W-1) ... 0 (today)

    # Re-base curves to 0% at day 0 so historical forward paths radiate cleanly from 0%
    def rebase_to_day0(norm_closes: list[float], future_path: list[float] | None = None):
        arr = np.asarray(norm_closes, dtype=float)
        base_factor = 1.0 + arr[-1] / 100.0
        hist_rebased = ((1.0 + arr / 100.0) / base_factor - 1.0) * 100.0
        if future_path:
            fut = np.asarray(future_path, dtype=float)
            return hist_rebased, fut
        return hist_rebased, None

    colors = ["#4cc9f0", "#f72585", "#72efdd", "#ffd166", "#b5179e", "#80ed99", "#ff9f1c"]
    future_matrix: list[np.ndarray] = []

    for idx, m in enumerate(matches):
        w = m.window
        hist_y, fut_y = rebase_to_day0(w.normalized_closes, w.future_normalized_path)
        color = colors[idx % len(colors)]
        label = f"#{idx + 1} {w.start_date} ~ {w.end_date} (Sim {m.combined_score:.0%})"

        if fut_y is not None and len(fut_y) > 0:
            x_fut = np.arange(0, len(fut_y) + 1)
            y_fut_full = np.concatenate([[0.0], fut_y])
            ax.plot(x_hist, hist_y, color=color, alpha=0.55, linewidth=1.6, linestyle="-")
            ax.plot(x_fut, y_fut_full, color=color, alpha=0.85, linewidth=1.8, linestyle="--", label=label)
            future_matrix.append(y_fut_full)
        else:
            ax.plot(x_hist, hist_y, color=color, alpha=0.65, linewidth=1.6, label=label)

    # Shaded range and median forward projection across retrieved analogs
    if future_matrix:
        min_len = min(len(arr) for arr in future_matrix)
        stacked = np.vstack([arr[:min_len] for arr in future_matrix])
        x_proj = np.arange(0, min_len)
        median_path = np.median(stacked, axis=0)
        low_path = np.min(stacked, axis=0)
        high_path = np.max(stacked, axis=0)

        ax.fill_between(x_proj, low_path, high_path, color="#00f5d4", alpha=0.10, label="Historical Range")
        ax.plot(x_proj, median_path, color="#00f5d4", linewidth=2.6, linestyle="-", label="Historical Median Path")

    # Current price curve highlighted on top
    curr_y, _ = rebase_to_day0(current.normalized_closes)
    ax.plot(
        x_hist,
        curr_y,
        color="#ffffff",
        linewidth=3.0,
        label=f"Current ({current.start_date} ~ {current.end_date}, ${current.end_price:,.0f})",
        zorder=10,
    )

    ax.axvline(0, color="#ffbe0b", linestyle=":", linewidth=1.6, alpha=0.9)
    ax.axhline(0, color="#888888", linestyle="-", linewidth=0.8, alpha=0.5)
    now_label = "Now (Bar 0)" if itv != "1d" else "Today (Day 0)"
    ax.text(0.4, ax.get_ylim()[1] * 0.90, now_label, color="#ffbe0b", fontsize=9, fontweight="bold")

    pattern_label = _window_label(w_len, itv)
    ax.set_title(
        f"BTC Price Trend RAG: Current {pattern_label} Pattern vs Top-{len(matches)} Historical Analogs",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    if itv == "1d":
        ax.set_xlabel(
            "Days Relative to Window End (Negative = Past Pattern, Positive = Subsequent Outcome)",
            fontsize=10,
        )
        ax.set_ylabel("Return Relative to Day 0 (%)", fontsize=10)
    else:
        ax.set_xlabel(
            f"Bars ({itv}) Relative to Window End (Negative = Past Pattern, Positive = Subsequent Outcome)",
            fontsize=10,
        )
        ax.set_ylabel("Return Relative to Bar 0 (%)", fontsize=10)
    ax.grid(True, alpha=0.18, linestyle="--")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.35)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
