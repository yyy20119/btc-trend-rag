"""Technical indicator computation and sliding window feature extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import bars_per_day, normalize_interval


@dataclass
class TrendWindow:
    """Represents a historical or current Bitcoin price trend window."""

    window_id: str
    start_date: str
    end_date: str
    window_size: int
    start_price: float
    end_price: float
    period_return_pct: float
    max_drawdown_pct: float
    volatility_pct: float
    rsi_end: float
    macd_hist_end: float
    ma20_dist_pct: float
    ma50_dist_pct: float
    ma200_dist_pct: float
    bb_position: float
    volume_ratio: float
    regime_label: str
    normalized_closes: list[float]  # percentage return curve relative to window start
    shape_vector: list[float]       # L2-ready quantitative vector for similarity search
    summary_text: str               # Rich text description for RAG context & semantic search
    # Forward outcome metrics (None for the current query window)
    future_returns: dict[str, float] = field(default_factory=dict)
    future_normalized_path: list[float] = field(default_factory=list)
    future_max_upside_pct: float | None = None
    future_max_drawdown_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "window_size": self.window_size,
            "start_price": self.start_price,
            "end_price": self.end_price,
            "period_return_pct": self.period_return_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "volatility_pct": self.volatility_pct,
            "rsi_end": self.rsi_end,
            "macd_hist_end": self.macd_hist_end,
            "ma20_dist_pct": self.ma20_dist_pct,
            "ma50_dist_pct": self.ma50_dist_pct,
            "ma200_dist_pct": self.ma200_dist_pct,
            "bb_position": self.bb_position,
            "volume_ratio": self.volume_ratio,
            "regime_label": self.regime_label,
            "normalized_closes": self.normalized_closes,
            "shape_vector": self.shape_vector,
            "summary_text": self.summary_text,
            "future_returns": self.future_returns,
            "future_normalized_path": self.future_normalized_path,
            "future_max_upside_pct": self.future_max_upside_pct,
            "future_max_drawdown_pct": self.future_max_drawdown_pct,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrendWindow":
        return cls(**data)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich OHLCV DataFrame with standard technical indicators."""
    out = df.copy().sort_values("date").reset_index(drop=True)
    close = out["close"].astype(float)
    volume = out["volume"].astype(float)

    out["ret_1d"] = close.pct_change().fillna(0.0)
    out["ma7"] = close.rolling(7, min_periods=1).mean()
    out["ma20"] = close.rolling(20, min_periods=1).mean()
    out["ma50"] = close.rolling(50, min_periods=1).mean()
    out["ma200"] = close.rolling(200, min_periods=1).mean()

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = (macd_line - signal_line) / close.replace(0.0, np.nan) * 100.0
    out["macd_hist"] = out["macd_hist"].fillna(0.0)

    # Bollinger Band position (0 = lower band, 0.5 = mid, 1 = upper band)
    std20 = close.rolling(20, min_periods=5).std().fillna(0.0)
    upper = out["ma20"] + 2.0 * std20
    lower = out["ma20"] - 2.0 * std20
    band_width = (upper - lower).replace(0.0, np.nan)
    out["bb_pos"] = ((close - lower) / band_width).fillna(0.5).clip(-0.5, 1.5)

    # Rolling volume ratio vs 30d mean
    vol_ma30 = volume.rolling(30, min_periods=5).mean().replace(0.0, np.nan)
    out["vol_ratio"] = (volume / vol_ma30).fillna(1.0).clip(0.0, 5.0)

    return out


def _classify_regime(
    period_return_pct: float,
    volatility_pct: float,
    ma50_dist_pct: float,
    rsi_end: float,
) -> str:
    if period_return_pct >= 18.0 and ma50_dist_pct > 5.0:
        return "强势拉升"
    if period_return_pct <= -18.0 and ma50_dist_pct < -5.0:
        return "快速下跌/恐慌抛售"
    if period_return_pct >= 6.0:
        return "震荡上行" if volatility_pct >= 3.0 else "温和上涨"
    if period_return_pct <= -6.0:
        return "高位回调" if rsi_end > 45.0 else "弱势阴跌"
    return "高波动宽幅震荡" if volatility_pct >= 3.5 else "缩量横盘整理"


def _date_fmt(interval: str) -> str:
    return "%Y-%m-%d" if normalize_interval(interval) == "1d" else "%Y-%m-%d %H:%M"


def _build_single_window(
    df: pd.DataFrame,
    start_idx: int,
    window_size: int,
    horizon_days: int,
    include_future: bool,
    interval: str = "1d",
) -> TrendWindow:
    end_idx = start_idx + window_size - 1
    seg = df.iloc[start_idx : end_idx + 1]
    closes = seg["close"].to_numpy(dtype=float)
    vols = seg["vol_ratio"].to_numpy(dtype=float)

    start_price = float(closes[0])
    end_price = float(closes[-1])
    period_return_pct = (end_price / start_price - 1.0) * 100.0

    # Max drawdown inside window
    running_max = np.maximum.accumulate(closes)
    drawdowns = (closes / running_max - 1.0) * 100.0
    max_drawdown_pct = float(drawdowns.min())

    # Daily return volatility (%)
    daily_rets = seg["ret_1d"].to_numpy(dtype=float)
    volatility_pct = float(np.std(daily_rets) * 100.0)

    last_row = seg.iloc[-1]
    rsi_end = float(last_row["rsi14"])
    macd_hist_end = float(last_row["macd_hist"])
    ma20_dist_pct = float((end_price / last_row["ma20"] - 1.0) * 100.0)
    ma50_dist_pct = float((end_price / last_row["ma50"] - 1.0) * 100.0)
    ma200_dist_pct = float((end_price / last_row["ma200"] - 1.0) * 100.0)
    bb_position = float(last_row["bb_pos"])
    volume_ratio = float(np.mean(vols[-5:]))

    regime_label = _classify_regime(period_return_pct, volatility_pct, ma50_dist_pct, rsi_end)

    # Percentage curve relative to start of window (for plotting & shape comparison)
    norm_closes = ((closes / start_price - 1.0) * 100.0).tolist()

    # Z-score normalized curve captures pure trajectory shape independent of amplitude
    c_std = float(np.std(closes))
    if c_std < 1e-8:
        z_curve = np.zeros_like(closes)
    else:
        z_curve = (closes - float(np.mean(closes))) / c_std

    # Technical indicator feature tail (scaled to roughly [-2, 2] so shape + regime balance well)
    tech_features = np.array(
        [
            np.clip(period_return_pct / 20.0, -3.0, 3.0),
            np.clip(max_drawdown_pct / 15.0, -3.0, 0.0),
            np.clip((volatility_pct - 2.5) / 2.0, -2.0, 3.0),
            np.clip((rsi_end - 50.0) / 20.0, -2.5, 2.5),
            np.clip(macd_hist_end * 1.5, -2.5, 2.5),
            np.clip(ma20_dist_pct / 10.0, -2.5, 2.5),
            np.clip(ma50_dist_pct / 15.0, -2.5, 2.5),
            np.clip(ma200_dist_pct / 30.0, -2.5, 2.5),
            np.clip((bb_position - 0.5) * 2.0, -2.0, 2.0),
            np.clip((volume_ratio - 1.0), -1.0, 2.5),
        ],
        dtype=float,
    )

    # Combine z-score trajectory (weight 0.7) + technical regime vector (weight 0.3)
    z_norm = z_curve / (np.linalg.norm(z_curve) + 1e-8) * 0.85
    t_norm = tech_features / (np.linalg.norm(tech_features) + 1e-8) * 0.52
    shape_vector = np.concatenate([z_norm, t_norm]).tolist()

    fmt = _date_fmt(interval)
    start_date_str = pd.Timestamp(seg.iloc[0]["date"]).strftime(fmt)
    end_date_str = pd.Timestamp(seg.iloc[-1]["date"]).strftime(fmt)
    window_id = f"{start_date_str}_{end_date_str}"
    itv = normalize_interval(interval)
    bpd = bars_per_day(itv)
    approx_days = window_size / bpd
    bar_label = "天" if itv == "1d" else f"根{itv}K线≈{approx_days:.1f}天"

    # Future outcomes for historical windows
    future_returns: dict[str, float] = {}
    future_norm_path: list[float] = []
    future_max_upside: float | None = None
    future_max_dd: float | None = None

    # Look far enough ahead for calendar 7/14/30d checkpoints even when horizon_days is shorter.
    calendar_need = 30 * bpd
    look_ahead = max(horizon_days, calendar_need)
    if include_future and end_idx + 1 < len(df):
        fut_closes = df.iloc[end_idx + 1 : end_idx + 1 + look_ahead]["close"].to_numpy(dtype=float)
        path_closes = fut_closes[:horizon_days] if len(fut_closes) >= horizon_days else fut_closes
        future_norm_path = ((path_closes / end_price - 1.0) * 100.0).tolist() if len(path_closes) else []
        for calendar_days in (7, 14, 30):
            bars = int(calendar_days * bpd)
            if bars <= len(fut_closes):
                future_returns[f"{calendar_days}d"] = round(
                    float((fut_closes[bars - 1] / end_price - 1.0) * 100.0), 2
                )
        if path_closes.size > 0:
            future_max_upside = round(float((path_closes.max() / end_price - 1.0) * 100.0), 2)
            future_max_dd = round(float((path_closes.min() / end_price - 1.0) * 100.0), 2)

    rsi_state = "超买" if rsi_end >= 70 else ("超卖" if rsi_end <= 30 else "中性")
    macd_state = "多头动能增强" if macd_hist_end > 0.1 else ("空头动能主导" if macd_hist_end < -0.1 else "动能走平")
    ma_trend = "多头排列上方" if (ma20_dist_pct > 0 and ma50_dist_pct > 0) else (
        "空头压制下方" if (ma20_dist_pct < 0 and ma50_dist_pct < 0) else "均线交织"
    )

    summary_text = (
        f"区间 {start_date_str} 至 {end_date_str}（{window_size}{bar_label}，周期 {itv}）："
        f"形态属于【{regime_label}】，价格从 ${start_price:,.0f} 变动至 ${end_price:,.0f}（涨跌幅 {period_return_pct:+.2f}%），"
        f"期间最大回撤 {max_drawdown_pct:.2f}%，波动率 {volatility_pct:.2f}%。"
        f"期末技术面：RSI(14)={rsi_end:.1f}（{rsi_state}），MACD柱状图 {macd_state}，"
        f"价格处于{ma_trend}（偏离MA20 {ma20_dist_pct:+.1f}%，偏离MA50 {ma50_dist_pct:+.1f}%，偏离MA200 {ma200_dist_pct:+.1f}%），"
        f"布林带分位 {bb_position:.2f}，近5根量比 {volume_ratio:.2f}。"
    )

    return TrendWindow(
        window_id=window_id,
        start_date=start_date_str,
        end_date=end_date_str,
        window_size=window_size,
        start_price=round(start_price, 2),
        end_price=round(end_price, 2),
        period_return_pct=round(period_return_pct, 2),
        max_drawdown_pct=round(max_drawdown_pct, 2),
        volatility_pct=round(volatility_pct, 2),
        rsi_end=round(rsi_end, 2),
        macd_hist_end=round(macd_hist_end, 4),
        ma20_dist_pct=round(ma20_dist_pct, 2),
        ma50_dist_pct=round(ma50_dist_pct, 2),
        ma200_dist_pct=round(ma200_dist_pct, 2),
        bb_position=round(bb_position, 3),
        volume_ratio=round(volume_ratio, 2),
        regime_label=regime_label,
        normalized_closes=[round(x, 3) for x in norm_closes],
        shape_vector=[round(x, 6) for x in shape_vector],
        summary_text=summary_text,
        future_returns=future_returns,
        future_normalized_path=[round(x, 3) for x in future_norm_path],
        future_max_upside_pct=future_max_upside,
        future_max_drawdown_pct=future_max_dd,
    )


def build_historical_windows(
    df: pd.DataFrame,
    window_size: int = 30,
    horizon_days: int = 30,
    stride: int = 3,
    interval: str = "1d",
) -> tuple[list[TrendWindow], TrendWindow]:
    """Build all historical windows (with known forward outcomes) plus the latest query window.

    `window_size` / `horizon_days` / `stride` are measured in bars of `interval`
    (for 1d, one bar equals one day; for 4h/1h/15m, bars_per_day() scales calendar stats).
    """
    itv = normalize_interval(interval)
    enriched = add_technical_indicators(df)
    total_len = len(enriched)
    # Need room for the window itself plus calendar 30d forward stats when possible.
    min_forward = max(horizon_days, 30 * bars_per_day(itv))
    if total_len < window_size + min_forward + 5:
        raise ValueError(
            f"Not enough historical rows ({total_len}) for window_size={window_size}, "
            f"horizon_days={horizon_days}, interval={itv}."
        )

    # Current query window = the most recent `window_size` bars
    current_window = _build_single_window(
        enriched,
        start_idx=total_len - window_size,
        window_size=window_size,
        horizon_days=horizon_days,
        include_future=False,
        interval=itv,
    )

    # Historical windows must end at least `min_forward` bars before the end of data,
    # and should not overlap with the current query window.
    max_hist_end_idx = min(total_len - min_forward - 1, total_len - window_size - 1)
    max_start_idx = max_hist_end_idx - window_size + 1

    historical_windows: list[TrendWindow] = []
    for start_idx in range(0, max_start_idx + 1, stride):
        w = _build_single_window(
            enriched,
            start_idx=start_idx,
            window_size=window_size,
            horizon_days=horizon_days,
            include_future=True,
            interval=itv,
        )
        historical_windows.append(w)

    return historical_windows, current_window
