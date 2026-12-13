"""Streamlit interactive dashboard for BTC Historical Price Trend RAG."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.agent_graph import run_advisor_graph
from src.config import SUPPORTED_INTERVALS, bars_per_day, interval_defaults, settings
from src.data_fetcher import fetch_btc_history
from src.features import build_historical_windows
from src.rag_store import TrendRAGStore
from src.visualizer import plot_analog_comparison

DATA_TTL_SECONDS = 3600  # 每小时自动更新一次


@st.cache_data(ttl=DATA_TTL_SECONDS, show_spinner=False)
def load_market_data(interval: str) -> tuple[pd.DataFrame, str]:
    df = fetch_btc_history(interval=interval, force_refresh=True)
    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return df, updated_at


@st.cache_resource(ttl=DATA_TTL_SECONDS, show_spinner=False)
def load_rag_bundle(interval: str, window_size: int, horizon_days: int, stride: int, updated_at: str):
    df, _ = load_market_data(interval)
    hist_windows, current_window = build_historical_windows(
        df,
        window_size=window_size,
        horizon_days=horizon_days,
        stride=stride,
        interval=interval,
    )
    store = TrendRAGStore()
    store.build(hist_windows, window_size=window_size, horizon_days=horizon_days, interval=interval)
    return store, current_window

st.set_page_config(page_title="BTC Trend RAG", page_icon="₿", layout="wide")
st.title("₿ 比特币历史走势 RAG 检索与参考")
st.caption("结合时间序列形态向量 + 技术指标 + 语义检索（Hybrid RAG），定位历史相似周期并生成历史走势参考。")
st.info("免责声明：本页面内容仅基于历史价格形态检索与统计分析，仅作研究与历史走势参考，不构成任何投资建议。")

with st.sidebar:
    st.header("参数配置")
    interval = st.selectbox(
        "K线周期",
        options=list(SUPPORTED_INTERVALS),
        index=list(SUPPORTED_INTERVALS).index(settings.interval)
        if settings.interval in SUPPORTED_INTERVALS
        else 0,
        help="1d=日线；4h=4小时；1h=1小时；15m=15分钟（窗口/观察期按K线根数，内部仍统计日历 7/14/30 日收益）",
    )
    defaults = interval_defaults(interval)
    bpd = bars_per_day(interval)
    window_size = st.slider(
        f"对比窗口（K线根数，约=天数×{bpd}）",
        min_value=max(12, defaults["window_size"] // 2),
        max_value=max(120, defaults["window_size"] * 2),
        value=defaults["window_size"],
        step=1,
        help=f"当前周期 {interval}：一天约 {bpd} 根K线。例如 42 根 4h ≈ 7 天。",
    )
    horizon_days = st.slider(
        f"后续观察（K线根数，约=天数×{bpd}）",
        min_value=max(6, defaults["horizon_days"] // 4),
        max_value=max(240, defaults["horizon_days"]),
        value=defaults["horizon_days"],
        step=1,
        help=f"用于统计相似样本之后的走势长度。当前周期一天约 {bpd} 根K线。",
    )
    top_k = st.slider("相似样本数量 (Top-K)", min_value=3, max_value=10, value=settings.top_k, step=1)
    min_gap = st.slider(
        "历史样本最小间隔天数",
        min_value=1,
        max_value=60,
        value=defaults["min_gap_days"],
        step=1,
    )
    use_dtw = st.checkbox("启用 DTW 形态重排", value=True)
    llm_available = settings.enable_llm and bool(settings.openai_api_key)
    use_llm = st.checkbox(
        "启用 LLM 深度分析",
        value=llm_available,
        disabled=not llm_available,
        help="需同时设置 ENABLE_LLM=true 与 OPENAI_API_KEY；公开部署时默认关闭以保护 API 额度。",
    )
    st.divider()
    st.caption("行情与索引每小时自动更新一次，无需手动刷新。")

with st.spinner(f"正在加载 {interval} 历史行情并检索相似走势..."):
    _, updated_at = load_market_data(interval)
    store, current_window = load_rag_bundle(
        interval,
        window_size,
        horizon_days,
        defaults["stride"],
        updated_at,
    )

    matches = store.retrieve(
        current_window,
        top_k=top_k,
        min_gap_days=min_gap,
        use_dtw_rerank=use_dtw,
    )
    result = run_advisor_graph(current_window, matches, use_llm=use_llm)

with st.sidebar:
    st.caption(f"上次更新：{updated_at}")

# Top metrics
approx_days = window_size / bpd
col1, col2, col3 = st.columns(3)
col1.metric(
    "当前价格 (USD)",
    f"${current_window.end_price:,.2f}",
    f"{current_window.period_return_pct:+.2f}% ({window_size}×{interval}≈{approx_days:.1f}d)",
)
col2.metric("当前形态", current_window.regime_label)
col3.metric("RSI(14)", f"{current_window.rsi_end:.1f}")

win_cols = st.columns(3)
for col, key, label in zip(
    win_cols,
    ("7d", "14d", "30d"),
    ("后续+7天胜率", "后续+14天胜率", "后续+30天胜率"),
):
    h_stat = result["stats"].horizons.get(key) or {}
    if h_stat:
        col.metric(
            label,
            f"{h_stat.get('win_rate', 0):.1f}%",
            f"中位收益 {h_stat.get('median', 0):+.2f}%",
        )
    else:
        col.metric(label, "N/A", "样本不足")

# Chart
chart_path = plot_analog_comparison(current_window, matches, interval=interval)
st.image(str(chart_path), caption="当前走势与历史 Top-K 相似走势对比（虚线为历史后续走势）", width="stretch")

# Table
st.subheader("历史最相似走势明细")
rows = []
for idx, m in enumerate(matches, start=1):
    w = m.window
    rows.append(
        {
            "排名": idx,
            "历史区间": f"{w.start_date} ~ {w.end_date}",
            "形态": w.regime_label,
            "综合相似度": f"{m.combined_score:.1%}",
            "区间涨跌(%)": w.period_return_pct,
            "后续+7d(%)": w.future_returns.get("7d"),
            "后续+14d(%)": w.future_returns.get("14d"),
            "后续+30d(%)": w.future_returns.get("30d"),
            "最大涨幅(%)": w.future_max_upside_pct,
            "最大回撤(%)": w.future_max_drawdown_pct,
        }
    )
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# Reference report
st.subheader(f"RAG 历史走势参考（{result['mode']} · {result['model']}）")
# Escape "~" so Markdown does not treat paired tildes as strikethrough
st.markdown(result["advice"].replace("~", r"\~"))
