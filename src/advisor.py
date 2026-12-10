"""RAG investment advisor: aggregates historical analogs and generates advice via LLM or statistical fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import settings
from .features import TrendWindow
from .rag_store import RetrievalMatch


@dataclass
class AnalogStatistics:
    sample_count: int
    horizons: dict[str, dict[str, float]]
    avg_max_upside_pct: float
    avg_max_drawdown_pct: float
    worst_drawdown_pct: float


def compute_analog_statistics(matches: list[RetrievalMatch]) -> AnalogStatistics:
    """Summarize subsequent performance across retrieved historical analogs."""
    horizons: dict[str, dict[str, float]] = {}
    for key in ("7d", "14d", "30d"):
        vals = [m.window.future_returns[key] for m in matches if key in m.window.future_returns]
        if vals:
            arr = np.asarray(vals, dtype=float)
            horizons[key] = {
                "avg": round(float(np.mean(arr)), 2),
                "median": round(float(np.median(arr)), 2),
                "win_rate": round(float(np.mean(arr > 0) * 100.0), 1),
                "min": round(float(np.min(arr)), 2),
                "max": round(float(np.max(arr)), 2),
            }

    upsides = [m.window.future_max_upside_pct for m in matches if m.window.future_max_upside_pct is not None]
    drawdowns = [m.window.future_max_drawdown_pct for m in matches if m.window.future_max_drawdown_pct is not None]

    return AnalogStatistics(
        sample_count=len(matches),
        horizons=horizons,
        avg_max_upside_pct=round(float(np.mean(upsides)), 2) if upsides else 0.0,
        avg_max_drawdown_pct=round(float(np.mean(drawdowns)), 2) if drawdowns else 0.0,
        worst_drawdown_pct=round(float(np.min(drawdowns)), 2) if drawdowns else 0.0,
    )


def build_rag_context(
    current: TrendWindow,
    matches: list[RetrievalMatch],
    stats: AnalogStatistics,
) -> str:
    """Format retrieved historical trends and aggregate statistics into structured RAG context."""
    lines = [
        "【当前比特币行情特征】",
        current.summary_text,
        "",
        f"【RAG 检索到的历史最相似走势（Top {len(matches)}）】",
    ]
    for rank, m in enumerate(matches, start=1):
        w = m.window
        fut_str = ", ".join(f"未来{k}: {v:+.2f}%" for k, v in w.future_returns.items())
        lines.append(
            f"{rank}. 综合相似度 {m.combined_score:.2%}（形态 {m.shape_score:.2%} / 语义 {m.semantic_score:.2%} / DTW {m.dtw_distance:.2f}）\n"
            f"   - {w.summary_text}\n"
            f"   - 后续表现：{fut_str}；期间最大涨幅 {w.future_max_upside_pct:+.2f}%，最大回撤 {w.future_max_drawdown_pct:+.2f}%"
        )

    lines.append("")
    lines.append("【历史相似样本后续收益汇总】")
    for h_key, h_stat in stats.horizons.items():
        lines.append(
            f"- 未来 {h_key}：胜率 {h_stat['win_rate']:.1f}%，平均收益 {h_stat['avg']:+.2f}%，"
            f"中位收益 {h_stat['median']:+.2f}%（区间 {h_stat['min']:+.2f}% ~ {h_stat['max']:+.2f}%）"
        )
    lines.append(
        f"- 观察期内平均最大潜在涨幅：{stats.avg_max_upside_pct:+.2f}%，"
        f"平均最大潜在回撤：{stats.avg_max_drawdown_pct:+.2f}%（最坏回撤 {stats.worst_drawdown_pct:+.2f}%）"
    )
    return "\n".join(lines)


def _generate_statistical_fallback_advice(
    current: TrendWindow,
    matches: list[RetrievalMatch],
    stats: AnalogStatistics,
) -> str:
    """Deterministic quantitative investment report when no LLM API key is configured."""
    stat_30d = stats.horizons.get("30d") or stats.horizons.get("14d") or stats.horizons.get("7d")
    if stat_30d:
        win_rate = stat_30d["win_rate"]
        med_ret = stat_30d["median"]
        avg_ret = stat_30d["avg"]
    else:
        win_rate, med_ret, avg_ret = 50.0, 0.0, 0.0

    # Determine directional bias
    if win_rate >= 65 and med_ret >= 5.0:
        stance = "偏多（逢回调分批布局）"
        position_hint = "建议轻中仓参与（30% ~ 50%），采用分批建仓方式降低入场时点风险。"
    elif win_rate <= 35 and med_ret <= -5.0:
        stance = "偏空/谨慎防守（控制仓位）"
        position_hint = "建议降低风险敞口（仓位控制在 0% ~ 20%），以观望或高抛减仓为主，等待企稳信号。"
    else:
        stance = "中性震荡（高抛低吸 / 观望为主）"
        position_hint = "历史相似走势后续分化明显，建议保持轻仓（15% ~ 30%），等待关键均线或量能突破后再加仓。"

    risk_notes: list[str] = []
    if current.rsi_end >= 70:
        risk_notes.append(f"当前 RSI(14)={current.rsi_end:.1f} 处于超买区间，短期存在获利回吐压力。")
    elif current.rsi_end <= 30:
        risk_notes.append(f"当前 RSI(14)={current.rsi_end:.1f} 处于超卖区间，存在技术性反抽机会但需警惕惯性杀跌。")
    else:
        risk_notes.append(f"当前 RSI(14)={current.rsi_end:.1f} 处于中性区间，方向选择依赖量能配合。")

    if current.volatility_pct >= 3.5:
        risk_notes.append(f"近期日均波动率达 {current.volatility_pct:.2f}%，处于高波动状态，需放宽止损幅度或降低杠杆。")

    stop_loss_ref = min(-5.0, round(stats.avg_max_drawdown_pct * 0.85, 1)) if stats.avg_max_drawdown_pct < 0 else -8.0
    take_profit_ref = max(8.0, round(stats.avg_max_upside_pct * 0.75, 1)) if stats.avg_max_upside_pct > 0 else 12.0

    top_dates = "、".join(f"{m.window.start_date}~{m.window.end_date}({m.combined_score:.0%})" for m in matches[:3])

    return (
        f"## 历史走势参考报告（量化统计模式 · 未配置 LLM API Key）\n\n"
        f"### 1. 综合倾向：{stance}\n"
        f"- **当前状态**：{current.regime_label}，最新收盘价 `${current.end_price:,.2f}`，"
        f"近 {current.window_size} 日涨跌幅 `{current.period_return_pct:+.2f}%`，MA50 偏离度 `{current.ma50_dist_pct:+.2f}%`。\n"
        f"- **历史对标**：最相似的历史阶段包括 {top_dates}。\n"
        f"- **概率评估**：相似样本后续胜率 `{win_rate:.1f}%`，中位收益 `{med_ret:+.2f}%`，平均收益 `{avg_ret:+.2f}%`。\n\n"
        f"### 2. 操作与仓位建议\n"
        f"- **仓位管理**：{position_hint}\n"
        f"- **参考止盈区间**：约 `{take_profit_ref:+.1f}%`（参考历史相似阶段平均最大涨幅 `{stats.avg_max_upside_pct:+.2f}%`）。\n"
        f"- **参考止损/风控线**：约 `{stop_loss_ref:.1f}%`（参考历史相似阶段平均最大回撤 `{stats.avg_max_drawdown_pct:+.2f}%`，极端最坏回撤 `{stats.worst_drawdown_pct:+.2f}%`）。\n\n"
        f"### 3. 风险提示与观察要点\n"
        + "\n".join(f"- {note}" for note in risk_notes)
        + "\n- 历史走势相似并不代表未来必然重演，宏观流动性、监管政策及ETF资金流等外部变量可能改变原有周期节奏。\n\n"
        f"> **免责声明**：本报告基于历史价格形态检索与统计分析生成，仅供参考与研究使用，不构成任何投资建议。加密资产波动剧烈，请独立决策并严格控制风险。\n"
        f"> *提示：在 `.env` 中配置 `OPENAI_API_KEY`（支持 OpenAI / DeepSeek / 通义千问 / Ollama 等兼容接口）即可启用大模型深度 RAG 分析。*"
    )


def generate_investment_advice(
    current: TrendWindow,
    matches: list[RetrievalMatch],
    use_llm: bool = True,
) -> dict[str, Any]:
    """Generate RAG-grounded investment advice using an OpenAI-compatible LLM with graceful fallback."""
    stats = compute_analog_statistics(matches)
    rag_context = build_rag_context(current, matches, stats)

    if not use_llm or not settings.openai_api_key:
        return {
            "mode": "statistical_fallback",
            "model": "rule-based-quant",
            "advice": _generate_statistical_fallback_advice(current, matches, stats),
            "stats": stats,
            "context": rag_context,
        }

    system_prompt = (
        "你是一位资深加密货币量化分析师与风控顾问。你将收到当前比特币（BTC）的价格技术面特征，"
        "以及通过 RAG 检索得到的历史最相似走势及其后续真实涨跌幅统计。\n"
        "请基于这些检索到的事实数据，输出一份客观、专业、结构清晰的中文投资分析报告，包含：\n"
        "1. **当前走势诊断与历史周期定位**（对比最相似的几个历史阶段，指出共同点与关键差异）\n"
        "2. **后续走势情景推演**（给出基准情景、乐观情景、悲观情景及大致概率/幅度参考）\n"
        "3. **具体投资与仓位建议**（明确偏多/中性/偏空立场、分批建仓/减仓策略、参考止盈与止损风控区间）\n"
        "4. **核心风险提示与失效条件**（说明什么情况下该历史类比会失效，以及需重点盯盘的指标）\n"
        "要求：\n"
        "- 严格引用检索到的历史日期与真实统计数据，严禁编造数据。\n"
        "- 语气理性克制，强调概率思维与风控，并在末尾附上简短免责声明。"
    )

    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        resp = client.chat.completions.create(
            model=settings.openai_model,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": rag_context},
            ],
        )
        content = resp.choices[0].message.content or ""
        return {
            "mode": "llm_rag",
            "model": settings.openai_model,
            "advice": content.strip(),
            "stats": stats,
            "context": rag_context,
        }
    except Exception as exc:
        fallback = _generate_statistical_fallback_advice(current, matches, stats)
        return {
            "mode": "statistical_fallback",
            "model": f"fallback (LLM error: {exc})",
            "advice": f"> ⚠️ LLM 调用失败（{exc}），已自动切换为量化统计模式。\n\n{fallback}",
            "stats": stats,
            "context": rag_context,
        }
