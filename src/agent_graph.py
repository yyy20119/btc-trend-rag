"""LangGraph state machine for the investment-advice stage of the BTC trend RAG pipeline.

Graph (after retrieval has produced the Top-K analogs):

    analyze ──(LLM enabled & key set?)──► llm ──ok──► END
        │                                  │
        │                                  └─error & attempts left──► llm (retry)
        │                                  └─error & no attempts────► quant
        └──(otherwise)─────────────────────► quant ──────────────────► END

- analyze: aggregate forward-return statistics and build the RAG context.
- llm:     call the OpenAI-compatible model (conditional retry on failure).
- quant:   deterministic statistical report; also the graceful fallback path.
"""

from __future__ import annotations

import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from .advisor import (
    AnalogStatistics,
    generate_statistical_advice,
    build_rag_context,
    call_llm,
    compute_analog_statistics,
)
from .config import settings
from .features import TrendWindow
from .rag_store import RetrievalMatch

MAX_LLM_ATTEMPTS = 2
RETRY_BACKOFF_SECONDS = 1.0


class AdvisorState(TypedDict, total=False):
    # inputs
    current: TrendWindow
    matches: list[RetrievalMatch]
    use_llm: bool
    # intermediate
    stats: AnalogStatistics
    context: str
    llm_attempts: int
    error: str | None
    # outputs
    mode: str
    model: str
    advice: str


def analyze_node(state: AdvisorState) -> dict[str, Any]:
    stats = compute_analog_statistics(state["matches"])
    context = build_rag_context(state["current"], state["matches"], stats)
    return {"stats": stats, "context": context, "llm_attempts": 0, "error": None}


def route_after_analyze(state: AdvisorState) -> Literal["llm", "quant"]:
    if state.get("use_llm") and settings.openai_api_key:
        return "llm"
    return "quant"


def llm_node(state: AdvisorState) -> dict[str, Any]:
    attempts = state.get("llm_attempts", 0) + 1
    if attempts > 1:
        time.sleep(RETRY_BACKOFF_SECONDS)
    try:
        content = call_llm(state["context"])
    except Exception as exc:  # network / auth / rate limit / malformed response
        return {"llm_attempts": attempts, "error": str(exc)}
    return {
        "llm_attempts": attempts,
        "error": None,
        "mode": "llm_rag",
        "model": settings.openai_model,
        "advice": content,
    }


def route_after_llm(state: AdvisorState) -> Literal["llm", "quant", "__end__"]:
    if state.get("error") is None:
        return END
    if state.get("llm_attempts", 0) < MAX_LLM_ATTEMPTS:
        return "llm"
    return "quant"


def quant_node(state: AdvisorState) -> dict[str, Any]:
    body = generate_statistical_advice(state["current"], state["matches"], state["stats"])
    error = state.get("error")
    if error:
        advice = f"> ⚠️ LLM 调用失败（{error}），已自动切换为量化统计模式。\n\n{body}"
        model = f"fallback (LLM error: {error})"
    else:
        advice = body
        model = "rule-based-quant"
    return {"mode": "statistical_fallback", "model": model, "advice": advice}


def _build_graph():
    graph = StateGraph(AdvisorState)
    graph.add_node("analyze", analyze_node)
    graph.add_node("llm", llm_node)
    graph.add_node("quant", quant_node)

    graph.set_entry_point("analyze")
    graph.add_conditional_edges("analyze", route_after_analyze, {"llm": "llm", "quant": "quant"})
    graph.add_conditional_edges("llm", route_after_llm, {"llm": "llm", "quant": "quant", END: END})
    graph.add_edge("quant", END)
    return graph.compile()


_ADVISOR_GRAPH = None


def run_advisor_graph(current: TrendWindow, matches: list[RetrievalMatch], use_llm: bool = True) -> dict[str, Any]:
    """Run the advisor state machine and return {mode, model, advice, stats, context}."""
    global _ADVISOR_GRAPH
    if _ADVISOR_GRAPH is None:
        _ADVISOR_GRAPH = _build_graph()

    final = _ADVISOR_GRAPH.invoke({"current": current, "matches": matches, "use_llm": use_llm})
    return {
        "mode": final["mode"],
        "model": final["model"],
        "advice": final["advice"],
        "stats": final["stats"],
        "context": final["context"],
    }
