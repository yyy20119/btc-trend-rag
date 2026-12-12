"""Tests for the LangGraph advisor state machine (quant path, LLM success, LLM retry/fallback)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src import agent_graph
from src.agent_graph import run_advisor_graph
from src.config import settings
from src.features import build_historical_windows
from src.rag_store import RetrievalMatch
from tests.test_pipeline import _make_synthetic_btc_df


@pytest.fixture()
def analog_inputs():
    df = _make_synthetic_btc_df(n_days=360)
    hist_windows, current_window = build_historical_windows(df, window_size=30, horizon_days=30, stride=3)
    matches = [
        RetrievalMatch(window=w, combined_score=0.9 - 0.1 * i, shape_score=0.8, semantic_score=0.5, dtw_distance=0.1)
        for i, w in enumerate(hist_windows[:5])
    ]
    return current_window, matches


@pytest.fixture(autouse=True)
def _fast_retry(monkeypatch):
    monkeypatch.setattr(agent_graph, "RETRY_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(agent_graph, "_ADVISOR_GRAPH", None)


def _set_api_key(monkeypatch, key: str) -> None:
    # Settings is a frozen dataclass; swap in a copy with the desired key for the graph module.
    monkeypatch.setattr(agent_graph, "settings", replace(settings, openai_api_key=key))


def test_quant_path_when_llm_disabled(analog_inputs, monkeypatch):
    current, matches = analog_inputs
    _set_api_key(monkeypatch, "sk-test")

    result = run_advisor_graph(current, matches, use_llm=False)

    assert result["mode"] == "statistical_fallback"
    assert result["model"] == "rule-based-quant"
    assert "历史走势参考" in result["advice"]
    assert "30d" in result["stats"].horizons


def test_quant_path_when_no_api_key(analog_inputs, monkeypatch):
    current, matches = analog_inputs
    _set_api_key(monkeypatch, "")

    result = run_advisor_graph(current, matches, use_llm=True)

    assert result["mode"] == "statistical_fallback"


def test_llm_success_path(analog_inputs, monkeypatch):
    current, matches = analog_inputs
    _set_api_key(monkeypatch, "sk-test")
    calls = []

    def fake_llm(context: str) -> str:
        calls.append(context)
        return "LLM 报告正文"

    monkeypatch.setattr(agent_graph, "call_llm", fake_llm)

    result = run_advisor_graph(current, matches, use_llm=True)

    assert result["mode"] == "llm_rag"
    assert result["advice"] == "LLM 报告正文"
    assert len(calls) == 1  # no retry on success
    assert "历史最相似走势" in calls[0]


def test_llm_error_retries_then_falls_back(analog_inputs, monkeypatch):
    current, matches = analog_inputs
    _set_api_key(monkeypatch, "sk-test")
    calls = []

    def failing_llm(context: str) -> str:
        calls.append(context)
        raise RuntimeError("boom")

    monkeypatch.setattr(agent_graph, "call_llm", failing_llm)

    result = run_advisor_graph(current, matches, use_llm=True)

    assert len(calls) == agent_graph.MAX_LLM_ATTEMPTS  # retried exactly up to the limit
    assert result["mode"] == "statistical_fallback"
    assert "boom" in result["model"]
    assert "已自动切换为量化统计模式" in result["advice"]
