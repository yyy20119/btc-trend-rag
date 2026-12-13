"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SUPPORTED_INTERVALS = ("1d", "4h", "1h", "15m")

_BARS_PER_DAY = {
    "1d": 1,
    "4h": 6,
    "1h": 24,
    "15m": 96,
}


def normalize_interval(interval: str | None) -> str:
    itv = (interval or "1d").strip().lower()
    if itv not in SUPPORTED_INTERVALS:
        raise ValueError(f"Unsupported interval '{interval}'. Choose from: {', '.join(SUPPORTED_INTERVALS)}")
    return itv


def bars_per_day(interval: str) -> int:
    """How many candles equal one calendar day for the given interval."""
    itv = normalize_interval(interval)
    return _BARS_PER_DAY[itv]


def interval_defaults(interval: str) -> dict[str, int]:
    """Recommended windowing defaults. window/horizon/stride are in bars."""
    itv = normalize_interval(interval)
    if itv == "4h":
        return {
            "window_size": 42,    # ~7 days of 4h bars
            "horizon_days": 180,  # ~30 days forward so 7d/14d/30d stats are available
            "stride": 6,          # ~1 day
            "min_gap_days": 7,    # calendar-day NMS gap
        }
    if itv == "1h":
        return {
            "window_size": 168,   # ~7 days of 1h bars
            "horizon_days": 720,  # ~30 days forward
            "stride": 24,         # ~1 day
            "min_gap_days": 7,
        }
    if itv == "15m":
        return {
            "window_size": 192,    # ~2 days of 15m bars (intraday-focused)
            "horizon_days": 2880,  # ~30 days forward so 7d/14d/30d stats are available
            "stride": 96,          # ~1 day
            "min_gap_days": 3,
        }
    return {
        "window_size": 30,
        "horizon_days": 30,
        "stride": 3,
        "min_gap_days": 21,
    }


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    output_dir: Path = PROJECT_ROOT / "output"

    # Market data
    symbol: str = os.getenv("BTC_SYMBOL", "BTCUSDT")
    interval: str = "1d"

    # RAG / windowing defaults (bars; for 1d one bar == one day)
    window_size: int = 30
    horizon_days: int = 30
    top_k: int = int(os.getenv("DEFAULT_TOP_K", "5"))
    stride: int = 3
    min_gap_days: int = 21  # NMS gap between retrieved historical windows (calendar days)

    # Chat LLM (OpenAI-compatible: OpenAI / DeepSeek / Qwen / Ollama, etc.)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    # Public deployments should keep this off so visitors cannot spend the owner's API quota
    enable_llm: bool = os.getenv("ENABLE_LLM", "false").lower() in ("1", "true", "yes")

    # Local semantic embeddings via LlamaIndex HuggingFace (independent of chat API)
    use_llm_embeddings: bool = os.getenv("USE_LLM_EMBEDDINGS", "false").lower() in ("1", "true", "yes")
    local_embedding_model: str = os.getenv(
        "LOCAL_EMBEDDING_MODEL",
        "BAAI/bge-small-zh-v1.5",
    ).strip()

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)


def _load_settings() -> Settings:
    interval = normalize_interval(os.getenv("BTC_INTERVAL", "1d"))
    defaults = interval_defaults(interval)
    window_env = os.getenv("DEFAULT_WINDOW_SIZE")
    horizon_env = os.getenv("DEFAULT_HORIZON_DAYS")
    return Settings(
        interval=interval,
        window_size=int(window_env) if window_env else defaults["window_size"],
        horizon_days=int(horizon_env) if horizon_env else defaults["horizon_days"],
        stride=defaults["stride"],
        min_gap_days=defaults["min_gap_days"],
    )


settings = _load_settings()


def with_interval(interval: str) -> Settings:
    """Return a copy of settings with interval-aware windowing defaults applied."""
    itv = normalize_interval(interval)
    defaults = interval_defaults(itv)
    return replace(
        settings,
        interval=itv,
        window_size=defaults["window_size"],
        horizon_days=defaults["horizon_days"],
        stride=defaults["stride"],
        min_gap_days=defaults["min_gap_days"],
    )
