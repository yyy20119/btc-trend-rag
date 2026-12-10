"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    output_dir: Path = PROJECT_ROOT / "output"

    # Market data
    symbol: str = os.getenv("BTC_SYMBOL", "BTCUSDT")
    interval: str = os.getenv("BTC_INTERVAL", "1d")

    # RAG / windowing defaults
    window_size: int = int(os.getenv("DEFAULT_WINDOW_SIZE", "30"))
    horizon_days: int = int(os.getenv("DEFAULT_HORIZON_DAYS", "30"))
    top_k: int = int(os.getenv("DEFAULT_TOP_K", "5"))
    stride: int = 3
    min_gap_days: int = 21  # NMS gap between retrieved historical windows

    # LLM / Embedding config (OpenAI-compatible)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
    use_llm_embeddings: bool = os.getenv("USE_LLM_EMBEDDINGS", "false").lower() in ("1", "true", "yes")
    # Public deployments should keep this off so visitors cannot spend the owner's API quota
    enable_llm: bool = os.getenv("ENABLE_LLM", "false").lower() in ("1", "true", "yes")

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
