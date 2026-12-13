"""LlamaIndex adapters for local semantic embeddings.

Default model: BAAI/bge-small-zh-v1.5 (Chinese-friendly, CPU-friendly).
Shape / DTW / NMS stays in `rag_store.py`; report synthesis stays in `advisor` (LangChain).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .config import settings

_embed_model: Any = None


def llama_available() -> bool:
    try:
        import llama_index.embeddings.huggingface  # noqa: F401

        return True
    except ImportError:
        return False


def _get_embed_model():
    """Lazy-load and cache the local HuggingFace embedding model."""
    global _embed_model
    if _embed_model is not None:
        return _embed_model
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    _embed_model = HuggingFaceEmbedding(
        model_name=settings.local_embedding_model,
        embed_batch_size=32,
        trust_remote_code=False,
    )
    return _embed_model


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """Embed texts with a local LlamaIndex HuggingFace model; L2-normalize rows."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    embed_model = _get_embed_model()
    vectors = embed_model.get_text_embedding_batch(list(texts), show_progress=False)
    mat = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
    return mat / norms
