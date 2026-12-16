"""Hybrid RAG vector store for Bitcoin historical price trends.

Combines:
1. Quantitative shape + technical indicator vector similarity (cosine similarity + optional DTW).
2. Semantic text similarity (local HuggingFace embeddings when enabled, or lightweight n-gram TF-IDF).
3. Non-Maximum Suppression (NMS) across dates to return distinct historical market regimes.

Optional accelerator (graceful fallback when the package is missing):
- FAISS IndexFlatIP for shape / semantic coarse candidate search.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import settings
from .features import TrendWindow


@dataclass
class RetrievalMatch:
    window: TrendWindow
    combined_score: float
    shape_score: float
    semantic_score: float
    dtw_distance: float


def _tokenize_zh_en(text: str) -> list[str]:
    """Simple character bigram + alphanumeric word tokenizer for local TF-IDF."""
    text = text.lower()
    words = re.findall(r"[a-z0-9_]+", text)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return words + zh_chars + bigrams


def _dtw_distances(query: np.ndarray, series: np.ndarray) -> np.ndarray:
    """DTW distance from one series to each row. Rows must match the query length."""
    query = np.asarray(query, dtype=float)
    series = np.asarray(series, dtype=float)
    if series.size == 0:
        return np.zeros(0, dtype=float)
    count, width = series.shape
    inf = np.inf
    prev = np.full((count, width + 1), inf)
    prev[:, 0] = 0.0
    for value in query:
        cost = np.abs(series - value)
        curr = np.full((count, width + 1), inf)
        for column in range(width):
            curr[:, column + 1] = cost[:, column] + np.minimum(
                np.minimum(prev[:, column + 1], curr[:, column]),
                prev[:, column],
            )
        prev = curr
    return prev[:, width] / max(len(query), width)


def _dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Compute Dynamic Time Warping distance between two 1D normalized series."""
    left = np.asarray(seq_a, dtype=float)
    right = np.asarray(seq_b, dtype=float)
    if left.shape != right.shape or left.ndim != 1:
        n, m = len(left), len(right)
        dtw = np.full((n + 1, m + 1), np.inf, dtype=float)
        dtw[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = abs(float(left[i - 1]) - float(right[j - 1]))
                dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
        return float(dtw[n, m] / max(n, m))
    return float(_dtw_distances(left, right.reshape(1, -1))[0])


def _batch_dtw(windows: list, indices, query: np.ndarray) -> dict[int, float]:
    """DTW of the query against each candidate. Equal-length rows share one pass."""
    grouped: dict[int, list[int]] = {}
    for idx in indices:
        length = len(windows[int(idx)].normalized_closes)
        grouped.setdefault(length, []).append(int(idx))
    distances: dict[int, float] = {}
    for length, group in grouped.items():
        if length != len(query):
            for idx in group:
                distances[idx] = _dtw_distance(query, _z_normalize(windows[idx].normalized_closes))
            continue
        rows = np.asarray([windows[idx].normalized_closes for idx in group], dtype=float)
        mean = rows.mean(axis=1, keepdims=True)
        std = rows.std(axis=1, keepdims=True)
        normalized = np.zeros_like(rows)
        np.divide(rows - mean, std, out=normalized, where=std >= 1e-8)
        found = _dtw_distances(query, normalized)
        for idx, distance in zip(group, found):
            distances[idx] = float(distance)
    return distances


def _z_normalize(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def _parse_window_ts(value: str) -> datetime:
    """Parse TrendWindow start/end stamps for both daily and intraday formats."""
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized window timestamp: {value!r}")


def faiss_available() -> bool:
    try:
        import faiss  # noqa: F401

        return True
    except ImportError:
        return False


def _build_faiss_ip_index(matrix: np.ndarray) -> Any:
    """L2-normalized rows → IndexFlatIP search equals cosine similarity."""
    import faiss

    mat = np.ascontiguousarray(matrix.astype(np.float32))
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)
    return index


def _faiss_top_indices(index: Any, query_vec: np.ndarray, k: int) -> list[int]:
    q = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
    k = max(1, min(int(k), int(index.ntotal)))
    _scores, idxs = index.search(q, k)
    return [int(i) for i in idxs[0] if int(i) >= 0]


class TrendRAGStore:
    """Persistent hybrid vector index for historical BTC trend windows."""

    def __init__(self, index_dir: Optional[Path] = None) -> None:
        settings.ensure_dirs()
        self.index_dir = index_dir or settings.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.windows: list[TrendWindow] = []
        self.shape_matrix: Optional[np.ndarray] = None
        self.text_matrix: Optional[np.ndarray] = None
        self.embedding_mode: str = "tfidf"
        self.vocab: dict[str, int] = {}
        self.idf: Optional[np.ndarray] = None
        self._faiss_shape: Any = None
        self._faiss_text: Any = None
        self._active_interval: str = "1d"
        self._candidate_backend: str = "numpy"

    def _index_prefix(self, window_size: int, horizon_days: int, interval: str = "1d") -> Path:
        itv = interval.strip().lower().replace("/", "")
        return self.index_dir / f"btc_{itv}_w{window_size}_h{horizon_days}"

    def _legacy_index_prefix(self, window_size: int, horizon_days: int) -> Path:
        # Pre-interval indexes (daily only)
        return self.index_dir / f"btc_w{window_size}_h{horizon_days}"

    def _resolve_prefix(self, window_size: int, horizon_days: int, interval: str = "1d") -> Path:
        primary = self._index_prefix(window_size, horizon_days, interval=interval)
        if Path(f"{primary}_meta.json").exists():
            return primary
        if interval.strip().lower() == "1d":
            legacy = self._legacy_index_prefix(window_size, horizon_days)
            if Path(f"{legacy}_meta.json").exists():
                return legacy
        return primary

    def _rebuild_faiss_indexes(self) -> None:
        self._faiss_shape = None
        self._faiss_text = None
        if not faiss_available():
            return
        if self.shape_matrix is None or self.text_matrix is None:
            return
        try:
            self._faiss_shape = _build_faiss_ip_index(self.shape_matrix)
            self._faiss_text = _build_faiss_ip_index(self.text_matrix)
        except Exception:
            self._faiss_shape = None
            self._faiss_text = None

    def _candidate_indices(
        self,
        q_shape: np.ndarray,
        q_text: np.ndarray,
        raw_combined: np.ndarray,
        candidate_count: int,
    ) -> np.ndarray:
        """Prefer FAISS shape/text coarse search; fall back to numpy argsort."""
        pool: set[int] = set()

        if self._faiss_shape is not None and self._faiss_text is not None:
            try:
                pool.update(_faiss_top_indices(self._faiss_shape, q_shape, candidate_count))
                pool.update(_faiss_top_indices(self._faiss_text, q_text, candidate_count))
            except Exception:
                pool.clear()

        if not pool:
            self._candidate_backend = "numpy"
            return np.argsort(raw_combined)[::-1][:candidate_count]

        if len(pool) < candidate_count:
            for idx in np.argsort(raw_combined)[::-1]:
                pool.add(int(idx))
                if len(pool) >= candidate_count:
                    break

        ranked = sorted(pool, key=lambda i: float(raw_combined[i]), reverse=True)[:candidate_count]
        self._candidate_backend = "faiss"
        return np.asarray(ranked, dtype=int)

    def _compute_llm_embeddings(self, texts: list[str]) -> np.ndarray:
        """Semantic embeddings via local LlamaIndex HuggingFace model."""
        from .llama_layer import embed_texts, llama_available

        if not llama_available():
            raise RuntimeError(
                "llama-index-embeddings-huggingface is required when USE_LLM_EMBEDDINGS is enabled."
            )
        return embed_texts(texts)

    def _fit_tfidf(self, texts: list[str]) -> np.ndarray:
        tokenized = [_tokenize_zh_en(t) for t in texts]
        doc_freq: Counter[str] = Counter()
        for tokens in tokenized:
            for tok in set(tokens):
                doc_freq[tok] += 1

        vocab = {tok: idx for idx, (tok, _) in enumerate(doc_freq.most_common(2048))}
        n_docs = len(texts)
        idf = np.zeros(len(vocab), dtype=np.float32)
        for tok, idx in vocab.items():
            idf[idx] = math.log((n_docs + 1.0) / (doc_freq[tok] + 1.0)) + 1.0

        self.vocab = vocab
        self.idf = idf
        return self._transform_tfidf(texts)

    def _transform_tfidf(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            counts = Counter(_tokenize_zh_en(text))
            total = sum(counts.values()) or 1
            for tok, cnt in counts.items():
                col_idx = self.vocab.get(tok)
                if col_idx is not None:
                    mat[row_idx, col_idx] = (cnt / total) * float(self.idf[col_idx])
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
        return mat / norms

    def build(
        self,
        windows: list[TrendWindow],
        window_size: int,
        horizon_days: int,
        interval: str = "1d",
    ) -> None:
        """Build and persist the hybrid vector index."""
        if not windows:
            raise ValueError("Cannot build index from an empty list of windows.")

        self.windows = windows
        shape_mat = np.asarray([w.shape_vector for w in windows], dtype=np.float32)
        shape_norms = np.linalg.norm(shape_mat, axis=1, keepdims=True) + 1e-8
        self.shape_matrix = shape_mat / shape_norms

        texts = [w.summary_text for w in windows]
        if settings.use_llm_embeddings:
            try:
                self.text_matrix = self._compute_llm_embeddings(texts)
                self.embedding_mode = "llamaindex"
            except Exception:
                self.text_matrix = self._fit_tfidf(texts)
                self.embedding_mode = "tfidf"
        else:
            self.text_matrix = self._fit_tfidf(texts)
            self.embedding_mode = "tfidf"

        self._active_interval = interval
        self._rebuild_faiss_indexes()
        self.save(window_size, horizon_days, interval=interval)

    def save(self, window_size: int, horizon_days: int, interval: str = "1d") -> None:
        prefix = self._index_prefix(window_size, horizon_days, interval=interval)
        meta_path = Path(f"{prefix}_meta.json")
        vec_path = Path(f"{prefix}_vectors.npz")

        payload = {
            "interval": interval,
            "embedding_mode": self.embedding_mode,
            "vocab": self.vocab,
            "windows": [w.to_dict() for w in self.windows],
            "vector_backends": {
                "faiss": faiss_available(),
            },
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        arrays = {
            "shape_matrix": self.shape_matrix,
            "text_matrix": self.text_matrix,
        }
        if self.idf is not None:
            arrays["idf"] = self.idf
        np.savez_compressed(vec_path, **arrays)

    def exists(self, window_size: int, horizon_days: int, interval: str = "1d") -> bool:
        prefix = self._resolve_prefix(window_size, horizon_days, interval=interval)
        return Path(f"{prefix}_meta.json").exists() and Path(f"{prefix}_vectors.npz").exists()

    def load(self, window_size: int, horizon_days: int, interval: str = "1d") -> None:
        prefix = self._resolve_prefix(window_size, horizon_days, interval=interval)
        meta_path = Path(f"{prefix}_meta.json")
        vec_path = Path(f"{prefix}_vectors.npz")
        if not meta_path.exists() or not vec_path.exists():
            raise FileNotFoundError(
                f"RAG index not found for interval={interval}, window={window_size}, horizon={horizon_days}."
            )

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        self.embedding_mode = payload.get("embedding_mode", "tfidf")
        self.vocab = payload.get("vocab", {})
        self.windows = [TrendWindow.from_dict(w) for w in payload["windows"]]
        self._active_interval = payload.get("interval", interval)

        npz = np.load(vec_path)
        self.shape_matrix = npz["shape_matrix"]
        self.text_matrix = npz["text_matrix"]
        self.idf = npz["idf"] if "idf" in npz.files else None
        self._rebuild_faiss_indexes()

    def retrieve(
        self,
        query: TrendWindow,
        top_k: int = 5,
        min_gap_days: int = 21,
        shape_weight: float = 0.72,
        semantic_weight: float = 0.28,
        use_dtw_rerank: bool = True,
    ) -> list[RetrievalMatch]:
        """Retrieve top-K non-overlapping historical windows similar to the query."""
        if self.shape_matrix is None or self.text_matrix is None or not self.windows:
            raise RuntimeError("RAG index is not loaded or built.")

        q_shape = np.asarray(query.shape_vector, dtype=np.float32)
        q_shape = q_shape / (np.linalg.norm(q_shape) + 1e-8)
        shape_scores = self.shape_matrix @ q_shape

        if self.embedding_mode == "llamaindex":
            q_text = self._compute_llm_embeddings([query.summary_text])[0]
        else:
            q_text = self._transform_tfidf([query.summary_text])[0]
        semantic_scores = self.text_matrix @ q_text

        # Map cosine similarity [-1, 1] -> [0, 1]
        shape_norm = (shape_scores + 1.0) / 2.0
        sem_norm = (semantic_scores + 1.0) / 2.0
        raw_combined = shape_weight * shape_norm + semantic_weight * sem_norm

        # Candidate pool: FAISS shape/text coarse search, then DTW refine.
        candidate_count = min(len(self.windows), max(top_k * 12, 60))
        candidate_indices = self._candidate_indices(q_shape, q_text, raw_combined, candidate_count)

        q_z = _z_normalize(query.normalized_closes)
        dtw_by_index = _batch_dtw(self.windows, candidate_indices, q_z) if use_dtw_rerank else {}
        scored_candidates: list[RetrievalMatch] = []
        for idx in candidate_indices:
            win = self.windows[int(idx)]
            dtw_dist = dtw_by_index.get(int(idx), 0.0)
            dtw_sim = math.exp(-0.55 * dtw_dist) if use_dtw_rerank else float(shape_norm[idx])

            # Blend cosine shape, DTW shape, and semantic score
            final_score = (
                0.45 * float(shape_norm[idx])
                + 0.30 * dtw_sim
                + 0.25 * float(sem_norm[idx])
            )
            scored_candidates.append(
                RetrievalMatch(
                    window=win,
                    combined_score=round(final_score, 4),
                    shape_score=round(float(shape_norm[idx]), 4),
                    semantic_score=round(float(sem_norm[idx]), 4),
                    dtw_distance=round(dtw_dist, 4),
                )
            )

        scored_candidates.sort(key=lambda m: m.combined_score, reverse=True)

        # Non-Maximum Suppression by timestamp so we return distinct historical episodes.
        # min_gap_days is calendar days; compare via absolute seconds for 4h stamps.
        min_gap_seconds = max(0, int(min_gap_days)) * 24 * 3600
        selected: list[RetrievalMatch] = []
        selected_dates: list[datetime] = []
        for match in scored_candidates:
            cand_end = _parse_window_ts(match.window.end_date)
            if all(abs((cand_end - dt).total_seconds()) >= min_gap_seconds for dt in selected_dates):
                selected.append(match)
                selected_dates.append(cand_end)
            if len(selected) >= top_k:
                break

        return selected
