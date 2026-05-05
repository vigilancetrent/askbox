"""Hybrid retriever: vector + BM25, fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from askbox.types import Chunk, Hit

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


class HybridRetriever:
    """Holds the in-memory matrix + BM25 index for a Box."""

    def __init__(
        self,
        chunks: list[Chunk],
        sources: list[str],
        matrix: np.ndarray,
        embedder: Any,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.sources = sources
        self.matrix = matrix
        self.embedder = embedder
        self.rrf_k = rrf_k
        self._bm25 = None

        if self.matrix.size > 0:
            norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.matrix = self.matrix / norms

    def _ensure_bm25(self) -> Any:
        if self._bm25 is None:
            try:
                from rank_bm25 import BM25Okapi
            except ImportError as e:
                raise ImportError(
                    "BM25 search requires rank-bm25. Install with: pip install rank-bm25"
                ) from e
            tokenized = [_tokenize(c.text) for c in self.chunks]
            if not any(tokenized):
                tokenized = [["__empty__"] for _ in self.chunks]
            self._bm25 = BM25Okapi(tokenized)
        return self._bm25

    def search(
        self, query: str, top_k: int = 5, alpha: float = 0.5
    ) -> list[Hit]:
        if not self.chunks:
            return []
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0,1], got {alpha}")

        n = len(self.chunks)
        top_k = max(1, min(top_k, n))
        cand_k = min(n, max(top_k * 4, 20))

        q_vec = self.embedder.encode([query])[0].astype(np.float32, copy=False)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm
        vec_scores = self.matrix @ q_vec
        vec_order = np.argsort(-vec_scores)[:cand_k]

        bm25 = self._ensure_bm25()
        bm25_scores = np.asarray(bm25.get_scores(_tokenize(query)), dtype=np.float64)
        bm25_order = np.argsort(-bm25_scores)[:cand_k]

        fused: dict[int, float] = {}
        for rank, idx in enumerate(vec_order, start=1):
            fused[int(idx)] = fused.get(int(idx), 0.0) + alpha * _rrf_score(
                rank, self.rrf_k
            )
        for rank, idx in enumerate(bm25_order, start=1):
            fused[int(idx)] = fused.get(int(idx), 0.0) + (1 - alpha) * _rrf_score(
                rank, self.rrf_k
            )

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        hits: list[Hit] = []
        for idx, score in ranked:
            hits.append(
                Hit(
                    chunk=self.chunks[idx],
                    source=self.sources[idx],
                    score=float(score),
                    vector_score=float(vec_scores[idx]),
                    bm25_score=float(bm25_scores[idx]),
                )
            )
        return hits
