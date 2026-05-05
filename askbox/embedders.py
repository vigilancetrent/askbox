"""Embedders. SentenceTransformer when available, deterministic hash fallback."""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


class HashEmbedder:
    """Pure-NumPy hash-trick embedder."""

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def encode(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            if not t:
                continue
            for tok in _TOKEN_RE.findall(t.lower()):
                h1 = int.from_bytes(
                    hashlib.md5(tok.encode("utf-8")).digest()[:4], "little"
                )
                h2 = int.from_bytes(
                    hashlib.md5(b"sign:" + tok.encode("utf-8")).digest()[:4],
                    "little",
                )
                bucket = h1 % self.dim
                sign = 1.0 if (h2 % 2) == 0 else -1.0
                out[i, bucket] += sign
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        out /= norms
        return out


class SentenceTransformerEmbedder:
    """Wraps sentence-transformers; lazy-imported."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "SentenceTransformerEmbedder requires sentence-transformers. "
                "Install with: pip install 'askbox[embed]'"
            ) from e
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> np.ndarray:
        vecs = self._model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vecs.astype(np.float32, copy=False)


class OpenAIEmbedder:
    """OpenAI embeddings (drop-in replacement)."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "OpenAIEmbedder requires openai. Install with: pip install 'askbox[llm]'"
            ) from e
        self.model = model
        self._client = OpenAI(api_key=api_key)
        self.dim = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }.get(model, 1536)

    def encode(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> np.ndarray:
        out: list[list[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            out.extend(d.embedding for d in resp.data)
        arr = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


def default_embedder() -> HashEmbedder | SentenceTransformerEmbedder:
    """Best embedder available without raising. Falls back to HashEmbedder."""
    try:
        return SentenceTransformerEmbedder()
    except Exception:
        return HashEmbedder()
