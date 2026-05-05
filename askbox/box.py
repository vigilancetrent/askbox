"""The Box — main entry point."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any

from askbox.chunkers import RecursiveSplitter
from askbox.embedders import default_embedder
from askbox.loaders import load_file, supported_extensions
from askbox.retriever import HybridRetriever
from askbox.store import SQLiteStore
from askbox.types import Answer, Document, Hit


def _doc_id(source: str) -> str:
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:16]


class Box:
    """A retrieval box. Point it at a folder, ask it questions."""

    def __init__(
        self,
        db_path: str | Path = "askbox.db",
        embedder: Any | None = None,
        chunker: Any | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.store = SQLiteStore(self.db_path)
        self.embedder = embedder if embedder is not None else default_embedder()
        self.chunker = chunker if chunker is not None else RecursiveSplitter()
        self._retriever: HybridRetriever | None = None

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        db_path: str | Path = "askbox.db",
        embedder: Any | None = None,
        chunker: Any | None = None,
        recursive: bool = True,
        **opts: Any,
    ) -> "Box":
        """Walk `path`, load supported files, chunk, embed, index."""
        box = cls(db_path=db_path, embedder=embedder, chunker=chunker)
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(f"path does not exist: {path}")

        if root.is_file():
            files = [root]
        else:
            pattern = "**/*" if recursive else "*"
            files = [p for p in root.glob(pattern) if p.is_file()]

        exts = supported_extensions()
        loaded = 0
        for fp in files:
            if fp.suffix.lower() not in exts:
                continue
            try:
                text = load_file(fp)
            except Exception as e:
                if opts.get("strict"):
                    raise
                print(f"[askbox] skipping {fp}: {e}")
                continue
            if not text or not text.strip():
                continue
            box.add(source=str(fp), text=text)
            loaded += 1

        if loaded == 0 and opts.get("strict"):
            raise ValueError(f"no supported files found under {path}")

        return box

    @classmethod
    def load(cls, path: str | Path) -> "Box":
        path = str(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"no askbox file at {path}")
        return cls(db_path=path)

    def save(self, path: str | Path) -> None:
        target = str(path)
        self.store.flush()
        if os.path.abspath(target) == os.path.abspath(self.db_path):
            return
        shutil.copyfile(self.db_path, target)

    def add(
        self,
        source: str,
        text: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a single document."""
        if text is None:
            text = load_file(Path(source))
        if not text or not text.strip():
            return

        doc_id = _doc_id(source)
        document = Document(
            doc_id=doc_id, source=source, text=text, metadata=metadata or {}
        )
        self.store.upsert_doc(document)

        chunks = self.chunker.split(document)
        if not chunks:
            return

        vectors = self.embedder.encode([c.text for c in chunks])
        for chunk, vec in zip(chunks, vectors):
            self.store.upsert_chunk(chunk)
            self.store.upsert_embedding(chunk.chunk_id, vec)

        self._retriever = None

    def clear(self) -> None:
        self.store.clear()
        self._retriever = None

    def _ensure_retriever(self) -> HybridRetriever:
        if self._retriever is None:
            chunks, sources, matrix = self.store.all_chunks_with_embeddings()
            self._retriever = HybridRetriever(
                chunks=chunks,
                sources=sources,
                matrix=matrix,
                embedder=self.embedder,
            )
        return self._retriever

    def search(
        self, query: str, top_k: int = 5, alpha: float = 0.5
    ) -> list[Hit]:
        if len(self) == 0:
            return []
        retriever = self._ensure_retriever()
        return retriever.search(query, top_k=top_k, alpha=alpha)

    def ask(
        self,
        query: str,
        top_k: int = 5,
        model: str = "claude-opus-4-7",
        alpha: float = 0.5,
    ) -> Answer:
        if len(self) == 0:
            raise ValueError(
                "Box is empty — add documents first via Box.from_path() or box.add()."
            )
        hits = self.search(query, top_k=top_k, alpha=alpha)
        from askbox.answer import synthesize
        return synthesize(query=query, hits=hits, model=model)

    def __len__(self) -> int:
        return self.store.chunk_count()

    def stats(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "documents": self.store.doc_count(),
            "chunks": self.store.chunk_count(),
            "embedder": type(self.embedder).__name__,
            "embedding_dim": getattr(self.embedder, "dim", None),
            "chunker": type(self.chunker).__name__,
        }

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"Box(db={s['db_path']!r}, docs={s['documents']}, "
            f"chunks={s['chunks']}, embedder={s['embedder']})"
        )
