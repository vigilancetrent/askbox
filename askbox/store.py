"""SQLite-backed store. Single file. Stdlib only."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from askbox.types import Chunk, Document

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,
    source        TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   TEXT PRIMARY KEY,
    doc_id     TEXT NOT NULL,
    text       TEXT NOT NULL,
    start      INTEGER NOT NULL,
    end        INTEGER NOT NULL,
    FOREIGN KEY(doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT PRIMARY KEY,
    dim      INTEGER NOT NULL,
    vector   BLOB NOT NULL,
    FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class SQLiteStore:
    """Thin wrapper around sqlite3 for documents, chunks, embeddings."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def upsert_doc(self, doc: Document) -> None:
        self._conn.execute(
            "INSERT INTO documents (doc_id, source, metadata_json) VALUES (?, ?, ?) "
            "ON CONFLICT(doc_id) DO UPDATE SET source=excluded.source, "
            "metadata_json=excluded.metadata_json",
            (doc.doc_id, doc.source, json.dumps(doc.metadata)),
        )
        self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
        self._conn.commit()

    def upsert_chunk(self, chunk: Chunk) -> None:
        self._conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, text, start, end) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(chunk_id) DO UPDATE SET text=excluded.text, "
            "start=excluded.start, end=excluded.end",
            (chunk.chunk_id, chunk.doc_id, chunk.text, chunk.start, chunk.end),
        )

    def upsert_embedding(self, chunk_id: str, vector: np.ndarray) -> None:
        v = np.asarray(vector, dtype=np.float32)
        if v.ndim != 1:
            raise ValueError(f"embedding must be 1-D, got shape {v.shape}")
        self._conn.execute(
            "INSERT INTO embeddings (chunk_id, dim, vector) VALUES (?, ?, ?) "
            "ON CONFLICT(chunk_id) DO UPDATE SET dim=excluded.dim, "
            "vector=excluded.vector",
            (chunk_id, int(v.shape[0]), v.tobytes()),
        )

    def flush(self) -> None:
        self._conn.commit()

    def chunk_count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM chunks")
        return int(cur.fetchone()[0])

    def doc_count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM documents")
        return int(cur.fetchone()[0])

    def list_documents(self) -> list[tuple[str, str, dict]]:
        rows = self._conn.execute(
            "SELECT doc_id, source, metadata_json FROM documents ORDER BY source"
        ).fetchall()
        out: list[tuple[str, str, dict]] = []
        for doc_id, source, meta_json in rows:
            try:
                meta = json.loads(meta_json) if meta_json else {}
            except json.JSONDecodeError:
                meta = {}
            out.append((doc_id, source, meta))
        return out

    def all_chunks_with_embeddings(
        self,
    ) -> tuple[list[Chunk], list[str], np.ndarray]:
        rows = self._conn.execute(
            "SELECT c.chunk_id, c.doc_id, c.text, c.start, c.end, "
            "       d.source, e.dim, e.vector "
            "FROM chunks c "
            "JOIN documents d ON d.doc_id = c.doc_id "
            "JOIN embeddings e ON e.chunk_id = c.chunk_id "
            "ORDER BY c.doc_id, c.start"
        ).fetchall()

        if not rows:
            return [], [], np.zeros((0, 0), dtype=np.float32)

        chunks: list[Chunk] = []
        sources: list[str] = []
        vectors: list[np.ndarray] = []
        first_dim = int(rows[0][6])
        for chunk_id, doc_id, text, start, end, source, dim, vector_blob in rows:
            if int(dim) != first_dim:
                continue
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    text=text,
                    start=int(start),
                    end=int(end),
                )
            )
            sources.append(source)
            vectors.append(
                np.frombuffer(vector_blob, dtype=np.float32).reshape(first_dim)
            )

        matrix = np.vstack(vectors) if vectors else np.zeros(
            (0, first_dim), dtype=np.float32
        )
        return chunks, sources, matrix

    def clear(self) -> None:
        self._conn.executescript(
            "DELETE FROM embeddings; DELETE FROM chunks; DELETE FROM documents;"
        )
        self._conn.commit()

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    def __del__(self) -> None:
        self.close()
