"""SQLiteStore tests."""

from __future__ import annotations

import numpy as np

from askbox.store import SQLiteStore
from askbox.types import Chunk, Document


def test_round_trip_document_chunks_embeddings(tmp_path) -> None:
    db = tmp_path / "test.db"
    store = SQLiteStore(str(db))

    doc = Document(doc_id="d1", source="a.txt", text="hello world", metadata={"k": 1})
    store.upsert_doc(doc)

    c1 = Chunk(chunk_id="d1:0:5", doc_id="d1", text="hello", start=0, end=5)
    c2 = Chunk(chunk_id="d1:6:11", doc_id="d1", text="world", start=6, end=11)
    store.upsert_chunk(c1)
    store.upsert_chunk(c2)

    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    store.upsert_embedding(c1.chunk_id, v1)
    store.upsert_embedding(c2.chunk_id, v2)
    store.flush()

    chunks, sources, matrix = store.all_chunks_with_embeddings()
    assert len(chunks) == 2
    assert sources == ["a.txt", "a.txt"]
    assert matrix.shape == (2, 3)
    assert matrix[0][0] == 1.0
    assert matrix[1][1] == 1.0

    assert store.doc_count() == 1
    assert store.chunk_count() == 2


def test_clear_removes_everything(tmp_path) -> None:
    db = tmp_path / "test.db"
    store = SQLiteStore(str(db))
    doc = Document(doc_id="d1", source="a.txt", text="x")
    store.upsert_doc(doc)
    store.upsert_chunk(Chunk(chunk_id="c1", doc_id="d1", text="x", start=0, end=1))
    store.upsert_embedding("c1", np.zeros(4, dtype=np.float32))
    store.flush()

    store.clear()
    assert store.doc_count() == 0
    assert store.chunk_count() == 0
    chunks, _, matrix = store.all_chunks_with_embeddings()
    assert chunks == []
    assert matrix.shape == (0, 0)


def test_upsert_doc_replaces_old_chunks(tmp_path) -> None:
    db = tmp_path / "test.db"
    store = SQLiteStore(str(db))
    doc = Document(doc_id="d1", source="a.txt", text="v1")
    store.upsert_doc(doc)
    store.upsert_chunk(Chunk(chunk_id="old", doc_id="d1", text="old", start=0, end=3))
    store.upsert_embedding("old", np.zeros(3, dtype=np.float32))
    store.flush()
    assert store.chunk_count() == 1

    store.upsert_doc(Document(doc_id="d1", source="a.txt", text="v2"))
    store.flush()
    assert store.chunk_count() == 0
