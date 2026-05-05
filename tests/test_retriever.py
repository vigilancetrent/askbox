"""Retriever tests."""

from __future__ import annotations

from askbox import Box
from askbox.chunkers import RecursiveSplitter
from askbox.embedders import HashEmbedder


def _box(tmp_path) -> Box:
    return Box(
        db_path=str(tmp_path / "t.db"),
        embedder=HashEmbedder(dim=64),
        chunker=RecursiveSplitter(chunk_size=400, overlap=0),
    )


def test_top_k_respects_limit(tmp_path) -> None:
    box = _box(tmp_path)
    for i in range(10):
        box.add(source=f"doc_{i}.txt", text=f"content number {i} talks about topic {i}.")
    hits = box.search("topic", top_k=3)
    assert len(hits) == 3
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_alpha_extremes_change_ranking(tmp_path) -> None:
    box = _box(tmp_path)
    box.add(source="exact.txt", text="The exact phrase indemnification appears here.")
    box.add(source="paraphrase.txt", text=(
        "This document discusses liability protection and contract clauses "
        "around hold-harmless agreements at length."
    ))
    box.add(source="unrelated.txt", text="The cat sat on the mat. The dog barked.")

    bm25_hits = box.search("indemnification", top_k=3, alpha=0.0)
    vec_hits = box.search("indemnification", top_k=3, alpha=1.0)

    assert bm25_hits[0].source == "exact.txt"
    assert bm25_hits[-1].source == "unrelated.txt" or vec_hits[-1].source == "unrelated.txt"


def test_hybrid_fusion_picks_overlap(tmp_path) -> None:
    box = _box(tmp_path)
    box.add(source="A.txt", text=(
        "Refund policy: customers may request a refund within 30 days "
        "of purchase. Refunds are processed via the original payment method."
    ))
    box.add(source="B.txt", text="refund refund refund unrelated content here.")
    box.add(source="C.txt", text="The weather today is sunny and warm.")

    hits = box.search("how do I get a refund?", top_k=3, alpha=0.5)
    sources = [h.source for h in hits]
    assert "A.txt" in sources[:2]


def test_invalid_alpha_raises(tmp_path) -> None:
    import pytest

    box = _box(tmp_path)
    box.add(source="x.txt", text="content")
    with pytest.raises(ValueError):
        box.search("anything", alpha=1.5)


def test_hit_carries_component_scores(tmp_path) -> None:
    box = _box(tmp_path)
    box.add(source="x.txt", text="apples are sweet and red.")
    box.add(source="y.txt", text="bananas are yellow and curved.")
    hits = box.search("apples", top_k=2)
    for h in hits:
        assert isinstance(h.vector_score, float)
        assert isinstance(h.bm25_score, float)
