"""Chunker tests."""

from __future__ import annotations

from askbox.chunkers import RecursiveSplitter, SentenceSplitter
from askbox.types import Document


def _doc(text: str) -> Document:
    return Document(doc_id="d1", source="x.txt", text=text)


def test_recursive_short_text_single_chunk() -> None:
    doc = _doc("A short doc.")
    chunks = RecursiveSplitter(chunk_size=800).split(doc)
    assert len(chunks) == 1
    assert chunks[0].text == "A short doc."
    assert chunks[0].start == 0
    assert chunks[0].end == len(doc.text)


def test_recursive_offsets_round_trip() -> None:
    text = "\n\n".join(f"Paragraph number {i} with some content." for i in range(40))
    doc = _doc(text)
    chunks = RecursiveSplitter(chunk_size=120, overlap=0).split(doc)
    assert len(chunks) > 1
    for c in chunks:
        assert doc.text[c.start : c.end] == c.text


def test_recursive_respects_chunk_size() -> None:
    text = "word " * 500
    doc = _doc(text)
    splitter = RecursiveSplitter(chunk_size=200, overlap=0)
    chunks = splitter.split(doc)
    for c in chunks:
        assert (c.end - c.start) <= 250


def test_recursive_overlap_extends_boundaries() -> None:
    text = "\n\n".join(f"para{i} " * 40 for i in range(10))
    doc = _doc(text)
    no_overlap = RecursiveSplitter(chunk_size=400, overlap=0).split(doc)
    with_overlap = RecursiveSplitter(chunk_size=400, overlap=50).split(doc)
    total_no = sum(c.end - c.start for c in no_overlap)
    total_yes = sum(c.end - c.start for c in with_overlap)
    assert total_yes >= total_no


def test_recursive_empty_text() -> None:
    chunks = RecursiveSplitter().split(_doc(""))
    assert chunks == []


def test_recursive_chunk_ids_are_unique() -> None:
    doc = _doc("\n\n".join("para " * 50 for _ in range(20)))
    chunks = RecursiveSplitter(chunk_size=300).split(doc)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_sentence_splitter_packs_sentences() -> None:
    text = " ".join(f"Sentence number {i}." for i in range(60))
    doc = _doc(text)
    chunks = SentenceSplitter(chunk_size=200, overlap_sentences=0).split(doc)
    assert len(chunks) > 1
    for c in chunks:
        assert doc.text[c.start : c.end] == c.text
