"""End-to-end Box tests using HashEmbedder."""

from __future__ import annotations

import pytest

from askbox import Box
from askbox.chunkers import RecursiveSplitter
from askbox.embedders import HashEmbedder


def _make_box(tmp_path, name: str = "t.db") -> Box:
    return Box(
        db_path=str(tmp_path / name),
        embedder=HashEmbedder(dim=64),
        chunker=RecursiveSplitter(chunk_size=200, overlap=20),
    )


def test_add_and_search(tmp_path) -> None:
    box = _make_box(tmp_path)
    box.add(source="contract.txt", text=(
        "The intellectual property clause states that all IP created during the engagement "
        "remains with the client. The vendor retains no rights to derivative works."
    ))
    box.add(source="memo.txt", text=(
        "Office hours are 9 to 5. Lunch is provided on Fridays. Parking is free."
    ))
    hits = box.search("Who owns intellectual property?", top_k=2)
    assert len(hits) >= 1
    assert hits[0].source == "contract.txt"


def test_empty_box_ask_raises(tmp_path) -> None:
    box = _make_box(tmp_path)
    with pytest.raises(ValueError):
        box.ask("anything?")


def test_search_on_empty_box_returns_empty(tmp_path) -> None:
    box = _make_box(tmp_path)
    assert box.search("anything") == []


def test_save_and_load_preserves_state(tmp_path) -> None:
    src = tmp_path / "a.db"
    dst = tmp_path / "b.askbox"
    box = Box(db_path=str(src), embedder=HashEmbedder(dim=64))
    box.add(source="doc.txt", text="This is some content about pythons and snakes.")
    box.save(str(dst))

    box2 = Box.load(str(dst))
    assert len(box2) == len(box)
    assert box2.stats()["documents"] == 1
    hits = box2.search("snakes", top_k=1)
    assert len(hits) == 1


def test_clear_empties_box(tmp_path) -> None:
    box = _make_box(tmp_path)
    box.add(source="a.txt", text="some content")
    assert len(box) >= 1
    box.clear()
    assert len(box) == 0


def test_from_path_indexes_directory(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("Apples are red and round.")
    (tmp_path / "b.md").write_text("# Bananas\nBananas are yellow.")
    (tmp_path / "ignore.bin").write_bytes(b"\x00\x01\x02")

    box = Box.from_path(
        tmp_path,
        db_path=str(tmp_path / "box.db"),
        embedder=HashEmbedder(dim=64),
    )
    assert box.stats()["documents"] == 2
    hits = box.search("yellow fruit", top_k=2)
    assert any("b.md" in h.source for h in hits)


def test_html_loader_strips_tags(tmp_path) -> None:
    html_file = tmp_path / "page.html"
    html_file.write_text(
        "<html><head><style>body{color:red}</style></head>"
        "<body><h1>Hello</h1><p>World &amp; everyone</p>"
        "<script>alert(1)</script></body></html>"
    )
    box = Box(db_path=str(tmp_path / "box.db"), embedder=HashEmbedder(dim=64))
    box.add(source=str(html_file))
    docs = box.store.list_documents()
    assert len(docs) == 1
    chunks, _, _ = box.store.all_chunks_with_embeddings()
    combined = " ".join(c.text for c in chunks)
    assert "Hello" in combined
    assert "World & everyone" in combined
    assert "alert(1)" not in combined
    assert "<script>" not in combined


def test_stats_reports_counts(tmp_path) -> None:
    box = _make_box(tmp_path)
    box.add(source="x.txt", text="one two three " * 50)
    box.add(source="y.txt", text="four five six " * 50)
    s = box.stats()
    assert s["documents"] == 2
    assert s["chunks"] >= 2
    assert s["embedder"] == "HashEmbedder"
    assert s["embedding_dim"] == 64
