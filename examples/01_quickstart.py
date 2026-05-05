"""Quickstart — the canonical 3-line demo."""

from __future__ import annotations

import tempfile
from pathlib import Path

from askbox import Box

CORPUS = {
    "ip_clause.md": (
        "# Intellectual Property\n\n"
        "All work product, deliverables, and intellectual property created during "
        "the engagement shall be owned by the Client."
    ),
    "payment_terms.md": (
        "# Payment Terms\n\n"
        "Invoices are issued monthly, net-30."
    ),
    "termination.md": (
        "# Termination\n\n"
        "Either party may terminate this agreement with 30 days written notice."
    ),
}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, body in CORPUS.items():
            (root / name).write_text(body)

        box = Box.from_path(root, db_path=str(root / "demo.askbox"))
        hits = box.search("Who owns the IP?", top_k=3)

        print(f"Indexed: {box.stats()}")
        print()
        print("Top results for: 'Who owns the IP?'")
        for i, h in enumerate(hits, start=1):
            snippet = h.chunk.text.strip().replace("\n", " ")[:100]
            print(f"  [{i}] {Path(h.source).name}  score={h.score:.4f}")
            print(f"      {snippet}...")


if __name__ == "__main__":
    main()
