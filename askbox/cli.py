"""askbox CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from askbox.box import Box


def _cmd_add(args: argparse.Namespace) -> int:
    box = Box(db_path=args.db)
    path = Path(args.path)
    if not path.exists():
        print(f"error: path does not exist: {path}", file=sys.stderr)
        return 2
    if path.is_file():
        box.add(source=str(path))
        print(f"added {path}")
    else:
        Box.from_path(path, db_path=args.db, embedder=box.embedder)
        print(f"indexed {path} -> {args.db}")
    s = box.stats()
    print(f"  documents={s['documents']}  chunks={s['chunks']}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    box = Box.load(args.db)
    if len(box) == 0:
        print("error: box is empty. add documents first.", file=sys.stderr)
        return 2
    answer = box.ask(args.question, top_k=args.top_k, alpha=args.alpha)
    print(answer.text)
    print()
    print("Citations:")
    for i, hit in enumerate(answer.citations, start=1):
        print(f"  [{i}] {hit.source}  (score={hit.score:.4f})")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    box = Box.load(args.db)
    if len(box) == 0:
        print("error: box is empty. add documents first.", file=sys.stderr)
        return 2
    hits = box.search(args.query, top_k=args.top_k, alpha=args.alpha)
    for i, hit in enumerate(hits, start=1):
        snippet = hit.chunk.text.strip().replace("\n", " ")
        if len(snippet) > 200:
            snippet = snippet[:197] + "..."
        print(f"[{i}] {hit.source}  score={hit.score:.4f} "
              f"(vec={hit.vector_score:.3f}, bm25={hit.bm25_score:.3f})")
        print(f"    {snippet}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    box = Box.load(args.db)
    docs = box.store.list_documents()
    if not docs:
        print("(empty)")
        return 0
    for doc_id, source, _meta in docs:
        print(f"{doc_id}  {source}")
    s = box.stats()
    print(f"\n{s['documents']} documents, {s['chunks']} chunks")
    return 0


def _cmd_clear(args: argparse.Namespace) -> int:
    box = Box.load(args.db) if Path(args.db).exists() else Box(db_path=args.db)
    box.clear()
    print(f"cleared {args.db}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="askbox", description="RAG without the religion."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="add a file or folder to the box")
    p_add.add_argument("path")
    p_add.add_argument("--to", dest="db", default="askbox.db")
    p_add.set_defaults(func=_cmd_add)

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--db", default="askbox.db")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--alpha", type=float, default=0.5)
    p_ask.set_defaults(func=_cmd_ask)

    p_search = sub.add_parser("search", help="search without LLM synthesis")
    p_search.add_argument("query")
    p_search.add_argument("--db", default="askbox.db")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--alpha", type=float, default=0.5)
    p_search.set_defaults(func=_cmd_search)

    p_list = sub.add_parser("list", help="list documents in the box")
    p_list.add_argument("--db", default="askbox.db")
    p_list.set_defaults(func=_cmd_list)

    p_clear = sub.add_parser("clear", help="delete all data from the box")
    p_clear.add_argument("--db", default="askbox.db")
    p_clear.set_defaults(func=_cmd_clear)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
