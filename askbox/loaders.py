"""File loaders. Registry keyed by extension."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Callable

LoaderFn = Callable[[Path], str]
_REGISTRY: dict[str, LoaderFn] = {}


def register(ext: str) -> Callable[[LoaderFn], LoaderFn]:
    ext = ext.lower()

    def deco(fn: LoaderFn) -> LoaderFn:
        _REGISTRY[ext] = fn
        return fn

    return deco


def supported_extensions() -> set[str]:
    return set(_REGISTRY.keys())


def load_file(path: Path) -> str:
    ext = path.suffix.lower()
    loader = _REGISTRY.get(ext)
    if loader is None:
        raise ValueError(f"no loader registered for extension {ext!r}")
    return loader(path)


@register(".txt")
@register(".md")
@register(".markdown")
@register(".rst")
@register(".log")
def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE
)
_WS_RE = re.compile(r"[ \t]+")
_NL_RE = re.compile(r"\n{3,}")


@register(".html")
@register(".htm")
def _load_html(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = _SCRIPT_STYLE_RE.sub(" ", raw)
    text = _TAG_RE.sub(" ", raw)
    text = (
        text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    text = _WS_RE.sub(" ", text)
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


@register(".json")
def _load_json(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    parts: list[str] = []

    def _walk(node: object) -> None:
        if isinstance(node, str):
            parts.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(data)
    return "\n".join(p for p in parts if p.strip())


@register(".csv")
def _load_csv(path: Path) -> str:
    out: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            cleaned = [c.strip() for c in row if c and c.strip()]
            if cleaned:
                out.append(" | ".join(cleaned))
    return "\n".join(out)


@register(".pdf")
def _load_pdf(path: Path) -> str:
    try:
        import pypdf
    except ImportError as e:
        raise ImportError(
            "PDF support requires pypdf. Install with: pip install 'askbox[pdf]'"
        ) from e
    reader = pypdf.PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n\n".join(p for p in pages if p.strip())
