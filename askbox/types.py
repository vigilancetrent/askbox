"""Core dataclasses used across askbox."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """A source document — typically one file."""

    doc_id: str
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A retrievable slice of a Document."""

    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Hit:
    """One retrieval result."""

    chunk: Chunk
    source: str
    score: float
    vector_score: float
    bm25_score: float


@dataclass(frozen=True)
class Answer:
    """A synthesized answer with citations."""

    text: str
    citations: list[Hit]
    model: str | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
