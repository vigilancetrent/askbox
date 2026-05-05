"""Chunking strategies."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from askbox.types import Chunk, Document


def _chunk_id(doc_id: str, start: int, end: int) -> str:
    h = hashlib.sha1(f"{doc_id}:{start}:{end}".encode()).hexdigest()[:12]
    return f"{doc_id}:{start}:{end}:{h}"


@dataclass
class RecursiveSplitter:
    """Recursive character splitter."""

    chunk_size: int = 800
    overlap: int = 80
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def split(self, document: Document) -> list[Chunk]:
        text = document.text
        if not text:
            return []

        windows = self._split_windows(text, 0, len(text), 0)
        if not windows:
            return []

        windows = self._apply_overlap(windows, text)

        chunks: list[Chunk] = []
        for start, end in windows:
            piece = text[start:end]
            if not piece.strip():
                continue
            cid = _chunk_id(document.doc_id, start, end)
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=document.doc_id,
                    text=piece,
                    start=start,
                    end=end,
                )
            )
        return chunks

    def _split_windows(
        self, text: str, start: int, end: int, sep_idx: int
    ) -> list[tuple[int, int]]:
        if end - start <= self.chunk_size:
            return [(start, end)]

        if sep_idx >= len(self.separators):
            return self._hard_split(start, end)

        sep = self.separators[sep_idx]
        if sep == "":
            return self._hard_split(start, end)

        positions: list[int] = []
        idx = start
        while True:
            found = text.find(sep, idx, end)
            if found == -1:
                break
            positions.append(found)
            idx = found + len(sep)

        if not positions:
            return self._split_windows(text, start, end, sep_idx + 1)

        windows: list[tuple[int, int]] = []
        cur = start
        last_split = start
        for pos in positions:
            piece_end = pos + len(sep)
            if piece_end - cur >= self.chunk_size:
                close = last_split if last_split > cur else piece_end
                if close - cur > self.chunk_size:
                    windows.extend(
                        self._split_windows(text, cur, close, sep_idx + 1)
                    )
                else:
                    windows.append((cur, close))
                cur = close
            last_split = piece_end

        if cur < end:
            if end - cur > self.chunk_size:
                windows.extend(self._split_windows(text, cur, end, sep_idx + 1))
            else:
                windows.append((cur, end))

        return [(s, e) for s, e in windows if e > s]

    def _hard_split(self, start: int, end: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        cur = start
        while cur < end:
            nxt = min(cur + self.chunk_size, end)
            out.append((cur, nxt))
            cur = nxt
        return out

    def _apply_overlap(
        self, windows: list[tuple[int, int]], text: str
    ) -> list[tuple[int, int]]:
        if self.overlap <= 0 or len(windows) <= 1:
            return windows
        out: list[tuple[int, int]] = []
        text_len = len(text)
        for i, (s, e) in enumerate(windows):
            new_s = s if i == 0 else max(0, s - self.overlap)
            new_e = e if i == len(windows) - 1 else min(text_len, e + self.overlap)
            out.append((new_s, new_e))
        return out


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class SentenceSplitter:
    """Simple sentence-boundary splitter."""

    chunk_size: int = 600
    overlap_sentences: int = 1

    def split(self, document: Document) -> list[Chunk]:
        text = document.text
        if not text:
            return []
        sentences: list[tuple[int, int]] = []
        cursor = 0
        for m in _SENTENCE_RE.finditer(text):
            end = m.start()
            if end > cursor:
                sentences.append((cursor, end))
            cursor = m.end()
        if cursor < len(text):
            sentences.append((cursor, len(text)))

        if not sentences:
            return []

        chunks: list[Chunk] = []
        i = 0
        while i < len(sentences):
            start = sentences[i][0]
            end = sentences[i][1]
            j = i + 1
            while j < len(sentences) and sentences[j][1] - start <= self.chunk_size:
                end = sentences[j][1]
                j += 1
            piece = text[start:end]
            if piece.strip():
                cid = _chunk_id(document.doc_id, start, end)
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        doc_id=document.doc_id,
                        text=piece,
                        start=start,
                        end=end,
                    )
                )
            if j == i + 1:
                i = j
            else:
                i = max(j - self.overlap_sentences, i + 1)
        return chunks
