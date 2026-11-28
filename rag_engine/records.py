"""Typed records shared by the extractor, chunker and retriever.

A record is one retrievable unit of a document: a table row, a heading, or a
``key: value`` spec line. Every record knows exactly where it came from, in both
character offsets and line numbers, because "the answer is in row 4 of table 2"
is more useful than a similarity score on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


@dataclass(frozen=True)
class Span:
    """Half-open character range plus the 1-based line numbers it covers."""

    start: int
    end: int
    line_start: int
    line_end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid span {self.start}:{self.end}")
        if self.line_start < 1 or self.line_end < self.line_start:
            raise ValueError(f"invalid lines {self.line_start}:{self.line_end}")

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Record:
    """One row or line, with its provenance."""

    doc_id: str
    kind: str                       # "table_row" | "kv" | "heading"
    text: str
    span: Span
    header: tuple[str, ...] = ()
    values: tuple[str, ...] = ()
    table_index: int = 0
    row_index: int = 0
    meta: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in ("table_row", "kv", "heading"):
            raise ValueError(f"unknown record kind {self.kind!r}")

    @property
    def key(self) -> str:
        """Stable identity: document, table, row (or line for key-value records)."""
        if self.kind == "table_row":
            return f"{self.doc_id}#t{self.table_index}r{self.row_index}"
        return f"{self.doc_id}#L{self.span.line_start}"

    def as_pairs(self) -> tuple[tuple[str, str], ...]:
        """Header/value pairs, for rendering a single row without its table."""
        if self.kind == "table_row" and self.header:
            return tuple(zip(self.header, self.values))
        return ()


@dataclass(frozen=True)
class Chunk:
    """A retrieval unit: one or more records that must stay together."""

    doc_id: str
    text: str
    span: Span
    records: tuple[Record, ...]
    header: tuple[str, ...] = ()
    table_index: int = 0

    @property
    def key(self) -> str:
        return f"{self.doc_id}#c{self.span.start}"

    @property
    def row_count(self) -> int:
        return sum(1 for r in self.records if r.kind == "table_row")


def line_index(text: str) -> Sequence[int]:
    """Character offset of the start of every line (0-based index → offset)."""
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def line_of(offset: int, starts: Sequence[int]) -> int:
    """1-based line number containing a character offset."""
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= offset:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1
