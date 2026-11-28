"""Table-preserving chunking.

A table row is the smallest meaningful unit: splitting one in half produces text
that no longer means anything ("VDD: 3.3"). So the chunker packs whole records
into a chunk up to a character budget, repeats the table header at the top of
every chunk, and reports the exact character span and line range the chunk
covers, so a citation can point back at the source.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .extractor import group_tables
from .records import Chunk, Record, Span

DEFAULT_MAX_CHARS = 700


def _chunk_text(records: Sequence[Record], header: Sequence[str], include_header: bool) -> str:
    body = [r.text for r in records]
    if include_header and header:
        return " | ".join(header) + "\n" + "\n".join(body)
    return "\n".join(body)


def chunk_records(records: Sequence[Record], max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Pack records into chunks without ever splitting a record."""
    if max_chars < 40:
        raise ValueError("max_chars must be at least 40")

    chunks: list[Chunk] = []
    buffer: list[Record] = []

    def flush() -> None:
        if not buffer:
            return
        header = buffer[0].header if buffer[0].kind == "table_row" else ()
        text = _chunk_text(buffer, header, include_header=True)
        span = Span(start=buffer[0].span.start, end=buffer[-1].span.end,
                    line_start=buffer[0].span.line_start, line_end=buffer[-1].span.line_end)
        chunks.append(Chunk(doc_id=buffer[0].doc_id, text=text, span=span,
                            records=tuple(buffer), header=tuple(header),
                            table_index=buffer[0].table_index))
        buffer.clear()

    for record in records:
        candidate = _chunk_text(buffer + [record],
                                buffer[0].header if buffer and buffer[0].kind == "table_row" else (),
                                include_header=True)
        if buffer and len(candidate) > max_chars:
            flush()
        buffer.append(record)
    flush()
    return chunks


def chunk_document(text: str, doc_id: str = "doc", max_chars: int = DEFAULT_MAX_CHARS,
                   hint: str | None = None) -> list[Chunk]:
    from .extractor import extract
    return chunk_records(extract(text, doc_id, hint=hint), max_chars=max_chars)


def chunk_tables(records: Iterable[Record], max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """One chunk per table (or a few, if the table is larger than the budget)."""
    chunks: list[Chunk] = []
    for _, rows in sorted(group_tables(records).items()):
        chunks.extend(chunk_records(rows, max_chars=max_chars))
    return chunks
