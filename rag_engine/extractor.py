"""Extract typed records from Markdown, HTML and CSV tables plus key-value specs.

The point of this module is to keep the *shape* of a table: a row is useless
without its header, so the row text is rebuilt as ``header: value`` pairs and the
header travels with it. Everything is stdlib: ``csv`` for CSV, ``html.parser``
for HTML, and a small line scanner for Markdown.
"""

from __future__ import annotations

import csv
import io
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Sequence

from .records import Record, Span, line_index, line_of

KV_RE = re.compile(r"^\s*([A-Za-z][\w .,/#+-]{0,60}?)\s*[:=]\s*(.+?)\s*$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")


def _cells(line: str) -> list[str]:
    """Split a Markdown table row on unescaped pipes."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    parts, buf, escaped = [], [], False
    for ch in stripped:
        if escaped:
            buf.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "|":
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    return parts


def _row_record(doc_id: str, kind: str, header: Sequence[str], values: Sequence[str],
                text: str, start: int, starts: Sequence[int], table_index: int,
                row_index: int, source_len: int | None = None) -> Record:
    # The span points at the SOURCE line, not at the rendered pairs, so a
    # citation resolves to a line a reader can open.
    end = start + (source_len if source_len is not None else len(text))
    span = Span(start=start, end=end,
                line_start=line_of(start, starts), line_end=line_of(max(start, end - 1), starts))
    meta = {}
    if kind == "table_row" and header:
        pairs = [f"{h}: {v}" for h, v in zip(header, values) if v]
        meta = {"pairs": "; ".join(pairs)}
    return Record(doc_id=doc_id, kind=kind, text=text, span=span,
                  header=tuple(header), values=tuple(values),
                  table_index=table_index, row_index=row_index, meta=meta)


def render_row(header: Sequence[str], values: Sequence[str]) -> str:
    """The searchable text of a row: ``header: value`` pairs, header included."""
    pairs = [f"{h}: {v}" for h, v in zip(header, values) if v]
    return "; ".join(pairs) if pairs else " | ".join(values)


def parse_markdown(text: str, doc_id: str = "doc") -> list[Record]:
    """Markdown tables, headings and key-value lines, in document order."""
    starts = line_index(text)
    records: list[Record] = []
    lines = text.splitlines(keepends=True)
    offset = 0
    table_index = -1
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip("\n")
        heading = HEADING_RE.match(line)
        if heading:
            records.append(_row_record(doc_id, "heading", (), (heading.group(2),),
                                       line, offset, starts, table_index, 0, len(line)))
            offset += len(raw)
            i += 1
            continue
        # a table starts with a header row followed by a separator row
        if i + 1 < len(lines) and "|" in line and SEPARATOR_RE.match(lines[i + 1].rstrip("\n")):
            table_index += 1
            header = _cells(line)
            header_offset = offset
            offset += len(raw) + len(lines[i + 1])
            i += 2
            row_index = 0
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                row_line = lines[i].rstrip("\n")
                values = _cells(row_line)
                pairs_text = render_row(header, values)
                records.append(_row_record(doc_id, "table_row", header, values, pairs_text,
                                           offset, starts, table_index, row_index, len(row_line)))
                row_index += 1
                offset += len(lines[i])
                i += 1
            del header_offset
            continue
        match = KV_RE.match(line)
        if match and not line.lstrip().startswith(("-", "*", "|")):
            key, value = match.group(1).strip(), match.group(2).strip()
            records.append(_row_record(doc_id, "kv", (), (key, value),
                                       f"{key}: {value}", offset, starts, table_index, 0, len(line)))
        offset += len(raw)
        i += 1
    return records


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(re.sub(r"\s+", " ", "".join(self._cell)).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            if any(c for c in self._row):
                self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            if self._table:
                self.tables.append(self._table)
            self._table = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def parse_html(text: str, doc_id: str = "doc") -> list[Record]:
    """Every ``<table>`` becomes typed rows; the first row is the header."""
    parser = _TableParser()
    parser.feed(text)
    starts = line_index(text)
    records: list[Record] = []
    for t_index, table in enumerate(parser.tables):
        if len(table) < 2:
            continue
        header = table[0]
        for r_index, values in enumerate(table[1:]):
            row_text = render_row(header, values)
            first = values[0] if values else ""
            position = text.find(first, 0) if first else -1
            if position < 0:
                position = text.find(header[0]) if header else 0
            records.append(_row_record(doc_id, "table_row", header, values, row_text,
                                       max(position, 0), starts, t_index, r_index, len(first) or 1))
    return records


def parse_csv(text: str, doc_id: str = "doc") -> list[Record]:
    """CSV with a header row; quoted fields and embedded commas survive."""
    starts = line_index(text)
    reader = csv.reader(io.StringIO(text))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        return []
    header = [cell.strip() for cell in rows[0]]
    records: list[Record] = []
    offset = 0
    cursor = 0
    for r_index, values in enumerate(rows[1:]):
        row_text = render_row(header, values)
        probe = values[0].strip() if values else ""
        position = text.find(probe, cursor) if probe else cursor
        if position < 0:
            position = cursor
        cursor = max(position, cursor)
        records.append(_row_record(doc_id, "table_row", header, values, row_text,
                                   position, starts, 0, r_index, len(probe) or 1))
        offset += 1
    del offset
    return records


def extract(text: str, doc_id: str = "doc", hint: str | None = None) -> list[Record]:
    """Dispatch on an explicit hint or on the content itself."""
    kind = (hint or "").lower().lstrip(".")
    if not kind:
        stripped = text.lstrip()
        if stripped.startswith("<") and "<table" in text.lower():
            kind = "html"
        elif "\n|" in text and SEPARATOR_RE.search(text):
            kind = "markdown"
        elif text.count(",") >= 2 and "\n" in text and "|" not in text:
            kind = "csv"
        else:
            kind = "markdown"
    if kind in ("html", "htm"):
        return parse_html(text, doc_id)
    if kind == "csv":
        return parse_csv(text, doc_id)
    return parse_markdown(text, doc_id)


def extract_file(path: str | Path, doc_id: str | None = None) -> list[Record]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    return extract(text, doc_id or p.stem, hint=p.suffix)


def group_tables(records: Iterable[Record]) -> dict[int, list[Record]]:
    """Rows grouped by table index, in document order."""
    tables: dict[int, list[Record]] = {}
    for record in records:
        if record.kind == "table_row":
            tables.setdefault(record.table_index, []).append(record)
    return tables
