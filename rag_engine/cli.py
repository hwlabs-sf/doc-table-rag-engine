"""Command line entry point.

    python -m rag_engine.cli --demo
    python -m rag_engine.cli --path doc.md --query "annular ring minimum"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .chunker import chunk_document
from .records import Chunk
from .retriever import HybridRetriever, cite

DEMO_DOC = """# Board stack-up notes

| layer | function | copper | dielectric |
| --- | --- | --- | --- |
| 1 | signal | 35 um | 0.1 mm |
| 2 | ground | 35 um | 0.2 mm |
| 3 | power | 70 um | 0.2 mm |
| 4 | signal | 35 um | 0.1 mm |

## Fabrication limits

min_trace: 0.15 mm
min_annular_ring: 0.13 mm
min_drill: 0.3 mm
board_thickness: 1.6 mm

| check | rule | source |
| --- | --- | --- |
| DFM001 | annular ring below minimum | IPC-2221 |
| DFM002 | through-hole ring below minimum | IPC-2221 |
| DFM011 | active pin on an unconnected net | internal |
"""

DEMO_QUERIES = (
    "what is the minimum annular ring",
    "which layer is the ground plane",
    "how thick is the board",
    "who won the 1998 world cup",
)


def build(doc: str, doc_id: str = "demo") -> tuple[list[Chunk], HybridRetriever]:
    chunks = chunk_document(doc, doc_id=doc_id, max_chars=400)
    return chunks, HybridRetriever(chunks)


def run_demo(stream=sys.stdout) -> int:
    chunks, retriever = build(DEMO_DOC)
    stream.write(f"chunks: {len(chunks)}\n")
    for chunk in chunks:
        stream.write(f"  {chunk.key}  lines {chunk.span.line_start}-{chunk.span.line_end}  "
                     f"rows {chunk.row_count}\n")
    for query in DEMO_QUERIES:
        stream.write(f"\nquery: {query}\n")
        results = retriever.search(query, k=3)
        if not results:
            stream.write("  abstained: the corpus does not cover this\n")
            continue
        for scored in results:
            first = scored.chunk.text.splitlines()[0][:80]
            stream.write(f"  {cite(scored)}\n    {first}\n")
    return 0


def run_query(path: str, query: str, k: int, stream=sys.stdout) -> int:
    text = Path(path).read_text(encoding="utf-8")
    chunks = chunk_document(text, doc_id=Path(path).stem)
    retriever = HybridRetriever(chunks)
    results = retriever.search(query, k=k)
    if not results:
        stream.write("abstained: the corpus does not cover this\n")
        return 2
    for scored in results:
        stream.write(f"{cite(scored)}\n{scored.chunk.text}\n\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Table-aware hybrid retrieval, stdlib only.")
    parser.add_argument("--demo", action="store_true", help="run the built-in sample corpus")
    parser.add_argument("--path", help="document to index (Markdown, CSV or HTML)")
    parser.add_argument("--query", help="question to ask")
    parser.add_argument("-k", type=int, default=3, help="number of results (default 3)")
    args = parser.parse_args(argv)
    if args.demo:
        return run_demo()
    if args.path and args.query:
        return run_query(args.path, args.query, args.k)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
