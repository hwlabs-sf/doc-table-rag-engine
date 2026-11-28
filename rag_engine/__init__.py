"""Table-aware extraction, chunking and hybrid retrieval, stdlib only."""

from .chunker import chunk_document, chunk_records, chunk_tables
from .extractor import extract, extract_file, group_tables, parse_csv, parse_html, parse_markdown
from .records import Chunk, Record, Span
from .retriever import BM25, HybridRetriever, Scored, TfIdf, cite, rrf, tokenize

__all__ = [
    "BM25", "Chunk", "HybridRetriever", "Record", "Scored", "Span", "TfIdf",
    "chunk_document", "chunk_records", "chunk_tables", "cite", "extract",
    "extract_file", "group_tables", "parse_csv", "parse_html", "parse_markdown",
    "rrf", "tokenize",
]

__version__ = "0.1.0"
