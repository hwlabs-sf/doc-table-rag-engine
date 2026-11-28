# doc-table-rag-engine

Table-aware retrieval for documents where the answer is a row, not a paragraph:
board stack-ups, BOMs, fabrication limits, DFM rule tables, spec sheets.

Most chunkers split a page every N characters. A table cannot survive that — half
a row reads as `VDD: 3.3` with nothing to say what `3.3` refers to. This engine
extracts tables into typed records that carry their header **and** their source
line numbers, packs whole records into chunks, and answers only when the corpus
actually covers the question.

```text
documents ──▶ extractor ──▶ records (span + lines) ──▶ chunker ──▶ BM25 ─┐
   MD/CSV/HTML                header: value pairs       header kept      ├─▶ RRF ──▶ answer or abstain
                                                                  TF-IDF ─┘
```

![architecture](architecture.svg)

## Quick start

```bash
python -m rag_engine.cli --demo

python -m rag_engine.cli --path samples/board.md --query "what is the minimum annular ring"
```

The demo prints the chunks it built, then answers four questions — three from the
sample document and one it refuses, because the corpus does not cover the 1998
World Cup.

## What it does

**Extraction.** `parse_markdown`, `parse_csv` and `parse_html` turn tables into
`Record` objects. Each record knows its document, table index, row index, the
header tuple, the values, the exact character span and the 1-based line range in
the source. Key-value lines (`min_annular_ring: 0.13 mm`) become records too, and
headings are kept so a chunk can explain what it is about.

**Chunking.** `chunk_records` packs whole records up to a character budget. It
never splits a record, repeats the table header at the top of every chunk, and
reports the span from the first record's start to the last record's end — so a
citation can be checked against the file.

**Retrieval.** `BM25` handles exact terms (`dfm001`, `0.13`), `TfIdf` handles
phrasing, and `rrf` fuses the two rankings without pretending the scores are
comparable. `HybridRetriever` then applies an abstention floor: if the best fused
score is below the threshold, it returns an empty list instead of a confident
wrong answer.

## Why the details matter

- **Identifiers are searchable by their parts.** `min_annular_ring` tokenises to
  `min`, `annular`, `ring`, so "minimum annular ring" finds it. Decimals such as
  `0.13` stay one token, because `0.13` and `0.1` are different limits.
- **The header travels with the row.** Every chunk starts with `layer | function |
  copper`, so a retrieved row is self-describing.
- **Spans point at the source, not at the rendered text.** The rendered
  `layer: 1; function: signal` line is what gets indexed; the span still points at
  line 5 of the original file.
- **Abstention is a feature.** A retrieval layer that always returns something
  trains the reader to distrust it. The demo shows the refusal case explicitly.

## API

```python
from rag_engine import chunk_document, HybridRetriever, cite

chunks = chunk_document(open("board.md").read(), doc_id="board", max_chars=600)
retriever = HybridRetriever(chunks, abstain_threshold=0.012)
for hit in retriever.search("minimum annular ring", k=3):
    print(cite(hit))
    print(hit.chunk.text)
```

`cite()` returns `board lines 19-21 (chars 378-541, score 0.033)` — the thing you
paste next to a quotation.

## Tests

```bash
python -m unittest discover -s tests -v
```

38 tests, no network, no fixtures on disk beyond `samples/board.md`. They cover
extraction (header mapping, line numbers, quoted CSV, HTML `th`, key-value
filtering), chunking (header repetition, no row splitting, span coverage, budget
enforcement), retrieval (BM25 exactness, idf monotonicity, TF-IDF self-similarity,
RRF ordering, abstention), and the CLI's exit codes.

## Limitations

- Table detection in Markdown relies on the `| --- |` separator row; a table
  without one is treated as text.
- HTML parsing handles `table/tr/th/td`; `rowspan` and `colspan` are not expanded,
  so a merged cell appears only in the row that declares it.
- The retriever is lexical. A question phrased with entirely different vocabulary
  will abstain rather than guess — which is the intended failure mode here.
- No index persistence: the corpus is rebuilt on each run, which is fine at a few
  thousand rows and not meant for millions.

## License

MIT — see [LICENSE](LICENSE).

---

Built by HW Labs Engineering · [hengwu.online/labs](https://hengwu.online/labs)
