"""Unit tests for the record extractor, table-preserving chunker and hybrid retriever.

Run from the repository root:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_engine import (  # noqa: E402
    BM25, Chunk, HybridRetriever, TfIdf, chunk_document, chunk_records, chunk_tables,
    cite, extract, group_tables, parse_csv, parse_html, parse_markdown, rrf, tokenize,
)

MD = """# Stack-up

| layer | function | copper |
| --- | --- | --- |
| 1 | signal | 35 um |
| 2 | ground | 35 um |
| 3 | power | 70 um |

min_annular_ring: 0.13 mm
min_drill: 0.3 mm
"""

CSV = """part,voltage,package
U1,3.3 V,QFN-48
U2,1.8 V,SOT-23
"""

HTML = """<html><body>
<table>
  <tr><th>check</th><th>rule</th></tr>
  <tr><td>DFM001</td><td>annular ring below minimum</td></tr>
  <tr><td>DFM002</td><td>through-hole ring below minimum</td></tr>
</table>
</body></html>
"""


class TestExtractor(unittest.TestCase):
    def test_markdown_row_count(self):
        rows = [r for r in parse_markdown(MD) if r.kind == "table_row"]
        self.assertEqual(len(rows), 3)

    def test_markdown_header_is_carried(self):
        row = parse_markdown(MD)[1]
        self.assertEqual(row.header, ("layer", "function", "copper"))

    def test_markdown_row_text_is_pairs(self):
        row = parse_markdown(MD)[1]
        self.assertIn("layer: 1", row.text)
        self.assertIn("function: signal", row.text)

    def test_markdown_values_are_split(self):
        row = parse_markdown(MD)[2]
        self.assertEqual(row.values, ("2", "ground", "35 um"))

    def test_markdown_line_numbers(self):
        rows = [r for r in parse_markdown(MD) if r.kind == "table_row"]
        self.assertEqual([r.span.line_start for r in rows], [5, 6, 7])

    def test_heading_record(self):
        records = parse_markdown(MD)
        self.assertEqual(records[0].kind, "heading")
        self.assertEqual(records[0].values, ("Stack-up",))

    def test_key_value_records(self):
        kvs = [r for r in parse_markdown(MD) if r.kind == "kv"]
        self.assertEqual([r.values[0] for r in kvs], ["min_annular_ring", "min_drill"])

    def test_key_value_ignores_list_items(self):
        text = "- min_trace: 0.15 mm\nmin_trace: 0.15 mm\n"
        kvs = [r for r in parse_markdown(text) if r.kind == "kv"]
        self.assertEqual(len(kvs), 1)

    def test_csv_quoted_comma(self):
        text = 'name,note\n"board, rev B",ok\n'
        rows = parse_csv(text)
        self.assertEqual(rows[0].values[0], "board, rev B")

    def test_csv_header_mapping(self):
        rows = parse_csv(CSV)
        self.assertEqual(len(rows), 2)
        self.assertIn("voltage: 3.3 V", rows[0].text)

    def test_html_table_parsed(self):
        rows = parse_html(HTML)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].values[0], "DFM001")

    def test_html_uses_th_as_header(self):
        rows = parse_html(HTML)
        self.assertEqual(rows[0].header, ("check", "rule"))

    def test_empty_table_yields_nothing(self):
        self.assertEqual(parse_markdown("| a | b |\n| --- | --- |\n"), [])

    def test_dispatch_markdown(self):
        self.assertEqual(len(extract(MD, "d")), 6)

    def test_dispatch_csv(self):
        rows = extract(CSV, "d", hint="csv")
        self.assertEqual(len(rows), 2)

    def test_dispatch_html(self):
        rows = extract(HTML, "d", hint="html")
        self.assertEqual(len(rows), 2)

    def test_group_tables(self):
        records = extract(MD + "\n| x | y |\n| --- | --- |\n| 1 | 2 |\n", "d")
        tables = group_tables(records)
        self.assertEqual(sorted(tables), [0, 1])


class TestChunker(unittest.TestCase):
    def setUp(self):
        self.records = parse_markdown(MD)
        self.chunks = chunk_records(self.records, max_chars=200)

    def test_chunk_keeps_header(self):
        table_chunks = [c for c in self.chunks if c.table_index == 0 and c.header]
        self.assertTrue(all(c.text.startswith("layer | function | copper") for c in table_chunks))

    def test_chunk_never_splits_a_row(self):
        rebuilt = [r for c in self.chunks for r in c.records]
        self.assertEqual(len(rebuilt), len(self.records))

    def test_chunk_span_covers_first_and_last(self):
        chunk = self.chunks[0]
        self.assertEqual(chunk.span.start, self.records[0].span.start)
        self.assertGreaterEqual(chunk.span.end, chunk.records[-1].span.end)

    def test_chunk_lines_are_ordered(self):
        bounds = [(c.span.line_start, c.span.line_end) for c in self.chunks]
        self.assertEqual(bounds, sorted(bounds))

    def test_chunk_respects_budget(self):
        small = chunk_records(self.records, max_chars=90)
        for chunk in small:
            self.assertLessEqual(len(chunk.text), 90 + len("layer | function | copper\n"))

    def test_chunk_tables_groups_by_table(self):
        chunks = chunk_tables(self.records, max_chars=400)
        self.assertEqual(len({c.table_index for c in chunks}), 1)

    def test_chunk_document_roundtrip(self):
        chunks = chunk_document(MD, "demo", max_chars=200)
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].doc_id, "demo")

    def test_max_chars_floor(self):
        with self.assertRaises(ValueError):
            chunk_records(self.records, max_chars=10)


class TestRetriever(unittest.TestCase):
    def setUp(self):
        self.chunks = chunk_document(MD, "board", max_chars=200)
        self.retriever = HybridRetriever(self.chunks)

    def test_bm25_prefers_exact_term(self):
        bm = BM25(self.chunks)
        top = bm.ranking("annular ring 0.13")[0]
        self.assertIn("annular", self.chunks[top].text)

    def test_idf_downweights_common_token(self):
        # the header repeats in every chunk, "annular" appears once: the repeated
        # token must end up with the lower idf
        text = "| layer | v |\n| --- | --- |\n| 1 | annular |\n| 2 | x |\n| 3 | y |\n"
        chunks = chunk_document(text, "d", max_chars=45)
        bm = BM25(chunks)
        self.assertGreater(bm.df["layer"], bm.df["annular"])
        self.assertLess(bm.idf("layer"), bm.idf("annular"))

    def test_tfidf_identical_document(self):
        tf = TfIdf(self.chunks)
        self.assertAlmostEqual(tf.score(self.chunks[0].text, 0), 1.0, places=6)

    def test_rrf_favours_documents_in_both_rankings(self):
        fused = rrf([[0, 1, 2], [1, 0, 2]])
        self.assertGreater(fused[1], fused[2])

    def test_rrf_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            rrf([[0]], k=0)

    def test_hybrid_returns_k(self):
        results = self.retriever.search("annular ring", k=2)
        self.assertTrue(results)
        self.assertLessEqual(len(results), 2)

    def test_hybrid_abstains_on_unrelated_query(self):
        self.assertEqual(self.retriever.search("who won the 1998 world cup"), [])

    def test_abstain_threshold_is_configurable(self):
        strict = HybridRetriever(self.chunks, abstain_threshold=10.0)
        self.assertEqual(strict.search("annular ring"), [])

    def test_empty_query_abstains(self):
        self.assertEqual(self.retriever.search("   "), [])

    def test_cite_mentions_lines(self):
        result = self.retriever.search("ground plane", k=1)[0]
        self.assertIn("lines", cite(result))
        self.assertIn("board", cite(result))

    def test_tokenize_drops_stopwords(self):
        self.assertEqual(tokenize("the annular ring of the board"), ["annular", "ring", "board"])


class TestCli(unittest.TestCase):
    def test_demo_runs(self):
        proc = subprocess.run([sys.executable, "-m", "rag_engine.cli", "--demo"],
                              cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("chunks:", proc.stdout)
        self.assertIn("abstained", proc.stdout)

    def test_query_abstain_exit_code(self):
        proc = subprocess.run(
            [sys.executable, "-m", "rag_engine.cli", "--path", "samples/board.md",
             "--query", "who won the 1998 world cup"],
            cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
