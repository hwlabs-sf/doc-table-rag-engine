"""Hybrid retrieval: BM25 for exact terms, TF-IDF cosine for phrasing, RRF to fuse.

Neither ranker is clever on its own. BM25 finds "0.10 mm annular ring" because the
tokens match exactly, TF-IDF copes when the question uses different words for the
same thing, and reciprocal-rank fusion combines them without pretending the two
scores are commensurable. The abstention threshold is the part that matters in
production: a retrieval that always answers is worse than one that says "the
documents do not cover that".
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from .records import Chunk

# Identifiers are searchable by their parts: min_annular_ring -> min, annular, ring,
# while decimals such as 0.13 stay one token.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOPWORDS = frozenset("""
a an and are as at be by for from has have how i if in into is it its of on or
that the their then there these this to was were what when where which who why
will with you your
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Scored:
    chunk: Chunk
    score: float
    bm25: float = 0.0
    tfidf: float = 0.0
    rank_bm25: int = 0
    rank_tfidf: int = 0


class BM25:
    """Okapi BM25 over chunk texts."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be > 0 and b within 0..1")
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.docs = [tokenize(c.text) for c in self.chunks]
        self.lengths = [len(d) for d in self.docs]
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.freqs: list[dict[str, int]] = []
        for doc in self.docs:
            freq: dict[str, int] = {}
            for token in doc:
                freq[token] = freq.get(token, 0) + 1
            self.freqs.append(freq)
        self.df: dict[str, int] = {}
        for freq in self.freqs:
            for token in freq:
                self.df[token] = self.df.get(token, 0) + 1
        self.n = len(self.docs)

    def idf(self, token: str) -> float:
        df = self.df.get(token, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: Sequence[str], index: int) -> float:
        if not query_tokens or index >= self.n:
            return 0.0
        freq = self.freqs[index]
        dl = self.lengths[index] or 1
        total = 0.0
        for token in query_tokens:
            tf = freq.get(token, 0)
            if not tf:
                continue
            denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            total += self.idf(token) * (tf * (self.k1 + 1)) / denom if denom else 0.0
        return total

    def ranking(self, query: str) -> list[int]:
        tokens = tokenize(query)
        scores = [(i, self.score(tokens, i)) for i in range(self.n)]
        scores.sort(key=lambda pair: pair[1], reverse=True)
        return [i for i, s in scores if s > 0]


class TfIdf:
    """L2-normalised TF-IDF cosine similarity."""

    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = list(chunks)
        self.docs = [tokenize(c.text) for c in self.chunks]
        df: dict[str, int] = {}
        for doc in self.docs:
            for token in set(doc):
                df[token] = df.get(token, 0) + 1
        self.n = len(self.docs)
        self.idf = {t: math.log((1 + self.n) / (1 + c)) + 1 for t, c in df.items()}
        self.vectors = [self._vector(doc) for doc in self.docs]

    def _vector(self, tokens: Sequence[str]) -> dict[str, float]:
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {t: v / norm for t, v in vec.items()} if norm else {}

    def score(self, query: str, index: int) -> float:
        if index >= len(self.vectors):
            return 0.0
        qvec = self._vector(tokenize(query))
        return sum(w * self.vectors[index].get(t, 0.0) for t, w in qvec.items())

    def ranking(self, query: str) -> list[int]:
        scores = [(i, self.score(query, i)) for i in range(len(self.vectors))]
        scores.sort(key=lambda pair: pair[1], reverse=True)
        return [i for i, s in scores if s > 0]


def rrf(rankings: Iterable[Sequence[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion: sum of 1/(k + rank) over the input rankings."""
    if k < 1:
        raise ValueError("rrf k must be >= 1")
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + position)
    return fused


class HybridRetriever:
    """BM25 + TF-IDF, fused with RRF, with an abstention floor."""

    def __init__(self, chunks: Sequence[Chunk], abstain_threshold: float = 0.012,
                 rrf_k: int = 60):
        if not chunks:
            raise ValueError("retriever needs at least one chunk")
        self.chunks = list(chunks)
        self.bm25 = BM25(self.chunks)
        self.tfidf = TfIdf(self.chunks)
        self.abstain_threshold = abstain_threshold
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 5) -> list[Scored]:
        """Top-k fused results, or an empty list when the corpus does not cover the query."""
        if k < 1:
            raise ValueError("k must be >= 1")
        tokens = tokenize(query)
        if not tokens:
            return []
        bm_ranking = self.bm25.ranking(query)
        tf_ranking = self.tfidf.ranking(query)
        fused = rrf([bm_ranking, tf_ranking], k=self.rrf_k)
        if not fused:
            return []
        best = max(fused.values())
        if best < self.abstain_threshold:
            return []
        bm_rank = {idx: pos for pos, idx in enumerate(bm_ranking, start=1)}
        tf_rank = {idx: pos for pos, idx in enumerate(tf_ranking, start=1)}
        ordered = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)[:k]
        return [
            Scored(chunk=self.chunks[idx], score=score,
                   bm25=self.bm25.score(tokens, idx), tfidf=self.tfidf.score(query, idx),
                   rank_bm25=bm_rank.get(idx, 0), rank_tfidf=tf_rank.get(idx, 0))
            for idx, score in ordered
        ]


def cite(scored: Scored) -> str:
    """A citation line a reader can act on."""
    span = scored.chunk.span
    return (f"{scored.chunk.doc_id} lines {span.line_start}-{span.line_end} "
            f"(chars {span.start}-{span.end}, score {scored.score:.3f})")
