from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from shastralab.data.filings import load_filings
from shastralab.schemas import Citation, FilingChunk

if TYPE_CHECKING:
    from shastralab.rag.cited_adapter import CitedRagRetriever

_TOKEN_RE = re.compile(r"[a-z]+[0-9]*(?:[a-z]+[0-9]*)*|[0-9][0-9,]*(?:\.[0-9]+)?%?")


def tokenize(text: str) -> list[str]:
    return [tok.rstrip("%").replace(",", "") for tok in _TOKEN_RE.findall(text.lower())]


def load_chunks() -> list[FilingChunk]:
    return [
        FilingChunk(
            chunk_id=f.id,
            ticker=f.ticker,
            period=f.period,
            source=f.source,
            section=f.section,
            url=f.url,
            text=f.text,
        )
        for f in load_filings()
    ]


def _index_text(chunk: FilingChunk) -> str:
    return f"{chunk.ticker} {chunk.period} {chunk.section} {chunk.text}"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    ticker: str
    period: str
    source: str
    section: str
    url: str
    text: str
    score: float
    bm25_score: float
    vector_score: float
    cross_score: float

    def citation(self) -> Citation:
        return Citation(
            chunk_id=self.chunk_id,
            ticker=self.ticker,
            source=self.source,
            url=self.url,
            score=max(self.score, 0.0),
        )


def _ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    return ranks


def _cross_score(query_tokens: list[str], text: str) -> float:
    q = set(query_tokens)
    if not q:
        return 0.0
    doc_tokens = tokenize(text)
    coverage = len(q & set(doc_tokens)) / len(q)
    phrase = 1.0 if " ".join(query_tokens) in " ".join(doc_tokens) else 0.0
    return 0.75 * coverage + 0.25 * phrase


class HybridRetriever:
    def __init__(self, chunks: list[FilingChunk] | None = None, rrf_k: int = 60) -> None:
        self.chunks = list(chunks) if chunks is not None else load_chunks()
        if not self.chunks:
            raise ValueError("retriever needs at least one chunk")
        self.rrf_k = rrf_k
        self._texts = [_index_text(c) for c in self.chunks]
        self._bm25 = BM25Okapi([tokenize(t) for t in self._texts])
        self._vectorizer = TfidfVectorizer(
            tokenizer=tokenize, token_pattern=None, lowercase=False, sublinear_tf=True
        )
        self._tfidf = self._vectorizer.fit_transform(self._texts)

    def retrieve(
        self, query: str, top_k: int = 5, ticker: str | None = None
    ) -> list[RetrievedChunk]:
        q_tokens = tokenize(query)
        if not q_tokens or top_k <= 0:
            return []
        idx = np.arange(len(self.chunks))
        if ticker is not None:
            idx = np.array([i for i, c in enumerate(self.chunks) if c.ticker == ticker])
            if len(idx) == 0:
                return []
        bm25 = np.asarray(self._bm25.get_scores(q_tokens), dtype=float)[idx]
        vector = cosine_similarity(
            self._vectorizer.transform([" ".join(q_tokens)]), self._tfidf[idx]
        ).ravel()
        rrf = 1.0 / (self.rrf_k + _ranks(bm25)) + 1.0 / (self.rrf_k + _ranks(vector))
        pool = int(min(len(idx), max(top_k * 4, top_k)))
        pool_pos = np.argsort(-rrf, kind="stable")[:pool]
        max_rrf = float(rrf[pool_pos].max())
        scored: list[tuple[float, int, RetrievedChunk]] = []
        for pos in pool_pos:
            gi = int(idx[pos])
            chunk = self.chunks[gi]
            cross = _cross_score(q_tokens, self._texts[gi])
            fused = float(rrf[pos]) / max_rrf if max_rrf > 0 else 0.0
            score = 0.5 * fused + 0.5 * cross
            scored.append(
                (
                    score,
                    gi,
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        ticker=chunk.ticker,
                        period=chunk.period,
                        source=chunk.source,
                        section=chunk.section,
                        url=chunk.url,
                        text=chunk.text,
                        score=score,
                        bm25_score=float(bm25[pos]),
                        vector_score=float(vector[pos]),
                        cross_score=cross,
                    ),
                )
            )
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [hit for _, _, hit in scored[:top_k]]


@lru_cache(maxsize=1)
def _hybrid_default() -> HybridRetriever:
    return HybridRetriever()


@lru_cache(maxsize=1)
def _cited_default() -> CitedRagRetriever:
    from shastralab.rag.cited_adapter import CitedRagRetriever

    return CitedRagRetriever()


def default_retriever() -> HybridRetriever | CitedRagRetriever:
    if os.getenv("SHASTRA_RAG_BACKEND", "hybrid").strip().lower() == "cited":
        return _cited_default()
    return _hybrid_default()


def retrieve(query: str, top_k: int = 5, ticker: str | None = None) -> list[RetrievedChunk]:
    return default_retriever().retrieve(query, top_k=top_k, ticker=ticker)
