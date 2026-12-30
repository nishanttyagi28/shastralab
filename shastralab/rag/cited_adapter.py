from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from shastralab.rag.hybrid import RetrievedChunk, load_chunks, tokenize
from shastralab.schemas import FilingChunk

if TYPE_CHECKING:
    from cited_rag.fusion import rrf as _rrf
    from cited_rag.sparse import STOPWORDS, BM25Index
else:
    try:
        from cited_rag.fusion import rrf as _rrf
        from cited_rag.sparse import STOPWORDS, BM25Index
    except ImportError:  # pragma: no cover - cited_rag is an optional dependency

        class BM25Index:
            def __init__(self, texts: list[str]) -> None:
                self._bm25 = BM25Okapi([tokenize(t) for t in texts])
                self.size = len(texts)

            def scores(self, query: str) -> np.ndarray:
                return np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float32)

        STOPWORDS = frozenset({"a", "an", "and", "for", "in", "is", "of", "on", "the", "to"})

        def _rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
            scores: dict[int, float] = {}
            for ranking in rankings:
                for rank, item in enumerate(ranking, start=1):
                    scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            return sorted(scores.items(), key=lambda kv: -kv[1])


def _meaningful(query: str, ticker: str | None) -> set[str]:
    banned = set(STOPWORDS)
    if ticker:
        banned.update(tokenize(ticker))
    return {t for t in tokenize(query) if t not in banned and len(t) > 1}


class CitedRagRetriever:
    def __init__(self, chunks: list[FilingChunk] | None = None, rrf_k: int = 60) -> None:
        self.chunks = list(chunks) if chunks is not None else load_chunks()
        if not self.chunks:
            raise ValueError("retriever needs at least one chunk")
        self.rrf_k = rrf_k
        self._texts = [
            f"{c.ticker} {c.period} {c.section} {c.text}" for c in self.chunks
        ]
        self._doc_tokens = [set(tokenize(t)) for t in self._texts]
        self._ticker_tokens = {t for c in self.chunks for t in tokenize(c.ticker)}
        self._bm25 = BM25Index(self._texts)
        self._vectorizer = TfidfVectorizer(
            tokenizer=tokenize, token_pattern=None, lowercase=False, sublinear_tf=True
        )
        self._tfidf = self._vectorizer.fit_transform(self._texts)

    def retrieve(
        self, query: str, top_k: int = 5, ticker: str | None = None
    ) -> list[RetrievedChunk]:
        if top_k <= 0 or not tokenize(query):
            return []
        idx = np.arange(len(self.chunks))
        if ticker is not None:
            idx = np.array([i for i, c in enumerate(self.chunks) if c.ticker == ticker])
            if len(idx) == 0:
                return []
        terms = _meaningful(query, ticker) - self._ticker_tokens
        if not terms:
            return []

        bm25 = np.asarray(self._bm25.scores(query), dtype=float)[idx]
        vector = cosine_similarity(
            self._vectorizer.transform([query]), self._tfidf[idx]
        ).ravel()
        bm25_rank = [int(idx[p]) for p in np.argsort(-bm25, kind="stable")]
        dense_rank = [int(idx[p]) for p in np.argsort(-vector, kind="stable")]
        fused = dict(_rrf([bm25_rank, dense_rank], k=self.rrf_k))
        max_fused = max(fused.values())
        bm25_by_id = {int(idx[p]): float(bm25[p]) for p in range(len(idx))}
        dense_by_id = {int(idx[p]): float(vector[p]) for p in range(len(idx))}

        scored: list[tuple[float, int, RetrievedChunk]] = []
        for gi in (int(i) for i in idx):
            coverage = len(terms & self._doc_tokens[gi]) / len(terms)
            if coverage == 0:
                continue
            fused_norm = fused[gi] / max_fused
            score = 0.5 * fused_norm + 0.5 * coverage
            chunk = self.chunks[gi]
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
                        score=min(score, 1.0),
                        bm25_score=bm25_by_id[gi],
                        vector_score=dense_by_id[gi],
                        cross_score=coverage,
                    ),
                )
            )
        if not scored:
            return []
        scored.sort(key=lambda t: (-t[0], t[1]))
        top_coverage = scored[0][2].cross_score
        if top_coverage < 0.5 and len(terms) > 1:
            return []
        cutoff = 0.95 * top_coverage
        kept = [
            hit
            for _, _, hit in scored
            if hit.cross_score >= cutoff and hit.score >= 0.9 * scored[0][0]
        ]
        return kept[:top_k]
