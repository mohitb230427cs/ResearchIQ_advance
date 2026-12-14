"""Hybrid Retrieval Engine: BM25 lexical search + Dense Semantic Cosine Similarity fused via RRF."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi
from src.vector_store import VectorStore

from src.ingestion import FigureRecord, TextChunk

TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


@dataclass
class RetrievalHit:
    """A ranked chunk with individual lexical, dense, and RRF fusion scores."""

    chunk: TextChunk
    rrf_score: float
    bm25_score: float
    dense_score: float


@dataclass
class FigureHit:
    """A ranked figure/table record matching a visual or caption query."""

    figure: FigureRecord
    score: float


class HybridRetriever:
    """Combines BM25Okapi exact matching with pretrained neural embeddings in ChromaDB via Reciprocal Rank Fusion."""

    def __init__(self, chunks: list[TextChunk], figures: list[FigureRecord] | None = None) -> None:
        self.chunks = chunks
        self.figures = figures or []
        self._bm25: BM25Okapi | None = None
        self._chunk_vectors = None
        self._figure_vectors = None
        self._fig_bm25: BM25Okapi | None = None

        if self.chunks:
            self._build_chunk_index()
        if self.figures:
            self._build_figure_index()

    def _build_chunk_index(self) -> None:
        corpus_docs = [
            f"{c.paper_id} {c.paper_title} {c.section} {' '.join(c.figure_refs)} {c.text}"
            for c in self.chunks
        ]
        tokenized = [_tokenize(doc) for doc in corpus_docs]
        self._bm25 = BM25Okapi(tokenized)

        self._chunk_vectors = VectorStore("chunks", corpus_docs, [c.paper_id for c in self.chunks])

    def _build_figure_index(self) -> None:
        fig_docs = [
            f"{f.paper_id} {f.paper_title} {f.label} {f.caption} {f.table_markdown} {f.nearby_text}"
            for f in self.figures
        ]
        self._fig_bm25 = BM25Okapi([_tokenize(d) for d in fig_docs])

        self._figure_vectors = VectorStore("figures", fig_docs, [f.paper_id for f in self.figures])

    def search_chunks(
        self,
        query: str,
        top_k: int = 6,
        paper_ids: Iterable[str] | None = None,
        rrf_k: int = 60,
    ) -> list[RetrievalHit]:
        """Retrieve top-k chunks using Reciprocal Rank Fusion over BM25 and dense cosine rankings."""
        if not self.chunks or self._bm25 is None or self._chunk_vectors is None:
            return []

        allowed = set(paper_ids) if paper_ids else None
        q_tokens = _tokenize(query)
        bm25_scores = np.array(self._bm25.get_scores(q_tokens), dtype=float)

        candidate_indices = [
            i for i, chunk in enumerate(self.chunks) if allowed is None or chunk.paper_id in allowed
        ]
        if not candidate_indices:
            return []

        pool = max(top_k * 5, 30)
        dense_scores = self._chunk_vectors.search(query, min(pool, len(candidate_indices)), allowed)
        bm25_order = sorted((i for i in candidate_indices if bm25_scores[i] > 0), key=lambda i: bm25_scores[i], reverse=True)[:pool]
        dense_order = sorted((i for i in dense_scores if dense_scores[i] >= 0.35), key=dense_scores.get, reverse=True)
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        dense_ranks = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
        scored = []
        for idx in sorted(set(bm25_ranks) | set(dense_ranks)):
            rrf = sum(1.0 / (rrf_k + ranks[idx]) for ranks in (bm25_ranks, dense_ranks) if idx in ranks)
            scored.append(RetrievalHit(self.chunks[idx], float(rrf), float(bm25_scores[idx]), float(dense_scores.get(idx, 0.0))))

        scored.sort(key=lambda h: h.rrf_score, reverse=True)
        return scored[:top_k]

    def search_figures(
        self,
        query: str,
        top_k: int = 3,
        paper_ids: Iterable[str] | None = None,
    ) -> list[FigureHit]:
        """Retrieve relevant figures/diagrams/tables matching explicit labels or visual descriptions."""
        if not self.figures or self._fig_bm25 is None:
            return []

        allowed = set(paper_ids) if paper_ids else None
        q_lower = query.lower()
        q_tokens = _tokenize(query)
        bm25_scores = self._fig_bm25.get_scores(q_tokens)

        eligible_count = sum(allowed is None or f.paper_id in allowed for f in self.figures)
        dense = self._figure_vectors.search(query, min(eligible_count, max(30, top_k * 5)), allowed) if self._figure_vectors else {}
        hits: list[FigureHit] = []
        for idx, fig in enumerate(self.figures):
            if allowed is not None and fig.paper_id not in allowed:
                continue
            score = float(bm25_scores[idx])
            # Boost exact Figure/Table label or paper ID matches (e.g., "Figure 3", "Table 2")
            if fig.label.lower() in q_lower:
                score += 8.0
            if fig.paper_id.lower() in q_lower:
                score += 3.0
            semantic = dense.get(idx, 0.0)
            if score > 0.2 or semantic >= 0.45:
                hits.append(FigureHit(figure=fig, score=score + 3 * max(0.0, semantic - 0.35)))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
