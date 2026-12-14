"""The detector's deeper search: keyword and vector candidates together, optionally reranked.

Keyword search misses documents worded differently from the question; vector search misses
some that keyword search finds. On the tuning questions (bench/scorer/reach.py), the best of
the two reached every gold document within 40 for 107 of 141 questions, against 89 for keyword
alone. So the deeper search pools both:

- without a reranker, the two rankings are interleaved (keyword 1, vector 1, keyword 2, ...)
  without repeats;
- with a reranker (a local cross-encoder), the pool is ordered by it.

    deep = HybridSearch(keyword_index, vector_index, embed, reranker=None, pool=40)
    hits = deep(question, k)   # files, best first

Files are told apart by (doc_id, path), as in the index.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from kfaas_gaps.keyword_index import Hit, KeywordIndex
from kfaas_gaps.rerank import Scorer, rerank
from kfaas_gaps.vector_index import BGE_PREFIX, VectorIndex

Embed = Callable[[list[str]], np.ndarray]


def interleave(*rankings: list[Hit]) -> list[Hit]:
    """Round-robin over the rankings, without repeating a file."""
    out: list[Hit] = []
    seen: set[tuple[str, str]] = set()
    for i in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if i < len(ranking):
                h = ranking[i]
                if (h.doc_id, h.path) not in seen:
                    seen.add((h.doc_id, h.path))
                    out.append(h)
    return out


class HybridSearch:
    def __init__(
        self,
        keyword: KeywordIndex,
        vectors: VectorIndex,
        embed: Embed,
        reranker: Scorer | None = None,
        pool: int = 40,
    ) -> None:
        if pool < 1:
            raise ValueError(f"pool must be at least 1, got {pool}")
        self.keyword, self.vectors, self.embed, self.reranker, self.pool = (
            keyword,
            vectors,
            embed,
            reranker,
            pool,
        )

    def candidates(self, question: str) -> list[Hit]:
        kw = self.keyword.search(question, self.pool)
        (found,) = self.vectors.search_many(self.embed([BGE_PREFIX + question]), self.pool)
        vec = [self.keyword.hit(doc, path, score) for doc, path, score in found]
        return interleave(kw, vec)

    def __call__(self, question: str, k: int) -> list[Hit]:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        hits = self.candidates(question)
        if self.reranker is None:
            return hits[:k]
        ordered = rerank(
            question,
            [(str(i), [self.keyword.text(h.doc_id, h.path)]) for i, h in enumerate(hits)],
            self.reranker,
        )
        return [hits[int(i)] for i, _ in ordered][:k]
