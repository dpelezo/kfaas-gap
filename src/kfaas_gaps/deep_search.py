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

Files are told apart by (doc_id, path), as in the index; two files sharing an ID can both come
from vector search. For a file found by vector search, `fetch` shows its text from shortly before
its best chunk, so the checker reads the passage that matched rather than only the file's start.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from kfaas_gaps.keyword_index import Hit, KeywordIndex
from kfaas_gaps.rerank import Scorer, rerank
from kfaas_gaps.vector_index import BGE_PREFIX, VectorIndex

LEAD_WORDS = 100  # words shown before a vector match's best chunk

Embed = Callable[[list[str]], np.ndarray]


def _key(hit: Hit) -> tuple[str, str]:
    return hit.doc_id, hit.path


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
        # where each file of the latest query's results is best matched (word index), and where
        # each file the checker has been shown for this question was shown from
        self.focus: dict[tuple[str, str], int] = {}
        self.shown: dict[tuple[str, str], int] = {}

    def candidates(self, question: str, depth: int | None = None) -> list[Hit]:
        """Keyword top `depth` (default: the pool) and vector top `depth`, interleaved. Records
        where each vector result is best matched, for this query only."""
        depth = self.pool if depth is None else depth
        self.focus = {}
        kw = self.keyword.search(question, depth)
        (found,) = self.vectors.search_many(self.embed([BGE_PREFIX + question]), depth, by="file")
        vec = []
        for f in found:
            vec.append(self.keyword.hit(f.doc_id, f.path, f.score))
            self.focus[(f.doc_id, f.path)] = max(f.first_word, 0)
        return interleave(kw, vec)

    def _text(self, doc_id: str, path: str, first: int) -> str:
        title, body = self.keyword.fields(doc_id, path)
        start = first - LEAD_WORDS
        if start <= 0:
            return f"{title}\n{body}"
        words = body.split()
        return f"{title}\n(from word {start + 1} of {len(words)}) " + " ".join(words[start:])

    def fetch(self, doc_id: str, path: str) -> str:
        """A file's text for the checker: from LEAD_WORDS before its best vector chunk under the
        query that found it. A file keeps the excerpt it was first shown with for the question,
        so a carried file reads the same after a rewrite."""
        key = (doc_id, path)
        if key not in self.shown:
            self.shown[key] = self.focus.get(key, 0)
        return self._text(doc_id, path, self.shown[key])

    def __call__(self, question: str, k: int) -> list[Hit]:
        """The question's top k files (reranked, if there is a reranker). Starts a new question:
        excerpts shown for an earlier one are forgotten."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        self.shown = {}
        hits = self.candidates(question)
        if self.reranker is None:
            return hits[:k]
        ordered = rerank(
            question,
            [
                (str(i), [self._text(h.doc_id, h.path, self.focus.get(_key(h), 0))])
                for i, h in enumerate(hits)
            ],
            self.reranker,
        )
        return [hits[int(i)] for i, _ in ordered][:k]

    def more(self, query: str, per_source: int) -> list[Hit]:
        """Another query for the same question (a rewrite): its keyword top `per_source` and vector
        top `per_source`, interleaved, never reranked, so no keyword hit of the old rewrite path is
        dropped. Files already shown keep their excerpt; new ones are shown from this query's match."""
        if per_source < 1:
            raise ValueError(f"per_source must be at least 1, got {per_source}")
        return self.candidates(query, per_source)
