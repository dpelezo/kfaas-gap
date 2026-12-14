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
        self.focus: dict[tuple[str, str], int] = {}  # file -> where its best vector chunk starts

    def candidates(self, question: str, keep_focus: bool = False) -> list[Hit]:
        if not keep_focus:
            self.focus = {}  # this question's matches only
        kw = self.keyword.search(question, self.pool)
        (found,) = self.vectors.search_many(self.embed([BGE_PREFIX + question]), self.pool, by="file")
        vec = []
        for f in found:
            vec.append(self.keyword.hit(f.doc_id, f.path, f.score))
            if f.first_word > 0:
                self.focus.setdefault((f.doc_id, f.path), f.first_word)
        return interleave(kw, vec)

    def fetch(self, doc_id: str, path: str) -> str:
        """A file's text for the checker: from LEAD_WORDS before its best vector chunk, if any."""
        title, body = self.keyword.fields(doc_id, path)
        start = self.focus.get((doc_id, path), 0) - LEAD_WORDS
        if start <= 0:
            return f"{title}\n{body}"
        words = body.split()
        return f"{title}\n(from word {start + 1} of {len(words)}) " + " ".join(words[start:])

    def __call__(self, question: str, k: int) -> list[Hit]:
        """The question's top k files; matches of an earlier question are forgotten."""
        return self._search(question, k, keep_focus=False)

    def more(self, query: str, k: int) -> list[Hit]:
        """Another query for the same question (a rewrite): files already matched keep their chunk."""
        return self._search(query, k, keep_focus=True)

    def _search(self, question: str, k: int, keep_focus: bool) -> list[Hit]:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        hits = self.candidates(question, keep_focus)
        if self.reranker is None:
            return hits[:k]
        ordered = rerank(
            question,
            [(str(i), [self.fetch(h.doc_id, h.path)]) for i, h in enumerate(hits)],
            self.reranker,
        )
        return [hits[int(i)] for i, _ in ordered][:k]
