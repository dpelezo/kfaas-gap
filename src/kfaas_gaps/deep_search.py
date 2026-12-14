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
A file found by keyword search alone is shown the same way from its best keyword passage: the
WINDOW-word stretch holding the most distinct question terms (`best_passage`). On the tuning
questions, about half the gold documents run past the checker's 800 words for deeper documents.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable

import numpy as np

from kfaas_gaps.keyword_index import _WORD, Hit, KeywordIndex, nfkc, query_terms
from kfaas_gaps.rerank import Scorer, rerank
from kfaas_gaps.vector_index import BGE_PREFIX, VectorIndex

LEAD_WORDS = 100  # words shown before a match's best chunk or passage
WINDOW = 200  # words in a keyword passage, as in a vector chunk
STEP = 50  # words between the starts of keyword passages

Embed = Callable[[list[str]], np.ndarray]


def _fold(token: str) -> str:
    """Lowercase and without accents, with "-ies" read as "-y": "café" is "cafe", "studies" is "study"."""
    token = nfkc(token).lower()
    token = "".join(c for c in unicodedata.normalize("NFKD", token) if not unicodedata.combining(c))
    return token[:-3] + "y" if token.endswith("ies") and len(token) > 5 else token


def _matches(token: str, term: str) -> bool:
    """The same word, or one with up to 3 more letters at the end ("process", "processes",
    "processed"), when the shorter has at least 4 letters. Close to, not the same as, the index's
    Porter stemmer; it only picks which passage of a long file to show."""
    if token == term:
        return True
    short, long = sorted((token, term), key=len)
    return len(short) >= 4 and len(long) - len(short) <= 3 and long.startswith(short)


def best_passage(terms: list[str], body: str) -> int:
    """Where the WINDOW-word passage with the most distinct query terms starts (word index of
    body.split()). Passages start every STEP words, plus one ending at the last word.

    Ties go to more term occurrences, then to the earlier passage; 0 when no term occurs."""
    wanted = sorted({_fold(t) for t in terms})
    if not wanted:
        return 0
    # per whitespace-separated word, the query terms among its tokens ("cpu/memory" has two)
    found = [
        {t for m in _WORD.finditer(nfkc(w)) for t in wanted if _matches(_fold(m.group(0)), t)}
        for w in body.split()
    ]
    last = max(len(found) - WINDOW, 0)
    starts = sorted({*range(0, last + 1, STEP), last})
    best, best_score = 0, (0, 0)
    for start in starts:
        window = found[start : start + WINDOW]
        distinct = set().union(*window) if window else set()
        score = (len(distinct), sum(len(w) for w in window))
        if score > best_score:
            best, best_score = start, score
    return best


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
        self.terms: list[str] = []  # this question's keyword terms
        self.keyword_found: set[tuple[str, str]] = set()  # files this question's keyword search found

    def candidates(self, question: str) -> list[Hit]:
        self.focus = {}  # this question's matches only
        self.terms = query_terms(question)
        kw = self.keyword.search(question, self.pool)
        self.keyword_found = {(h.doc_id, h.path) for h in kw}
        (found,) = self.vectors.search_many(self.embed([BGE_PREFIX + question]), self.pool, by="file")
        vec = []
        for f in found:
            vec.append(self.keyword.hit(f.doc_id, f.path, f.score))
            self.focus.setdefault((f.doc_id, f.path), f.first_word)
        return interleave(kw, vec)

    def fetch(self, doc_id: str, path: str) -> str:
        """A file's text for the checker: from LEAD_WORDS before its best vector chunk; for a file
        this question's keyword search found (and the vector search didn't), before its best keyword
        passage; otherwise (such as a file a rewritten query found) from the start."""
        return self._text(doc_id, path, keyword_focus=True)

    def _text(self, doc_id: str, path: str, keyword_focus: bool) -> str:
        title, body = self.keyword.fields(doc_id, path)
        focus = self.focus.get((doc_id, path))
        if focus is None and keyword_focus and (doc_id, path) in self.keyword_found:
            focus = best_passage(self.terms, body)
        start = (focus or 0) - LEAD_WORDS
        if start <= 0:
            return f"{title}\n{body}"
        words = body.split()
        return f"{title}\n(from word {start + 1} of {len(words)}) " + " ".join(words[start:])

    def __call__(self, question: str, k: int) -> list[Hit]:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        hits = self.candidates(question)
        if self.reranker is None:
            return hits[:k]
        ordered = rerank(
            question,
            # the reranker reads keyword-only files from their start, as before passage focus
            [(str(i), [self._text(h.doc_id, h.path, keyword_focus=False)]) for i, h in enumerate(hits)],
            self.reranker,
        )
        return [hits[int(i)] for i, _ in ordered][:k]
