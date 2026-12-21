"""Hybrid document search: keyword and vector results fused by reciprocal rank.

Used by the benchmark agent as a stronger baseline than keyword search alone (kfaas #10), and by
the scorer's free measurement (bench/scorer/reach.py), so both rank documents the same way:

- keyword: the distinct documents of the first KEYWORD_HITS files found;
- vector: documents by their best chunk, for the question with BGE's query prefix;
- fused: by the sum of 1 / (RRF_K + rank) over the searches that rank a document FUSION_DEPTH or
  better. Ties go to the better keyword rank, then the better vector rank, then the document ID.

    docs = HybridDocs(keyword_index, vector_index, embed)
    hits = docs.search(question, k)   # one file per document, best first
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from kfaas_gaps.keyword_index import Hit, KeywordIndex
from kfaas_gaps.vector_index import BGE_PREFIX, Found, VectorIndex

RRF_K = 60  # reciprocal rank fusion constant (the usual default)
FUSION_DEPTH = 100  # ranks taken from each search before fusion
KEYWORD_HITS = 200  # files searched for the distinct documents (a document can have several files)


def document_ranks(hits: list) -> dict[str, int]:
    """Each document ID's position among the distinct documents of the hit list."""
    return {d: i for i, d in enumerate(dict.fromkeys(h.doc_id for h in hits), 1)}


def fuse(keyword: dict[str, int], vector: dict[str, int], depth: int = FUSION_DEPTH) -> dict[str, int]:
    """Hybrid ranks, from each search's document ranks."""
    score: dict[str, float] = {}
    for ranks in (keyword, vector):
        for doc, rank in ranks.items():
            if rank <= depth:
                score[doc] = score.get(doc, 0.0) + 1 / (RRF_K + rank)
    far = depth + 1
    order = sorted(score, key=lambda d: (-score[d], keyword.get(d, far), vector.get(d, far), d))
    return {d: i for i, d in enumerate(order, 1)}


class HybridDocs:
    def __init__(
        self, keyword: KeywordIndex, vectors: VectorIndex, embed: Callable[[list[str]], np.ndarray]
    ) -> None:
        if vectors.documents() != keyword.count():
            raise ValueError(
                f"the vector index has {vectors.documents()} files and the keyword index {keyword.count()}; "
                "they weren't built on the same corpus"
            )
        self.keyword, self.vectors, self.embed = keyword, vectors, embed
        self._found: dict[str, list[Found]] = {}

    def prefetch(self, questions: list[str]) -> None:
        """Search the vectors for many questions in one pass over the shards."""
        new = [q for q in dict.fromkeys(questions) if q not in self._found]
        if new:
            found = self.vectors.search_many(self.embed([BGE_PREFIX + q for q in new]), FUSION_DEPTH)
            self._found.update(zip(new, found, strict=True))

    def search(self, question: str, k: int = 10) -> list[Hit]:
        """The top k documents, each as one file: its best keyword file, else its best vector file."""
        if not 1 <= k <= FUSION_DEPTH:
            raise ValueError(f"k must be from 1 to {FUSION_DEPTH}, got {k}")
        self.prefetch([question])
        found = self._found[question]
        hits = self.keyword.search(question, KEYWORD_HITS)
        ranks = fuse(document_ranks(hits), document_ranks(found))
        file_of: dict[str, Hit] = {}
        for h in hits:
            file_of.setdefault(h.doc_id, h)
        path_of = {f.doc_id: f.path for f in found}
        return [
            file_of[d] if d in file_of else self.keyword.hit(d, path_of[d])
            for d, rank in ranks.items()
            if rank <= k
        ]
