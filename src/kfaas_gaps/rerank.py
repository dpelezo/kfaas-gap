"""Rerank candidate documents with a cross-encoder (a local model, free on CPU).

A cross-encoder reads the question and a passage together and scores how well the passage
answers it. It reads about 512 tokens, so a document is split into word windows and scored by
its best window. Only the first MAX_WINDOWS windows of each file are read, which bounds the time
per document; a document with several files is read file by file, so each file is reached.

    scored = rerank(question, [(doc_id, [text of each file]), ...], reranker)   # best first
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

WINDOW_WORDS = 200
OVERLAP_WORDS = 40
MAX_WINDOWS = 8

Scorer = Callable[[str, list[str]], list[float]]


def windows(
    text: str, window: int = WINDOW_WORDS, overlap: int = OVERLAP_WORDS, limit: int = MAX_WINDOWS
) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    out = []
    start = 0
    while len(out) < limit:
        out.append(" ".join(words[start : start + window]))
        if start + window >= len(words):
            break
        start += window - overlap
    return out


def rerank(question: str, docs: Iterable[tuple[str, list[str]]], score: Scorer) -> list[tuple[str, float]]:
    """Documents ordered by their best window's score, best first. Ties keep the given order."""
    owners: list[int] = []
    passages: list[str] = []
    ids: list[str] = []
    for n, (doc_id, files) in enumerate(docs):
        if not files:
            raise ValueError(f"document {doc_id} has no text to rerank")
        ids.append(doc_id)
        for text in files:
            for passage in windows(text):
                owners.append(n)
                passages.append(passage)
    if not passages:
        return []
    scores = score(question, passages)
    best = [float("-inf")] * len(ids)
    for owner, s in zip(owners, scores, strict=True):
        best[owner] = max(best[owner], float(s))
    order = sorted(range(len(ids)), key=lambda i: (-best[i], i))
    return [(ids[i], best[i]) for i in order]


def supported_rerankers() -> list[str]:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return [m["model"] for m in TextCrossEncoder.list_supported_models()]


def fastembed_reranker(model: str, batch_size: int = 32) -> Scorer:
    """A fastembed cross-encoder (in the `vectors` extra; downloads from HuggingFace once)."""
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    engine = TextCrossEncoder(model)

    def score(question: str, passages: list[str]) -> list[float]:
        return [float(s) for s in engine.rerank(question, passages, batch_size=batch_size)]

    return score
