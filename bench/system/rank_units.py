"""System side: rank Knowledge Units for each question by meaning (dense vectors), for an offline
comparison with keyword ranking (kfaas #10, fact selection).

Each tuning question (with the BGE query prefix the document search uses) and each unit's
statement are embedded with the same small local model as the document vectors; units are ranked
by cosine similarity. The output names units only by a short hash of their ID (the first 12 hex
characters of its SHA-256), so it can be printed to a public log: no unit text, no document IDs.
The comparison against labelled right facts happens on the scorer side, outside this repo.

No model API calls: the embedding model runs on the CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable, Sequence

import numpy as np

from bench.system.units import Unit, load
from kfaas_gaps.vector_index import BGE_PREFIX

TOP = 100  # units listed per question
HASH_CHARS = 12
MAX_TOKENS = 512  # bge-small-en-v1.5's input limit: a longer text would be ranked by its start only


def unit_hash(unit_id: str) -> str:
    return hashlib.sha256(unit_id.encode("utf-8")).hexdigest()[:HASH_CHARS]


def _normalise(vectors: np.ndarray) -> np.ndarray:
    if not np.isfinite(vectors).all():
        raise ValueError("an embedding has a NaN or infinite value")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("an embedding is all zeros")
    return vectors / norms


def rank(
    questions: Sequence[dict],
    units: Sequence[Unit],
    embed: Callable[[list[str]], np.ndarray],
    top: int = TOP,
    count_tokens: Callable[[list[str]], list[int]] | None = None,
) -> dict[str, list[str]]:
    """Question ID -> the hashes of its `top` nearest units, nearest first (ties by unit order).
    With `count_tokens` (the embedder's untruncated counter), a text over MAX_TOKENS is refused,
    not ranked by its start."""
    if top < 1:
        raise ValueError(f"top must be at least 1, got {top}")
    if not units:
        raise ValueError("no units to rank")
    hashes = [unit_hash(u.id) for u in units]
    if len(set(hashes)) != len(hashes):
        raise ValueError("two unit IDs share a hash prefix; lengthen HASH_CHARS")
    if count_tokens is not None:
        texts = [u.statement for u in units] + [BGE_PREFIX + q["question"] for q in questions]
        longest = max(count_tokens(texts))
        if longest > MAX_TOKENS:
            raise ValueError(f"a text has {longest} tokens, over the model's {MAX_TOKENS}")
    unit_vecs = _normalise(np.asarray(embed([u.statement for u in units]), dtype=np.float32))
    question_vecs = _normalise(
        np.asarray(embed([BGE_PREFIX + q["question"] for q in questions]), dtype=np.float32)
    )
    if unit_vecs.shape[0] != len(units) or question_vecs.shape[0] != len(questions):
        raise ValueError("the embedder returned a different number of vectors than texts")
    scores = question_vecs @ unit_vecs.T
    out: dict[str, list[str]] = {}
    for q, row in zip(questions, scores, strict=True):
        order = np.argsort(-row, kind="stable")[:top]
        out[q["id"]] = [hashes[i] for i in order]
    return out


def tuning_questions(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row) != {"id", "question", "split"}:
                raise ValueError("public questions must have exactly id, question and split")
            if row["split"] == "tuning":
                rows.append(row)
    if not rows:
        raise ValueError(f"no tuning questions in {path}")
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rank units by meaning for each tuning question.")
    parser.add_argument("public_questions")
    parser.add_argument("serve_file")
    parser.add_argument("out")
    parser.add_argument("--top", type=int, default=TOP)
    args = parser.parse_args(argv)
    questions = tuning_questions(args.public_questions)
    units = load(args.serve_file)
    from kfaas_gaps.vectors import fastembed_embedder

    embedder = fastembed_embedder()
    ranked = rank(questions, units, embedder.embed, args.top, embedder.count_tokens)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"model_sha256": embedder.model_sha256, "units": len(units), "ranked": ranked}, fh)
    os.replace(tmp, args.out)
    print(f"ranked {len(units)} units for {len(questions)} tuning questions")


if __name__ == "__main__":
    main()
