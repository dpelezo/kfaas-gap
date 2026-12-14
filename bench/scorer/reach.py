"""Scorer side: how far down a search do the gold documents rank? (Tuning analysis for T1.)

For each question with gold documents, finds the rank of its worst-ranked gold document (the
one a deeper search must reach) under keyword search, under vector search, and under the best
of the two per document. Prints counts per rank bucket: no question text, no document text.

    python -m bench.scorer.reach ANSWER_KEY_DIR VECTORS_DIR OUT_JSON --split tuning [--index KEYWORD_SQLITE]

VECTORS_DIR holds the vectors workflow's shards (shard-I.f16.npy, shard-I.chunks.jsonl). The
question is embedded with the corpus's model, both with and without BGE's retrieval prefix,
since bge-small-en-v1.5 was trained with one for queries.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections.abc import Callable

import numpy as np

BUCKETS = ((10, "1-10"), (40, "11-40"), (100, "41-100"), (200, "101-200"))
TOP_CHUNKS = 5000  # chunks kept per question per shard, before grouping by document
BGE_PREFIX = "Represent this sentence for searching relevant passages: "


def bucket(rank: int | None) -> str:
    for limit, name in BUCKETS:
        if rank is not None and rank <= limit:
            return name
    return "beyond 200 or not found"


def worst_rank(ranks: dict[str, int], gold: set[str]) -> int | None:
    """The rank a search must reach to have every gold document; None if one is never found."""
    found = [ranks.get(g) for g in gold]
    return None if any(r is None for r in found) else max(r for r in found if r is not None)


def doc_ranks_from_chunks(scores: np.ndarray, doc_of_chunk: list[str], limit: int) -> dict[str, int]:
    """Document ranks from chunk scores: a document ranks by its best chunk."""
    top = np.argsort(-scores)[:limit]
    ranks: dict[str, int] = {}
    for i in top:
        doc = doc_of_chunk[int(i)]
        if doc not in ranks:
            ranks[doc] = len(ranks) + 1
    return ranks


def vector_ranks(queries: np.ndarray, shards: list[str], limit: int = TOP_CHUNKS) -> list[dict[str, int]]:
    """Per query, document ranks over all shards (best chunk per document)."""
    best: list[list[tuple[float, str]]] = [[] for _ in range(len(queries))]
    for base in shards:
        vectors = np.load(base + ".f16.npy").astype(np.float32)
        with open(base + ".chunks.jsonl", encoding="utf-8") as fh:
            docs = [json.loads(line)["doc_id"] for line in fh]
        if len(docs) != len(vectors):
            raise SystemExit(f"{base}: {len(vectors)} vectors but {len(docs)} chunk rows")
        scores = queries @ vectors.T
        k = min(limit, scores.shape[1])
        for q in range(len(queries)):
            top = np.argpartition(-scores[q], k - 1)[:k]
            best[q] += [(float(scores[q, i]), docs[int(i)]) for i in top]
    out = []
    for pairs in best:
        pairs.sort(key=lambda p: -p[0])
        ranks: dict[str, int] = {}
        for _, doc in pairs:
            if doc not in ranks:
                ranks[doc] = len(ranks) + 1
        out.append(ranks)
    return out


def summarise(worst: list[int | None]) -> dict[str, int]:
    counts = {name: 0 for _, name in BUCKETS} | {"beyond 200 or not found": 0}
    for r in worst:
        counts[bucket(r)] += 1
    return counts


def best_of(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {d: min(r for r in (a.get(d), b.get(d)) if r is not None) for d in set(a) | set(b)}


def main(argv: list[str] | None = None, embed: Callable[[list[str]], np.ndarray] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Where gold documents rank (tuning analysis).")
    parser.add_argument("answer_key_dir")
    parser.add_argument("vectors_dir")
    parser.add_argument("out")
    parser.add_argument("--split", default="tuning", choices=["tuning"])
    parser.add_argument("--index")
    args = parser.parse_args(argv)
    with open(os.path.join(args.answer_key_dir, "split.json"), encoding="utf-8") as fh:
        mapping = json.load(fh)["questions"]
    wanted = {m["question_id"] for m in mapping.values() if m["split"] == args.split}
    with open(os.path.join(args.answer_key_dir, "questions.jsonl"), encoding="utf-8") as fh:
        questions = [json.loads(line) for line in fh if line.strip()]
    questions = [q for q in questions if q["question_id"] in wanted and q.get("expected_doc_ids")]
    shards = sorted(
        p[: -len(".f16.npy")] for p in glob.glob(os.path.join(args.vectors_dir, "shard-*.f16.npy"))
    )
    if not shards:
        raise SystemExit(f"no vector shards in {args.vectors_dir}")
    if embed is None:
        from kfaas_gaps.vectors import fastembed_embedder

        embed = fastembed_embedder().embed
    texts = [q["question"] for q in questions]
    plain = vector_ranks(embed(texts), shards)
    prefixed = vector_ranks(embed([BGE_PREFIX + t for t in texts]), shards)
    keyword: list[dict[str, int]] | None = None
    if args.index:
        from kfaas_gaps.keyword_index import KeywordIndex

        index = KeywordIndex(args.index)
        keyword = []
        for t in texts:
            ranks: dict[str, int] = {}
            for h in index.search(t, 200):
                ranks.setdefault(h.doc_id, len(ranks) + 1)
            keyword.append(ranks)
    gold = [set(q["expected_doc_ids"]) for q in questions]
    result: dict = {"split": args.split, "questions": len(questions), "shards": len(shards)}
    result["vector"] = summarise([worst_rank(r, g) for r, g in zip(plain, gold, strict=True)])
    result["vector_with_prefix"] = summarise([worst_rank(r, g) for r, g in zip(prefixed, gold, strict=True)])
    if keyword is not None:
        result["keyword"] = summarise([worst_rank(r, g) for r, g in zip(keyword, gold, strict=True)])
        result["best_of_keyword_and_vector_with_prefix"] = summarise(
            [worst_rank(best_of(k, v), g) for k, v, g in zip(keyword, prefixed, gold, strict=True)]
        )
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
