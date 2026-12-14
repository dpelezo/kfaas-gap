"""Scorer side: how far down a search do the gold documents rank? (Tuning analysis for T1.)

For each question with gold documents, finds the rank of its worst-ranked gold document (the
one a deeper search must reach) under keyword search, under vector search, and under the best
of the two per document. Prints counts per rank bucket: no IDs, no question or document text.

    python -m bench.scorer.reach ANSWER_KEY_DIR VECTORS_DIR OUT_JSON --corpus-sha256 HASH
        [--split tuning] [--index KEYWORD_SQLITE]

VECTORS_DIR holds the vectors workflow's shards (shard-I.f16.npy, shard-I.chunks.jsonl,
shard-I.summary.json). Only a complete set is used: every shard 0..N-1 of one run, unlimited,
each finished on the given corpus with the same model, and the model files the query embedder
loads must be the same. The question is embedded with and without BGE's retrieval prefix, since
bge-small-en-v1.5 was trained with one for queries.

Ranks are exact. A keyword rank is the position of a document's first hit in the search, as a
detector reading that far would meet it. A vector rank orders documents by their best chunk
over all shards.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable

import numpy as np

BUCKETS = ((10, "1-10"), (40, "11-40"), (100, "41-100"), (200, "101-200"))
KEYWORD_DEPTH = 200
DOCS_PER_SHARD = 300  # best documents kept per shard: enough for an exact top 200 overall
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


def keyword_ranks(hits: list) -> dict[str, int]:
    """Each document ID's first position in the hit list (hits are files; an ID can repeat)."""
    ranks: dict[str, int] = {}
    for position, h in enumerate(hits, 1):
        ranks.setdefault(h.doc_id, position)
    return ranks


def check_shards(vectors_dir: str, corpus_sha256: str, model_sha256: str | None) -> list[str]:
    """The shard bases of one complete, unlimited run on this corpus with one model."""
    summaries = []
    for name in sorted(os.listdir(vectors_dir)):
        if name.endswith(".summary.json"):
            with open(os.path.join(vectors_dir, name), encoding="utf-8") as fh:
                summaries.append(json.load(fh))
    if not summaries:
        raise SystemExit(f"no shard summaries in {vectors_dir}")
    sizes = {s["shards"] for s in summaries}
    if len(sizes) != 1:
        raise SystemExit(f"shards from runs of different sizes: {sorted(sizes)}")
    total = sizes.pop()
    present = sorted(s["shard"] for s in summaries)
    if present != list(range(total)):
        raise SystemExit(f"{len(present)} of {total} shards present; the vector index is incomplete")
    if any(s.get("limit") for s in summaries):
        raise SystemExit("a shard was built with a document limit; use a full run")
    if {s["corpus_sha256"] for s in summaries} != {corpus_sha256}:
        raise SystemExit("the shards weren't all built on this corpus")
    models = {s["model_sha256"] for s in summaries}
    if len(models) != 1 or (model_sha256 is not None and models != {model_sha256}):
        raise SystemExit("the shards and the query embedder don't use the same model files")
    bases = [os.path.join(vectors_dir, f"shard-{i}") for i in range(total)]
    for base in bases:
        for suffix in (".f16.npy", ".chunks.jsonl"):
            if not os.path.isfile(base + suffix):
                raise SystemExit(f"{base}{suffix} is missing")
    return bases


def best_docs(scores: np.ndarray, docs: np.ndarray, keep: int) -> list[tuple[float, str]]:
    """The best `keep` documents of one shard by their best chunk, exactly."""
    out: list[tuple[float, str]] = []
    seen: set[str] = set()
    for i in np.argsort(-scores, kind="stable"):
        doc = str(docs[i])
        if doc not in seen:
            seen.add(doc)
            out.append((float(scores[i]), doc))
            if len(out) == keep:
                break
    return out


def vector_ranks(queries: np.ndarray, bases: list[str], keep: int = DOCS_PER_SHARD) -> list[dict[str, int]]:
    """Per query, document ranks over all shards, a document ranking by its best chunk."""
    best: list[list[tuple[float, str]]] = [[] for _ in range(len(queries))]
    for base in bases:
        vectors = np.load(base + ".f16.npy").astype(np.float32)
        with open(base + ".chunks.jsonl", encoding="utf-8") as fh:
            docs = np.array([json.loads(line)["doc_id"] for line in fh])
        if len(docs) != len(vectors):
            raise SystemExit(f"{base}: {len(vectors)} vectors but {len(docs)} chunk rows")
        scores = queries @ vectors.T
        for q in range(len(queries)):
            best[q] += best_docs(scores[q], docs, keep)
    out = []
    for pairs in best:
        pairs.sort(key=lambda p: -p[0])
        ranks: dict[str, int] = {}
        for _, doc in pairs:
            ranks.setdefault(doc, len(ranks) + 1)
        out.append(ranks)
    return out


def summarise(worst: list[int | None]) -> dict[str, int]:
    counts = {name: 0 for _, name in BUCKETS} | {"beyond 200 or not found": 0}
    for r in worst:
        counts[bucket(r)] += 1
    return counts


def best_of(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {d: min(r for r in (a.get(d), b.get(d)) if r is not None) for d in set(a) | set(b)}


def load_questions(answer_key_dir: str, split: str) -> tuple[list[dict], int]:
    """The split's questions with gold documents, and how many have none (High Level)."""
    with open(os.path.join(answer_key_dir, "split.json"), encoding="utf-8") as fh:
        mapping = json.load(fh)["questions"]
    wanted = {m["question_id"] for m in mapping.values() if m["split"] == split}
    with open(os.path.join(answer_key_dir, "questions.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rows = [q for q in rows if q["question_id"] in wanted]
    if len(rows) != len(wanted):
        raise SystemExit(f"split.json names {len(wanted)} {split} questions; questions.jsonl has {len(rows)}")
    bad = [q["question_id"] for q in rows if not isinstance(q.get("expected_doc_ids"), list)]
    if bad:
        raise SystemExit(f"{len(bad)} questions have no expected_doc_ids list, for example {bad[0]}")
    return [q for q in rows if q["expected_doc_ids"]], sum(not q["expected_doc_ids"] for q in rows)


Embed = Callable[[list[str]], np.ndarray]


def main(argv: list[str] | None = None, embedder: tuple[Embed, str | None] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Where gold documents rank (tuning analysis).")
    parser.add_argument("answer_key_dir")
    parser.add_argument("vectors_dir")
    parser.add_argument("out")
    parser.add_argument("--corpus-sha256", required=True)
    parser.add_argument("--split", default="tuning", choices=["tuning"])
    parser.add_argument("--index")
    args = parser.parse_args(argv)
    questions, without_gold = load_questions(args.answer_key_dir, args.split)
    if embedder is None:
        from kfaas_gaps.vectors import fastembed_embedder

        real = fastembed_embedder()
        embedder = (real.embed, real.model_sha256)
    embed, model_sha256 = embedder
    bases = check_shards(args.vectors_dir, args.corpus_sha256, model_sha256)
    texts = [q["question"] for q in questions]
    plain = vector_ranks(embed(texts), bases)
    prefixed = vector_ranks(embed([BGE_PREFIX + t for t in texts]), bases)
    gold = [set(q["expected_doc_ids"]) for q in questions]
    result: dict = {
        "split": args.split,
        "questions_with_gold": len(questions),
        "questions_without_gold": without_gold,
        "shards": len(bases),
        "vector": summarise([worst_rank(r, g) for r, g in zip(plain, gold, strict=True)]),
        "vector_with_prefix": summarise([worst_rank(r, g) for r, g in zip(prefixed, gold, strict=True)]),
    }
    if args.index:
        from kfaas_gaps.keyword_index import KeywordIndex

        index = KeywordIndex(args.index)
        keyword = [keyword_ranks(index.search(t, KEYWORD_DEPTH)) for t in texts]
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
