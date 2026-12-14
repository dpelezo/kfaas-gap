"""Search the dense vector index built by kfaas_gaps.vectors (stands in for a customer's vector DB).

    index = VectorIndex.load(VECTORS_DIR, corpus_sha256, model_sha256)
    ranked = index.search_many(query_vectors, k)   # per query: [(doc_id, path, score), ...]

Only a complete set of shards is loaded: every shard 0..N-1 of one run, with no document limit,
built on the given corpus with the given model files. A document ranks by its best chunk, and the
top k is exact: each shard keeps its best k documents before they are merged.

BGE_PREFIX is the instruction bge-small-en-v1.5 was trained with for retrieval queries.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

BGE_PREFIX = "Represent this sentence for searching relevant passages: "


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


def best_docs(
    scores: np.ndarray, docs: np.ndarray, paths: np.ndarray, keep: int
) -> list[tuple[float, str, str]]:
    """The best `keep` documents of one shard by their best chunk, exactly."""
    if keep < 1:
        raise ValueError(f"keep must be at least 1, got {keep}")
    out: list[tuple[float, str, str]] = []
    seen: set[str] = set()
    for i in np.argsort(-scores, kind="stable"):
        doc = str(docs[i])
        if doc not in seen:
            seen.add(doc)
            out.append((float(scores[i]), doc, str(paths[i])))
            if len(out) == keep:
                break
    return out


@dataclass
class _Shard:
    vectors: np.ndarray  # float16, unit rows
    docs: np.ndarray
    paths: np.ndarray


class VectorIndex:
    def __init__(self, shards: list[_Shard]):
        self.shards = shards

    @classmethod
    def load(cls, vectors_dir: str, corpus_sha256: str, model_sha256: str | None) -> VectorIndex:
        shards = []
        for base in check_shards(vectors_dir, corpus_sha256, model_sha256):
            vectors = np.load(base + ".f16.npy")
            with open(base + ".chunks.jsonl", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh]
            if len(rows) != len(vectors):
                raise SystemExit(f"{base}: {len(vectors)} vectors but {len(rows)} chunk rows")
            shards.append(
                _Shard(vectors, np.array([r["doc_id"] for r in rows]), np.array([r["path"] for r in rows]))
            )
        return cls(shards)

    def search_many(self, queries: np.ndarray, k: int) -> list[list[tuple[str, str, float]]]:
        """Per query, the top k documents (doc_id, path of its best chunk, score). The shards stay
        in memory (about 1.8 GB for the full corpus) so that a run can search many times."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        best: list[list[tuple[float, str, str]]] = [[] for _ in range(len(queries))]
        q32 = np.asarray(queries, dtype=np.float32)
        for shard in self.shards:
            scores = q32 @ shard.vectors.astype(np.float32).T
            for q in range(len(q32)):
                best[q] += best_docs(scores[q], shard.docs, shard.paths, k)
        out = []
        for pairs in best:
            pairs.sort(key=lambda p: -p[0])
            ranked: list[tuple[str, str, float]] = []
            seen: set[str] = set()
            for score, doc, path in pairs:
                if doc not in seen:
                    seen.add(doc)
                    ranked.append((doc, path, score))
                    if len(ranked) == k:
                        break
            out.append(ranked)
        return out
