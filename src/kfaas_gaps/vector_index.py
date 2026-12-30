"""Search the dense vector index built by kfaas_gaps.vectors (stands in for a customer's vector DB).

    index = VectorIndex.load(VECTORS_DIR, corpus_sha256, model_sha256)
    ranked = index.search_many(query_vectors, k)   # per query: [(doc_id, path, score), ...]

Only a complete set of shards is loaded: every shard 0..N-1 of one run, with no document limit,
built on the given corpus with the given model files. A document ranks by its best chunk, and the
top k is exact: each shard keeps its best k documents before they are merged.

BGE_PREFIX is the instruction bge-small-en-v1.5 was trained with for retrieval queries.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

BGE_PREFIX = "Represent this sentence for searching relevant passages: "


def check_shards(
    vectors_dir: str, corpus_sha256: str, model_sha256: str | None, verify: bool = False
) -> list[str]:
    """The shard bases of one complete, unlimited run on this corpus with one model. With `verify`,
    each shard's vectors and chunk map must also match the SHA-256 its summary recorded."""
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
    if verify:
        for summary in sorted(summaries, key=lambda s: s["shard"]):
            base = bases[summary["shard"]]
            for suffix, key in ((".f16.npy", "vectors_sha256"), (".chunks.jsonl", "chunks_sha256")):
                recorded = summary.get(key)
                if not recorded:
                    raise SystemExit(f"{base}.summary.json records no {key}")
                if _sha256(base + suffix) != recorded:
                    raise SystemExit(f"{base}{suffix} isn't the file its summary recorded")
    return bases


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def best_docs(scores: np.ndarray, keys: np.ndarray, keep: int) -> list[tuple[float, int]]:
    """The best `keep` distinct keys of one shard by their best chunk: (score, chunk index)."""
    if keep < 1:
        raise ValueError(f"keep must be at least 1, got {keep}")
    out: list[tuple[float, int]] = []
    seen: set[str] = set()
    for i in np.argsort(-scores, kind="stable"):
        key = str(keys[i])
        if key not in seen:
            seen.add(key)
            out.append((float(scores[i]), int(i)))
            if len(out) == keep:
                break
    return out


@dataclass(frozen=True)
class Found:
    """One search result: the document, the file and chunk of its best match, and the score."""

    doc_id: str
    path: str
    first_word: int  # where the best chunk starts in the file's body (negative: in a long title)
    score: float


@dataclass
class _Shard:
    vectors: np.ndarray  # float16, unit rows
    docs: np.ndarray
    paths: np.ndarray
    first_words: np.ndarray
    files: np.ndarray  # doc_id + NUL + path


class VectorIndex:
    def __init__(self, shards: list[_Shard]):
        self.shards = shards

    @classmethod
    def load(
        cls, vectors_dir: str, corpus_sha256: str, model_sha256: str | None, verify: bool = False
    ) -> VectorIndex:
        shards = []
        for base in check_shards(vectors_dir, corpus_sha256, model_sha256, verify):
            vectors = np.load(base + ".f16.npy")
            with open(base + ".chunks.jsonl", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh]
            if len(rows) != len(vectors):
                raise SystemExit(f"{base}: {len(vectors)} vectors but {len(rows)} chunk rows")
            docs = np.array([r["doc_id"] for r in rows])
            paths = np.array([r["path"] for r in rows])
            first = np.array([int(r.get("first_word", 0)) for r in rows])
            files = np.array([f"{d}\x00{p}" for d, p in zip(docs, paths, strict=True)])
            shards.append(_Shard(vectors, docs, paths, first, files))
        return cls(shards)

    @classmethod
    def of(cls, vectors: np.ndarray, rows: list[tuple[str, str, int]]) -> VectorIndex:
        """One in-memory shard: unit vectors and, per row, (doc_id, path, first_word)."""
        if len(rows) != len(vectors):
            raise ValueError(f"{len(vectors)} vectors but {len(rows)} rows")
        docs = np.array([r[0] for r in rows], dtype=str)
        paths = np.array([r[1] for r in rows], dtype=str)
        first = np.array([r[2] for r in rows], dtype=np.int64)
        files = np.array([f"{d}\x00{p}" for d, p in zip(docs, paths, strict=True)], dtype=str)
        return cls([_Shard(np.asarray(vectors, dtype=np.float16), docs, paths, first, files)])

    def keyed(self, key: Callable[[str, int], str | None]) -> VectorIndex:
        """The same vectors keyed by key(path, first_word) in place of the document ID, so that
        search_many(by="doc") ranks those keys by their best chunk. Chunks whose key is None are
        left out. The vectors are shared, not copied, unless some are left out."""
        shards = []
        for shard in self.shards:
            pairs = zip(shard.paths.tolist(), shard.first_words.tolist(), strict=True)
            keys = [key(p, int(f)) for p, f in pairs]
            keep = np.array([k is not None for k in keys], dtype=bool)
            docs = np.array([k for k in keys if k is not None], dtype=str)
            if keep.all():
                vectors, paths, first = shard.vectors, shard.paths, shard.first_words
            else:
                vectors, paths, first = shard.vectors[keep], shard.paths[keep], shard.first_words[keep]
            files = np.array(
                [f"{d}\x00{p}" for d, p in zip(docs.tolist(), paths.tolist(), strict=True)], dtype=str
            )
            shards.append(_Shard(vectors, docs, paths, first, files))
        return VectorIndex(shards)

    def search_many(self, queries: np.ndarray, k: int, by: str = "doc") -> list[list[Found]]:
        """Per query, the top k documents (by="doc") or files (by="file", so two files sharing an
        ID both appear), each with where its best chunk is. The shards stay in memory (about
        1.8 GB for the full corpus) so that a run can search many times."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if by not in ("doc", "file"):
            raise ValueError(f"by must be doc or file, got {by!r}")
        best: list[list[tuple[float, Found]]] = [[] for _ in range(len(queries))]
        q32 = np.asarray(queries, dtype=np.float32)
        for shard in self.shards:
            scores = q32 @ shard.vectors.astype(np.float32).T
            keys = shard.docs if by == "doc" else shard.files
            for q in range(len(q32)):
                for score, i in best_docs(scores[q], keys, k):
                    found = Found(str(shard.docs[i]), str(shard.paths[i]), int(shard.first_words[i]), score)
                    best[q].append((score, found))
        out = []
        for pairs in best:
            pairs.sort(key=lambda p: -p[0])
            ranked: list[Found] = []
            seen: set[tuple[str, ...]] = set()
            for _, f in pairs:
                key = (f.doc_id,) if by == "doc" else (f.doc_id, f.path)
                if key not in seen:
                    seen.add(key)
                    ranked.append(f)
                    if len(ranked) == k:
                        break
            out.append(ranked)
        return out

    def documents(self) -> int:
        """Distinct documents (doc_id, path) in the index."""
        return len(self.files())

    def files(self) -> set[tuple[str, str]]:
        """Every file's (doc_id, path)."""
        pairs: set[tuple[str, str]] = set()
        for shard in self.shards:
            pairs.update(zip(shard.docs.tolist(), shard.paths.tolist(), strict=True))
        return pairs
