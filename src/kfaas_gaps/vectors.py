"""Dense vectors for the corpus: chunk, embed one shard, write it with its provenance.

Stands in for a customer's existing vector index. Runs in CI (the model comes from
HuggingFace), one shard per job:

    python -m kfaas_gaps.vectors CORPUS OUT_DIR --shard I --shards N [--limit DOCS]

Each shard writes, under OUT_DIR:
- shard-I.f16.npy: float16 vectors, one row per chunk (unit length, so dot product = cosine)
- shard-I.chunks.jsonl: one row per vector: doc_id, path, chunk number, first word
- shard-I.summary.json: counts, timing, model, chunking settings and the corpus SHA-256,
  written last, so a shard without it is unfinished
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
WINDOW_WORDS = 200  # about 260 tokens: inside the model's 512-token limit with the header
OVERLAP_WORDS = 40

Embedder = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    path: str
    number: int
    first_word: int
    text: str


def chunk_document(doc: dict, window: int = WINDOW_WORDS, overlap: int = OVERLAP_WORDS) -> list[Chunk]:
    """Overlapping word windows, each led by the document's source and title."""
    if not 0 <= overlap < window:
        raise ValueError(f"overlap must be at least 0 and below the window ({window}), got {overlap}")
    header = f"[{doc['source']}] {doc['title']}".strip()
    words = doc["text"].split()
    if not words:
        return [Chunk(doc["doc_id"], doc["path"], 0, 0, header)]
    chunks = []
    step = window - overlap
    start = 0
    while True:
        piece = " ".join(words[start : start + window])
        chunks.append(Chunk(doc["doc_id"], doc["path"], len(chunks), start, f"{header}\n{piece}"))
        if start + window >= len(words):
            return chunks
        start += step


def shard_documents(corpus_path: str, shard: int, shards: int, limit: int = 0) -> Iterator[dict]:
    """Documents whose line number is shard modulo shards (round robin keeps shards even).
    With limit, only the first `limit` documents of the corpus are considered."""
    if not 0 <= shard < shards:
        raise ValueError(f"shard must be between 0 and {shards - 1}, got {shard}")
    with open(corpus_path, encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if limit and n >= limit:
                return
            if n % shards == shard:
                yield json.loads(line)


def fastembed_embedder(model: str = MODEL, batch_size: int = 128) -> Embedder:
    """The real model (downloads from HuggingFace on first use). Imported lazily so unit
    tests never load it."""
    from fastembed import TextEmbedding

    engine = TextEmbedding(model)

    def embed(texts: list[str]) -> np.ndarray:
        return np.asarray(list(engine.embed(texts, batch_size=batch_size)), dtype=np.float32)

    return embed


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def embed_shard(
    corpus_path: str,
    out_dir: str,
    shard: int,
    shards: int,
    embedder: Embedder,
    limit: int = 0,
    batch: int = 1024,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"shard-{shard}")
    summary_path = base + ".summary.json"
    if os.path.exists(summary_path):
        os.unlink(summary_path)
    started = time.monotonic()
    vectors: list[np.ndarray] = []
    docs = chunks = 0
    pending: list[Chunk] = []

    def flush(fh) -> None:
        nonlocal chunks
        if not pending:
            return
        out = embedder([c.text for c in pending])
        if out.shape != (len(pending), DIMENSIONS):
            raise RuntimeError(f"embedder returned shape {out.shape} for {len(pending)} chunks")
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise RuntimeError("embedder returned a zero vector")
        vectors.append((out / norms).astype(np.float16))
        for c in pending:
            fh.write(
                json.dumps(
                    {"doc_id": c.doc_id, "path": c.path, "chunk": c.number, "first_word": c.first_word}
                )
            )
            fh.write("\n")
        chunks += len(pending)
        pending.clear()

    with open(base + ".chunks.jsonl.tmp", "w", encoding="utf-8") as fh:
        for doc in shard_documents(corpus_path, shard, shards, limit):
            docs += 1
            pending.extend(chunk_document(doc))
            if len(pending) >= batch:
                flush(fh)
        flush(fh)
    matrix = np.concatenate(vectors) if vectors else np.zeros((0, DIMENSIONS), dtype=np.float16)
    with open(base + ".f16.npy.tmp", "wb") as vec_fh:
        np.save(vec_fh, matrix)
    os.replace(base + ".chunks.jsonl.tmp", base + ".chunks.jsonl")
    os.replace(base + ".f16.npy.tmp", base + ".f16.npy")
    seconds = time.monotonic() - started
    summary = {
        "shard": shard,
        "shards": shards,
        "limit": limit,
        "documents": docs,
        "chunks": chunks,
        "seconds": round(seconds, 1),
        "chunks_per_second": round(chunks / seconds, 1) if seconds else None,
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "window_words": WINDOW_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "corpus_sha256": file_sha256(corpus_path),
        "vectors_sha256": file_sha256(base + ".f16.npy"),
    }
    with open(summary_path, "w", encoding="utf-8") as fh:  # written last: marks the shard finished
        json.dump(summary, fh, indent=1)
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Embed one shard of the corpus.")
    parser.add_argument("corpus")
    parser.add_argument("out_dir")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N documents (a timing sample)")
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = embed_shard(
        args.corpus, args.out_dir, args.shard, args.shards, fastembed_embedder(), args.limit
    )
    json.dump(summary, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
