"""Dense vectors for the corpus: chunk, embed one shard, write it with its provenance.

Stands in for a customer's existing vector index. Runs in CI (the model comes from
HuggingFace; install with the `vectors` extra), one shard per job:

    python -m kfaas_gaps.vectors CORPUS OUT_DIR --shard I --shards N [--limit DOCS]

Each shard writes, under OUT_DIR:
- shard-I.f16.npy: float16 vectors, one row per chunk (unit length, so dot product = cosine)
- shard-I.chunks.jsonl: one row per vector: doc_id, path, chunk number, first word of the body
  (negative when the chunk starts in a long title that was put in front of the body)
- shard-I.summary.json: counts, timing, settings, and SHA-256 of the corpus, the model files,
  the vectors and the chunk map. Written last and atomically: a shard without it is unfinished.

Chunks are word windows, then split further wherever the model's own tokenizer counts more
than MAX_TOKENS, so no text is silently cut off at the model's 512-token limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
WINDOW_WORDS = 200
OVERLAP_WORDS = 40
MAX_TOKENS = 510  # the model's limit is 512, including its two special tokens
HEADER_WORDS = 30  # some benchmark "titles" are a whole Slack thread; the header keeps the first words
HEADER_CHARS = 200  # and at most this many characters, which bounds its tokens (URLs, encoded blobs)
PROGRESS_EVERY = 10_000  # chunks between progress lines on stderr


@dataclass(frozen=True)
class Embedder:
    """What embed_shard needs from a model: vectors, untruncated token counts, and an identity."""

    embed: Callable[[list[str]], np.ndarray]
    count_tokens: Callable[[list[str]], list[int]]
    model_sha256: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    path: str
    number: int
    first_word: int
    header: str
    words: tuple[str, ...]
    piece: str = ""  # how this chunk was split from its window: "0" left half, "1" right half, ...

    @property
    def text(self) -> str:
        body = " ".join(self.words)
        return f"{self.header}\n{body}" if body else self.header


def chunk_document(doc: dict, window: int = WINDOW_WORDS, overlap: int = OVERLAP_WORDS) -> list[Chunk]:
    """Overlapping word windows, each led by a short header: the source and the start of the
    title (at most HEADER_WORDS words and HEADER_CHARS characters). A long title that isn't
    already in the body is put at the start of the body, so none of its words are lost."""
    if not 0 <= overlap < window:
        raise ValueError(f"overlap must be at least 0 and below the window ({window}), got {overlap}")
    title_words = doc["title"].split()
    words = doc["text"].split()
    short = " ".join(title_words[:HEADER_WORDS])
    cut = len(title_words) > HEADER_WORDS or len(short) > HEADER_CHARS
    prepended = 0
    if cut:
        short = short[:HEADER_CHARS] + " ..."
        if " ".join(title_words) not in " ".join(words):
            words = title_words + words
            prepended = len(title_words)
    header = f"[{doc['source']}] {short}".strip()
    if not words:
        return [Chunk(doc["doc_id"], doc["path"], 0, 0, header, ())]
    chunks = []
    step = window - overlap
    start = 0
    while True:
        piece = tuple(words[start : start + window])
        # first_word counts words of the body; a negative value means the chunk starts in a prepended title
        chunks.append(Chunk(doc["doc_id"], doc["path"], len(chunks), start - prepended, header, piece))
        if start + window >= len(words):
            return chunks
        start += step


def fit_to_tokens(
    chunks: list[Chunk], count_tokens: Callable[[list[str]], list[int]], max_tokens: int = MAX_TOKENS
) -> tuple[list[Chunk], int]:
    """Split any chunk over max_tokens in half (by words) until every piece fits.
    Returns the chunks renumbered per document, and how many splits were needed."""
    splits = 0
    todo = list(chunks)
    fitted: list[Chunk] = []
    while todo:
        counts = count_tokens([c.text for c in todo])
        later: list[Chunk] = []
        for chunk, n in zip(todo, counts, strict=True):
            if n <= max_tokens:
                fitted.append(chunk)
            elif not chunk.words or (len(chunk.words) == 1 and len(chunk.words[0]) <= 1):
                raise ValueError(
                    f"{chunk.path}: the header (source and title) alone is {n} tokens, over {max_tokens}"
                )
            elif len(chunk.words) == 1:  # one very long unbroken string (a URL, an encoded blob)
                word = chunk.words[0]
                half = len(word) // 2
                later.append(replace(chunk, words=(word[:half],), piece=chunk.piece + "0"))
                later.append(replace(chunk, words=(word[half:],), piece=chunk.piece + "1"))
                splits += 1
            else:
                half = len(chunk.words) // 2
                later.append(replace(chunk, words=chunk.words[:half], piece=chunk.piece + "0"))
                later.append(
                    replace(
                        chunk,
                        words=chunk.words[half:],
                        first_word=chunk.first_word + half,
                        piece=chunk.piece + "1",
                    )
                )
                splits += 1
        todo = later
    # Reading order: by window start, then by split path ("0" left half, "1" right half).
    fitted.sort(key=lambda c: (c.path, c.first_word, c.piece))
    numbered: list[Chunk] = []
    for c in fitted:
        same_doc = bool(numbered) and numbered[-1].path == c.path
        numbered.append(replace(c, number=numbered[-1].number + 1 if same_doc else 0))
    return numbered, splits


def count_lines(path: str) -> int:
    with open(path, "rb") as fh:
        return sum(block.count(b"\n") for block in iter(lambda: fh.read(1 << 20), b""))


def shard_documents(corpus_path: str, shard: int, shards: int, limit: int = 0) -> Iterator[dict]:
    """The shard's documents, round robin by position. With limit, an evenly spaced sample of
    `limit` documents across the whole corpus (every source), not its first lines."""
    if not 0 <= shard < shards:
        raise ValueError(f"shard must be between 0 and {shards - 1}, got {shard}")
    if limit < 0:
        raise ValueError(f"limit must be 0 (the full corpus) or more, got {limit}")
    total = count_lines(corpus_path)
    # Lines i * total // limit for i in 0..limit-1: evenly spaced from the first line to near the last.
    wanted = {i * total // limit for i in range(limit)} if limit and limit < total else None
    taken = 0
    with open(corpus_path, encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if wanted is not None and n not in wanted:
                continue
            if taken % shards == shard:
                yield json.loads(line)
            taken += 1


def tree_sha256(folder: str) -> str:
    """One hash over every file in a folder (relative names and contents, in sorted order)."""
    digest = hashlib.sha256()
    for root, _, files in sorted(os.walk(folder)):
        for name in sorted(files):
            full = os.path.join(root, name)
            digest.update(os.path.relpath(full, folder).encode() + b"\0")
            with open(full, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(block)
    return digest.hexdigest()


def fastembed_embedder(model: str = MODEL, batch_size: int = 128) -> Embedder:
    """The real model (downloads from HuggingFace on first use). Imported lazily so unit
    tests never load it. Token counts use the model's own tokenizer, without truncation."""
    from fastembed import TextEmbedding
    from tokenizers import Tokenizer

    engine = TextEmbedding(model)
    folder = getattr(engine.model, "_model_dir", None)  # fastembed keeps the folder private
    if folder is None:
        raise RuntimeError(
            "this fastembed version doesn't expose the model folder; update fastembed_embedder"
        )
    model_dir = str(folder)
    counter = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    counter.no_truncation()
    counter.no_padding()

    def embed(texts: list[str]) -> np.ndarray:
        return np.asarray(list(engine.embed(texts, batch_size=batch_size)), dtype=np.float32)

    def count_tokens(texts: list[str]) -> list[int]:
        return [len(e.ids) for e in counter.encode_batch(texts)]

    return Embedder(embed, count_tokens, tree_sha256(model_dir))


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
    docs = chunks = splits = 0
    next_report = PROGRESS_EVERY
    pending: list[Chunk] = []

    def flush(fh) -> None:
        nonlocal chunks, splits, next_report
        if not pending:
            return
        fitted, n_splits = fit_to_tokens(pending, embedder.count_tokens)
        splits += n_splits
        out = embedder.embed([c.text for c in fitted])
        if out.shape != (len(fitted), DIMENSIONS):
            raise RuntimeError(f"embedder returned shape {out.shape} for {len(fitted)} chunks")
        if not np.all(np.isfinite(out)):
            raise RuntimeError("embedder returned NaN or infinite values")
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise RuntimeError("embedder returned a zero vector")
        vectors.append((out / norms).astype(np.float16))
        for c in fitted:
            fh.write(
                json.dumps(
                    {"doc_id": c.doc_id, "path": c.path, "chunk": c.number, "first_word": c.first_word}
                )
            )
            fh.write("\n")
        chunks += len(fitted)
        pending.clear()
        if chunks >= next_report:
            elapsed = time.monotonic() - started
            print(
                f"shard {shard}: {docs} documents, {chunks} chunks, {chunks / elapsed:.1f} chunks/s, "
                f"{splits} token splits",
                file=sys.stderr,
                flush=True,
            )
            next_report = chunks + PROGRESS_EVERY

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
        "token_splits": splits,
        "seconds": round(seconds, 1),
        "chunks_per_second": round(chunks / seconds, 1) if seconds else None,
        "model": MODEL,
        "model_sha256": embedder.model_sha256,
        "dimensions": DIMENSIONS,
        "window_words": WINDOW_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "max_tokens": MAX_TOKENS,
        "header_words": HEADER_WORDS,
        "header_chars": HEADER_CHARS,
        "corpus_sha256": file_sha256(corpus_path),
        "vectors_sha256": file_sha256(base + ".f16.npy"),
        "chunks_sha256": file_sha256(base + ".chunks.jsonl"),
    }
    with open(summary_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    os.replace(summary_path + ".tmp", summary_path)  # last, and atomic: marks the shard finished
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Embed one shard of the corpus.")
    parser.add_argument("corpus")
    parser.add_argument("out_dir")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument(
        "--limit", type=int, default=0, help="an evenly spaced sample of N documents (timing)"
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.limit < 0:
        parser.error("--limit must be 0 (the full corpus) or more")
    summary = embed_shard(
        args.corpus, args.out_dir, args.shard, args.shards, fastembed_embedder(), args.limit
    )
    json.dump(summary, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
