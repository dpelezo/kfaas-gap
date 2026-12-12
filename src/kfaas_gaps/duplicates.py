"""Near-duplicate groups across a corpus, with MinHash and locality-sensitive hashing.

Code only, no model. Signatures come from a small C program (native/minhash.c)
reading normalised text on stdin. Candidate pairs share at least one LSH band;
each pair is kept if its estimated Jaccard similarity of word 5-grams is at least
`threshold`. Buckets larger than `max_bucket` (boilerplate) are skipped and counted.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import threading
from collections.abc import Iterable

import numpy as np

K = 128
_WORDS = re.compile(r"[^\W_]+")  # letters and digits in any script


def normalise(text: str) -> str:
    return " ".join(_WORDS.findall(text.lower()))


def signatures(texts: Iterable[str], binary: str) -> np.ndarray:
    """MinHash signatures, one row per text. If reading the texts fails, the helper is stopped."""
    proc = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    stdin, stdout = proc.stdin, proc.stdout
    if stdin is None or stdout is None:
        proc.kill()
        raise RuntimeError(f"could not open pipes to {binary}")
    chunks: list[bytes] = []
    reader = threading.Thread(target=lambda: chunks.append(stdout.read()), daemon=True)
    reader.start()
    try:
        for text in texts:
            stdin.write((normalise(text) + "\n").encode())
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        if not stdin.closed:
            with contextlib.suppress(BrokenPipeError):
                stdin.close()
    reader.join()
    if proc.wait() != 0:
        raise RuntimeError(f"{binary} exited with code {proc.returncode}")
    return np.frombuffer(b"".join(chunks), dtype=np.uint32).reshape(-1, K)


def candidate_pairs(sig: np.ndarray, bands: int = 32, rows: int = 4, max_bucket: int = 50):
    """Pairs (i, j), i < j, sharing a band. Returns (pairs, skipped_buckets)."""
    valid = sig[:, 0] != 0xFFFFFFFF
    idx_all = np.nonzero(valid)[0]
    pairs: set[tuple[int, int]] = set()
    skipped = 0
    for b in range(bands):
        block = sig[idx_all, b * rows : (b + 1) * rows].astype(np.uint64)
        key = np.zeros(len(idx_all), dtype=np.uint64)
        for r in range(rows):
            key = (key * np.uint64(0x100000001B3)) ^ block[:, r]
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        cuts = np.nonzero(np.diff(sorted_key))[0] + 1
        for group in np.split(order, cuts):
            if len(group) < 2:
                continue
            if len(group) > max_bucket:
                skipped += 1
                continue
            members = np.sort(idx_all[group])
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    pairs.add((int(members[x]), int(members[y])))
    return pairs, skipped


def groups(sig: np.ndarray, threshold: float = 0.5, **kw):
    """Connected groups of documents whose pairwise estimated Jaccard >= threshold."""
    pairs, skipped = candidate_pairs(sig, **kw)
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kept = []
    for i, j in pairs:
        sim = float(np.mean(sig[i] == sig[j]))
        if sim >= threshold:
            kept.append((i, j, sim))
            parent.setdefault(i, i)
            parent.setdefault(j, j)
            parent[find(i)] = find(j)
    clusters: dict[int, list[int]] = {}
    for x in parent:
        clusters.setdefault(find(x), []).append(x)
    return [sorted(c) for c in clusters.values() if len(c) > 1], kept, len(pairs), skipped


def run(corpus_path: str, binary: str, out_path: str, threshold: float = 0.5) -> dict:
    """Write near-duplicate pairs to out_path and a summary to out_path + '.summary.json'."""
    if os.path.exists(out_path + ".summary.json"):
        os.unlink(out_path + ".summary.json")
    ids: list[str] = []
    paths: list[str] = []
    sources: list[str] = []

    def texts():
        with open(corpus_path, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                ids.append(d["doc_id"])
                paths.append(d["path"])
                sources.append(d["source"])
                yield f"{d['title']}\n{d['text']}"

    corpus_digest = hashlib.sha256()
    with open(corpus_path, "rb") as raw:
        for block in iter(lambda: raw.read(1 << 20), b""):
            corpus_digest.update(block)
    sig = signatures(texts(), binary)
    if len(sig) != len(ids):
        raise RuntimeError(f"{binary} returned {len(sig)} signatures for {len(ids)} documents")
    found, kept, n_candidates, skipped = groups(sig, threshold=threshold)
    with open(out_path + ".tmp", "w", encoding="utf-8") as fh:
        for i, j, sim in sorted(kept, key=lambda t: -t[2]):
            fh.write(
                json.dumps(
                    {
                        "a": ids[i],
                        "b": ids[j],
                        "a_path": paths[i],
                        "b_path": paths[j],
                        "similarity": round(sim, 3),
                        "sources": [sources[i], sources[j]],
                    }
                )
                + "\n"
            )
    os.replace(out_path + ".tmp", out_path)
    with open(out_path, "rb") as fh:
        pairs_sha256 = hashlib.sha256(fh.read()).hexdigest()
    in_groups = sum(len(g) for g in found)
    summary = {
        "documents": len(ids),
        "short_or_empty": int(np.sum(sig[:, 0] == 0xFFFFFFFF)),
        "candidate_pairs": n_candidates,
        "pairs_kept": len(kept),
        "groups": len(found),
        "documents_in_groups": in_groups,
        # An upper bound: groups are linked pair by pair, so the ends of a long chain may not
        # be similar enough to each other for one copy to stand in for all.
        "beyond_one_per_group_upper_bound": in_groups - len(found),
        "skipped_large_buckets": skipped,
        "threshold": threshold,
        "corpus": os.path.abspath(corpus_path),
        "corpus_sha256": corpus_digest.hexdigest(),
        "pairs_sha256": pairs_sha256,
    }
    # Written last: a pairs file without its summary is an unfinished run.
    with open(out_path + ".summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    return summary
