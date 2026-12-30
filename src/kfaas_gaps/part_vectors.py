"""Vector search over the session's parts, for `kfaas-gap mcp --vectors` (bench/plan.md, the third
MCP condition).

The session's keyword index holds one document per part of a page (`path`, or `path#1` to `path#n`
for a page in several parts), so vector search is keyed the same way: a hit is a part ID, ranked by
its best chunk, and the passage shown is that part, as for a keyword hit.

- In the product, embed_parts chunks and embeds the parts on the user's machine.
- In the benchmark, 511,962 pages are too many to embed in each run, so from_shards takes the
  vectors of kfaas_gaps.vectors' shards, which are keyed by corpus (doc_id, path), and resolves
  each chunk to the part holding its first word (part_keyer).

    vectors = embed_parts(pages, embedder)      # or from_shards(index, pages, embedder.embed)
    vectors.search("refund window", 50)          # part IDs, best first

Searches pool keyword and vector results as the T1 detector's deeper search did
(kfaas_gaps.deep_search): round-robin, without repeats (interleave).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from kfaas_gaps.docs_folder import Page
from kfaas_gaps.vector_index import BGE_PREFIX, VectorIndex
from kfaas_gaps.vectors import Embedder, chunk_document, fit_to_tokens

EMBED_BATCH = 256  # chunks embedded at a time

Embed = Callable[[list[str]], np.ndarray]


@dataclass
class PartVectors:
    """A vector index keyed by part ID, and the model that embeds queries for it."""

    index: VectorIndex
    embed: Embed
    model_sha256: str = ""

    def search(self, text: str, k: int) -> list[str]:
        """The k parts whose best chunk is closest to the text, best first."""
        (found,) = self.index.search_many(self.embed([BGE_PREFIX + text]), k, by="doc")
        return [f.doc_id for f in found]


def interleave(*rankings: Iterable[str]) -> list[str]:
    """Round-robin over the rankings (the first one's first, the second one's first, ...), without
    repeating an ID: the order the T1 detector's deeper search pooled keyword and vector hits in."""
    lists = [list(r) for r in rankings]
    out: list[str] = []
    seen: set[str] = set()
    for i in range(max((len(r) for r in lists), default=0)):
        for ranking in lists:
            if i < len(ranking) and ranking[i] not in seen:
                seen.add(ranking[i])
                out.append(ranking[i])
    return out


def embed_parts(pages: list[Page], embedder: Embedder) -> PartVectors:
    """Chunk and embed every part, as kfaas_gaps.vectors chunks a corpus document."""
    chunks = []
    for page in pages:
        for part_id, text in zip(page.part_ids(), page.parts, strict=True):
            doc = {"doc_id": part_id, "path": part_id, "title": page.title, "source": "docs", "text": text}
            chunks += chunk_document(doc)
    chunks, _ = fit_to_tokens(chunks, embedder.count_tokens)
    if not chunks:
        raise ValueError("there are no pages to embed")
    texts = [c.text for c in chunks]
    vectors = np.concatenate(
        [embedder.embed(texts[i : i + EMBED_BATCH]) for i in range(0, len(texts), EMBED_BATCH)]
    )
    rows = [(c.doc_id, c.path, c.first_word) for c in chunks]
    return PartVectors(VectorIndex.of(vectors, rows), embedder.embed, embedder.model_sha256)


def part_keyer(pages: list[Page]) -> Callable[[str, int], str | None]:
    """key(path, first_word): the ID of the part of the page at `path` that holds the body's word
    number `first_word` (counted from 0, over the page's whole text, as kfaas_gaps.vectors counts it).
    A negative first_word (a chunk starting in a long title) is the first part. None for a path that
    isn't one of the pages, or a word past the page's end."""
    ends: dict[str, tuple[list[int], list[str]]] = {}
    for page in pages:
        total, cuts = 0, []
        for part in page.parts:
            total += len(part.split())
            cuts.append(total)
        ends[page.path] = (cuts, page.part_ids())

    def key(path: str, first_word: int) -> str | None:
        found = ends.get(path)
        if found is None:
            return None
        cuts, ids = found
        if first_word < 0:
            return ids[0]
        for end, part_id in zip(cuts, ids, strict=True):
            if first_word < end:
                return part_id
        return None

    return key


def from_shards(index: VectorIndex, pages: list[Page], embed: Embed, model_sha256: str = "") -> PartVectors:
    """The shards' vectors keyed by the session's part IDs (part_keyer)."""
    return PartVectors(index.keyed(part_keyer(pages)), embed, model_sha256)
