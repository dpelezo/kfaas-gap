"""Vector search keyed by the session's parts (kfaas_gaps.part_vectors), with a stand-in model."""

import hashlib

import numpy as np
import pytest
from tests.test_vector_index import CORPUS, MODEL, _shard

from kfaas_gaps.docs_folder import Page
from kfaas_gaps.part_vectors import PartVectors, embed_parts, from_shards, interleave, part_keyer
from kfaas_gaps.vector_index import VectorIndex
from kfaas_gaps.vectors import Embedder

DIM = 64


def _embed(texts):
    """Bag of words, hashed: texts sharing words are close. Never a real model."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in text.lower().replace(":", " ").split():
            out[row, int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


FAKE = Embedder(_embed, lambda texts: [len(t.split()) for t in texts], MODEL)

ONE = Page("one.md", "One", ("cats purr softly",))
TWO = Page("two.md", "Two", ("dogs bark loudly at night", "parrots talk all day long"))


def test_rankings_are_interleaved_without_repeats():
    assert interleave(["a", "b", "c"], ["b", "d"]) == ["a", "b", "d", "c"]
    assert interleave([], ["x"]) == ["x"]
    assert interleave() == []


def test_a_word_resolves_to_the_part_that_holds_it():
    key = part_keyer([ONE, TWO])
    assert key("one.md", 0) == "one.md"  # a page in one part is its path
    assert key("one.md", 2) == "one.md"
    assert [key("two.md", w) for w in (0, 4, 5, 9)] == ["two.md#1", "two.md#1", "two.md#2", "two.md#2"]
    assert key("two.md", -3) == "two.md#1"  # a chunk that starts in a long title: the first part
    assert key("two.md", 10) is None  # past the page's end
    assert key("elsewhere.md", 0) is None  # not one of the pages


def test_parts_are_embedded_and_found_by_meaning():
    vectors = embed_parts([ONE, TWO], FAKE)
    assert vectors.search("parrots talk", 3)[0] == "two.md#2"
    assert vectors.search("cats purr", 3)[0] == "one.md"
    assert set(vectors.search("anything", 10)) == {"one.md", "two.md#1", "two.md#2"}  # each part once
    assert vectors.model_sha256 == MODEL


def test_nothing_to_embed_is_refused():
    with pytest.raises(ValueError, match="no pages"):
        embed_parts([], FAKE)


def test_shard_chunks_become_parts_ranked_by_their_best_chunk(tmp_path):
    # chunks keyed by corpus (doc_id, path): two.md's chunks start at words 0 and 5, one at 7
    _shard(
        tmp_path,
        0,
        [[1, 0], [0, 1], [0.9, 0.1], [0.5, 0.5]],
        ["d1", "d2", "d2", "d9"],
        shards=1,
        paths=["one.md", "two.md", "two.md", "gone.md"],
        first=[0, 0, 5, 0],
    )
    index = VectorIndex.load(str(tmp_path), CORPUS, MODEL)
    vectors = from_shards(index, [ONE, TWO], lambda texts: np.array([[1.0, 0.0]] * len(texts)))
    assert vectors.search("q", 5) == ["one.md", "two.md#2", "two.md#1"]  # gone.md isn't a page: left out
    assert len(vectors.index.shards[0].docs) == 3


def test_keying_every_chunk_shares_the_vectors(tmp_path):
    _shard(tmp_path, 0, [[1, 0], [0, 1]], ["d1", "d2"], shards=1, paths=["one.md", "two.md"])
    index = VectorIndex.load(str(tmp_path), CORPUS, MODEL)
    keyed = index.keyed(lambda path, first: path.upper())
    assert keyed.shards[0].vectors is index.shards[0].vectors
    assert [f.doc_id for f in keyed.search_many(np.array([[0.0, 1.0]]), 2)[0]] == ["TWO.MD", "ONE.MD"]


def test_an_index_of_rows_must_match_its_vectors():
    with pytest.raises(ValueError, match="2 vectors but 1 rows"):
        VectorIndex.of(np.eye(2), [("a", "a", 0)])


def test_a_search_is_by_part():
    index = VectorIndex.of(
        np.array([[1, 0], [0.8, 0.6], [0, 1]]), [("p#1", "p#1", 0), ("p#1", "p#1", 9), ("q", "q", 0)]
    )
    vectors = PartVectors(index, lambda texts: np.array([[1.0, 0.0]] * len(texts)))
    assert vectors.search("x", 5) == ["p#1", "q"]
