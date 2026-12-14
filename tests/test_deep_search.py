import json

import numpy as np
import pytest
from tests.test_vector_index import CORPUS, MODEL, _shard

from kfaas_gaps.deep_search import HybridSearch, interleave
from kfaas_gaps.keyword_index import Hit, KeywordIndex, build
from kfaas_gaps.vector_index import VectorIndex


def _h(d, p=None):
    return Hit(d, "s", p or f"p/{d}.json", "", "", 1.0)


def test_interleave_takes_turns_without_repeating_a_file():
    out = interleave([_h("a"), _h("b"), _h("c")], [_h("x"), _h("a"), _h("y")])
    assert [h.doc_id for h in out] == ["a", "x", "b", "c", "y"]
    # the same id at another path is another file
    assert len(interleave([_h("a")], [_h("a", "q/a.json")])) == 2


@pytest.fixture
def indexes(tmp_path):
    docs = [
        {"doc_id": f"d{i}", "source": "s", "path": f"p/d{i}.json", "date": "", "title": f"t{i}", "text": text}
        for i, text in enumerate(["alpha words", "beta words", "gamma needle", "delta words"])
    ]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in docs))
    build(str(corpus), str(tmp_path / "k.sqlite"))
    vec = tmp_path / "vec"
    vec.mkdir()
    # vector search favours d3, then d2
    _shard(vec, 0, [[0, 1], [0.1, 0.9], [0.8, 0.2], [1, 0]], ["d0", "d1", "d2", "d3"], shards=1)
    return KeywordIndex(str(tmp_path / "k.sqlite")), VectorIndex.load(str(vec), CORPUS, MODEL)


def test_hybrid_pools_keyword_and_vector_results(indexes):
    keyword, vectors = indexes
    deep = HybridSearch(keyword, vectors, lambda t: np.array([[1.0, 0.0]] * len(t)), pool=2)
    hits = deep("words", 10)
    ids = [h.doc_id for h in hits]
    assert ids[1] == "d3"  # vector's best comes second, after keyword's best
    assert len(ids) == len(set(ids))
    assert hits[1].path == "p/d3.json"


def test_a_reranker_orders_the_pool(indexes):
    keyword, vectors = indexes

    def score(question, passages):
        return [5.0 if "needle" in p else 0.0 for p in passages]

    deep = HybridSearch(keyword, vectors, lambda t: np.array([[1.0, 0.0]] * len(t)), reranker=score, pool=2)
    assert deep("words", 1)[0].doc_id == "d2"


def test_limits_below_one_are_refused(indexes):
    keyword, vectors = indexes
    with pytest.raises(ValueError, match="pool must be at least 1"):
        HybridSearch(keyword, vectors, lambda t: np.zeros((1, 2)), pool=0)
    with pytest.raises(ValueError, match="k must be at least 1"):
        HybridSearch(keyword, vectors, lambda t: np.zeros((1, 2)))("q", 0)


def test_a_vector_match_is_shown_from_just_before_its_best_chunk(tmp_path):
    body = " ".join(f"w{i}" for i in range(1000))
    docs = [{"doc_id": "long", "source": "s", "path": "p/long.json", "date": "", "title": "T", "text": body}]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in docs))
    build(str(corpus), str(tmp_path / "k.sqlite"))
    vec = tmp_path / "vec"
    vec.mkdir()
    _shard(vec, 0, [[1, 0]], ["long"], shards=1, paths=["p/long.json"], first=[600])
    keyword = KeywordIndex(str(tmp_path / "k.sqlite"))
    deep = HybridSearch(
        keyword, VectorIndex.load(str(vec), CORPUS, MODEL), lambda t: np.array([[1.0, 0.0]] * len(t))
    )
    deep("anything", 5)
    shown = deep.fetch("long", "p/long.json")
    assert shown.startswith("T\n(from word 501 of 1000) w500 ")


def test_excerpts_are_kept_for_the_question_and_a_rewrite_shows_new_files_from_its_match(tmp_path):
    body = " ".join(f"w{i}" for i in range(1000))
    docs = [
        {"doc_id": d, "source": "s", "path": f"p/{d}.json", "date": "", "title": d.upper(), "text": body}
        for d in ("long", "late")
    ]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in docs))
    build(str(corpus), str(tmp_path / "k.sqlite"))
    vec = tmp_path / "vec"
    vec.mkdir()
    # long matches the question at word 600, and the rewrite at word 300; late matches only the rewrite
    _shard(
        vec,
        0,
        [[1, 0], [0.6, 0.8], [0, 1]],
        ["long", "long", "late"],
        shards=1,
        paths=["p/long.json", "p/long.json", "p/late.json"],
        first=[600, 300, 300],
    )
    embeds = {"question": [1.0, 0.0], "rewrite": [0.0, 1.0]}

    def never(q, texts):
        raise AssertionError("a rewrite is never reranked")

    deep = HybridSearch(
        KeywordIndex(str(tmp_path / "k.sqlite")),
        VectorIndex.load(str(vec), CORPUS, MODEL),
        lambda texts: np.array([embeds[t.split(": ")[-1]] for t in texts]),
        pool=1,
    )
    deep("question", 5)
    assert deep.fetch("long", "p/long.json").startswith("LONG\n(from word 501 of 1000) ")
    deep.reranker = never
    assert [h.doc_id for h in deep.more("rewrite", 2)] == ["late", "long"]
    # long keeps the excerpt it was shown with; late is shown from the rewrite's match
    assert deep.fetch("long", "p/long.json").startswith("LONG\n(from word 501 of 1000) ")
    assert deep.fetch("late", "p/late.json").startswith("LATE\n(from word 201 of 1000) ")
    deep.reranker = None
    deep("rewrite", 5)  # a new question forgets what was shown: long isn't among its results now
    assert deep.fetch("long", "p/long.json").startswith("LONG\nw0 ")
    with pytest.raises(ValueError, match="at least 1"):
        deep.more("rewrite", 0)
