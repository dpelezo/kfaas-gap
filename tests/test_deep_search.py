import json

import numpy as np
import pytest
from tests.test_vector_index import CORPUS, MODEL, _shard

from kfaas_gaps.deep_search import HybridSearch, best_passage, interleave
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
    assert deep.fetch("long", "p/long.json").startswith("T\nw0")  # before any search: from the start
    deep.candidates("anything")
    shown = deep.fetch("long", "p/long.json")
    assert shown.startswith("T\n(from word 501 of 1000) w500 ")
    deep.candidates("other")  # focus is per question
    deep.focus.clear()
    assert deep.fetch("long", "p/long.json").startswith("T\nw0")


def _body(n, inserts):
    words = [f"w{i}" for i in range(n)]
    for at, word in inserts:
        words[at] = word
    return " ".join(words)


def test_the_best_passage_holds_the_most_distinct_question_terms():
    body = _body(1000, [(30, "rollback"), (610, "rollback"), (650, "deployments"), (700, "freeze")])
    assert best_passage(["rollback", "deployment", "freeze"], body) == 550  # 610, 650 and 700 together
    assert best_passage(["rollback"], body) == 0  # a tie goes to the earlier passage
    assert best_passage(["absent"], body) == 0
    assert best_passage([], body) == 0
    assert best_passage(["rollback"], "short rollback text") == 0


def test_more_occurrences_break_a_tie_on_distinct_terms():
    body = _body(1000, [(30, "rollback"), (800, "rollback"), (820, "rollback.")])
    assert best_passage(["rollback"], body) == 650  # punctuation doesn't hide a word


def test_a_match_in_the_last_words_is_reached():
    body = _body(1001, [(1000, "rollback")])  # 1001 isn't on the 50-word grid
    assert best_passage(["rollback"], body) == 801  # the passage ending at the last word


@pytest.mark.parametrize(
    ("term", "word", "found"),
    [
        ("cafe", "café", True),
        ("café", "cafe", True),
        ("study", "studies", True),
        ("process", "processes", True),
        ("database", "databases", True),
        ("policy", "police", False),
        ("memory", "cpu/memory", True),
        ("api", "apis", False),  # too short to take an ending
    ],
)
def test_term_matching(term, word, found):
    body = _body(1000, [(900, word)])
    assert (best_passage([term], body) > 0) is found


def test_a_keyword_match_is_shown_from_its_best_passage_and_a_vector_one_from_its_chunk(tmp_path):
    body = _body(1000, [(700, "rollback"), (710, "freeze")])
    docs = [
        {"doc_id": "kw", "source": "s", "path": "p/kw.json", "date": "", "title": "T", "text": body},
        {"doc_id": "vec", "source": "s", "path": "p/vec.json", "date": "", "title": "V", "text": body},
    ]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in docs))
    build(str(corpus), str(tmp_path / "k.sqlite"))
    vec = tmp_path / "vec"
    vec.mkdir()
    # the vector search's best chunk for "vec" starts at word 0: the vector focus wins
    _shard(vec, 0, [[1, 0]], ["vec"], shards=1, paths=["p/vec.json"], first=[0])
    deep = HybridSearch(
        KeywordIndex(str(tmp_path / "k.sqlite")),
        VectorIndex.load(str(vec), CORPUS, MODEL),
        lambda t: np.array([[1.0, 0.0]] * len(t)),
    )
    deep.candidates("rollback freeze?")
    passage = best_passage(["rollback", "freeze"], body)
    assert deep.fetch("kw", "p/kw.json").startswith(f"T\n(from word {passage - 100 + 1} of 1000) ")
    assert deep.fetch("vec", "p/vec.json").startswith("V\nw0")


def test_a_rewrite_hit_and_the_reranker_read_a_keyword_file_from_its_start(tmp_path):
    late = _body(1000, [(800, "rollback"), (810, "freeze")])
    docs = [
        {"doc_id": "kw", "source": "s", "path": "p/kw.json", "date": "", "title": "T", "text": late},
        {"doc_id": "other", "source": "s", "path": "p/other.json", "date": "", "title": "O", "text": late},
    ]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in docs))
    build(str(corpus), str(tmp_path / "k.sqlite"))
    vec = tmp_path / "vec"
    vec.mkdir()
    _shard(vec, 0, [[1, 0]], ["x"], shards=1, paths=["p/x.json"], first=[0])
    seen = []
    deep = HybridSearch(
        KeywordIndex(str(tmp_path / "k.sqlite")),
        VectorIndex.load(str(vec), CORPUS, MODEL),
        lambda t: np.array([[1.0, 0.0]] * len(t)),
        reranker=lambda q, texts: [seen.append(t) or 0.0 for t in texts],
        pool=1,
    )
    deep.keyword.search = lambda q, k: [deep.keyword.hit("kw", "p/kw.json")][:k]  # type: ignore[method-assign]
    deep.vectors.search_many = lambda e, k, by="doc": [[]]  # type: ignore[method-assign]
    deep("rollback freeze?", 1)
    assert seen
    assert not any("(from word" in t for t in seen)  # the reranker: the whole file
    assert deep.fetch("kw", "p/kw.json").startswith("T\n(from word ")  # the checker: the passage
    assert deep.fetch("other", "p/other.json").startswith("O\nw0")  # not found by this question's search
