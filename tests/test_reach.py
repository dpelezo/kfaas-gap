import json
from dataclasses import dataclass

import numpy as np
import pytest
from bench.scorer.reach import (
    best_of,
    bucket,
    keyword_ranks,
    main,
    pool,
    summarise,
    top_k_report,
    worst_rank,
)
from tests.test_vector_index import CORPUS, MODEL, _shard

from kfaas_gaps.hybrid_docs import FUSION_DEPTH, RRF_K, document_ranks, fuse


@dataclass
class _Hit:
    doc_id: str


def test_a_keyword_rank_is_the_first_hit_position_not_the_distinct_id_count():
    assert keyword_ranks([_Hit("a"), _Hit("a"), _Hit("b")]) == {"a": 1, "b": 3}


def test_worst_rank_buckets_best_of_and_pool():
    assert worst_rank({"a": 3, "b": 30}, {"a", "b"}) == 30
    assert worst_rank({"a": 3}, {"a", "b"}) is None
    assert [bucket(r) for r in (10, 11, 100, 200, 201, None)] == [
        "1-10",
        "11-40",
        "41-100",
        "101-200",
        "beyond 200 or not found",
        "beyond 200 or not found",
    ]
    assert summarise([1, 50, None])["41-100"] == 1
    assert best_of({"a": 5, "b": 1}, {"a": 2, "c": 4}) == {"a": 2, "b": 1, "c": 4}
    assert pool({"a": 1, "b": 2, "c": 3}, {"c": 1, "d": 2}, 2) == ["a", "b", "c", "d"]
    # "b" is the third hit (two files share "a"), so a depth of 2 leaves it out
    assert pool(keyword_ranks([_Hit("a"), _Hit("a"), _Hit("b")]), {}, 2) == ["a"]


def _key(tmp_path, rows):
    key = tmp_path / "key"
    key.mkdir()
    split = {
        f"o{i}": {"question_id": r["question_id"], "split": r.pop("_split", "tuning")}
        for i, r in enumerate(rows)
    }
    (key / "split.json").write_text(json.dumps({"questions": split}))
    (key / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(key)


def test_main_measures_each_search_and_a_reranker_and_writes_no_ids(tmp_path):
    key = _key(
        tmp_path,
        [
            {"question_id": "qst_1", "question": "x", "expected_doc_ids": ["d2"]},
            {"question_id": "qst_2", "question": "y", "expected_doc_ids": ["d1"], "_split": "held_out"},
            {"question_id": "qst_3", "question": "z", "expected_doc_ids": []},
        ],
    )
    vec = tmp_path / "vec"
    vec.mkdir()
    _shard(vec, 0, [[1, 0], [0, 1]], ["d1", "d2"], shards=1)
    out = tmp_path / "out.json"
    result = main(
        [key, str(vec), str(out), "--corpus-sha256", CORPUS, "--pool", "10"],
        embedder=(lambda texts: np.array([[1.0, 0.0]] * len(texts)), MODEL),
        keyword_search=lambda q, k: [_Hit("d1"), _Hit("d3"), _Hit("d2")],
        texts_of=lambda d: ["the answer"] if d == "d2" else ["nothing"],
        scorers={"fake": lambda: lambda q, ps: [1.0 if "answer" in p else 0.0 for p in ps]},
    )
    assert (result["questions_with_gold"], result["questions_without_gold"]) == (1, 1)
    assert result["vector"]["1-10"] == 1  # d2 is second
    assert result["keyword"]["1-10"] == 1  # d2 is the third hit
    assert result["pool"]["questions_with_every_gold_document_in_the_pool"] == 1
    assert result["reranked by fake"]["1-10"] == 1
    assert "qst_" not in out.read_text()


def test_a_question_without_an_expected_doc_ids_list_is_refused(tmp_path):
    key = _key(tmp_path, [{"question_id": "qst_1", "question": "x"}])
    with pytest.raises(SystemExit, match="no expected_doc_ids list"):
        main(
            [key, str(tmp_path), str(tmp_path / "o.json"), "--corpus-sha256", CORPUS],
            embedder=(lambda t: np.zeros((1, 2)), MODEL),
        )


def _vec(tmp_path):
    vec = tmp_path / "vec"
    vec.mkdir()
    _shard(vec, 0, [[1, 0], [0, 1]], ["d1", "d2"], shards=1)
    return str(vec)


EMBED = (lambda texts: np.array([[1.0, 0.0]] * len(texts)), MODEL)


def test_a_vector_only_report_needs_no_index(tmp_path):
    key = _key(tmp_path, [{"question_id": "qst_1", "question": "x", "expected_doc_ids": ["d2"]}])
    result = main([key, _vec(tmp_path), str(tmp_path / "o.json"), "--corpus-sha256", CORPUS], embedder=EMBED)
    assert result["vector"]["1-10"] == 1
    assert "keyword" not in result


@pytest.mark.parametrize("value", ["9", "201", "-5"])
def test_the_pool_must_be_from_10_to_200(tmp_path, value):
    with pytest.raises(SystemExit, match="--pool"):
        main(
            [
                str(tmp_path),
                str(tmp_path),
                str(tmp_path / "o.json"),
                "--corpus-sha256",
                CORPUS,
                "--pool",
                value,
            ]
        )


def test_unknown_reranker_names_are_refused_before_any_search(tmp_path, monkeypatch):
    import kfaas_gaps.rerank

    monkeypatch.setattr(kfaas_gaps.rerank, "supported_rerankers", lambda: ["Xenova/ms-marco-MiniLM-L-12-v2"])
    with pytest.raises(SystemExit, match="not a fastembed reranker: x/typo"):
        main(
            [
                str(tmp_path),
                str(tmp_path),
                str(tmp_path / "o.json"),
                "--corpus-sha256",
                CORPUS,
                "--rerankers",
                "x/typo",
            ]
        )


def test_reranking_without_an_index_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="needs --index"):
        main(
            [str(tmp_path), str(tmp_path), str(tmp_path / "o.json"), "--corpus-sha256", CORPUS],
            scorers={"fake": lambda: lambda q, ps: [0.0] * len(ps)},
        )


def test_pool_sizes_count_every_and_any_gold_document(tmp_path):
    key = _key(
        tmp_path,
        [
            # both gold documents are reached only with a deep enough keyword pool
            {"question_id": "qst_1", "question": "x", "expected_doc_ids": ["g1", "g2"]},
        ],
    )
    vec = tmp_path / "vec"
    vec.mkdir()
    _shard(vec, 0, [[1, 0]], ["v1"], shards=1)
    hits = (
        [_Hit("g1")] + [_Hit(f"n{i}") for i in range(40)] + [_Hit("g2")] + [_Hit(f"m{i}") for i in range(200)]
    )
    result = main(
        [key, str(vec), str(tmp_path / "out.json"), "--corpus-sha256", CORPUS],
        embedder=(lambda texts: np.array([[1.0, 0.0]] * len(texts)), MODEL),
        keyword_search=lambda q, k: hits[:k],
    )
    sizes = result["pool_sizes"]
    assert sizes["25"] == {"every_gold_document": 0, "at_least_one_gold_document": 1, "mean_documents": 26.0}
    assert sizes["50"]["every_gold_document"] == 1  # g2 is the 42nd hit
    assert sizes["200"]["mean_documents"] == 201.0  # 200 keyword documents and the one vector document


def test_by_type_and_whether_unreached_gold_is_findable_by_its_title(tmp_path):
    key = _key(
        tmp_path,
        [
            {"question_id": "qst_1", "question": "x", "question_type": "basic", "expected_doc_ids": ["d1"]},
            {
                "question_id": "qst_2",
                "question": "y",
                "question_type": "semantic",
                "expected_doc_ids": ["g1", "g2", "g3"],
            },
        ],
    )
    vec = tmp_path / "vec"
    vec.mkdir()
    _shard(vec, 0, [[1, 0]], ["v1"], shards=1)

    def keyword_search(q, k):
        if q == "title of g1":
            return [_Hit("g1")]
        return [_Hit("d1")]

    result = main(
        [key, str(vec), str(tmp_path / "out.json"), "--corpus-sha256", CORPUS, "--pool", "10"],
        embedder=(lambda texts: np.array([[1.0, 0.0]] * len(texts)), MODEL),
        keyword_search=keyword_search,
        # g1 has two files: a blank title first, then one that finds it
        title_of=lambda d: None if d == "g3" else (["", "title of g1"] if d == "g1" else [f"title of {d}"]),
    )
    assert result["by_type"] == {
        "basic": {"questions": 1, "every": 1, "any": 1},
        "semantic": {"questions": 1, "every": 0, "any": 0},
    }
    assert result["gold_documents"] == {
        "of_questions_with_none_in_the_pool": 3,
        "not_in_the_keyword_index": 1,
        "found_by_their_own_title_in_keyword_top_10": 1,
    }


def test_hyde_searches_with_the_passage_and_reports_pools_and_usage(tmp_path):
    key = _key(
        tmp_path,
        [
            {
                "question_id": "qst_1",
                "question": "x",
                "question_type": "semantic",
                "expected_doc_ids": ["g1"],
            },
            {"question_id": "qst_2", "question": "y", "question_type": "basic", "expected_doc_ids": ["d1"]},
        ],
    )
    vec = tmp_path / "vec"
    vec.mkdir()
    # the question's embedding finds d1; only the passage's finds g1
    _shard(vec, 0, [[1, 0], [0, 1]], ["d1", "g1"], shards=1)

    class Chat:
        calls = 0

        def chat(self, messages, max_tokens=800):
            Chat.calls += 1
            return _Reply("a passage about g")

        def usage_report(self):
            return {
                "model": "m/fake",
                "calls": Chat.calls,
                "prompt_tokens": 9,
                "completion_tokens": 3,
                "cost_usd": 0.0,
            }

    def embed(texts):
        return np.array([[0.0, 1.0] if t.startswith("a passage") else [1.0, 0.0] for t in texts])

    result = main(
        [key, str(vec), str(tmp_path / "out.json"), "--corpus-sha256", CORPUS, "--pool", "10", "--hyde"],
        embedder=(embed, MODEL),
        keyword_search=lambda q, k: [],
        chat=Chat(),
    )
    pools = result["hyde_pools"]
    three = pools["keyword 10 + vector 10 + HyDE 10"]
    assert three["every_gold_document"] == 2
    assert pools["keyword 10 + vector 10 + HyDE 10, semantic questions only"]["questions"] == 1
    assert result["hyde_empty_passages"] == 0
    assert result["hyde_usage"]["calls"] == 2
    assert "hyde_pools" not in main(
        [key, str(vec), str(tmp_path / "o2.json"), "--corpus-sha256", CORPUS],
        embedder=(embed, MODEL),
        keyword_search=lambda q, k: [],
    )


@dataclass
class _Reply:
    content: str


def _hyde_setup(tmp_path):
    key = _key(
        tmp_path,
        [
            # qst_1's gold isn't in the vectors: only qst_2 can be credited
            {
                "question_id": "qst_1",
                "question": "x",
                "question_type": "semantic",
                "expected_doc_ids": ["zz"],
            },
            {
                "question_id": "qst_2",
                "question": "y",
                "question_type": "semantic",
                "expected_doc_ids": ["g1"],
            },
        ],
    )
    vec = tmp_path / "vec"
    vec.mkdir()
    _shard(vec, 0, [[1, 0], [0, 1]], ["d1", "g1"], shards=1)
    return key, str(vec)


def _embed(texts):
    # the question "y", searched without the prefix, would find g1: a fallback must get no credit for it
    return np.array([[0.0, 1.0] if t in ("y", "a passage") else [1.0, 0.0] for t in texts])


class _ScriptedChat:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def chat(self, messages, max_tokens=800):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _Reply(reply)

    def usage_report(self):
        return {"model": "m/fake", "calls": self.calls, "unconfirmed_tokens": 7}


def test_an_empty_passage_gets_no_hyde_credit(tmp_path):
    key, vec = _hyde_setup(tmp_path)
    result = main(
        [key, vec, str(tmp_path / "out.json"), "--corpus-sha256", CORPUS, "--pool", "10", "--hyde"],
        embedder=(_embed, MODEL),
        keyword_search=lambda q, k: [],
        chat=_ScriptedChat(["something else", "   "]),
    )
    assert result["hyde_empty_passages"] == 1
    assert result["hyde_pools"]["keyword 10 + HyDE 10"]["at_least_one_gold_document"] == 0
    # with a passage for qst_2, the same search credits it
    again = main(
        [key, vec, str(tmp_path / "o2.json"), "--corpus-sha256", CORPUS, "--pool", "10", "--hyde"],
        embedder=(_embed, MODEL),
        keyword_search=lambda q, k: [],
        chat=_ScriptedChat(["something else", "a passage"]),
    )
    assert again["hyde_pools"]["keyword 10 + HyDE 10"]["at_least_one_gold_document"] == 1
    assert result["hyde_usage"]["unconfirmed_tokens"] == 7


def test_a_hyde_failure_keeps_the_free_report_and_the_usage_marked_incomplete(tmp_path):
    from kfaas_gaps.llm import BudgetExceededError

    key, vec = _hyde_setup(tmp_path)
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit, match="HyDE stopped: budget spent"):
        main(
            [key, vec, str(out), "--corpus-sha256", CORPUS, "--pool", "10", "--hyde"],
            embedder=(_embed, MODEL),
            keyword_search=lambda q, k: [],
            chat=_ScriptedChat(["a passage", BudgetExceededError("budget spent")]),
        )
    written = json.loads(out.read_text())
    assert written["hyde_incomplete"] == {"questions_done": 1, "of": 2, "error": "budget spent"}
    assert written["hyde_usage"]["calls"] == 2
    assert "keyword" in written
    assert "pool_sizes" in written
    assert "hyde_pools" not in written


def test_a_document_only_the_passage_finds_is_credited_to_the_passage(tmp_path):
    key, vec = _hyde_setup(tmp_path)
    # ten documents nearer the question than g1, so its own search never pools g1
    near = [f"d{i}" for i in range(10)]
    _shard(tmp_path / "vec", 0, [[1, 0]] * 10 + [[0, 1]], [*near, "g1"], shards=1)
    result = main(
        [key, vec, str(tmp_path / "out.json"), "--corpus-sha256", CORPUS, "--pool", "10", "--hyde"],
        embedder=(_embed, MODEL),
        keyword_search=lambda q, k: [],
        chat=_ScriptedChat(["something else", "a passage"]),
    )
    assert result["pool"]["questions_with_every_gold_document_in_the_pool"] == 0
    assert result["hyde_pools"]["keyword 10 + vector 10 + HyDE 10"]["every_gold_document"] == 1


def test_hyde_needs_the_index_and_a_token_budget(tmp_path, monkeypatch):
    key, vec = _hyde_setup(tmp_path)
    with pytest.raises(SystemExit, match="--hyde needs --index"):
        main(
            [key, vec, str(tmp_path / "o.json"), "--corpus-sha256", CORPUS, "--hyde"],
            embedder=(_embed, MODEL),
        )
    monkeypatch.delenv("LLM_TOKEN_BUDGET", raising=False)
    with pytest.raises(SystemExit, match="set LLM_TOKEN_BUDGET"):
        main(
            [key, vec, str(tmp_path / "o.json"), "--corpus-sha256", CORPUS, "--hyde"],
            embedder=(_embed, MODEL),
            keyword_search=lambda q, k: [],
        )


# ---- hybrid top K ----


def test_fusion_ranks_a_document_both_searches_find_above_one_only_one_finds():
    # b: 1/62 + 1/62 = 0.0323; a: 1/61 = 0.0164; c: 1/61, tied with a, so the keyword rank decides
    assert fuse({"a": 1, "b": 2}, {"c": 1, "b": 2}) == {"b": 1, "a": 2, "c": 3}


def test_fusion_ignores_ranks_past_its_depth():
    assert fuse({"a": FUSION_DEPTH + 1}, {"b": FUSION_DEPTH}) == {"b": 1}
    assert fuse({}, {}) == {}


def test_fusion_uses_the_same_constant_as_the_units_ranking():
    from bench.system import units

    assert (RRF_K, FUSION_DEPTH) == (units.RRF_K, units.POOL)


def test_top_k_counts_every_and_any_gold_and_the_questions_that_move():
    filler = {f"k{i}": i for i in range(1, 11)}
    keyword = [{**filler, "g1": 11}, {"g2": 10, **{f"k{i}": i for i in range(1, 10)}}, {"g3": 1}]
    # g1: vector's first, so fusion lifts it into the top 10; g2: nine documents found by both rank
    # above it, and it ties with x, which only vector finds, so its keyword rank keeps it at 10
    both = {f"k{i}": i for i in range(1, 10)} | {"x": 10}
    vector = [{"g1": 1}, {**both, "y": 11}, {"g3": 1}]
    report = top_k_report(keyword, keyword, vector, [{"g1"}, {"g2"}, {"g3", "g4"}])["10"]
    assert report["keyword"] == {"every_gold_document": 1, "at_least_one_gold_document": 2}
    assert report["vector"]["every_gold_document"] == 1
    assert report["hybrid"]["every_gold_document"] == 2
    assert report["hybrid_vs_keyword"] == {"gained": 1, "lost": 0}


def test_top_k_counts_a_question_hybrid_loses():
    keyword = [{f"k{i}": i for i in range(1, 10)} | {"g": 10, "z": 11}]
    vector = [{f"k{i}": i for i in range(1, 10)} | {"z": 10}]  # z is found by both, g by keyword only
    report = top_k_report(keyword, keyword, vector, [{"g"}])["10"]
    assert report["hybrid_vs_keyword"] == {"gained": 0, "lost": 1}


def test_main_reports_top_k(tmp_path):
    key = _key(tmp_path, [{"question_id": "qst_1", "question": "x", "expected_doc_ids": ["d2"]}])
    result = main(
        [key, _vec(tmp_path), str(tmp_path / "o.json"), "--corpus-sha256", CORPUS],
        embedder=EMBED,
        keyword_search=lambda q, k: [_Hit("d1"), _Hit("d2")],
    )
    assert result["top_k"]["5"]["hybrid"]["every_gold_document"] == 1
    assert set(result["top_k"]) == {"5", "10", "20"}


def test_a_document_with_several_files_takes_one_place_when_searches_are_compared():
    hits = [_Hit("a"), _Hit("a"), _Hit("a"), _Hit("b"), _Hit("c"), _Hit("g")]
    assert document_ranks(hits) == {"a": 1, "b": 2, "c": 3, "g": 4}
    report = top_k_report([keyword_ranks(hits)], [document_ranks(hits)], [{}], [{"g"}])["5"]
    assert report["keyword_files"]["every_gold_document"] == 0  # the sixth file
    assert report["keyword"]["every_gold_document"] == 1  # the fourth document
    assert report["hybrid"]["every_gold_document"] == 1
    assert report["hybrid_vs_keyword"] == {"gained": 0, "lost": 0}  # so no gain is credited to fusion
