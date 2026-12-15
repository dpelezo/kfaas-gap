import json

import pytest
from bench.scorer import fields
from bench.scorer.fields import (
    Searches,
    against_baseline,
    build_side,
    gold_loss,
    main,
    path_words,
    plus_extra,
    recall,
    rrf,
)

from kfaas_gaps.keyword_index import build

# A Slack thread whose title is only the channel name: its topic is in the path alone.
DOCS = [
    {
        "doc_id": "d1",
        "source": "slack",
        "path": "slack/eng-ml/1919-retention-policy-tracker.json",
        "date": "2026-01-01",
        "title": "eng-ml",
        "text": "we discussed the rollout in standup",
    },
    {
        "doc_id": "d2",
        "source": "confluence",
        "path": "confluence/ops/runbook.json",
        "date": "2026-01-02",
        "title": "Ops runbook",
        "text": "retention policy retention policy steps",
    },
    {
        "doc_id": "d3",
        "source": "gmail",
        "path": "gmail/ana/20260101-hello.json",
        "date": "2026-01-03",
        "title": "Hello",
        "text": "lunch plans",
    },
]


@pytest.fixture
def index(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in DOCS))
    db = tmp_path / "keyword.sqlite"
    build(str(corpus), str(db))
    side = tmp_path / "side.sqlite"
    assert build_side(str(db), str(side)) == 3
    return str(db), str(side)


def test_path_words_drop_separators_and_the_extension():
    assert (
        path_words("slack/eng-ml/1919-retention_policy.tracker.json")
        == "slack eng ml 1919 retention policy tracker"
    )


def test_the_baseline_is_the_agents_search_and_the_side_index_finds_a_topic_only_in_a_path(index):
    s = Searches(*index)
    assert s.baseline("retention policy tracker", 10) == ["d2"]
    assert s.weighted("retention policy tracker", 10, 2.0) == s.baseline("retention policy tracker", 10)
    assert s.title_and_path("retention policy tracker", 10) == ["d1"]
    assert s.title_and_path("the of", 10) == []  # stop words only: no query


def test_rrf_keeps_both_lists_and_breaks_ties_by_the_first_list():
    assert rrf(["a", "a", "b"], ["c"]) == ["a", "c", "b"]
    assert rrf(["x"], ["y"]) == ["x", "y"]  # equal scores: the first list's document first


def test_recall_counts_every_and_any_by_type():
    qs = [
        {"question_type": "basic", "expected_doc_ids": ["a", "b"]},
        {"question_type": "semantic", "expected_doc_ids": ["c"]},
    ]
    out = recall(qs, [["a", "x", "b"], ["z"]])
    assert out["all"]["10"] == {"every": 1, "any": 1}
    assert out["by_type"]["semantic"]["10"] == {"every": 0, "any": 0}


def test_against_baseline_counts_gains_and_losses_per_question():
    qs = [{"expected_doc_ids": ["a"]}, {"expected_doc_ids": ["b"]}, {"expected_doc_ids": ["c"]}]
    base = [["a"], ["x"], ["c"]]
    other = [["x"], ["b"], ["c"]]
    out = against_baseline(qs, base, other)["10"]
    assert (out["every"], out["gained"], out["lost"]) == (2, 1, 1)
    assert 0 < out["interval_95"][0] < 2 / 3 < out["interval_95"][1] < 1


def test_plus_extra_adds_only_documents_not_already_shown():
    qs = [{"expected_doc_ids": ["g"]}, {"expected_doc_ids": ["a"]}]
    base = [[f"b{i}" for i in range(12)], ["a"]]
    extra = [["b0", "b1", "g"], ["a", "z"]]
    out = plus_extra(qs, base, extra)
    # "g" is the extra search's third hit but its first one not already shown, so 2 extras reach it
    assert out["top_10_plus_2"]["every"] == 2
    assert out["top_10_plus_2"]["gained"] == 1
    assert out["top_10_plus_2"]["mean_documents"] == (11 + 2) / 2  # b0-b9 + g; a + z


def test_gold_loss_puts_each_gold_document_in_one_stage_and_finds_facts_cut_off(monkeypatch):
    monkeypatch.setattr(fields, "MAX_DOC_WORDS", 5)
    long_text = "filler " * 10 + "refund window thirty days enterprise"
    qs = [
        {
            "question_type": "basic",
            "expected_doc_ids": ["shown", "deep", "absent", "gone"],
            "answer_facts": ["The refund window is thirty days for enterprise."],
        },
    ]
    hits = [["shown"] + ["x"] * 11 + ["deep"]]
    out = gold_loss(qs, hits, lambda d: d != "gone", lambda d: [long_text])
    assert {k: out[k] for k in ("not_in_index", "not_in_top_200", "ranked_11_to_200", "shown")} == {
        "not_in_index": 1,
        "not_in_top_200": 1,
        "ranked_11_to_200": 1,
        "shown": 1,
    }
    assert out["shown_but_cut_before_a_fact"] == 1
    assert out["by_type"]["basic"]["shown"] == 1


def test_main_writes_counts_only_and_reuses_the_side_index(tmp_path, index):
    db, side = index
    key = tmp_path / "key"
    key.mkdir()
    rows = [
        {
            "question_id": "qst_1",
            "question_type": "semantic",
            "question": "retention policy tracker",
            "expected_doc_ids": ["d1"],
            "answer_facts": [],
        },
        {
            "question_id": "qst_2",
            "question_type": "basic",
            "question": "lunch",
            "expected_doc_ids": ["d3"],
            "answer_facts": [],
            "_split": "held_out",
        },
    ]
    split = {
        f"o{i}": {"question_id": r["question_id"], "split": r.pop("_split", "tuning")}
        for i, r in enumerate(rows)
    }
    (key / "split.json").write_text(json.dumps({"questions": split}))
    (key / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "fields.json"
    result = main([str(key), db, side, str(out)])
    assert result["questions_with_gold"] == 1  # held-out is never read into the counts
    assert result["files_in_side_index"] == "reused"
    assert result["recall"]["baseline"]["all"]["10"]["every"] == 0
    assert result["recall"]["title_and_path"]["all"]["10"]["every"] == 1
    assert result["recall"]["baseline_fused_with_title_and_path"]["all"]["10"]["every"] == 1
    text = out.read_text()
    for leaked in ("qst_1", "d1", "retention"):
        assert leaked not in text


def test_main_refuses_a_side_index_from_another_index(tmp_path, index):
    db, _ = index
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps(DOCS[0]) + "\n")
    build(str(other), str(tmp_path / "other.sqlite"))
    stale = tmp_path / "stale.sqlite"
    build_side(str(tmp_path / "other.sqlite"), str(stale))
    key = tmp_path / "key"
    key.mkdir()
    (key / "split.json").write_text(
        json.dumps({"questions": {"o0": {"question_id": "qst_1", "split": "tuning"}}})
    )
    (key / "questions.jsonl").write_text(
        json.dumps({"question_id": "qst_1", "question": "x", "expected_doc_ids": ["d1"]}) + "\n"
    )
    with pytest.raises(SystemExit, match="side index"):
        main([str(key), db, str(stale), str(tmp_path / "out.json")])
