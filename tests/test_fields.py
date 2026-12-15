import json

import pytest
from bench.scorer import fields
from bench.scorer.fields import (
    Searches,
    against_baseline,
    build_side,
    docs,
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


def _build(tmp_path, rows, name):
    corpus = tmp_path / f"{name}.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in rows))
    db = tmp_path / f"{name}.sqlite"
    build(str(corpus), str(db))
    return str(db)


@pytest.fixture
def index(tmp_path):
    db = _build(tmp_path, DOCS, "keyword?#1")  # "?" and "#" in a file name stay literal
    side = tmp_path / "side?#.sqlite"
    assert build_side(db, str(side)) == 3
    return db, str(side)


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


def test_path_words_drop_separators_and_the_extension():
    assert (
        path_words("slack/eng-ml/1919-retention_policy.tracker.json")
        == "slack eng ml 1919 retention policy tracker"
    )


def test_the_baseline_is_the_agents_search_and_only_the_path_finds_a_topic_it_alone_holds(index):
    s = Searches(*index)
    s.check_side()
    assert s.baseline("retention policy tracker", 10) == [("d2", "confluence/ops/runbook.json")]
    assert s.weighted("retention policy tracker", 10, 2.0) == s.baseline("retention policy tracker", 10)
    assert docs(s.title_and_path("retention policy tracker", 10)) == ["d1"]
    assert s.title_only("retention policy tracker", 10) == []  # the control: d1's title is "eng-ml"
    assert docs(s.title_only("ops runbook", 10)) == ["d2"]
    assert s.title_and_path("the of", 10) == []  # stop words only: no query


def test_rrf_ranks_files_and_breaks_ties_by_the_first_list():
    a1, a2, b, c = ("a", "1"), ("a", "2"), ("b", "1"), ("c", "1")
    # both files of "a" keep their own slots, as in the baseline
    assert rrf([a1, a2, b], [c]) == [a1, c, a2, b]
    assert rrf([("x", "1")], [("y", "1")]) == [("x", "1"), ("y", "1")]  # equal scores: first list first


def test_the_title_only_control_ignores_paths_in_matching_and_ranking(tmp_path):
    # the long path comes first: a path-length penalty would put "short" first, rowid order "long"
    rows = [
        dict(DOCS[2], doc_id="long", title="refund policy", path="p/" + "-".join(["x"] * 40) + ".json"),
        dict(DOCS[2], doc_id="short", title="refund policy", path="p/a.json"),
    ]
    db = _build(tmp_path, rows, "titles")
    side = str(tmp_path / "titles-side.sqlite")
    build_side(db, side)
    s = Searches(db, side)
    # equal titles score equally, so the rowid order decides, whatever the paths' lengths
    assert docs(s.title_only("refund policy", 10)) == ["long", "short"]
    assert docs(s.title_and_path("refund policy", 10)) == ["short", "long"]  # the penalty, where paths count
    assert docs(s.title_only("x", 10)) == []


def test_recall_counts_every_and_any_by_type_with_intervals():
    qs = [
        {"question_type": "basic", "expected_doc_ids": ["a", "b"]},
        {"question_type": "semantic", "expected_doc_ids": ["c"]},
    ]
    out = recall(qs, [["a", "x", "b"], ["z"]])
    assert out["all"]["10"]["every"] == 1
    assert out["all"]["10"]["any"] == 1
    assert 0 < out["all"]["10"]["interval_95"][0] < 0.5 < out["all"]["10"]["interval_95"][1]
    assert out["by_type"]["semantic"]["10"]["every"] == 0


def test_a_second_file_of_a_shown_document_uses_a_slot_so_the_eleventh_hit_isnt_shown():
    qs = [{"expected_doc_ids": ["g"]}]
    hits = [["a", "a"] + [f"b{i}" for i in range(8)] + ["g"]]  # 11 files, 10 distinct documents
    assert recall(qs, hits)["all"]["10"]["every"] == 0


def test_against_baseline_counts_gains_and_losses_per_question():
    qs = [{"expected_doc_ids": ["a"]}, {"expected_doc_ids": ["b"]}, {"expected_doc_ids": ["c"]}]
    out = against_baseline(qs, [["a"], ["x"], ["c"]], [["x"], ["b"], ["c"]])["10"]
    assert (out["every"], out["gained"], out["lost"]) == (2, 1, 1)
    assert 0 < out["interval_95"][0] < 2 / 3 < out["interval_95"][1] < 1


def test_plus_extra_adds_only_new_documents_and_gives_the_control_the_same_files():
    qs = [{"expected_doc_ids": ["g"]}, {"expected_doc_ids": ["h"]}, {"expected_doc_ids": ["k"]}]
    base = [
        [f"b{i}" for i in range(12)],
        [f"c{i}" for i in range(11)] + ["h"],
        [f"d{i}" for i in range(10)] + ["k"],
    ]
    extra = [["b0", "b1", "g"], ["z", "y"], ["d0"]]
    out = plus_extra(qs, base, extra)["top_10_plus_2"]
    # "g" is the extra search's third hit but its first new one, so 2 extras reach it
    assert out["every"] == 1
    assert out["gained"] == 1
    assert out["mean_files"] == 11.0  # 10 + g; 10 + z + y; 10 + nothing new
    control = out["control_same_files_from_baseline"]
    # question 2: two files added, so the control gets 12 and reaches "h"; question 3: none
    # added, so the control gets only 10 and doesn't reach "k" at the 11th
    assert control["every"] == 1
    assert control["gained"] == 1


def test_gold_loss_puts_each_gold_document_in_one_stage_and_checks_only_shown_files(monkeypatch):
    monkeypatch.setattr(fields, "MAX_DOC_WORDS", 5)
    texts = {
        ("shown", "long"): "filler " * 10 + "refund window thirty days enterprise",
        ("shown", "short"): "refund window thirty days enterprise",
        ("deep", "x"): "",
    }
    qs = [
        {
            "question_type": "basic",
            "expected_doc_ids": ["shown", "deep", "absent", "gone"],
            "answer_facts": ["The refund window is thirty days for enterprise.", "Refund."],
        },
    ]
    hits = [[("shown", "long")] + [("x", "x")] * 11 + [("deep", "x")]]
    out = gold_loss(qs, hits, lambda d: d != "gone", lambda d, p: texts[(d, p)])
    assert {k: out[k] for k in ("not_in_index", "not_in_top_200", "ranked_11_to_200", "shown")} == {
        "not_in_index": 1,
        "not_in_top_200": 1,
        "ranked_11_to_200": 1,
        "shown": 1,
    }
    assert out["shown_but_cut_before_a_fact"] == 1
    assert out["by_type"]["basic"]["shown_but_cut_before_a_fact"] == 1
    # the same document shown through its short file: nothing was cut, though its other file is long
    short = gold_loss(qs, [[("shown", "short")]], lambda d: True, lambda d, p: texts[(d, p)])
    assert short["shown_but_cut_before_a_fact"] == 0


def test_a_fact_with_fewer_than_three_distinctive_words_is_never_checked(monkeypatch):
    monkeypatch.setattr(fields, "MAX_DOC_WORDS", 5)
    qs = [{"question_type": "basic", "expected_doc_ids": ["d"], "answer_facts": ["Refund window."]}]
    out = gold_loss(qs, [[("d", "p")]], lambda d: True, lambda d, p: "filler " * 10 + "refund window")
    assert out["shown_but_cut_before_a_fact"] == 0


def test_main_writes_counts_only_and_reuses_the_side_index(tmp_path, index, monkeypatch):
    monkeypatch.setattr(fields, "EXPECTED_DOCUMENTS", 3)
    db, side = index
    key = _key(
        tmp_path,
        [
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
        ],
    )
    out = tmp_path / "fields.json"
    result = main([key, db, side, str(out)])
    assert result["questions_with_gold"] == 1  # held-out is never read into the counts
    assert result["files_in_side_index"] == "reused"
    assert result["recall"]["baseline"]["all"]["10"]["every"] == 0
    assert result["recall"]["title_only"]["all"]["10"]["every"] == 0
    assert result["recall"]["title_and_path"]["all"]["10"]["every"] == 1
    assert result["recall"]["baseline_fused_with_title_and_path"]["all"]["10"]["every"] == 1
    assert result["agent_context_plus_title_and_path"]["top_10_plus_2"]["gained"] == 1
    assert result["agent_context_plus_title_only"]["top_10_plus_2"]["gained"] == 0  # d1's title is "eng-ml"
    text = out.read_text()
    for leaked in ("qst_1", "d1", "retention"):
        assert leaked not in text


def test_main_refuses_less_than_the_full_corpus_before_building_anything(tmp_path, index):
    db, _ = index
    key = _key(tmp_path, [{"question_id": "qst_1", "question": "x", "expected_doc_ids": ["d1"]}])
    side = tmp_path / "new-side.sqlite"
    with pytest.raises(SystemExit, match="full corpus"):
        main([key, db, str(side), str(tmp_path / "out.json")])
    assert not side.exists()


def test_main_refuses_a_side_index_from_other_content_of_the_same_size(tmp_path, index, monkeypatch):
    monkeypatch.setattr(fields, "EXPECTED_DOCUMENTS", 3)
    db, _ = index
    swapped = [dict(d, path=d["path"].replace("retention", "billing")) for d in DOCS]
    other = _build(tmp_path, swapped, "other")
    stale = tmp_path / "stale.sqlite"
    build_side(other, str(stale))
    key = _key(tmp_path, [{"question_id": "qst_1", "question": "x", "expected_doc_ids": ["d1"]}])
    with pytest.raises(SystemExit, match="side index"):
        main([key, db, str(stale), str(tmp_path / "out.json")])


def test_plus_extra_counts_a_new_document_once_and_flags_a_short_control():
    qs = [{"expected_doc_ids": ["g"]}]
    base = [[f"b{i}" for i in range(10)]]  # the baseline has no hits past its top 10
    extra = [["n", "n", "g"]]  # two files of "n", then "g"
    out = plus_extra(qs, base, extra)["top_10_plus_2"]
    assert out["every"] == 1  # "n" uses one slot, so "g" gets the second
    assert out["mean_files"] == 12.0
    assert out["control_same_files_from_baseline"]["control_short"] == 1
