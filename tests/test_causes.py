import json

import pytest
from bench.scorer.causes import cause_of, ground_truth, t1_score, t2_summary
from bench.scorer.to_evaluator import convert


def _q(qid, qtype, gold=("d1",)):
    return {"question_id": qid, "question_type": qtype, "expected_doc_ids": list(gold)}


QUESTIONS = [
    _q("qst_0001", "basic", ("d1",)),  # correct
    _q("qst_0002", "basic", ("d1", "d2")),  # failed, d2 not retrieved -> retrieval
    _q("qst_0003", "semantic", ("d1",)),  # failed, d1 retrieved -> model
    _q("qst_0004", "info_not_found", ()),  # failed -> missing_knowledge
    _q("qst_0005", "high_level", ()),  # excluded
    _q("qst_0006", "basic", ("d1",)),  # disputed -> excluded
    _q("qst_0007", "basic", ("d9",)),  # tuning split -> not in held_out
]
MAPPING = {
    f"q_{i}": {"question_id": f"qst_000{i}", "split": "tuning" if i == 7 else "held_out"} for i in range(1, 8)
}
CORRECT = {
    "qst_0001": True,
    "qst_0002": False,
    "qst_0003": False,
    "qst_0004": False,
    "qst_0005": False,
    "qst_0006": False,
    "qst_0007": False,
}


def _trace(opaque, docs=("d1",)):
    return {
        "id": f"t-{opaque}",
        "input": {"question_id": opaque},
        "observations": [
            {"type": "SPAN", "name": "retrieve", "output": {"documents": [{"doc_id": d} for d in docs]}},
            {"type": "GENERATION", "name": "answer"},
        ],
    }


TRACES = [_trace(o) for o in MAPPING]
RESULTS = {"questions": [{"question_id": q, "answer_correct": c} for q, c in CORRECT.items()]}


def _rows(**kw):
    args = {
        "questions": QUESTIONS,
        "mapping": MAPPING,
        "traces": TRACES,
        "results": RESULTS,
        "split": "held_out",
        "disputed": {"qst_0006"},
    }
    args.update(kw)
    return ground_truth(**args)


def test_each_failure_gets_its_cause_in_the_fixed_order():
    rows = {r["question_id"]: r for r in _rows()}
    assert set(rows) == {"qst_0001", "qst_0002", "qst_0003", "qst_0004"}
    assert [rows[q]["cause"] for q in sorted(rows)] == [None, "retrieval", "model", "missing_knowledge"]
    assert rows["qst_0002"]["gold_not_retrieved"] == 1


def test_a_correct_info_not_found_answer_has_no_cause():
    assert cause_of(_q("x", "info_not_found", ()), True, set()) is None


def test_an_answerable_question_without_gold_is_refused():
    with pytest.raises(ValueError, match="no gold"):
        cause_of(_q("x", "basic", ()), False, set())


def test_an_incomplete_run_is_refused():
    with pytest.raises(SystemExit, match="without a trace"):
        _rows(traces=TRACES[1:])
    partial = {"questions": RESULTS["questions"][1:]}
    with pytest.raises(SystemExit, match="without an evaluator verdict"):
        _rows(results=partial)


def test_two_traces_for_one_question_are_refused():
    with pytest.raises(SystemExit, match="two traces"):
        _rows(traces=[*TRACES, _trace("q_1")])


def test_t2_counts_retrieval_among_failed_answerable_questions():
    summary = t2_summary(_rows())
    assert summary["overall"]["retrieval"] == 1
    assert summary["overall"]["failed_answerable"] == 2
    assert summary["overall"]["share"] == 0.5
    assert summary["prediction_held"] is False  # 50% is not "more than half"
    assert "info_not_found" not in summary["by_type"]


def test_t1_scores_detector_labels_with_interval_and_confusion():
    labels = [
        {"id": "q_2", "cause": "retrieval"},
        {"id": "q_3", "cause": "retrieval"},
        {"id": "q_4", "cause": "missing_knowledge"},
    ]
    score = t1_score(_rows(), labels)
    assert (score["agreement"], score["failed"]) == (2, 3)
    assert score["confusion"] == {
        "missing_knowledge -> missing_knowledge": 1,
        "model -> retrieval": 1,
        "retrieval -> retrieval": 1,
    }
    assert score["pass"] is False  # 67% is under 70%, and 3 cases give a wide interval


def test_t1_refuses_unlabelled_or_unknown_labels():
    with pytest.raises(SystemExit, match="unlabelled"):
        t1_score(_rows(), [{"id": "q_2", "cause": "retrieval"}])
    with pytest.raises(SystemExit, match="not one of"):
        t1_score(_rows(), [{"id": "q_2", "cause": "gremlins"}])


def test_convert_maps_opaque_ids_back(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"questions": MAPPING}))
    answers = tmp_path / "answers.jsonl"
    answers.write_text(json.dumps({"id": "q_2", "answer": "a", "document_ids": ["d1"]}) + "\n")
    out = tmp_path / "eval.jsonl"
    assert convert(str(split), str(answers), str(out)) == 1
    assert json.loads(out.read_text()) == {"question_id": "qst_0002", "answer": "a", "document_ids": ["d1"]}


def test_convert_refuses_unknown_or_repeated_ids(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"questions": MAPPING}))
    answers = tmp_path / "answers.jsonl"
    answers.write_text(json.dumps({"id": "q_zz", "answer": "a", "document_ids": []}) + "\n")
    with pytest.raises(SystemExit, match="unknown id"):
        convert(str(split), str(answers), str(tmp_path / "o.jsonl"))
    row = json.dumps({"id": "q_2", "answer": "a", "document_ids": []})
    answers.write_text(row + "\n" + row + "\n")
    with pytest.raises(SystemExit, match="twice"):
        convert(str(split), str(answers), str(tmp_path / "o.jsonl"))
