import json

import pytest
from bench.scorer.causes import (
    cause_of,
    ground_truth,
    main,
    read_verdicts,
    retrieved_ids,
    t1_score,
    t2_summary,
)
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
RESULTS = {
    "questions": [
        {"question_id": q, "answer_correct": c, "correctness_reasoning": "r"} for q, c in CORRECT.items()
    ]
}
VERDICTS = dict(CORRECT)


def _rows(**kw):
    args = {
        "questions": QUESTIONS,
        "mapping": MAPPING,
        "traces": TRACES,
        "verdicts": VERDICTS,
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
    partial = {q: c for q, c in VERDICTS.items() if q != "qst_0001"}
    with pytest.raises(SystemExit, match="without an evaluator verdict"):
        _rows(verdicts=partial)


def test_excluded_questions_still_need_a_trace_and_a_verdict():
    # qst_0005 (high_level) and qst_0006 (disputed) aren't scored, but the run must still cover them
    with pytest.raises(SystemExit, match="1 questions without a trace"):
        _rows(traces=[t for t in TRACES if t["input"]["question_id"] != "q_5"])
    with pytest.raises(SystemExit, match="without an evaluator verdict"):
        _rows(verdicts={q: c for q, c in VERDICTS.items() if q != "qst_0006"})


def test_a_split_that_misses_part_of_the_answer_key_is_refused():
    with pytest.raises(SystemExit, match="1 questions missing"):
        _rows(mapping={o: m for o, m in MAPPING.items() if o != "q_7"})


def test_a_trace_without_a_retrieval_span_is_refused():
    with pytest.raises(SystemExit, match="no retrieval span"):
        retrieved_ids({"id": "t-x", "observations": [{"type": "GENERATION", "name": "answer"}]})


def test_verdicts_must_be_single_json_booleans():
    assert read_verdicts(RESULTS) == VERDICTS
    twice = {
        "questions": [
            *RESULTS["questions"],
            {"question_id": "qst_0001", "answer_correct": False, "correctness_reasoning": "r"},
        ]
    }
    with pytest.raises(SystemExit, match="more than one verdict"):
        read_verdicts(twice)
    for bad in (None, "false", 1):
        with pytest.raises(SystemExit, match="not true or false"):
            read_verdicts({"questions": [{"question_id": "qst_0001", "answer_correct": bad}]})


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


def test_t2_with_no_answerable_failures_is_unmeasured():
    all_right = dict.fromkeys(VERDICTS, True)
    summary = t2_summary(_rows(verdicts=all_right))
    assert summary["overall"]["share"] is None
    assert summary["prediction_held"] is None


def test_t1_scores_detector_labels_with_interval_and_confusion():
    labels = [
        {"id": "q_2", "cause": "retrieval"},
        {"id": "q_3", "cause": "retrieval"},
        {"id": "q_4", "cause": "missing_knowledge"},
    ]
    score = t1_score(_rows(), labels, "held_out")
    assert (score["agreement"], score["failed"]) == (2, 3)
    assert score["confusion"] == {
        "missing_knowledge -> missing_knowledge": 1,
        "model -> retrieval": 1,
        "retrieval -> retrieval": 1,
    }
    assert score["pass"] is False  # 67% is under 70%, and 3 cases give a wide interval


def test_t1_gives_no_pass_verdict_off_held_out():
    labels = [
        {"id": f"q_{i}", "cause": c} for i, c in ((2, "retrieval"), (3, "model"), (4, "missing_knowledge"))
    ]
    assert t1_score(_rows(), labels, "held_out")["pass"] is False  # 3 of 3, but the interval is too wide
    assert t1_score(_rows(), labels, "all")["pass"] is None
    assert t1_score(_rows(), labels, "tuning")["pass"] is None


def test_t1_counts_a_none_label_as_a_miss():
    labels = [
        {"id": "q_2", "cause": "none"},
        {"id": "q_3", "cause": "model"},
        {"id": "q_4", "cause": "none"},
    ]
    score = t1_score(_rows(), labels, "tuning")
    assert (score["agreement"], score["failed"]) == (1, 3)
    assert score["confusion"]["retrieval -> none"] == 1


def test_mcp_labels_score_only_for_a_finished_run_on_the_sealed_corpus_and_these_traces(tmp_path):
    import hashlib

    from bench.scorer.causes import SEALED_CORPUS_SHA256, check_finished

    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"id": "q_2", "cause": "none"}) + "\n")
    traces = tmp_path / "traces.jsonl"
    traces.write_text('{"id": "t"}\n')
    good = {
        "complete": True,
        "labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
        "settings": {
            "corpus_sha256": SEALED_CORPUS_SHA256,
            "traces_sha256": hashlib.sha256(traces.read_bytes()).hexdigest(),
        },
    }
    summary = tmp_path / "summary.json"
    with pytest.raises(SystemExit, match="summary.json"):
        check_finished(str(labels), str(traces))
    for change, error in (
        ({"complete": False, "unfinished": 9}, "9 unfinished"),
        ({"labels_sha256": "0" * 64}, "aren't the ones"),
        ({"settings": {**good["settings"], "traces_sha256": "2" * 64}}, "other traces"),
        ({"settings": {**good["settings"], "corpus_sha256": "1" * 64}}, "not the sealed"),
    ):
        summary.write_text(json.dumps({**good, **change}))
        with pytest.raises(SystemExit, match=error):
            check_finished(str(labels), str(traces))
    summary.write_text(json.dumps(good))
    check_finished(str(labels), str(traces))


def test_t1_refuses_unlabelled_or_unknown_labels():
    with pytest.raises(SystemExit, match="unlabelled"):
        t1_score(_rows(), [{"id": "q_2", "cause": "retrieval"}], "held_out")
    with pytest.raises(SystemExit, match="not one of"):
        t1_score(_rows(), [{"id": "q_2", "cause": "gremlins"}], "held_out")
    twice = [{"id": "q_2", "cause": "retrieval"}, {"id": "q_2", "cause": "model"}]
    with pytest.raises(SystemExit, match="two detector labels"):
        t1_score(_rows(), twice, "held_out")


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


def _run(tmp_path, complete=True):
    """An answer key, a finished agent run, its evaluator input (by the converter) and verdicts."""
    key = tmp_path / "key"
    key.mkdir()
    (key / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS))
    (key / "split.json").write_text(json.dumps({"questions": MAPPING}))
    run = tmp_path / "run"
    run.mkdir()
    answers = "".join(json.dumps({"id": o, "answer": "a", "document_ids": []}) + "\n" for o in MAPPING)
    (run / "answers.jsonl").write_text(answers)
    (run / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in TRACES))
    (run / "summary.json").write_text(json.dumps({"complete": complete}))
    eval_input = tmp_path / "eval_input.jsonl"
    convert(str(key / "split.json"), str(run / "answers.jsonl"), str(eval_input))
    results = tmp_path / "results.json"
    results.write_text(json.dumps(RESULTS))
    return [str(key), str(run), str(eval_input), str(results), str(tmp_path / "out")]


def test_main_scores_a_verified_run(tmp_path):
    main(_run(tmp_path))
    summary = json.loads((tmp_path / "out" / "causes.summary.json").read_text())
    # main reads the real disputed list (qst_0413), so qst_0006 is scored here: 5 held-out, minus high_level
    assert summary["scored"] == 5
    assert summary["failed_by_cause"] == {"retrieval": 1, "model": 2, "missing_knowledge": 1}
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_main_refuses_an_incomplete_agent_run(tmp_path):
    with pytest.raises(SystemExit, match="isn't complete"):
        main(_run(tmp_path, complete=False))
    assert not (tmp_path / "out").exists()


def test_main_refuses_verdicts_for_other_answers(tmp_path):
    args = _run(tmp_path)
    with open(tmp_path / "run" / "answers.jsonl", "a") as fh:  # the answers changed after conversion
        fh.write("\n")
    with pytest.raises(SystemExit, match="different answers"):
        main(args)


def test_main_refuses_verdicts_that_dont_match_the_evaluated_questions(tmp_path):
    args = _run(tmp_path)
    extra = {
        "questions": [
            *RESULTS["questions"],
            {"question_id": "qst_0099", "answer_correct": True, "correctness_reasoning": "r"},
        ]
    }
    (tmp_path / "results.json").write_text(json.dumps(extra))
    with pytest.raises(SystemExit, match="1 extra"):
        main(args)


def test_a_refused_label_file_leaves_earlier_outputs_untouched(tmp_path):
    args = _run(tmp_path)
    main(args)
    before = (tmp_path / "out" / "causes.jsonl").read_text()
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"id": "q_2", "cause": "gremlins"}) + "\n")
    with pytest.raises(SystemExit, match="not one of"):
        main([*args, "--detector", str(labels)])
    assert (tmp_path / "out" / "causes.jsonl").read_text() == before


def test_convert_records_the_hashes_it_was_made_from(tmp_path):
    _run(tmp_path)
    source = json.loads((tmp_path / "eval_input.jsonl.source.json").read_text())
    assert set(source) == {"answers_sha256", "eval_input_sha256"}


def test_a_verdict_without_its_reason_is_refused():
    row = {"question_id": "qst_0001", "answer_correct": False, "correctness_reasoning": ""}
    with pytest.raises(SystemExit, match="judge call failed"):
        read_verdicts({"questions": [row]})
    row["correctness_reasoning"] = "matches the official answer"
    assert read_verdicts({"questions": [row]}) == {"qst_0001": False}
    del row["correctness_reasoning"]  # a row without the field is no verdict either
    with pytest.raises(SystemExit, match="judge call failed"):
        read_verdicts({"questions": [row]})


def test_main_checks_mcp_labels_provenance_even_without_none(tmp_path):
    import hashlib

    from bench.scorer.causes import SEALED_CORPUS_SHA256

    args = _run(tmp_path)
    detector = tmp_path / "detector"
    detector.mkdir()
    labels = detector / "labels.jsonl"
    labels.write_text("".join(json.dumps({"id": o, "cause": "retrieval"}) + "\n" for o in MAPPING))
    with pytest.raises(SystemExit, match="summary.json"):  # --mcp: checked with no "none" at all
        main([*args, "--detector", str(labels), "--mcp"])
    traces = (tmp_path / "run" / "traces.jsonl").read_bytes()
    (detector / "summary.json").write_text(
        json.dumps(
            {
                "complete": True,
                "labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
                "settings": {
                    "corpus_sha256": SEALED_CORPUS_SHA256,
                    "traces_sha256": hashlib.sha256(traces).hexdigest(),
                },
            }
        )
    )
    main([*args, "--detector", str(labels), "--mcp"])
    assert "t1" in json.loads((tmp_path / "out" / "causes.summary.json").read_text())
