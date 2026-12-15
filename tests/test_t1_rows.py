import json

import pytest
from bench.scorer.t1_rows import main, rows, summary, where_gold


def _check(stage, docs, answer=False, evidence=(), partial=()):
    return {
        "stage": stage,
        "doc_ids": list(docs),
        "contains_answer": answer,
        "evidence": list(evidence),
        "partial": list(partial),
    }


QUESTIONS = [
    {"question_id": "qst_1", "expected_doc_ids": ["g1"]},
    {"question_id": "qst_2", "expected_doc_ids": ["g2", "g3"]},
    {"question_id": "qst_3", "expected_doc_ids": ["g4"]},
    {"question_id": "qst_4", "expected_doc_ids": ["g5"]},
]
CAUSES = [
    {
        "question_id": "qst_1",
        "id": "q_a",
        "question_type": "basic",
        "cause": "retrieval",
        "gold_not_retrieved": 1,
    },
    {
        "question_id": "qst_2",
        "id": "q_b",
        "question_type": "basic",
        "cause": "retrieval",
        "gold_not_retrieved": 2,
    },
    {
        "question_id": "qst_3",
        "id": "q_c",
        "question_type": "semantic",
        "cause": "retrieval",
        "gold_not_retrieved": 1,
    },
    {"question_id": "qst_4", "id": "q_d", "question_type": "basic", "cause": None, "gold_not_retrieved": 0},
]
DETAILS = [
    # gold found in the deeper search and cited: right
    {
        "id": "q_a",
        "cause": "retrieval",
        "evidence": ["g1"],
        "checks": [_check("retrieved", ["x"]), _check("deeper", ["g1", "y"], True, ["g1"])],
    },
    # one gold shown, never cited: called missing
    {
        "id": "q_b",
        "cause": "missing_knowledge",
        "evidence": [],
        "checks": [_check("retrieved", ["x"]), _check("deeper", ["g2"], partial=[])],
    },
    # answered from other retrieved documents: called model
    {"id": "q_c", "cause": "model", "evidence": ["x"], "checks": [_check("retrieved", ["x"], True, ["x"])]},
]


def test_where_the_gold_documents_got_to():
    assert where_gold({"g"}, [_check("deeper", ["g"], True, ["g"])]) == "all cited"
    assert where_gold({"g"}, [_check("deeper", ["g"], partial=["g"])]) == "all cited"
    assert where_gold({"g", "h"}, [_check("deeper", ["g", "h"], True, ["g"])]) == "some cited"
    assert where_gold({"g", "h"}, [_check("deeper", ["g"], True, ["g"])]) == "some cited"
    assert where_gold({"g", "h"}, [_check("deeper", ["g", "h"])]) == "all shown, none cited"
    assert where_gold({"g", "h"}, [_check("deeper", ["g"])]) == "partly shown, none cited"
    assert where_gold({"g"}, [_check("deeper", ["x"])]) == "never shown"
    assert where_gold(set(), [_check("deeper", ["x"])]) == "no gold"


def test_one_row_per_failed_question():
    table = rows(QUESTIONS, CAUSES, DETAILS)
    assert [r["id"] for r in table] == ["q_a", "q_b", "q_c"]  # q_d didn't fail
    a, b, c = table
    assert (a["agree"], a["gold"], a["answered_at"], a["evidence_gold"]) == (True, "all cited", "deeper", 1)
    assert (b["gold_shown"], b["gold_cited"]) == (1, 0)
    assert a["batches"] == {"retrieved": 1, "deeper": 1, "complete": 0}
    assert (b["agree"], b["gold"], b["answered_at"]) == (False, "partly shown, none cited", None)
    assert (c["detector_cause"], c["gold"], c["evidence_gold"], c["evidence_other"]) == (
        "model",
        "never shown",
        0,
        1,
    )
    s = summary(table)
    assert s["failed"] == 3
    assert s["agree"] == 1
    assert s["by_cause_and_gold"]["retrieval -> missing_knowledge, gold partly shown, none cited"] == 1
    assert s["answered_without_gold_evidence"] == 1
    assert s["problems"] == {}


def test_a_gold_document_cited_as_partial_is_cited_but_not_evidence():
    d = {
        "id": "q_c",
        "cause": "model",
        "evidence": ["x"],
        "checks": [_check("retrieved", ["x", "g4"], True, ["x"], ["g4"])],
    }
    (row,) = rows(QUESTIONS, CAUSES[2:3], [d])
    assert (row["gold"], row["gold_cited"], row["evidence_gold"]) == ("all cited", 1, 0)
    assert summary([row])["answered_without_gold_evidence"] == 1


def test_a_question_with_no_gold_is_labelled_and_not_counted_as_missing_gold():
    qs = [{"question_id": "qst_9", "expected_doc_ids": []}]
    cs = [
        {
            "question_id": "qst_9",
            "id": "q_z",
            "question_type": "info_not_found",
            "cause": "missing_knowledge",
            "gold_not_retrieved": 0,
        }
    ]
    ds = [
        {
            "id": "q_z",
            "cause": "model",
            "evidence": ["x"],
            "checks": [_check("retrieved", ["x"], True, ["x"])],
        }
    ]
    (row,) = rows(qs, cs, ds)
    assert row["gold"] == "no gold"
    assert summary([row])["answered_without_gold_evidence"] == 0


def test_a_question_without_the_gold_field_is_refused():
    with pytest.raises(SystemExit, match="qst_1 has no expected_doc_ids"):
        rows([{"question_id": "qst_1"}], CAUSES[:1], DETAILS[:1])


def test_no_gold_ids_in_the_output(tmp_path):
    for name, data in (("q", QUESTIONS), ("c", CAUSES), ("d", DETAILS)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    out = tmp_path / "out.json"
    main([str(tmp_path / "q.jsonl"), str(tmp_path / "c.jsonl"), str(tmp_path / "d.jsonl"), str(out)])
    text = out.read_text()
    assert json.loads(text)["summary"]["failed"] == 3
    assert json.loads(text)["summary"]["details_not_scored"] == 0
    assert not any(g in text for g in ("g1", "g2", "g3", "g4"))


def test_a_failed_question_without_details_is_refused():
    with pytest.raises(SystemExit, match="no details for failed question q_c"):
        rows(QUESTIONS, CAUSES, DETAILS[:2])


def test_repeated_details_are_refused():
    with pytest.raises(SystemExit, match="two detector details"):
        rows(QUESTIONS, CAUSES, DETAILS + DETAILS[:1])


def test_the_workflow_checks_the_run_id():
    import pathlib
    import subprocess
    import sys
    import textwrap

    text = (pathlib.Path(__file__).resolve().parents[1] / ".github/workflows/t1-rows.yml").read_text()
    body = text[text.index("- name: Check the run is a successful detect run") :]
    script = textwrap.dedent(body.split("<<'EOF'\n", 1)[1].split("\n          EOF", 1)[0])
    env = {"DETECT_RUN": "49222543898 && x", "GH_TOKEN": "fake-token", "REPO": "o/r", "PATH": ""}
    result = subprocess.run([sys.executable, "-I", "-c", script], env=env, capture_output=True, text=True)
    assert "must be a run number" in result.stderr


def test_details_for_questions_the_scorer_left_out_are_counted(tmp_path):
    extra = {"id": "q_x", "cause": "model", "evidence": [], "checks": []}
    for name, data in (("q", QUESTIONS), ("c", CAUSES), ("d", [*DETAILS, extra])):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    out = tmp_path / "out.json"
    main([str(tmp_path / "q.jsonl"), str(tmp_path / "c.jsonl"), str(tmp_path / "d.jsonl"), str(out)])
    assert json.loads(out.read_text())["summary"]["details_not_scored"] == 1


def _many():
    causes = [
        {
            "question_id": f"qst_{i}",
            "id": f"q_{i}",
            "question_type": "basic",
            "cause": "retrieval",
            "gold_not_retrieved": 1,
        }
        for i in range(6)
    ]
    causes.append(
        {
            "question_id": "qst_ok",
            "id": "q_ok",
            "question_type": "basic",
            "cause": None,
            "gold_not_retrieved": 0,
        }
    )
    return causes


def test_review_ids_are_benchmark_ids_sorted_and_unpaired():
    from bench.scorer.t1_rows import benchmark_ids

    ids = benchmark_ids(_many(), ["q_4", "q_0", "q_2", "q_1", "q_3", "q_0"])
    assert ids == ["qst_0", "qst_1", "qst_2", "qst_3", "qst_4"]
    with pytest.raises(SystemExit, match="at least 5"):
        benchmark_ids(_many(), ["q_0", "q_1", "q_2", "q_3"])
    with pytest.raises(SystemExit, match="not a scored question: q_x"):
        benchmark_ids(_many(), ["q_0", "q_1", "q_2", "q_3", "q_x"])
    with pytest.raises(SystemExit, match="not a failed question: q_ok"):
        benchmark_ids(_many(), ["q_0", "q_1", "q_2", "q_3", "q_ok"])


def test_main_prints_the_review_list_only_after_the_breakdown_succeeds(tmp_path, capsys):
    questions = [{"question_id": f"qst_{i}", "expected_doc_ids": ["g"]} for i in range(6)] + [
        {"question_id": "qst_ok", "expected_doc_ids": ["g"]}
    ]
    details = [{"id": f"q_{i}", "cause": "missing_knowledge", "evidence": [], "checks": []} for i in range(6)]
    for name, data in (("q", questions), ("c", _many()), ("d", details)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    args = [str(tmp_path / f"{n}.jsonl") for n in "qcd"] + [str(tmp_path / "out.json")]
    main([*args, "--review", "q_3,q_1,q_0,q_2,q_4"])
    out = capsys.readouterr().out
    listed = out.split("=== BEGIN review question IDs\n", 1)[1].split("\n=== END", 1)[0]
    assert listed == "qst_0\nqst_1\nqst_2\nqst_3\nqst_4"
    # details missing for a failed question: refused, and no list printed
    (tmp_path / "d.jsonl").write_text("".join(json.dumps(r) + "\n" for r in details[:5]))
    with pytest.raises(SystemExit, match="no details"):
        main([*args, "--review", "q_3,q_1,q_0,q_2,q_4"])
    assert "BEGIN review" not in capsys.readouterr().out


def test_problems_are_counted_by_kind():
    details = [
        dict(d, problems=["deeper check cited ids it wasn't shown, or not as a list"]) for d in DETAILS
    ]
    details[0]["problems"].append("rewrite call failed")
    s = summary(rows(QUESTIONS, CAUSES, details))
    assert s["problems"] == {
        "deeper check cited ids it wasn't shown, or not as a list": 3,
        "rewrite call failed": 1,
    }


def test_unknown_or_malformed_problem_notes_never_reach_the_log():
    from bench.scorer.t1_rows import problem_kinds

    assert problem_kinds(None) == []
    assert problem_kinds(["rewrite call failed", "secret text from a reply", 7]) == [
        "rewrite call failed",
        "other",
        "other",
    ]
    with pytest.raises(SystemExit, match="isn't a list"):
        problem_kinds("rewrite call failed")
