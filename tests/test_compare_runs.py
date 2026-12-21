import json
import pathlib
from math import comb

import pytest
from bench.scorer.compare_runs import main, mcnemar_exact

JUDGE = "anthropic/claude-haiku-5.5"


def _row(n, correct, cause=None, qtype="basic", missing=0):
    return {
        "question_id": f"qst_{n}",
        "id": f"q_{n:012x}",
        "question_type": qtype,
        "split": "tuning",
        "correct": correct,
        "cause": cause,
        "gold_documents": 2,
        "gold_not_retrieved": missing,
    }


def _run(tmp_path, name, rows, agent_run="1", split="tuning", judge=JUDGE, source=None, version=None):
    base = tmp_path / name
    (base / "eval").mkdir(parents=True)
    (base / "causes").mkdir()
    source = {"agent_run_id": agent_run, "split": split} if source is None else source
    (base / "eval" / "source.json").write_text(json.dumps(source))
    call = {
        "call_id": "c1",
        "requested_model": judge,
        "status": 200,
        "model": version or judge,
        "input_tokens": 1,
        "output_tokens": 1,
    }
    (base / "eval" / "calls.jsonl").write_text(json.dumps(call) + "\n")
    (base / "causes" / "causes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(base)


def _compare(tmp_path, before, after, after_run="2", **kw):
    out = str(tmp_path / "compare.json")
    return main([_run(tmp_path, "b", before, "1"), _run(tmp_path, "a", after, after_run, **kw), out])


BEFORE = [
    _row(1, True),  # right in both
    _row(2, False, "retrieval", missing=1),  # gained: shown its gold
    _row(3, True, qtype="semantic"),  # lost: a new model failure
    _row(4, False, "retrieval", missing=2),  # wrong in both, now a model failure
    _row(5, False, "model"),  # wrong in both, still model
]
AFTER = [
    _row(1, True),
    _row(2, True, missing=0),
    _row(3, False, "model", qtype="semantic"),
    _row(4, False, "model", missing=0),
    _row(5, False, "model"),
]


def _after_with(index, **changes):
    rows = [dict(r) for r in AFTER]
    rows[index].update(changes)
    return rows


def test_mcnemar_exact_matches_the_binomial():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(1, 1) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_exact(10, 3) == pytest.approx(2 * sum(comb(13, k) for k in range(4)) / 2**13)


def test_it_compares_question_by_question(tmp_path):
    result = _compare(tmp_path, BEFORE, AFTER)
    assert (result["right_in_both"], result["wrong_in_both"], result["gained"], result["lost"]) == (
        1,
        2,
        1,
        1,
    )
    assert result["moves"] == {"correct -> model": 1, "retrieval -> correct": 1, "retrieval -> model": 1}
    assert result["by_type"]["semantic"] == {"questions": 1, "gained": 0, "lost": 1}
    assert (result["shown_more_gold"], result["shown_fewer_gold"]) == (2, 0)
    assert result["ids"] == {
        "gained": ["q_000000000002"],
        "lost": ["q_000000000003"],
        "new_model_failures": ["q_000000000003", "q_000000000004"],
    }
    assert result["before_correct"].startswith("2/5 (40%")
    assert result["judge"] == [JUDGE]
    assert "qst_" not in (tmp_path / "compare.json").read_text()  # benchmark IDs never leave the scorer


def test_a_small_p_value_is_written_as_itself_not_zero(tmp_path):
    before = [_row(n, False, "retrieval") for n in range(1, 17)]
    after = [_row(n, True) for n in range(1, 17)]
    result = _compare(tmp_path, before, after)
    assert result["mcnemar_exact_p"] > 0
    assert result["mcnemar_exact_p"] == pytest.approx(2 / 2**16, rel=1e-2)


@pytest.mark.parametrize(
    ("after", "error"),
    [
        (AFTER[:4], "different questions"),
        (AFTER + [AFTER[0]], "appears twice"),
        (_after_with(1, id=AFTER[0]["id"]), "appears twice"),
        (_after_with(0, correct="yes"), "correct is missing or not a bool"),
        (_after_with(1, correct=False, cause="correct"), "disagree"),
        (_after_with(1, correct=True, cause="model"), "disagree"),
        (_after_with(1, gold_not_retrieved=None), "gold_not_retrieved"),
        (_after_with(1, gold_not_retrieved=True), "gold_not_retrieved"),
        (_after_with(1, id="qst_2"), "not an opaque ID"),
        (_after_with(1, split="held_out"), "split isn't the source's"),
        (_after_with(1, id="q_00000000abcd"), "its id differs"),
        (_after_with(1, question_type="semantic"), "question_type differs"),
        (_after_with(1, gold_documents=3), "gold_documents differs"),
    ],
)
def test_it_refuses_rows_it_cannot_compare(tmp_path, after, error):
    with pytest.raises(SystemExit, match=error):
        _compare(tmp_path, BEFORE, after)


def test_it_refuses_runs_it_cannot_compare(tmp_path):
    with pytest.raises(SystemExit, match="same agent run"):
        _compare(tmp_path / "1", BEFORE, AFTER, after_run="1")
    with pytest.raises(SystemExit, match="different splits"):
        _compare(tmp_path / "2", BEFORE, [dict(r, split="held_out") for r in AFTER], split="held_out")
    with pytest.raises(SystemExit, match="different judges"):
        _compare(tmp_path / "3", BEFORE, AFTER, judge="openai/gpt-5.4")
    with pytest.raises(SystemExit, match="different versions of the judge"):
        _compare(tmp_path / "6", BEFORE, AFTER, version=JUDGE + "-20261101")
    with pytest.raises(SystemExit, match="agent run number"):
        _compare(tmp_path / "4", BEFORE, AFTER, source={"split": "tuning"})
    with pytest.raises(SystemExit, match="needs a split"):
        _compare(tmp_path / "5", BEFORE, AFTER, source={"agent_run_id": "2"})


def test_it_refuses_a_directory_that_is_not_an_evaluation(tmp_path):
    with pytest.raises(SystemExit, match="is missing"):
        main([str(tmp_path), _run(tmp_path, "a", AFTER, "2"), str(tmp_path / "o.json")])


def _traces(run_dir, cut_ids, ids, extra=None):
    base = pathlib.Path(run_dir) / "agent"
    base.mkdir()
    rows = []
    for i in ids:
        gen = {
            "type": "GENERATION",
            "name": "answer",
            "metadata": {"finish_reason": "length" if i in cut_ids else "stop"},
        }
        rows.append(
            {"input": {"question_id": i}, "observations": [{"type": "SPAN", "name": "retrieve"}, gen]}
        )
    rows += extra or []
    (base / "traces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


IDS = [f"q_{n:012x}" for n in range(1, 6)]


def _with_traces(tmp_path, cut_before=(), cut_after=(), after_ids=IDS, extra=None):
    b, a = _run(tmp_path, "b", BEFORE, "1"), _run(tmp_path, "a", AFTER, "2")
    _traces(b, set(cut_before), IDS)
    _traces(a, set(cut_after), after_ids, extra)
    return main([b, a, str(tmp_path / "compare.json"), "--traces"])


def test_replies_cut_at_the_token_limit_are_counted_where_they_land(tmp_path):
    # question 3 was lost to a new model failure and its reply was cut; question 5 was a model
    # failure in both runs and cut only in the first
    result = _with_traces(tmp_path, cut_before=[IDS[4]], cut_after=[IDS[2]])["token_limit"]
    assert result == {
        "traces_not_compared": {"before": 0, "after": 0},
        "cut_before": "1/5",
        "cut_after": "1/5",
        "cut_after_among_lost": "1/1",
        "cut_after_among_gained": "0/1",
        "cut_after_among_model_failures": "1/3",
        "cut_after_among_new_model_failures": "1/2",
        "cut_before_among_model_failures_before": "1/1",
        "ids_cut_after": [IDS[2]],
    }


def test_without_traces_there_is_no_token_limit_report(tmp_path):
    assert "token_limit" not in _compare(tmp_path, BEFORE, AFTER)


@pytest.mark.parametrize(
    ("kw", "error"),
    [
        ({"after_ids": IDS[:4]}, "the after traces miss 1 compared questions"),
        (
            {
                "extra": [
                    {
                        "input": {"question_id": IDS[0]},
                        "observations": [{"type": "GENERATION", "name": "answer"}],
                    }
                ]
            },
            "a second trace",
        ),
        ({"extra": [{"input": {"question_id": "qst_1"}, "observations": []}]}, "not an opaque ID"),
        (
            {"extra": [{"input": {"question_id": "q_0000000000ff"}, "observations": []}]},
            "one answer generation, found 0",
        ),
    ],
)
def test_traces_that_dont_match_one_to_one_are_refused(tmp_path, kw, error):
    with pytest.raises(SystemExit, match=error):
        _with_traces(tmp_path, **kw)


def test_traces_requested_but_absent_are_refused(tmp_path):
    b, a = _run(tmp_path, "b", BEFORE, "1"), _run(tmp_path, "a", AFTER, "2")
    with pytest.raises(SystemExit, match="agent/traces.jsonl is missing"):
        main([b, a, str(tmp_path / "compare.json"), "--traces"])


def _trace(opaque, metadata):
    return {
        "input": {"question_id": opaque},
        "observations": [{"type": "GENERATION", "name": "answer", "metadata": metadata}],
    }


def test_traces_of_questions_not_scored_are_counted_not_used(tmp_path):
    # an agent run answers excluded questions too; their cut replies don't enter the counts
    extra = [_trace("q_0000000000aa", {"finish_reason": "length"})]
    result = _with_traces(tmp_path, extra=extra)["token_limit"]
    assert result["traces_not_compared"] == {"before": 0, "after": 1}
    assert result["cut_after"] == "0/5"
    assert result["ids_cut_after"] == []


def test_missing_and_extra_traces_together_are_refused_not_crashed(tmp_path):
    extra = [_trace("q_0000000000aa", {"finish_reason": "stop"})]
    with pytest.raises(SystemExit, match="the after traces miss 1 compared questions"):
        _with_traces(tmp_path, after_ids=IDS[:4], extra=extra)


@pytest.mark.parametrize("metadata", [{}, None, {"finish_reason": None}, {"finish_reason": 3}])
def test_an_answer_without_a_finish_reason_is_refused_not_read_as_uncut(tmp_path, metadata):
    b, a = _run(tmp_path, "b", BEFORE, "1"), _run(tmp_path, "a", AFTER, "2")
    _traces(b, set(), IDS)
    _traces(a, set(), IDS[1:], [_trace(IDS[0], metadata)])
    with pytest.raises(SystemExit, match=f"answer generation for {IDS[0]} has no finish_reason"):
        main([b, a, str(tmp_path / "compare.json"), "--traces"])


def test_it_refuses_runs_that_each_mix_judge_versions(tmp_path):
    dirs = [_run(tmp_path, "b", BEFORE, "1"), _run(tmp_path, "a", AFTER, "2")]
    for d in dirs:
        with open(f"{d}/eval/calls.jsonl", "a", encoding="utf-8") as fh:
            call = {"call_id": "c2", "requested_model": JUDGE, "status": 200, "model": JUDGE + "-20261101"}
            fh.write(json.dumps(call | {"input_tokens": 1, "output_tokens": 1}) + "\n")
    with pytest.raises(SystemExit, match="different versions of the judge"):
        main([*dirs, str(tmp_path / "compare.json")])


def test_it_refuses_runs_whose_judge_replies_name_no_model(tmp_path):
    dirs = [_run(tmp_path, "b", BEFORE, "1"), _run(tmp_path, "a", AFTER, "2")]
    for d in dirs:
        call = {"call_id": "c1", "requested_model": JUDGE, "status": 200}
        with open(f"{d}/eval/calls.jsonl", "w", encoding="utf-8") as fh:
            fh.write(json.dumps(call | {"input_tokens": 1, "output_tokens": 1}) + "\n")
    with pytest.raises(SystemExit, match="don't say which version answered"):
        main([*dirs, str(tmp_path / "compare.json")])
