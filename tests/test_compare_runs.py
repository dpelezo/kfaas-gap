import json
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


def _run(tmp_path, name, rows, agent_run="1", split="tuning", judge=JUDGE, source=None):
    base = tmp_path / name
    (base / "eval").mkdir(parents=True)
    (base / "causes").mkdir()
    source = {"agent_run_id": agent_run, "split": split} if source is None else source
    (base / "eval" / "source.json").write_text(json.dumps(source))
    call = {
        "call_id": "c1",
        "requested_model": judge,
        "status": 200,
        "model": judge,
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
    with pytest.raises(SystemExit, match="agent run number"):
        _compare(tmp_path / "4", BEFORE, AFTER, source={"split": "tuning"})
    with pytest.raises(SystemExit, match="needs a split"):
        _compare(tmp_path / "5", BEFORE, AFTER, source={"agent_run_id": "2"})


def test_it_refuses_a_directory_that_is_not_an_evaluation(tmp_path):
    with pytest.raises(SystemExit, match="is missing"):
        main([str(tmp_path), _run(tmp_path, "a", AFTER, "2"), str(tmp_path / "o.json")])
