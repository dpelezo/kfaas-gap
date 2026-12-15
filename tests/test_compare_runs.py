import json

import pytest
from bench.scorer.compare_runs import main, mcnemar_exact


def _row(n, correct, cause=None, qtype="basic", missing=0):
    return {
        "question_id": f"qst_{n}",
        "id": f"q_{n:012d}",
        "question_type": qtype,
        "split": "tuning",
        "correct": correct,
        "cause": cause,
        "gold_documents": 2,
        "gold_not_retrieved": missing,
    }


def _run(tmp_path, name, rows, agent_run="1", split="tuning"):
    base = tmp_path / name
    (base / "eval").mkdir(parents=True)
    (base / "causes").mkdir()
    (base / "eval" / "source.json").write_text(json.dumps({"agent_run_id": agent_run, "split": split}))
    (base / "causes" / "causes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(base)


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


def test_mcnemar_exact_matches_the_binomial():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(1, 1) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_exact(10, 3) == pytest.approx(
        2 * sum(__import__("math").comb(13, k) for k in range(4)) / 2**13
    )


def test_it_compares_question_by_question(tmp_path):
    out = tmp_path / "compare.json"
    result = main([_run(tmp_path, "b", BEFORE, "1"), _run(tmp_path, "a", AFTER, "2"), str(out)])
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
    text = out.read_text()
    assert "qst_" not in text  # benchmark question IDs never leave the scorer


@pytest.mark.parametrize(
    ("after", "after_run", "split", "error"),
    [
        (AFTER[:4], "2", "tuning", "different questions"),
        (AFTER, "1", "tuning", "same agent run"),
        (AFTER, "2", "held_out", "different splits"),
        (AFTER + [AFTER[0]], "2", "tuning", "appears twice"),
        ([dict(AFTER[0], correct="yes")] + AFTER[1:], "2", "tuning", "correct is missing or not a bool"),
        (
            [dict(AFTER[1], correct=False, cause="other")] + AFTER[:1] + AFTER[2:],
            "2",
            "tuning",
            "unknown outcome",
        ),
    ],
)
def test_it_refuses_runs_it_cannot_compare(tmp_path, after, after_run, split, error):
    with pytest.raises(SystemExit, match=error):
        main(
            [
                _run(tmp_path, "b", BEFORE, "1"),
                _run(tmp_path, "a", after, after_run, split),
                str(tmp_path / "o.json"),
            ]
        )


def test_it_refuses_a_directory_that_is_not_an_evaluation(tmp_path):
    with pytest.raises(SystemExit, match="is missing"):
        main([str(tmp_path), _run(tmp_path, "a", AFTER, "2"), str(tmp_path / "o.json")])
