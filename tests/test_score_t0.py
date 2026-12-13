import json

import pytest
from bench.scorer.score_t0 import check_candidate, decide, main

LABELS = {f"qst_{i:04d}": i % 3 != 0 for i in range(1, 51)}


def _candidate(
    root, name, model, verdicts, *, calls=None, reasons=True, cost: float | None = 0.01, reply_model=None
):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "candidate.json").write_text(json.dumps({"name": name, "model": model}))
    rows = [
        {"question_id": q, "answer_correct": v, "correctness_reasoning": "because" if reasons else ""}
        for q, v in verdicts.items()
    ]
    (folder / "results.json").write_text(json.dumps({"questions": rows}))
    call = {
        "status": 200,
        "requested_model": model,
        "model": reply_model or model,
        "input_tokens": 10,
        "output_tokens": 1,
    }
    if cost is not None:
        call["cost"] = cost
    calls = calls or [call]
    (folder / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    return str(folder)


def _flip(n):
    """Verdicts that disagree with the labels on the first n questions."""
    return {q: (not v) if i < n else v for i, (q, v) in enumerate(LABELS.items())}


def test_agreement_with_interval_confusion_and_floor(tmp_path):
    c = check_candidate(_candidate(tmp_path, "a", "x/a", _flip(3)), LABELS)
    assert c["scored"] is True
    assert (c["agreement"], c["n"]) == (47, 50)
    assert c["over_floor"] is True  # 94%, lower bound about 84%
    assert sum(c["confusion"].values()) == 50
    assert len(c["disagreements"]) == 3


def test_45_of_50_misses_the_floor_on_its_lower_bound(tmp_path):
    c = check_candidate(_candidate(tmp_path, "a", "x/a", _flip(5)), LABELS)
    assert c["share"] == 0.9
    assert c["ci95"][0] < 0.8
    assert c["over_floor"] is False


@pytest.mark.parametrize(
    ("kwargs", "problem"),
    [
        (
            {"calls": [{"status": 402, "requested_model": "x/a", "refused": "budget"}]},
            "refused by the budget",
        ),
        ({"calls": [{"status": 500, "requested_model": "x/a"}]}, "1 failed"),
        (
            {"calls": [{"status": 200, "requested_model": "x/other", "input_tokens": 1, "output_tokens": 1}]},
            "not only",
        ),
        ({"reasons": False}, "no verdict"),
    ],
)
def test_an_unverifiable_run_is_not_scored(tmp_path, kwargs, problem):
    c = check_candidate(_candidate(tmp_path, "a", "x/a", dict(LABELS), **kwargs), LABELS)
    assert c["scored"] is False
    assert any(problem in p for p in c["problems"])


def test_missing_questions_are_not_scored(tmp_path):
    some = dict(list(LABELS.items())[:49])
    c = check_candidate(_candidate(tmp_path, "a", "x/a", some), LABELS)
    assert any("1 missing" in p for p in c["problems"])


def test_the_cheapest_of_the_tied_wins(tmp_path):
    best = check_candidate(_candidate(tmp_path, "best", "x/best", _flip(1), cost=1.0), LABELS)
    close = check_candidate(_candidate(tmp_path, "close", "x/close", _flip(2), cost=0.1), LABELS)
    decision = decide([best, close], full_calls=2927)
    assert decision["best_agreement"] == "best"
    assert decision["winner"] == "close"
    assert set(decision["tied_with_best"]) == {"best", "close"}


def test_no_winner_under_the_floor_or_with_an_unscored_candidate(tmp_path):
    low = check_candidate(_candidate(tmp_path, "low", "x/low", _flip(10)), LABELS)
    assert decide([low], 2927)["winner"] is None
    bad = check_candidate(_candidate(tmp_path, "bad", "x/bad", dict(LABELS), reasons=False), LABELS)
    good = check_candidate(_candidate(tmp_path, "good", "x/good", dict(LABELS)), LABELS)
    assert "not every candidate" in decide([good, bad], 2927)["why"]


def test_main_writes_the_result(tmp_path):
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"labels": LABELS}))
    judges = tmp_path / "judges"
    _candidate(judges, "a", "x/a", dict(LABELS))
    questions = tmp_path / "questions.jsonl"
    questions.write_text(
        "".join(json.dumps({"question_id": q, "answer_facts": ["f1", "f2"]}) + "\n" for q in LABELS)
    )
    out = tmp_path / "t0.json"
    main(str(labels), str(judges), str(questions), str(out), "a")
    result = json.loads(out.read_text())
    assert result["full_run_calls"] == 150
    assert result["decision"]["winner"] == "a"
    # a candidate the contest ran but whose job left nothing blocks the decision
    main(str(labels), str(judges), str(questions), str(out), "a,b")
    result = json.loads(out.read_text())
    assert result["decision"]["winner"] is None
    assert result["candidates"][1] == {
        "name": "b",
        "scored": False,
        "problems": ["no results: the judge's job left none"],
    }


def test_a_missing_call_log_is_not_scored(tmp_path):
    folder = _candidate(tmp_path, "a", "x/a", dict(LABELS))
    (tmp_path / "a" / "calls.jsonl").unlink()
    c = check_candidate(folder, LABELS)
    assert c["scored"] is False
    assert "no call log" in c["problems"][0]


def test_replies_from_another_model_are_not_scored(tmp_path):
    c = check_candidate(_candidate(tmp_path, "a", "x/haiku", dict(LABELS), reply_model="x/sonnet"), LABELS)
    assert any("replies came from" in p for p in c["problems"])
    dated = check_candidate(
        _candidate(tmp_path, "b", "x/haiku", dict(LABELS), reply_model="x/haiku-20261007"), LABELS
    )
    assert dated["scored"] is True


def test_an_unknown_cost_among_the_tied_leaves_the_winner_undecided(tmp_path):
    a = check_candidate(_candidate(tmp_path, "a", "x/a", _flip(1), cost=None), LABELS)
    b = check_candidate(_candidate(tmp_path, "b", "x/b", _flip(2), cost=0.1), LABELS)
    decision = decide([a, b], 2927)
    assert decision["winner"] is None
    assert "cost" in decision["why"]


def test_costs_are_compared_before_rounding(tmp_path):
    # both estimates round to the same cent, but b's is lower
    a = check_candidate(_candidate(tmp_path, "a", "x/a", _flip(1), cost=0.00099), LABELS)
    b = check_candidate(_candidate(tmp_path, "b", "x/b", _flip(2), cost=0.00098), LABELS)
    decision = decide([a, b], 293)
    assert a["full_run_cost_usd_estimate"] == b["full_run_cost_usd_estimate"]
    assert decision["winner"] == "b"
