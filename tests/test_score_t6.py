import pytest
from bench.scorer.score_t6 import score

from kfaas_gaps.stats import fmt, wilson


def _questions(gold):
    qs = [
        {"question_id": f"q{i}", "question_type": "conflicting_info", "expected_doc_ids": g}
        for i, g in enumerate(gold)
    ]
    return qs + [{"question_id": "other", "question_type": "basic", "expected_doc_ids": ["x"]}]


def _splits(n):
    return {f"q{i}": "tuning" if i < 6 else "held_out" for i in range(n)}


def _pair(a, ap, b, bp):
    return {"a": a, "a_path": ap, "b": b, "b_path": bp}


def test_two_gold_files_in_one_group_count():
    gold = [["d1", "d2"]] + [["n"]] * 19
    found, by_split = score(_questions(gold), _splits(20), [_pair("d1", "p/1", "d2", "p/2")])
    assert found["q0"] is True
    assert sum(by_split["all"]) == 1


def test_a_repeated_gold_id_counts_once():
    gold = [["d1", "d1"]] + [["n"]] * 19
    found, _ = score(_questions(gold), _splits(20), [_pair("d1", "p/1", "z", "p/z")])
    assert found["q0"] is False


def test_shared_id_does_not_join_unrelated_groups():
    # "dup" names two different files, each paired with a different document.
    pairs = [_pair("dup", "jira/x", "d1", "p/1"), _pair("dup", "conf/y", "d2", "p/2")]
    gold = [["d1", "d2"]] + [["n"]] * 19
    found, _ = score(_questions(gold), _splits(20), pairs)
    assert found["q0"] is False


def test_incomplete_run_is_refused():
    with pytest.raises(SystemExit, match="expected 20"):
        score(_questions([["a"]] * 19), _splits(19), [])


def test_wilson_interval():
    lo, hi = wilson(0, 20)
    assert lo == 0.0
    assert 0.16 < hi < 0.17
    assert fmt(0, 14) == "0/14 (0%; 95% CI 0% to 22%)"
    with pytest.raises(ValueError, match="between 0 and 2"):
        wilson(3, 2)
