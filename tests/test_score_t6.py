import pytest
from bench.scorer.score_t6 import score
from bench.scorer.stats import fmt, wilson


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
    with pytest.raises(SystemExit, match="expected 20 distinct"):
        score(_questions([["a"]] * 19), _splits(19), [])


def test_wilson_interval():
    lo, hi = wilson(0, 20)
    assert lo == 0.0
    assert 0.16 < hi < 0.17
    assert fmt(0, 14) == "0/14 (0%; 95% CI 0% to 22%)"
    with pytest.raises(ValueError, match="between 0 and 2"):
        wilson(3, 2)


def test_one_ambiguous_id_alone_earns_no_credit():
    # "dup" names two files that are copies of each other; the second gold id is elsewhere.
    pairs = [_pair("dup", "jira/x", "dup", "conf/y"), _pair("d2", "p/2", "z", "p/z")]
    gold = [["dup", "d2"]] + [["n"]] * 19
    found, _ = score(_questions(gold), _splits(20), pairs)
    assert found["q0"] is False


def test_repeated_question_rows_are_refused():
    gold = [["a"]] * 20
    qs = _questions(gold)
    qs[1]["question_id"] = "q0"
    with pytest.raises(SystemExit, match="19 distinct"):
        score(qs, _splits(20), [])


def _key(tmp_path):
    import json

    key = tmp_path / "key"
    key.mkdir()
    qs = _questions([["d1", "d2"]] + [["n"]] * 19)
    (key / "questions.jsonl").write_text("\n".join(json.dumps(q) for q in qs) + "\n")
    mapping = {f"o{i}": {"question_id": f"q{i}", "split": s} for i, s in enumerate(_splits(20).values())}
    (key / "split.json").write_text(json.dumps({"questions": mapping}))
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(_pair("d1", "p/1", "d2", "p/2")) + "\n")
    return key, pairs


def test_scorer_runs_as_a_module_from_a_clean_checkout(tmp_path):
    import json
    import pathlib
    import subprocess
    import sys

    key, pairs = _key(tmp_path)
    import hashlib

    digest = hashlib.sha256(pairs.read_bytes()).hexdigest()
    summary = {**_sealed(tmp_path), "pairs_kept": 1, "pairs_sha256": digest}
    (tmp_path / "pairs.jsonl.summary.json").write_text(json.dumps(summary))
    root = pathlib.Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [sys.executable, "-m", "bench.scorer.score_t6", str(key), str(pairs)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert run.returncode == 0, run.stderr
    assert "all: 1/20" in run.stdout


def test_unfinished_duplicate_run_is_refused(tmp_path):
    from bench.scorer.score_t6 import main

    key, pairs = _key(tmp_path)
    with pytest.raises(SystemExit, match="didn't finish"):
        main(str(key), str(pairs))


def _sealed(tmp_path, documents=511_962, digest="corpus-hash"):
    import json

    corpus = tmp_path / "corpus.jsonl"
    (tmp_path / "corpus.jsonl.manifest.json").write_text(
        json.dumps({"documents": documents, "corpus_sha256": digest, "commit": "c"})
    )
    return {
        "pairs_kept": 3,
        "documents": 511_962,
        "pairs_sha256": "abc",
        "corpus": str(corpus),
        "corpus_sha256": "corpus-hash",
    }


def test_summary_from_another_run_or_a_sample_is_refused(tmp_path):
    from bench.scorer.score_t6 import check_summary

    good = _sealed(tmp_path)
    check_summary(good, "abc", 3, "p")
    with pytest.raises(SystemExit, match="doesn't match its summary"):
        check_summary(good, "other", 3, "p")
    with pytest.raises(SystemExit, match="not the full corpus"):
        check_summary({**good, "documents": 1000}, "abc", 3, "p")


def test_a_same_size_but_different_corpus_is_refused(tmp_path):
    from bench.scorer.score_t6 import check_summary

    summary = _sealed(tmp_path, digest="the-exported-corpus")
    with pytest.raises(SystemExit, match="different corpus"):
        check_summary(summary, "abc", 3, "p")


def test_an_unsealed_corpus_is_refused(tmp_path):
    from bench.scorer.score_t6 import check_summary

    summary = {**_sealed(tmp_path), "corpus": str(tmp_path / "elsewhere.jsonl")}
    with pytest.raises(SystemExit, match="never sealed"):
        check_summary(summary, "abc", 3, "p")


def test_unknown_split_labels_are_refused():
    splits = _splits(20)
    splits["q3"] = "all"
    with pytest.raises(SystemExit, match="split labels"):
        score(_questions([["a"]] * 20), splits, [])


def test_non_string_split_labels_get_the_clear_error():
    splits: dict[str, object] = dict(_splits(20))
    splits["q3"] = ["held_out"]
    with pytest.raises(SystemExit, match="split labels"):
        score(_questions([["a"]] * 20), splits, [])
