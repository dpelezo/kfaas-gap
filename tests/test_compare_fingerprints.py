"""tools/compare_fingerprints.py: identical answers between runs, from their logs."""

import json

import pytest
from tools.compare_fingerprints import fingerprints, identical, main


def _log(tmp_path, name, rows, end=True):
    body = ["noise", "=== BEGIN answer fingerprints", *(f"{q} {h}" for q, h in rows)]
    if end:
        body.append("=== END")
    p = tmp_path / name
    p.write_text("\n".join([*body, "after"]) + "\n")
    return str(p)


A = [("q_01", "0" * 16), ("q_02", "1" * 16), ("q_03", "2" * 16)]
B = [("q_01", "0" * 16), ("q_02", "f" * 16)]


def test_counts_identical_answers_on_the_questions_both_runs_answered(tmp_path):
    a, b = fingerprints(_log(tmp_path, "a", A)), fingerprints(_log(tmp_path, "b", B))
    assert identical(a, b) == {"questions": 2, "identical": 1}
    assert identical(a, b, within={"q_02", "q_03"}) == {"questions": 1, "identical": 0}


def test_the_command_line_prints_the_counts(tmp_path, capsys):
    main(
        [
            _log(tmp_path, "a", A),
            _log(tmp_path, "b", A),
            "--within",
            _log(tmp_path, "c", B),
            _log(tmp_path, "d", B),
        ]
    )
    assert json.loads(capsys.readouterr().out) == {"questions": 2, "identical": 2}


def test_a_log_without_a_complete_block_is_refused(tmp_path):
    empty = tmp_path / "empty"
    empty.write_text("nothing\n")
    with pytest.raises(ValueError, match="no answer fingerprints block"):
        fingerprints(str(empty))
    with pytest.raises(ValueError, match="no end marker"):
        fingerprints(_log(tmp_path, "cut", A, end=False))
    with pytest.raises(ValueError, match="printed twice"):
        fingerprints(_log(tmp_path, "dup", [*A, A[0]]))
