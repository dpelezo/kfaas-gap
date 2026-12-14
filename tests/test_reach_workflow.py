import pathlib
import subprocess
import sys
import textwrap

import pytest

TEXT = (pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows" / "reach.yml").read_text(
    encoding="utf-8"
)


def _script(step_name):
    body = TEXT[TEXT.index(f"- name: {step_name}") :]
    return textwrap.dedent(body.split("<<'EOF'\n", 1)[1].split("\n          EOF", 1)[0])


@pytest.mark.parametrize(
    ("run_id", "rerankers", "pool", "error"),
    [
        ("49050926700", "Xenova/ms-marco-MiniLM-L-12-v2", "50", None),
        ("49050926700", "", "10", None),
        ("abc", "", "50", "vectors_run_id"),
        ("1", "", "9", "pool"),
        ("1", "", "201", "pool"),
        ("1", "not a model", "50", "not a model name"),
    ],
)
def test_the_inputs_are_checked(run_id, rerankers, pool, error):
    env = {"RUN_ID": run_id, "RERANKERS": rerankers, "POOL": pool, "PATH": ""}
    result = subprocess.run(
        [sys.executable, "-I", "-c", _script("Check inputs")], env=env, capture_output=True, text=True
    )
    assert (result.returncode == 0) if error is None else (error in result.stderr)


def test_no_reranker_runs_unless_one_is_named():
    # GitHub replaces an empty dispatch input with the default, so the default must be empty
    rerankers = TEXT[TEXT.index("      rerankers:") : TEXT.index("      pool:")]
    assert 'default: ""' in rerankers
