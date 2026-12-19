"""The evaluate workflow is on demand, scorer side only, judges with T0's winner on tuning only,
and keeps the key in the proxy."""

import hashlib
import json
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = (ROOT / ".github" / "workflows" / "evaluate.yml").read_text(encoding="utf-8")


def test_on_demand_only():
    head = TEXT.split("\njobs:\n")[0]
    assert re.search(r"(?m)^on:\n  workflow_dispatch:", head)
    assert not re.search(r"(?m)^  (push|pull_request|schedule):", head)


def test_the_judge_is_the_one_t0_chose():
    t0 = json.loads((ROOT / "bench" / "results" / "t0.json").read_text(encoding="utf-8"))
    assert f"JUDGE_MODEL: {t0['decision']['model']}" in TEXT


def test_the_split_is_an_input():
    assert "SPLIT: ${{ inputs.split }}" in TEXT


def test_the_key_reaches_only_the_proxy():
    assert TEXT.count("secrets.OPENROUTER_API_KEY") == 1
    assert "env -u OPENROUTER_API_KEY" in TEXT
    assert "LLM_API_KEY=held-by-proxy" in TEXT


def test_no_system_side_code_runs_here():
    assert "bench.system" not in TEXT
    assert "kfaas_gaps" not in TEXT


def test_actions_are_pinned_by_commit():
    uses = re.findall(r"uses: (\S+)", TEXT)
    assert uses
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)


def _script(step_name: str) -> str:
    body = TEXT[TEXT.index(f"- name: {step_name}") :]
    return textwrap.dedent(body.split("<<'EOF'\n", 1)[1].split("\n          EOF", 1)[0])


def _run(script: str, env: dict[str, str], cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-c", script],
        env={"MAX_USD": "0.50", **env, "PATH": ""},
        cwd=cwd,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("run_id", "budget", "concurrent", "error"),
    [
        ("49186609528", "2000000", "2", None),
        ("abc", "2000000", "2", "agent_run_id"),
        ("1", "99999", "2", "token_budget"),
        ("1", "8000001", "2", "token_budget"),
        ("1", "2000000", "0", "max_concurrent"),
        ("1", "2000000", "5", "max_concurrent"),
    ],
)
def test_the_inputs_are_checked(run_id, budget, concurrent, error):
    env = {"RUN_ID": run_id, "BUDGET": budget, "MAX_CONCURRENT": concurrent, "SPLIT": "tuning", "CONFIRM": ""}
    result = _run(_script("Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr)


def _provenance(tmp_path, *, recorded=None, complete=True, answered=("q_1", "q_2")):
    (tmp_path / "system").mkdir()
    (tmp_path / "run").mkdir()
    public = tmp_path / "system" / "public_questions.jsonl"
    rows = [
        {"id": "q_1", "question": "?", "split": "tuning"},
        {"id": "q_2", "question": "?", "split": "tuning"},
        {"id": "q_3", "question": "?", "split": "held_out"},
    ]
    public.write_text("".join(json.dumps(r) + "\n" for r in rows))
    digest = recorded or hashlib.sha256(public.read_bytes()).hexdigest()
    (tmp_path / "run" / "run.json").write_text(json.dumps({"questions_sha256": digest}))
    (tmp_path / "run" / "summary.json").write_text(json.dumps({"complete": complete}))
    (tmp_path / "run" / "answers.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in answered))
    return _run(_script("Check the answers came from"), {"SPLIT": "tuning"}, cwd=tmp_path)


def test_answers_for_the_whole_split_from_this_public_file_pass(tmp_path):
    assert _provenance(tmp_path).returncode == 0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"recorded": "0" * 64}, "different public file"),
        ({"complete": False}, "isn't complete"),
        ({"answered": ("q_1",)}, "answered 1 of the 2 tuning questions"),
    ],
)
def test_answers_that_cant_be_scored_are_refused_before_any_judging(tmp_path, kwargs, error):
    result = _provenance(tmp_path, **kwargs)
    assert result.returncode != 0
    assert error in result.stderr


@pytest.mark.parametrize(
    ("report", "error"),
    [
        (
            {
                "requested_models": ["anthropic/claude-haiku-5.5"],
                "reply_models": ["anthropic/claude-haiku-5.5-20261007"],
                "ok": 3,
            },
            None,
        ),
        (
            {"requested_models": ["anthropic/claude-haiku-5.5", "x/y"], "reply_models": [], "ok": 3},
            "not only",
        ),
        (
            {"requested_models": ["anthropic/claude-haiku-5.5"], "reply_models": ["openai/gpt-5.4"], "ok": 3},
            "replies came from",
        ),
    ],
)
def test_calls_must_go_to_t0s_judge(tmp_path, report, error):
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "calls.report.json").write_text(json.dumps(report))
    result = _run(
        _script("Check every call went to the judge"),
        {"JUDGE_MODEL": "anthropic/claude-haiku-5.5"},
        cwd=tmp_path,
    )
    assert (result.returncode == 0) if error is None else (error in result.stderr)


def test_the_source_run_and_the_whole_split_are_checked_before_judging():
    judging = TEXT.index("- name: Judge the answers")
    assert TEXT.index("- name: Check the run is a finished run of the agent workflow") < judging
    assert TEXT.index("- name: Check the answers came from") < judging
    assert ".github/workflows/agent.yml" in TEXT


@pytest.mark.parametrize(
    ("split", "confirm", "ok"),
    [
        ("held_out", "held-out once", True),
        ("held_out", "", False),
        ("tuning", "held-out once", False),
        ("tuning", "yes", False),
    ],
)
def test_a_held_out_judging_is_confirmed(split, confirm, ok):
    budget = "8000000" if split == "held_out" else "2000000"
    env = {"RUN_ID": "1", "BUDGET": budget, "MAX_CONCURRENT": "2", "SPLIT": split, "CONFIRM": confirm}
    result = _run(_script("Check inputs"), env)
    assert (result.returncode == 0) is ok, result.stderr


def test_the_evaluation_records_which_answers_it_judged(tmp_path):
    import hashlib

    (tmp_path / "evaluator" / "answers").mkdir(parents=True)
    (tmp_path / "eval").mkdir()
    (tmp_path / "evaluator" / "answers" / "answers.jsonl").write_bytes(b"x\n")
    result = _run(
        _script("Record which answers were judged"), {"RUN_ID": "7", "SPLIT": "held_out"}, cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr
    source = json.loads((tmp_path / "eval" / "source.json").read_text())
    assert source == {
        "agent_run_id": "7",
        "answers_sha256": hashlib.sha256(b"x\n").hexdigest(),
        "split": "held_out",
    }
    upload = TEXT[TEXT.index("name: evaluation") :]
    assert "eval/source.json" in upload.split("retention-days")[0]
