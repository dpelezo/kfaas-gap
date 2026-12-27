"""The detect-mcp workflow (T1 through the MCP server): sides apart, on demand, paid runs gated."""

import json
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest
from tests.test_boundary import FORBIDDEN

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = (ROOT / ".github" / "workflows" / "detect-mcp.yml").read_text(encoding="utf-8")


def jobs() -> dict[str, str]:
    body = TEXT.split("\njobs:\n", 1)[1]
    parts = re.split(r"(?m)^  ([a-z][a-z0-9_-]*):\n", body)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_the_jobs_are_the_expected_three():
    assert list(jobs()) == ["failures", "detect", "score"]


def test_the_session_job_never_gets_the_key_or_the_answer_key():
    detect = jobs()["detect"]
    assert "SPLIT_KEY" not in detect
    assert not [line for line in detect.splitlines() if FORBIDDEN.search(line)]
    assert "evaluation" not in detect  # verdicts reach it only as failed IDs
    assert detect.index("rm -rf bench-src") < detect.index("bench.system.mcp_detect")


def test_a_dry_run_gets_no_model_key_and_isnt_scored():
    detect = jobs()["detect"]
    assert (
        "OPENROUTER_API_KEY: ${{ inputs.dry_run == 'false' && secrets.OPENROUTER_API_KEY || '' }}" in detect
    )
    assert "if: inputs.dry_run == 'false'" in jobs()["score"]


def test_on_demand_only_and_pinned():
    head = TEXT.split("\njobs:\n")[0]
    assert re.search(r"(?m)^on:\n  workflow_dispatch:", head)
    assert not re.search(r"(?m)^  (push|pull_request|schedule):", head)
    uses = re.findall(r"uses: (\S+)", TEXT)
    assert uses
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)


def test_the_inputs_are_the_ones_bench_plan_freezes():
    assert "'49440961511' || '49186609528'" in TEXT  # agent runs: held_out, tuning
    assert "'49462965836' || '49189602789'" in TEXT  # evaluate runs
    assert "MODEL: anthropic/claude-haiku-5.5" in TEXT


def test_the_session_code_is_checked_against_the_tag_before_anything_else():
    failures = jobs()["failures"]
    assert "python3 -I tools/frozen_files.py --against v0.1.0" in failures
    assert failures.index("frozen_files.py") < failures.index("Write the failed questions")


def _script(step_name: str) -> str:
    body = TEXT[TEXT.index(f"- name: {step_name}") :]
    return textwrap.dedent(body.split("<<'EOF'\n", 1)[1].split("\n          EOF", 1)[0])


def _run(script, env, cwd=None):
    return subprocess.run(
        [sys.executable, "-c", script],
        env={**env, "PATH": "", "PYTHONPATH": str(ROOT)},
        cwd=cwd,
        capture_output=True,
        text=True,
    )


INPUTS = {
    "SPLIT": "tuning",
    "DRY_RUN": "true",
    "CONFIRM": "",
    "TUNING_RUN": "",
    "MAX_CALLS": "100",
    "BUDGET": "12000000",
    "MAX_USD": "1.50",
    "REF": "refs/heads/feat",
}


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({}, None),
        ({"DRY_RUN": "false"}, "no paid run until bench/plan.md"),
        (
            {"DRY_RUN": "false", "SPLIT": "held_out", "CONFIRM": "held-out once", "TUNING_RUN": "5"},
            "no paid run",
        ),
        ({"SPLIT": "held_out", "CONFIRM": "held-out once", "TUNING_RUN": "5"}, "a dry run is on tuning"),
        ({"CONFIRM": "held-out once"}, "confirm"),
        ({"TUNING_RUN": "5"}, "tuning_run_id"),
        ({"MAX_CALLS": "0"}, "max_calls"),
        ({"MAX_CALLS": "101"}, "max_calls"),
    ],
)
def test_the_inputs_are_checked(changes, error):
    result = _run(_script("Check inputs"), {**INPUTS, **changes})
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert error in result.stderr


def _gate(tmp_path, summary_changes=None, t1_changes=None):
    (tmp_path / "tuning-detector").mkdir()
    (tmp_path / "tuning-t1").mkdir()
    env_block = TEXT.split("\nenv:\n", 1)[1].split("\njobs:\n", 1)[0]
    found = re.search(r"EXTRA_BODY: '(.+)'", env_block)
    assert found
    extra = found.group(1)
    summary = {
        "dry_run": False,
        "settings": {"model": "anthropic/claude-haiku-5.5", "max_calls": 12, "extra_body": json.loads(extra)},
    }
    summary.update(summary_changes or {})
    t1 = {"split": "tuning", "failed": 67, "agreement": 47, **(t1_changes or {})}
    (tmp_path / "tuning-detector" / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "tuning-t1" / "causes.summary.json").write_text(json.dumps({"t1": t1}))
    env = {"MODEL": "anthropic/claude-haiku-5.5", "EXTRA_BODY": extra, "MAX_CALLS": "12"}
    return _run(_script("Check the tuning run reached 47 of 67"), env, cwd=tmp_path)


def test_held_out_runs_only_after_a_paid_tuning_run_at_the_gate(tmp_path):
    assert _gate(tmp_path).returncode == 0


@pytest.mark.parametrize(
    ("summary", "t1", "error"),
    [
        ({"dry_run": True}, None, "dry run"),
        (None, {"agreement": 46}, "under the gate"),
        (None, {"failed": 68}, "tuning's 67"),
        ({"settings": {"model": "other/model", "max_calls": 12, "extra_body": {}}}, None, "another model"),
    ],
)
def test_held_out_is_refused_otherwise(tmp_path, summary, t1, error):
    result = _gate(tmp_path, summary, t1)
    assert result.returncode != 0
    assert error in result.stderr


def test_runs_are_named_by_split_and_mode_and_held_out_runs_once():
    assert "run-name: detect-mcp ${{ inputs.split }} dry_run=${{ inputs.dry_run }}" in TEXT
    gate = _script("Check the tuning run, and that held_out hasn't run")
    assert '"detect-mcp held_out dry_run=false"' in gate
    assert "it runs once" in gate
    assert '"detect-mcp tuning dry_run=false"' in gate
    assert '--corpus-sha256 "$CORPUS_SHA256"' in jobs()["detect"]
    assert "--detector detector-mcp/labels.jsonl --mcp" in jobs()["score"]  # provenance always checked


def test_the_harness_and_scorer_seal_the_workflows_corpus():
    from bench.scorer import causes
    from bench.system import mcp_detect

    assert f"CORPUS_SHA256: {mcp_detect.SEALED_CORPUS_SHA256}" in TEXT
    assert mcp_detect.SEALED_CORPUS_SHA256 == causes.SEALED_CORPUS_SHA256


def test_prompt_caching_is_on_for_paid_runs():
    env_block = TEXT.split("\nenv:\n", 1)[1].split("\njobs:\n", 1)[0]
    found = re.search(r"EXTRA_BODY: '(.+)'", env_block)
    assert found
    assert json.loads(found.group(1))["cache_control"] == {"type": "ephemeral"}
