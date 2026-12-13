"""The agent workflow keeps the two sides apart, job by job (a text check: no YAML parser)."""

from __future__ import annotations

import pathlib
import re

from tests.test_boundary import FORBIDDEN

WORKFLOW = pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows" / "agent.yml"


def jobs() -> dict[str, str]:
    """Each top-level job's text, keyed by its id."""
    text = WORKFLOW.read_text(encoding="utf-8")
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"(?m)^  ([a-z][a-z0-9_-]*):\n", body)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_the_jobs_are_the_expected_three():
    assert list(jobs()) == ["questions", "agent", "convert"]


def test_the_agent_job_never_gets_the_key_or_the_answer_key():
    agent = jobs()["agent"]
    assert "SPLIT_KEY" not in agent
    assert not [line for line in agent.splitlines() if FORBIDDEN.search(line)]
    assert "rm -rf bench-src" in agent
    # the checkout is deleted before the agent runs
    assert agent.index("rm -rf bench-src") < agent.index("bench.system.baseline_agent")


def test_the_agent_runs_on_tuning_only_with_a_budget():
    agent = jobs()["agent"]
    assert "--split tuning" in agent
    assert "held_out" not in agent
    assert "LLM_TOKEN_BUDGET: ${{ inputs.token_budget }}" in agent


def test_the_key_is_only_in_scorer_jobs_and_never_printed():
    text = WORKFLOW.read_text(encoding="utf-8")
    for name, job in jobs().items():
        if "SPLIT_KEY" in job:
            assert name in {"questions", "convert"}
    assert not re.search(r"echo[^\n]*SPLIT_KEY", text)


def test_on_demand_only():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert re.search(r"(?m)^on:\n  workflow_dispatch:", text)
    assert not re.search(r"(?m)^  (push|pull_request|schedule):", text.split("\njobs:\n")[0])


def test_actions_are_pinned_by_commit():
    uses = re.findall(r"uses: (\S+)", WORKFLOW.read_text(encoding="utf-8"))
    assert uses
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)
