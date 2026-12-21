"""The agent workflow keeps the two sides apart, job by job (a text check: no YAML parser)."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest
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


def test_the_agent_runs_on_the_chosen_split_with_a_budget():
    agent = jobs()["agent"]
    assert '--split "$SPLIT"' in agent
    assert "SPLIT: ${{ inputs.split }}" in agent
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


def _script(job: str, step_name: str) -> str:
    """The Python heredoc of a step, as the runner would run it."""
    text = jobs()[job]
    start = text.index(f"- name: {step_name}")
    body = text[start:]
    script = body.split("<<'EOF'\n", 1)[1].split("\n          EOF", 1)[0]
    return textwrap.dedent(script)


def _run(script: str, env: dict[str, str], cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-c", script],
        env={"MAX_USD": "0.50", **env, "PATH": ""},
        cwd=cwd,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("limit", "budget", "error"),
    [
        ("50", "1500000", None),
        ("150", "4500000", None),
        ("0", "1500000", "limit must be"),
        ("151", "5000000", "limit must be"),
        ("ten", "1500000", "limit must be"),
        ("50", "0", "token_budget must be"),
        ("50", "12000001", "token_budget must be"),
        ("150", "1500000", "too small for 150 questions"),
    ],
)
def test_the_dispatch_inputs_are_checked(limit, budget, error):
    env = {
        "LIMIT": limit,
        "BUDGET": budget,
        "SPLIT": "tuning",
        "CONFIRM": "",
        "EXTRA_FIELDS": "0",
        "REFLECT": "false",
    }
    result = _run(_script("questions", "Check inputs"), env)
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert error in result.stderr


def test_answers_from_another_public_file_are_refused(tmp_path):
    (tmp_path / "system").mkdir()
    (tmp_path / "run").mkdir()
    public = tmp_path / "system" / "public_questions.jsonl"
    public.write_text('{"id": "q_1", "question": "?", "split": "tuning"}\n')
    script = _script("convert", "Check the answers came from this public file")
    digest = hashlib.sha256(public.read_bytes()).hexdigest()
    (tmp_path / "run" / "run.json").write_text(json.dumps({"questions_sha256": digest}))
    assert _run(script, {}, cwd=tmp_path).returncode == 0
    (tmp_path / "run" / "run.json").write_text(json.dumps({"questions_sha256": "0" * 64}))
    result = _run(script, {}, cwd=tmp_path)
    assert result.returncode != 0
    assert "different public file" in result.stderr


def test_the_public_file_check_comes_before_conversion():
    convert = jobs()["convert"]
    assert convert.index("cmp system/public_questions.jsonl") < convert.index("bench.scorer.to_evaluator")
    assert convert.index("questions_sha256") < convert.index("bench.scorer.to_evaluator")


def test_model_text_is_printed_with_workflow_commands_paused():
    convert = jobs()["convert"]
    stop, cat, resume = (
        convert.index('echo "::stop-commands::$stop_token"'),
        convert.index("cat eval/answers.jsonl"),
        convert.index('echo "::$stop_token::"'),
    )
    assert stop < cat < resume


def test_the_agent_gets_the_extra_body_variable():
    assert "LLM_EXTRA_BODY: ${{ vars.LLM_EXTRA_BODY }}" in jobs()["agent"]


def test_every_printed_file_ends_its_line_before_the_end_marker():
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    ends = [i for i, line in enumerate(lines) if line.strip() == 'echo "=== END"']
    assert ends
    for i in ends:
        assert lines[i - 1].strip().startswith("echo  #"), lines[i - 2 : i + 1]


@pytest.mark.parametrize(
    ("split", "confirm", "limit", "budget", "error"),
    [
        ("held_out", "held-out once", "350", "12000000", None),
        ("held_out", "", "350", "12000000", "needs confirm"),
        ("held_out", "held out once", "350", "12000000", "needs confirm"),
        ("tuning", "held-out once", "50", "1500000", "needs confirm"),
        ("held_out", "held-out once", "150", "12000000", "all 350"),
        ("held_out", "held-out once", "350", "11000000", "budget bench/plan.md fixes"),
        ("tuning", "yes", "50", "1500000", "needs confirm"),
        ("all", "", "50", "1500000", "split must be"),
    ],
)
def test_a_held_out_run_is_confirmed_and_complete(split, confirm, limit, budget, error):
    env = {
        "LIMIT": limit,
        "BUDGET": budget,
        "SPLIT": split,
        "CONFIRM": confirm,
        "EXTRA_FIELDS": "0",
        "REFLECT": "false",
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


@pytest.mark.parametrize(
    ("split", "confirm", "limit", "budget", "extra", "error"),
    [
        ("tuning", "", "150", "8250000", "5", None),
        ("tuning", "", "150", "8249999", "5", "too small for 150 questions with 5 extra files"),
        ("tuning", "", "50", "4000000", "10", None),
        ("tuning", "", "150", "4500000", "11", "extra_fields must be"),
        ("tuning", "", "150", "4500000", "-1", "extra_fields must be"),
        ("tuning", "", "150", "4500000", "five", "extra_fields must be"),
        ("tuning", "", "150", "4500000", "00", "written plainly"),
        ("tuning", "", "150", "4500000", " 5", "written plainly"),
        ("held_out", "held-out once", "350", "12000000", "0", None),
        ("held_out", "held-out once", "350", "12000000", "5", "extra_fields 0"),
    ],
)
def test_extra_fields_is_checked_and_never_on_for_held_out(split, confirm, limit, budget, extra, error):
    env = {
        "LIMIT": limit,
        "BUDGET": budget,
        "SPLIT": split,
        "CONFIRM": confirm,
        "EXTRA_FIELDS": extra,
        "REFLECT": "false",
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_extra_fields_is_off_by_default_and_builds_its_index_only_when_on():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert re.search(r'extra_fields:\n\s+description: "[^"]*"\n\s+default: "0"', text)
    agent = jobs()["agent"]
    assert "if: inputs.extra_fields != '0'" in agent
    assert "build_field_index" in agent
    run_step = agent[agent.index("- name: Run the agent on the split's questions") :]
    assert 'if [ "$EXTRA_FIELDS" != "0" ]' in run_step
    assert '--extra-fields "$EXTRA_FIELDS" --field-index data/fields.sqlite' in run_step


@pytest.mark.parametrize(
    ("split", "confirm", "limit", "budget", "extra", "reflect", "error"),
    [
        ("tuning", "", "150", "12000000", "0", "true", None),
        ("tuning", "", "150", "10500000", "0", "true", None),
        ("tuning", "", "150", "10499999", "0", "true", "too small for 150 questions with reflect"),
        ("tuning", "", "150", "12000000", "5", "true", "separate conditions"),
        ("tuning", "", "150", "12000000", "0", "True", "written plainly"),
        ("tuning", "", "150", "12000000", "0", "yes", "written plainly"),
        ("tuning", "", "150", "12000000", "0", "", "written plainly"),
        ("held_out", "held-out once", "350", "12000000", "0", "true", "reflect false"),
        ("held_out", "held-out once", "350", "12000000", "0", "false", None),
    ],
)
def test_reflect_is_checked_and_never_on_for_held_out(split, confirm, limit, budget, extra, reflect, error):
    env = {
        "LIMIT": limit,
        "BUDGET": budget,
        "SPLIT": split,
        "CONFIRM": confirm,
        "EXTRA_FIELDS": extra,
        "REFLECT": reflect,
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_reflect_is_off_by_default_and_reaches_the_agent_only_when_true():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert re.search(r'reflect:\n\s+description: "[^"]*"\n\s+default: "false"', text)
    agent = jobs()["agent"]
    assert "REFLECT: ${{ inputs.reflect }}" in agent
    run_step = agent[agent.index("- name: Run the agent on the split's questions") :]
    assert 'if [ "$REFLECT" = "true" ]; then extra+=(--reflect); fi' in run_step
    assert '"${extra[@]}"' in run_step


# ---- Knowledge Units (fix condition 1, kfaas #10) ----


@pytest.mark.parametrize(
    ("split", "confirm", "limit", "budget", "extra", "reflect", "units", "error"),
    [
        ("tuning", "", "150", "4950000", "0", "false", "123", None),
        ("tuning", "", "150", "4949999", "0", "false", "123", "too small for 150 questions with units"),
        ("tuning", "", "150", "4950000", "0", "false", "", None),
        ("tuning", "", "150", "4950000", "0", "false", "12a", "must be a run number"),
        ("tuning", "", "150", "12000000", "2", "false", "123", "separate conditions"),
        ("tuning", "", "150", "12000000", "0", "true", "123", "separate conditions"),
        ("held_out", "held-out once", "350", "12000000", "0", "false", "123", "tuning only"),
    ],
)
def test_units_are_checked_tuning_only_and_a_condition_of_their_own(
    split, confirm, limit, budget, extra, reflect, units, error
):
    env = {
        "LIMIT": limit,
        "BUDGET": budget,
        "SPLIT": split,
        "CONFIRM": confirm,
        "EXTRA_FIELDS": extra,
        "REFLECT": reflect,
        "UNITS_RUN": units,
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_units_reach_the_agent_only_from_a_fix_units_run_and_never_in_the_clear():
    agent = jobs()["agent"]
    assert "UNITS_RUN: ${{ inputs.units_run_id }}" in agent
    assert 'run.get("path") != ".github/workflows/fix-units.yml"' in agent
    run_step = agent[agent.index("- name: Run the agent on the split's questions") :]
    assert 'if [ -n "$UNITS_RUN" ]; then extra+=(--units units/serve.jsonl); fi' in run_step
    # the prompts are withheld from the public traces, and the detail is encrypted before upload
    withhold = agent[agent.index("- name: Withhold the prompts and encrypt the detail") :]
    assert withhold.index("bench.system.redact_traces") < withhold.index("openssl enc -aes-256-cbc")
    assert "rm -rf detail units fix" in withhold
    assert withhold.index("rm -rf detail units fix") < withhold.index("name: agent-run")
    # the secret is only in the steps that use it
    assert agent.count("RESULTS_PASSPHRASE: ${{ secrets.RESULTS_PASSPHRASE }}") == 2
    # redaction runs with the project importable, and fails closed
    assert "uv run python -m bench.system.redact_traces" in withhold
    assert "python3 -I -m bench.system.redact_traces" not in agent
    assert "trap 'withhold' ERR" in withhold
    guard = agent[agent.index("- name: Keep unredacted traces out of the public artifact") :]
    assert "test -f run/REDACTED || { rm -f run/traces.jsonl run/errors.jsonl" in guard
    assert guard.index("rm -f run/traces.jsonl") < guard.index("name: agent-run")


def test_a_failed_redaction_leaves_no_trace_file_for_the_public_upload(tmp_path):
    agent = jobs()["agent"]
    step = agent[agent.index("- name: Withhold the prompts and encrypt the detail") :]
    script = textwrap.dedent(step.split("run: |\n", 1)[1].split("\n      - ", 1)[0])
    script = script.split("touch run/REDACTED", 1)[0] + "touch run/REDACTED\n"
    guard = agent[agent.index("- name: Keep unredacted traces out of the public artifact") :]
    guard_script = textwrap.dedent(guard.split("run: |\n", 1)[1].split("\n      - ", 1)[0])
    run = tmp_path / "run"
    run.mkdir()
    (run / "traces.jsonl").write_text('{"secret": "unit text"}\n')
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "uv").write_text("#!/bin/sh\nexit 1\n")  # the redactor fails
    (fake / "uv").chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin"}
    first = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert first.returncode != 0
    assert not (run / "traces.jsonl").exists()
    subprocess.run(["bash", "-c", guard_script], cwd=tmp_path, env=env, check=True, capture_output=True)
    assert not (run / "traces.jsonl").exists()


def test_the_guard_withholds_traces_when_the_redaction_step_never_ran(tmp_path):
    agent = jobs()["agent"]
    guard = agent[agent.index("- name: Keep unredacted traces out of the public artifact") :]
    guard_script = textwrap.dedent(guard.split("run: |\n", 1)[1].split("\n      - ", 1)[0])
    run = tmp_path / "run"
    run.mkdir()
    (run / "traces.jsonl").write_text('{"secret": "unit text"}\n')
    subprocess.run(["bash", "-c", guard_script], cwd=tmp_path, check=True, capture_output=True)
    assert not (run / "traces.jsonl").exists()


@pytest.mark.parametrize(
    ("units", "floor", "error"),
    [
        ("123", "-28", None),
        ("123", "-28.5", None),
        ("123", "", None),
        ("", "-28", "needs units_run_id"),
        ("123", "28", "negative number"),
        ("123", "-0", "negative number"),
        ("123", "-28; rm", "negative number"),
        ("123", "-1e3", "negative number"),
    ],
)
def test_the_units_score_floor_is_checked(units, floor, error):
    env = {
        "LIMIT": "150",
        "BUDGET": "4950000",
        "SPLIT": "tuning",
        "CONFIRM": "",
        "EXTRA_FIELDS": "0",
        "REFLECT": "false",
        "UNITS_RUN": units,
        "UNITS_MAX_BM25": floor,
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_the_units_score_floor_reaches_the_agent_only_when_set():
    agent = WORKFLOW.read_text(encoding="utf-8")
    assert agent.count("UNITS_MAX_BM25: ${{ inputs.units_max_bm25 }}") == 2
    run_step = agent[agent.index("- name: Run the agent on the split's questions") :]
    assert 'if [ -n "$UNITS_MAX_BM25" ]; then extra+=(--units-max-bm25 "$UNITS_MAX_BM25"); fi' in run_step


# ---- pinning one provider ----


@pytest.mark.parametrize(
    ("provider", "error"),
    [
        ("", None),
        ("relace", None),
        ("inference-net", None),
        ("google-vertex/us-east5", None),
        ("relace/", "provider slug"),
        ("a/b/c", "provider slug"),
        ("Relace", "provider slug"),
        ("relace; rm", "provider slug"),
        ("-relace", "provider slug"),
    ],
)
def test_the_provider_is_checked(provider, error):
    env = {
        "LIMIT": "150",
        "BUDGET": "4950000",
        "SPLIT": "tuning",
        "CONFIRM": "",
        "EXTRA_FIELDS": "0",
        "REFLECT": "false",
        "UNITS_RUN": "",
        "PROVIDER": provider,
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


@pytest.mark.parametrize(
    ("variable", "provider", "expected"),
    [
        (
            '{"reasoning": {"enabled": false}, "provider": {"sort": "price"}}',
            "relace",
            {
                "reasoning": {"enabled": False},
                "provider": {"order": ["relace"], "only": ["relace"], "allow_fallbacks": False},
            },
        ),
        (
            '{"reasoning": {"enabled": false}, "provider": {"sort": "price"}}',
            "",
            {"reasoning": {"enabled": False}, "provider": {"sort": "price"}},
        ),
        ("", "relace", {"provider": {"order": ["relace"], "only": ["relace"], "allow_fallbacks": False}}),
        ("", "", {}),
    ],
)
def test_pinning_replaces_only_the_routing(variable, provider, expected):
    result = _run(_script("agent", "Pin the provider"), {"LLM_EXTRA_BODY": variable, "PROVIDER": provider})
    assert result.returncode == 0, result.stderr
    name, value = result.stdout.strip().split("=", 1)
    assert name == "extra_body"
    assert json.loads(value) == expected
    assert "\n" not in result.stdout.strip()  # one GITHUB_OUTPUT line


def test_the_agent_gets_the_pinned_body_and_the_check_runs_only_when_pinned():
    agent = jobs()["agent"]
    run_step = agent[agent.index("- name: Run the agent on the split's questions") :]
    run_env = run_step[: run_step.index("run: |")]
    assert "LLM_EXTRA_BODY: ${{ steps.pin.outputs.extra_body }}" in run_env
    assert "vars.LLM_EXTRA_BODY" not in run_env
    check = agent[agent.index("- name: Check every call went to the pinned provider") :]
    assert check.split("\n")[1].strip() == "if: inputs.provider != ''"


@pytest.mark.parametrize(
    ("providers", "error"),
    [
        ({"Relace": {}}, None),
        ({"Relace": {}, "River": {}}, "not only relace"),
        ({}, "not only relace"),
    ],
)
def test_a_pinned_run_fails_if_any_call_went_elsewhere(tmp_path, providers, error):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "summary.json").write_text(json.dumps({"usage": {"by_provider": providers}}))
    result = _run(
        _script("agent", "Check every call went to the pinned provider"), {"PROVIDER": "relace"}, tmp_path
    )
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_answer_fingerprints_match_only_identical_answers(tmp_path):
    (tmp_path / "run").mkdir()
    rows = [
        {"id": "q_1", "answer": "6000.", "document_ids": ["d2", "d1"]},
        {"id": "q_2", "answer": "6000.", "document_ids": ["d1", "d2"]},
        {"id": "q_3", "answer": "5000.", "document_ids": ["d1", "d2"]},
    ]
    (tmp_path / "run" / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = _run(_script("agent", "Print answer fingerprints"), {}, tmp_path)
    assert result.returncode == 0, result.stderr
    prints = dict(line.split() for line in result.stdout.splitlines())
    assert set(prints) == {"q_1", "q_2", "q_3"}
    assert prints["q_1"] == prints["q_2"] != prints["q_3"]  # document order doesn't matter


@pytest.mark.parametrize(
    ("providers", "error"), [({"Google Vertex": {}}, None), ({"Anthropic": {}}, "not only")]
)
def test_a_regional_pin_is_checked_by_its_provider_name(tmp_path, providers, error):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "summary.json").write_text(json.dumps({"usage": {"by_provider": providers}}))
    result = _run(
        _script("agent", "Check every call went to the pinned provider"),
        {"PROVIDER": "google-vertex/us-east5"},
        tmp_path,
    )
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


# ---- rank-units.yml: free, tuning only, no answer key on the system side ----

RANK = WORKFLOW.parent / "rank-units.yml"


def test_rank_units_keeps_the_split_key_on_the_scorer_side_and_prints_only_hashes():
    text = RANK.read_text(encoding="utf-8")
    questions, rank_job = text.split("\n  rank:\n", 1)
    assert "secrets.SPLIT_KEY" in questions
    assert "SPLIT_KEY" not in rank_job
    assert "OPENROUTER_API_KEY" not in text  # no model API calls
    assert "LLM_" not in text
    assert "bench.system.rank_units" in rank_job
    assert "rm -rf units fix" in rank_job  # decrypted units don't outlive the job
    # the rankings use the question IDs of the agent run the units were drafted for
    assert "run-id: ${{ inputs.agent_run_id }}" in rank_job
    assert "cmp system/public_questions.jsonl used/public_questions.jsonl" in rank_job
    assert rank_job.index("cmp system/public_questions.jsonl") < rank_job.index("bench.system.rank_units")


@pytest.mark.parametrize(
    ("units", "k", "rank", "floor", "error"),
    [
        ("123", "10", "hybrid", "", None),
        ("123", "5", "keyword", "", None),
        ("", "5", "keyword", "", None),
        ("", "10", "keyword", "", "need units_run_id"),
        ("", "5", "hybrid", "", "need units_run_id"),
        ("123", "21", "hybrid", "", "units_k must be 1 to 20"),
        ("123", "0", "keyword", "", "units_k must be 1 to 20"),
        ("123", "10", "dense", "", "keyword or hybrid"),
        ("123", "10", "hybrid", "-28", "separate conditions"),
    ],
)
def test_the_units_ranking_inputs_are_checked(units, k, rank, floor, error):
    env = {
        "LIMIT": "150",
        "BUDGET": str(42_000 * 150),  # enough for 20 units a question
        "SPLIT": "tuning",
        "CONFIRM": "",
        "EXTRA_FIELDS": "0",
        "REFLECT": "false",
        "UNITS_RUN": units,
        "UNITS_MAX_BM25": floor,
        "UNITS_K": k,
        "UNITS_RANK": rank,
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_hybrid_installs_the_model_only_when_asked_and_reaches_the_agent():
    agent = jobs()["agent"]
    for step in (
        "Install the local embedding extra",
        "Cache the embedding model",
        "Check the embedding model loads",
    ):
        block = agent[agent.index(f"- name: {step}") :]
        condition = "if: inputs.units_rank == 'hybrid' || inputs.vectors_run_id != ''"
        assert block.split("\n")[1].strip() == condition
    run_step = agent[agent.index("- name: Run the agent on the split's questions") :]
    assert (
        'extra+=(--units-k "$UNITS_K" --units-rank "$UNITS_RANK" --units-prompt "$UNITS_PROMPT")' in run_step
    )


@pytest.mark.parametrize(
    ("k", "budget", "error"),
    [
        ("5", str(33_000 * 150), None),
        ("20", str(33_000 * 150), "allow at least 42,000 per question"),
        ("20", str(42_000 * 150), None),
    ],
)
def test_the_units_budget_floor_scales_with_k(k, budget, error):
    env = {
        "LIMIT": "150",
        "BUDGET": budget,
        "SPLIT": "tuning",
        "CONFIRM": "",
        "EXTRA_FIELDS": "0",
        "REFLECT": "false",
        "UNITS_RUN": "123",
        "UNITS_K": k,
        "UNITS_RANK": "hybrid",
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


@pytest.mark.parametrize(
    ("units", "prompt", "error"),
    [
        ("123", "facts-first", None),
        ("123", "default", None),
        ("", "facts-first", "units_prompt needs units_run_id"),
        ("123", "shouty", "default or facts-first"),
    ],
)
def test_the_units_prompt_input_is_checked(units, prompt, error):
    env = {
        "LIMIT": "150",
        "BUDGET": str(42_000 * 150),
        "SPLIT": "tuning",
        "CONFIRM": "",
        "EXTRA_FIELDS": "0",
        "REFLECT": "false",
        "UNITS_RUN": units,
        "UNITS_K": "10" if units else "5",
        "UNITS_RANK": "hybrid" if units else "keyword",
        "UNITS_PROMPT": prompt,
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({}, None),
        ({"VECTORS_RUN": ""}, None),
        ({"VECTORS_RUN": "12; rm"}, "must be a run number"),
        ({"SPLIT": "held_out", "LIMIT": "350", "BUDGET": "12000000", "CONFIRM": "held_out"}, "tuning"),
        ({"REFLECT": "true", "BUDGET": str(60_000 * 150)}, "separate conditions"),
        ({"EXTRA_FIELDS": "5", "BUDGET": str(60_000 * 150)}, "separate conditions"),
    ],
)
def test_the_vectors_run_input_is_checked(change, error):
    env = {
        "LIMIT": "150",
        "BUDGET": str(42_000 * 150),
        "SPLIT": "tuning",
        "CONFIRM": "",
        "EXTRA_FIELDS": "0",
        "REFLECT": "false",
        "UNITS_RUN": "",
        "UNITS_K": "5",
        "UNITS_RANK": "keyword",
        "UNITS_PROMPT": "default",
        "VECTORS_RUN": "49050926700",
        **change,
    }
    result = _run(_script("questions", "Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr
