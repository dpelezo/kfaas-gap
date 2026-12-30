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
    assert 'python3 -I tools/frozen_files.py --against "$frozen"' in failures
    assert "python3 -I tools/frozen_files.py --against FETCH_HEAD" in failures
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
    "RESUME_RUN": "",
    "CONDITION": "mcp-v0.1.0",
}


# the limits bench/plan.md fixes ("Limits, fixed from the dry run")
PAID_TUNING = {"DRY_RUN": "false", "MAX_CALLS": "19", "BUDGET": "54000000", "MAX_USD": "1.40"}
PAID_HELD_OUT = {
    "DRY_RUN": "false",
    "SPLIT": "held_out",
    "CONFIRM": "held-out once",
    "TUNING_RUN": "5",
    "MAX_CALLS": "19",
    "BUDGET": "114000000",
    "MAX_USD": "3.00",
}


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({}, None),
        ({**PAID_TUNING, "REF": "refs/heads/main"}, None),
        ({**PAID_TUNING, "REF": "refs/heads/main", "RESUME_RUN": "7"}, None),
        ({**PAID_HELD_OUT, "REF": "refs/heads/main"}, None),
        ({**PAID_TUNING}, "runs from main"),
        ({**PAID_TUNING, "REF": "refs/heads/main", "MAX_USD": "2.00"}, "these differ: max_usd"),
        ({**PAID_TUNING, "REF": "refs/heads/main", "MAX_CALLS": "20"}, "these differ: max_calls"),
        ({**PAID_HELD_OUT, "REF": "refs/heads/main", "BUDGET": "54000000"}, "these differ: token_budget"),
        ({"DRY_RUN": "false"}, "these differ"),
        ({"RESUME_RUN": "7"}, "resume_run_id"),
        ({"CONDITION": "mcp-search-first"}, None),  # its dry run
        (
            {**PAID_TUNING, "REF": "refs/heads/main", "CONDITION": "mcp-search-first"},
            None,
        ),  # frozen, limits fixed
        ({**PAID_TUNING, "REF": "refs/heads/main", "RESUME_RUN": "x"}, "resume_run_id"),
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
    env = {
        "MODEL": "anthropic/claude-haiku-5.5",
        "EXTRA_BODY": extra,
        "MAX_CALLS": "12",
        "CONDITION": "mcp-v0.1.0",
    }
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


def test_runs_are_named_by_split_and_mode_and_paid_runs_join_one_chain():
    assert (
        "run-name: detect-mcp ${{ inputs.condition }} ${{ inputs.split }} dry_run=${{ inputs.dry_run }}"
        in TEXT
    )
    failures = jobs()["failures"]
    assert 'python3 -I tools/mcp_lineage.py admit "$CONDITION" "$SPLIT" "$RUN_ID" "$RESUME_RUN"' in failures
    assert 'test "$RUN_ATTEMPT" = 1' in failures  # a re-run keeps its ID: it isn't allowed
    assert 'python3 -I tools/mcp_lineage.py latest "$CONDITION" tuning "$RUN_ID"' in failures
    assert failures.index("mcp_lineage.py admit") < failures.index("Write the failed questions")
    gate = _script("Check the tuning run (held_out only)")
    assert "detect-mcp {os.environ['CONDITION']} tuning dry_run=false" in gate
    assert '"detect-mcp tuning dry_run=false"' in gate  # the first condition's runs, titled before the input
    assert '--corpus-sha256 "$CORPUS_SHA256"' in jobs()["detect"]
    assert "--detector detector-mcp/labels.jsonl --mcp" in jobs()["score"]  # provenance always checked


def test_a_complete_run_is_scored_even_after_an_allowed_stop_and_a_resumes_part_is_kept():
    detect = jobs()["detect"]
    assert 'json.load(open("detector-mcp/summary.json"))["complete"]' in detect
    assert detect.index("bench.system.merge_mcp failed/failed_ids.json") < detect.index('["complete"]')
    assert "name: detector-mcp-part" in detect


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


def test_a_resume_stays_within_the_conditions_caps_and_merges():
    detect = jobs()["detect"]
    assert 'export LLM_TOKEN_BUDGET="$LEFT_TOKENS" LLM_COST_CAP_USD="$LEFT_USD"' in detect
    assert "bench.system.merge_mcp --remaining failed/failed_ids.json previous" in detect
    assert "bench.system.merge_mcp failed/failed_ids.json previous detector-part detector-mcp" in detect


def _left(tmp_path, usage, max_calls=19):
    (tmp_path / "previous").mkdir()
    summary = {"settings": {"max_calls": max_calls}, "usage": usage}
    (tmp_path / "previous" / "summary.json").write_text(json.dumps(summary))
    step = TEXT[TEXT.index("- name: List the unfinished failures") :]
    script = textwrap.dedent(step.split("<<'EOF' >> \"$GITHUB_ENV\"\n", 1)[1].split("\n          EOF", 1)[0])
    env = {"BUDGET": "54000000", "MAX_USD": "1.40", "MAX_CALLS": "19"}
    return _run(script, env, cwd=tmp_path)


def test_a_resume_gets_only_whats_left_of_the_caps(tmp_path):
    usage = {
        "prompt_tokens": 50_000_000,
        "completion_tokens": 10_000,
        "unconfirmed_tokens": 0,
        "cost_usd": 1.0,
        "unconfirmed_cost_usd": 0.0,
    }
    result = _left(tmp_path, usage)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["LEFT_TOKENS=3990000", "LEFT_USD=0.400000"]


def test_a_resume_is_refused_when_the_caps_are_spent_or_the_limit_differs(tmp_path):
    spent = {"prompt_tokens": 1, "completion_tokens": 0, "cost_usd": 1.40}
    result = _left(tmp_path, spent)
    assert result.returncode != 0
    assert "caps are spent" in result.stderr
    other = tmp_path / "other"
    other.mkdir()
    result = _left(other, {"prompt_tokens": 1, "completion_tokens": 0, "cost_usd": 0.1}, max_calls=12)
    assert result.returncode != 0
    assert "tool calls" in result.stderr


def test_the_conditions_file_freezes_and_fixes_each_condition():
    conditions = json.loads((ROOT / "bench" / "mcp_conditions.json").read_text())
    first = conditions["mcp-v0.1.0"]
    assert first["frozen"] == "v0.1.0"
    assert first["paid"]["tuning"] == {"max_calls": "19", "token_budget": "54000000", "max_usd": "1.40"}
    second = conditions["mcp-search-first"]
    assert second["frozen"] == "2dc9858c6e9e0e2fba680fad1d6a6e887f73e142"  # the merge of #113
    assert second["paid"] == first["paid"]  # the same limits, from its own dry run
    third = conditions["mcp-vector-search"]  # not frozen until its change merges and its dry run is done
    assert third == {"frozen": None, "paid": {"tuning": None, "held_out": None}}
    choices = re.search(r"condition:\n.*?options: \[(.*?)\]", TEXT, re.S)
    assert choices
    assert {c.strip().strip('"') for c in choices.group(1).split(",")} == {
        k for k in conditions if not k.startswith("_")
    }


def test_a_held_out_run_needs_a_tuning_run_of_its_own_condition(tmp_path):
    result = _gate(
        tmp_path,
        {
            "settings": {
                "model": "anthropic/claude-haiku-5.5",
                "max_calls": 12,
                "condition": "mcp-search-first",
                "extra_body": {},
            }
        },
    )
    assert result.returncode != 0
    assert "condition mcp-search-first, not mcp-v0.1.0" in result.stderr


def test_a_condition_not_yet_frozen_has_no_paid_run(tmp_path):
    (tmp_path / "bench").mkdir()
    unfrozen = {"mcp-v0.1.0": {"frozen": None, "paid": {"tuning": None, "held_out": None}}}
    (tmp_path / "bench" / "mcp_conditions.json").write_text(json.dumps(unfrozen))
    paid = {**INPUTS, **PAID_TUNING, "REF": "refs/heads/main"}
    result = _run(_script("Check inputs"), paid, cwd=tmp_path)
    assert result.returncode != 0
    assert "freezes this condition" in result.stderr
    dry = _run(_script("Check inputs"), INPUTS, cwd=tmp_path)
    assert dry.returncode == 0, dry.stderr  # its dry run still runs


def test_only_the_vector_condition_gets_the_t1_vectors():
    assert "VECTORS_RUN: ${{ inputs.condition == 'mcp-vector-search' && '49050926700' || '' }}" in TEXT
    assert 'mode+=(--vectors vectors --vectors-run "$VECTORS_RUN")' in TEXT
    assert TEXT.count("if: env.VECTORS_RUN != ''") == 2  # the model cache and the shards
    assert 'runs.append((os.environ["VECTORS_RUN"], "vectors.yml"))' in TEXT  # a successful vectors run
