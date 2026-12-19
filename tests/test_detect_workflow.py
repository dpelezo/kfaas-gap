"""The detect workflow keeps the two sides apart, job by job, and is on demand only."""

import json
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest
from tests.test_boundary import FORBIDDEN

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = (ROOT / ".github" / "workflows" / "detect.yml").read_text(encoding="utf-8")


def jobs() -> dict[str, str]:
    body = TEXT.split("\njobs:\n", 1)[1]
    parts = re.split(r"(?m)^  ([a-z][a-z0-9_-]*):\n", body)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_the_jobs_are_the_expected_three():
    assert list(jobs()) == ["failures", "detect", "score"]


def test_the_detector_job_never_gets_the_key_or_the_answer_key():
    detect = jobs()["detect"]
    assert "SPLIT_KEY" not in detect
    assert not [line for line in detect.splitlines() if FORBIDDEN.search(line)]
    assert "evaluation" not in detect  # verdicts reach it only as failed IDs
    assert detect.index("rm -rf bench-src") < detect.index("bench.system.detect")


def test_on_demand_tuning_only():
    head = TEXT.split("\njobs:\n")[0]
    assert re.search(r"(?m)^on:\n  workflow_dispatch:", head)
    assert not re.search(r"(?m)^  (push|pull_request|schedule):", head)
    assert "SPLIT: ${{ inputs.split }}" in TEXT


def test_actions_are_pinned_by_commit():
    uses = re.findall(r"uses: (\S+)", TEXT)
    assert uses
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)


def _script(step_name: str) -> str:
    body = TEXT[TEXT.index(f"- name: {step_name}") :]
    return textwrap.dedent(body.split("<<'EOF'\n", 1)[1].split("\n          EOF", 1)[0])


def _run(script, env, cwd=None):
    return subprocess.run(
        [sys.executable, "-c", script],
        env={"MAX_USD": "0.50", **env, "PATH": "", "PYTHONPATH": str(ROOT)},
        cwd=cwd,
        capture_output=True,
        text=True,
    )


DEFAULTS = {
    "AGENT_RUN": "1",
    "EVALUATE_RUN": "2",
    "BUDGET": "8000000",
    "VECTORS_RUN": "49050926700",
    "RERANKER": "",
    "POOL": "40",
    "DEEP_K": "80",
    "QUOTES": "false",
    "MODEL": "",
    "LIMIT": "0",
    "SPLIT": "tuning",
    "CONFIRM": "",
}


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({}, None),
        ({"VECTORS_RUN": ""}, None),
        ({"RERANKER": "Xenova/ms-marco-MiniLM-L-12-v2"}, None),
        ({"AGENT_RUN": "x"}, "agent_run"),
        ({"BUDGET": "999999"}, "token_budget"),
        ({"BUDGET": "25000001"}, "token_budget"),
        ({"POOL": "40", "DEEP_K": "81"}, "reads past the pool"),
        ({"VECTORS_RUN": "", "POOL": "10", "DEEP_K": "100"}, None),
        ({"VECTORS_RUN": "abc"}, "vectors_run_id"),
        ({"VECTORS_RUN": "", "RERANKER": "Xenova/ms-marco-MiniLM-L-12-v2"}, "needs vectors_run_id"),
        ({"RERANKER": "not a model"}, "not a model name"),
        ({"POOL": "9"}, "pool"),
        ({"DEEP_K": "101"}, "deep_k"),
        ({"MODEL": "anthropic/claude-haiku-5.5"}, None),
        ({"MODEL": "deepseek/deepseek-v4.1-flash:nitro"}, None),
        ({"MODEL": "haiku; rm -rf /"}, "not a model name"),
        ({"LIMIT": "5"}, None),
        ({"LIMIT": "-1"}, "limit"),
        ({"LIMIT": "201"}, "limit"),
        ({"LIMIT": "00"}, "leading zeros"),
        (
            {
                "SPLIT": "held_out",
                "CONFIRM": "held-out once",
                "MODEL": "anthropic/claude-haiku-5.5",
                "POOL": "50",
                "DEEP_K": "100",
                "BUDGET": "22000000",
            },
            None,
        ),
        (
            {
                **{
                    "SPLIT": "held_out",
                    "CONFIRM": "held-out once",
                    "MODEL": "anthropic/claude-haiku-5.5",
                    "POOL": "50",
                    "DEEP_K": "100",
                    "BUDGET": "22000000",
                },
                "DEEP_K": "80",
            },
            "these differ: deep_k",
        ),
        (
            {
                **{
                    "SPLIT": "held_out",
                    "CONFIRM": "held-out once",
                    "MODEL": "anthropic/claude-haiku-5.5",
                    "POOL": "50",
                    "DEEP_K": "100",
                    "BUDGET": "22000000",
                },
                "MODEL": "",
            },
            "these differ: model",
        ),
        ({"CONFIRM": "typo"}, "needs confirm"),
        ({"SPLIT": "held_out"}, "needs confirm"),
        ({"CONFIRM": "held-out once"}, "needs confirm"),
        (
            {
                **{
                    "SPLIT": "held_out",
                    "CONFIRM": "held-out once",
                    "MODEL": "anthropic/claude-haiku-5.5",
                    "POOL": "50",
                    "DEEP_K": "100",
                    "BUDGET": "22000000",
                },
                "LIMIT": "5",
            },
            "no probe limit",
        ),
        ({"LIMIT": "05"}, "leading zeros"),
        ({"QUOTES": "true"}, None),
        ({"QUOTES": "True"}, "written plainly"),
        ({"QUOTES": ""}, "written plainly"),
        (
            {
                "SPLIT": "held_out",
                "CONFIRM": "held-out once",
                "MODEL": "anthropic/claude-haiku-5.5",
                "POOL": "50",
                "DEEP_K": "100",
                "BUDGET": "22000000",
                "QUOTES": "true",
            },
            "these differ: quotes",
        ),
    ],
)
def test_the_inputs_are_checked(changes, error):
    result = _run(_script("Check inputs"), {**DEFAULTS, **changes})
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_the_detector_gets_the_deeper_search_options():
    detect = jobs()["detect"]
    assert '--deep-k "$DEEP_K"' in detect
    assert "--vectors vectors --corpus-sha256" in detect
    assert '--reranker "$RERANKER"' in detect


def _failures(tmp_path, judged_extra=False):
    for d in ("evaluation/eval", "evaluator-input", "answer-key"):
        (tmp_path / d).mkdir(parents=True)
    verdicts = {"qst_0001": True, "qst_0002": False, "qst_0003": False}
    rows = [
        {"question_id": q, "answer_correct": v, "correctness_reasoning": "r"} for q, v in verdicts.items()
    ]
    (tmp_path / "evaluation/eval/results.json").write_text(json.dumps({"questions": rows}))
    judged = list(verdicts) + (["qst_0009"] if judged_extra else [])
    (tmp_path / "evaluator-input/answers.jsonl").write_text(
        "".join(json.dumps({"question_id": q}) + "\n" for q in judged)
    )
    mapping = {
        "q_a": {"question_id": "qst_0001", "split": "tuning"},
        "q_b": {"question_id": "qst_0002", "split": "tuning"},
        "q_c": {"question_id": "qst_0003", "split": "held_out"},
    }
    (tmp_path / "answer-key/split.json").write_text(json.dumps({"questions": mapping}))
    (tmp_path / "failed").mkdir()
    return _run(_script("Write the failed questions' opaque IDs"), {"SPLIT": "tuning"}, cwd=tmp_path)


def test_only_the_splits_failed_opaque_ids_are_written(tmp_path):
    result = _failures(tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "failed/failed_ids.json").read_text()) == ["q_b"]


def test_verdicts_for_other_answers_are_refused(tmp_path):
    result = _failures(tmp_path, judged_extra=True)
    assert result.returncode != 0
    assert "other answers" in result.stderr


def test_the_corpus_and_index_must_be_the_agents(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data/keyword.sqlite").write_bytes(b"x" * 10)
    sealed = "b6479f8b8068794552c225638c2fbd30acf5bb30eefa1bdc36f132bc4b6f09dd"
    assert f"CORPUS_SHA256: {sealed}" in TEXT
    script = _script("Check the corpus and index are the ones the agent used")
    env = {"CORPUS_SHA256": sealed}
    (tmp_path / "data/corpus.jsonl.manifest.json").write_text(json.dumps({"corpus_sha256": sealed}))
    (tmp_path / "run/run.json").write_text(json.dumps({"index": "keyword.sqlite:10"}))
    assert _run(script, env, cwd=tmp_path).returncode == 0
    (tmp_path / "run/run.json").write_text(json.dumps({"index": "keyword.sqlite:11"}))
    assert "the agent used index" in _run(script, env, cwd=tmp_path).stderr
    (tmp_path / "data/corpus.jsonl.manifest.json").write_text(json.dumps({"corpus_sha256": "0" * 64}))
    assert "not the sealed" in _run(script, env, cwd=tmp_path).stderr


def test_a_model_input_overrides_the_variable_and_a_probe_is_not_scored():
    assert "LLM_MODEL: ${{ inputs.model || vars.LLM_MODEL }}" in TEXT
    score = TEXT[TEXT.index("\n  score:") :]
    assert "if: inputs.limit == '0'" in score.split("steps:", 1)[0]


def test_a_probe_takes_the_first_n_failed_questions_in_order(tmp_path):
    (tmp_path / "failed").mkdir()
    (tmp_path / "failed" / "failed_ids.json").write_text(json.dumps([f"q_{i}" for i in range(10)]))
    result = _run(_script("Take the probe's questions"), {"LIMIT": "3"}, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "failed" / "probe_ids.json").read_text()) == ["q_0", "q_1", "q_2"]
    run_step = TEXT[TEXT.index("- name: Run the detector") :]
    assert "failed=failed/probe_ids.json" in run_step.split("uv run python")[0]


@pytest.mark.parametrize(
    ("summary", "fails"),
    [
        ({"complete": True, "errors": []}, False),
        ({"complete": False, "errors": []}, True),
        ({"complete": True, "errors": [{"id": "q_0", "error": "provider error"}]}, True),
    ],
)
def test_a_probe_with_undiagnosed_questions_fails(tmp_path, summary, fails):
    (tmp_path / "detector").mkdir()
    (tmp_path / "detector" / "summary.json").write_text(json.dumps(summary))
    run_step = TEXT[TEXT.index("- name: Run the detector") :]
    probe_check = run_step.split("# no scorer checks a probe", 1)[1]
    check = probe_check.split("python3 -c '", 1)[1].split("' || status", 1)[0]
    result = _run(check, {}, cwd=tmp_path)
    assert (result.returncode != 0) is fails


def _source_case(tmp_path, source, answers=b'{"question_id": "q_1"}\n'):
    import hashlib

    (tmp_path / "evaluator-input").mkdir()
    (tmp_path / "evaluator-input" / "answers.jsonl").write_bytes(answers)
    if source is not None:
        (tmp_path / "evaluation" / "eval").mkdir(parents=True)
        source = {"answers_sha256": hashlib.sha256(answers).hexdigest(), **source}
        (tmp_path / "evaluation" / "eval" / "source.json").write_text(json.dumps(source))


@pytest.mark.parametrize(
    ("split", "source", "error"),
    [
        ("held_out", {"agent_run_id": "7", "split": "held_out"}, None),
        ("held_out", {"agent_run_id": "8", "split": "held_out"}, "other answers"),
        ("held_out", {"agent_run_id": "7", "answers_sha256": "0" * 64, "split": "held_out"}, "other answers"),
        ("held_out", {"agent_run_id": "7", "split": "tuning"}, "judged tuning"),
        ("held_out", None, "doesn't record"),
        ("tuning", None, None),
    ],
)
def test_the_evaluation_must_have_judged_this_agent_run(tmp_path, split, source, error):
    _source_case(tmp_path, source)
    result = _run(
        _script("Check the evaluation judged this agent run's answers"),
        {"SPLIT": split, "AGENT_RUN": "7"},
        cwd=tmp_path,
    )
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_quotes_are_off_by_default_and_reach_the_detector_only_when_true():
    text = (ROOT / ".github" / "workflows" / "detect.yml").read_text(encoding="utf-8")
    assert re.search(r'quotes:\n\s+description: "[^"]*"\n\s+default: "false"', text)
    detect = jobs()["detect"]
    assert "QUOTES: ${{ inputs.quotes }}" in detect
    assert 'if [ "$QUOTES" = "true" ]; then deeper+=(--quotes); fi' in detect


# ---- resuming a run that stopped early ----


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"RESUME_RUN": "50509993960"}, None),
        ({"RESUME_RUN": ""}, None),
        ({"RESUME_RUN": "5050x"}, "must be a run number"),
        ({"RESUME_RUN": "1", "LIMIT": "5"}, "split tuning and limit 0"),
        (
            {
                "RESUME_RUN": "1",
                "SPLIT": "held_out",
                "CONFIRM": "held-out once",
                "MODEL": "anthropic/claude-haiku-5.5",
                "POOL": "50",
                "DEEP_K": "100",
                "BUDGET": "22000000",
            },
            "split tuning and limit 0",
        ),
    ],
)
def test_a_resume_is_checked(changes, error):
    result = _run(_script("Check inputs"), {**DEFAULTS, **changes})
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_a_resume_diagnoses_only_what_was_left_and_merges():
    detect = jobs()["detect"]
    check = detect.index("- name: Check the run to resume")
    listing = detect.index("- name: List what the run to resume left")
    run = detect.index("- name: Run the detector")
    assert check < listing < run
    # the run to resume is checked against this run's agent and evaluate runs, from its own log
    step = detect[check:listing]
    assert 'grep -Eq " agent\\.yml $AGENT_RUN on [0-9a-f]{12}$"' in step
    assert 'grep -Eq " evaluate\\.yml $EVALUATE_RUN on [0-9a-f]{12}$"' in step
    assert 'j["name"].startswith("run the gap detector")' in step
    assert "merge_detect --remaining failed/failed_ids.json previous failed/remaining_ids.json" in detect
    body = detect[run:]
    assert 'if [ -n "$RESUME_RUN" ]; then failed=failed/remaining_ids.json; out=detector-part; fi' in body
    assert "merge_detect failed/failed_ids.json previous detector-part detector" in body
    assert body.index("bench.system.detect run/traces.jsonl") < body.index(
        "merge_detect failed/failed_ids.json"
    )


def test_the_resume_check_matches_what_this_workflow_prints():
    assert 'print(path, run_id, "on", run["head_sha"][:12])' in TEXT
    assert "name: list the failed questions (scorer side)" in TEXT
    assert "name: run the gap detector (system side)" in TEXT


# ---- after Qodo's review of #71 ----


def _resume_script():
    detect = jobs()["detect"]
    step = detect[detect.index("- name: Check the run to resume (only") :]
    return step.split("python3 - <<'EOF'\n", 1)[1].split("\n          EOF", 1)[0]


@pytest.mark.parametrize(
    ("run", "detector", "error"),
    [
        ({"head_branch": "main", "event": "workflow_dispatch"}, "success", None),
        ({"head_branch": "main", "event": "workflow_dispatch"}, "failure", None),  # a budget stop exits 2
        ({"head_branch": "main", "event": "workflow_dispatch"}, "cancelled", "ran to the end"),
        ({"head_branch": "feature", "event": "workflow_dispatch"}, "success", "not a dispatch on main"),
        ({"head_branch": "main", "event": "push"}, "success", "not a dispatch on main"),
    ],
)
def test_the_run_to_resume_is_a_dispatch_on_main_whose_detector_ran_to_the_end(
    tmp_path, run, detector, error
):
    (tmp_path / "resume-run.json").write_text(
        json.dumps({"id": 1, "path": ".github/workflows/detect.yml", **run})
    )
    jobs_ = [
        {"id": 7, "name": "list the failed questions (scorer side)", "conclusion": "success"},
        {"id": 8, "name": "run the gap detector (system side)", "conclusion": detector},
    ]
    (tmp_path / "resume-jobs.json").write_text(json.dumps({"jobs": jobs_}))
    result = _run(textwrap.dedent(_resume_script()), {}, cwd=tmp_path)
    if error is None:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "7"
    else:
        assert error in result.stderr, result.stderr


def _settings_env(**changes):
    env = {
        "MODEL_NOW": "m/x",
        "DEEP_K": "100",
        "QUOTES": "true",
        "VECTORS_RUN": "49050926700",
        "POOL": "50",
        "RERANKER": "",
    }
    return {**env, **changes}


def _previous(tmp_path, **deep):
    (tmp_path / "previous").mkdir(exist_ok=True)
    summary = {
        "settings": {
            "deep_k": 100,
            "quotes": {"min_words": 4},
            "deeper_search": {
                "kind": "keyword+vector",
                "pool": 50,
                "reranker": None,
                "vectors_run": "49050926700",
                **deep,
            },
        },
        "usage": {"model": "m/x"},
    }
    (tmp_path / "previous" / "summary.json").write_text(json.dumps(summary))


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({}, None),
        ({"MODEL_NOW": "m/other"}, "checker model"),
        ({"DEEP_K": "80"}, "deep_k"),
        ({"QUOTES": "false"}, "quotes"),
        ({"POOL": "40"}, "pool"),
        ({"VECTORS_RUN": "1"}, "vectors run"),
        ({"VECTORS_RUN": ""}, "deeper search"),
    ],
)
def test_the_run_to_resume_must_have_used_this_runs_settings_before_any_call(tmp_path, changes, error):
    _previous(tmp_path)
    detect = jobs()["detect"]
    step = detect[detect.index("- name: Check the run to resume used this run's settings") :]
    script = textwrap.dedent(step.split("python3 - <<'EOF'\n", 1)[1].split("\n          EOF", 1)[0])
    result = _run(script, _settings_env(**changes), cwd=tmp_path)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr
    assert detect.index("used this run's settings") < detect.index("- name: Run the detector")
