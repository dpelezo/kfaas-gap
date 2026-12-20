"""The fix-units workflow (kfaas #10): system side only, the private compiler pinned, nothing in the clear."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest
from tests.test_boundary import FORBIDDEN

WORKFLOW = pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows" / "fix-units.yml"
TEXT = WORKFLOW.read_text(encoding="utf-8")


def _script(step_name: str) -> str:
    body = TEXT[TEXT.index(f"- name: {step_name}") :]
    return textwrap.dedent(body.split("<<'EOF'\n", 1)[1].split("\n          EOF", 1)[0])


def _run(script, env, cwd=None):
    return subprocess.run(
        [sys.executable, "-I", "-c", script],
        env={"MAX_USD": "0.50", **env, "PATH": ""},
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def test_on_demand_only_and_actions_pinned():
    assert re.search(r"(?m)^on:\n  workflow_dispatch:", TEXT)
    uses = re.findall(r"uses: (\S+)", TEXT)
    assert uses
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)


def test_system_side_only():
    assert "SPLIT_KEY" not in TEXT.split("\njobs:\n", 1)[1]
    assert not [line for line in TEXT.split("\njobs:\n", 1)[1].splitlines() if FORBIDDEN.search(line)]
    assert TEXT.index("rm -rf bench-src") < TEXT.index("python -m kfaas.from_evidence")


def test_the_private_compiler_is_checked_out_read_only_at_the_pinned_commit():
    checkout = TEXT[
        TEXT.index("repository: dpelezo/kfaas") - 200 : TEXT.index(
            "Check the compiler is at the pinned commit"
        )
    ]
    assert "ref: ${{ inputs.kfaas_ref }}" in checkout
    assert "token: ${{ secrets.KFAAS_READ_TOKEN }}" in checkout
    assert "persist-credentials: false" in checkout
    assert 'test "$(git -C kfaas-src rev-parse HEAD)" = "$KFAAS_REF"' in TEXT
    assert "uv sync --locked --project kfaas-src" in TEXT


def test_units_are_encrypted_and_the_clear_text_removed_before_upload():
    encrypt = TEXT[TEXT.index("- name: Encrypt the units") :]
    assert encrypt.index("openssl enc -aes-256-cbc -pbkdf2") < encrypt.index("rm -rf out kfaas-src")
    assert encrypt.index("rm -rf out kfaas-src") < encrypt.index("upload-artifact")
    upload = encrypt[encrypt.index("upload-artifact") :]
    assert "path: fix-units.enc" in upload
    assert not re.search(r"echo[^\n]*\$\{?(RESULTS_PASSPHRASE|KFAAS_READ_TOKEN)", TEXT)  # never printed


@pytest.mark.parametrize(
    ("detect", "agent", "ref", "budget", "error"),
    [
        ("1", "2", "a" * 40, "1500000", None),
        ("x", "2", "a" * 40, "1500000", "must be a run number"),
        ("1", "2", "main", "1500000", "40-character commit SHA"),
        ("1", "2", "A" * 40, "1500000", "40-character commit SHA"),
        ("1", "2", "a" * 40, "99999", "token_budget must be"),
        ("1", "2", "a" * 40, "4000001", "token_budget must be"),
    ],
)
def test_the_dispatch_inputs_are_checked(detect, agent, ref, budget, error):
    env = {"DETECT_RUN": detect, "AGENT_RUN": agent, "KFAAS_REF": ref, "BUDGET": budget}
    result = _run(_script("Check inputs"), env)
    assert (result.returncode == 0) if error is None else (error in result.stderr), result.stderr


def test_units_come_only_from_tuning_failures(tmp_path):
    (tmp_path / "system").mkdir()
    (tmp_path / "detector").mkdir()
    qs = [{"id": "a", "question": "?", "split": "tuning"}, {"id": "b", "question": "?", "split": "held_out"}]
    (tmp_path / "system" / "public_questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    script = _script("Check every diagnosed failure is a tuning question")
    for failed, ok in ((["a"], True), (["a", "b"], False), ([], False)):
        rows = "".join(json.dumps({"id": q, "evidence": []}) + "\n" for q in failed)
        (tmp_path / "detector" / "details.jsonl").write_text(rows)
        result = _run(script, {}, cwd=tmp_path)
        assert (result.returncode == 0) is ok, result.stderr


def test_the_detect_run_must_have_diagnosed_the_chosen_agent_run():
    step = TEXT[TEXT.index("- name: Check the detect run diagnosed this agent run") :]
    step = step[: step.index("\n      - ", 10)]
    assert "/actions/runs/$DETECT_RUN/jobs" in step
    assert "list the failed questions" in step
    assert 'grep -Eq " agent\\.yml $AGENT_RUN on [0-9a-f]{12}$"' in step
    # it runs before anything is fetched or compiled
    assert TEXT.index("Check the detect run diagnosed this agent run") < TEXT.index("Fetch the benchmark")


def test_the_check_matches_what_the_detect_workflow_prints():
    detect = (WORKFLOW.parent / "detect.yml").read_text(encoding="utf-8")
    assert 'print(path, run_id, "on", run["head_sha"][:12])' in detect
    assert "name: list the failed questions (scorer side)" in detect


def test_the_serve_file_is_asked_for_by_name():
    assert "--serve-unreviewed-for-tuning" in TEXT[TEXT.index("python -m kfaas.from_evidence") :]


def _named(name: str) -> str:
    start = TEXT.index(f"- name: {name}")
    return TEXT[start : TEXT.index("\n      - ", start + 1)]


def test_the_compiler_import_is_checked_on_the_runner_before_any_paid_step():
    # kfaas sets [tool.uv] package = false, so `uv sync` doesn't install it: run 50573387975 failed
    # with "No module named 'kfaas'" before any model call. The check step imports it for real,
    # with the same PYTHONPATH as the draft step, before the price check and the draft.
    check = _named("Check the compiler imports")
    draft = _named("Draft units from the cited documents")
    path = re.search(r"PYTHONPATH: (\S+)", check)
    assert path is not None
    assert f"PYTHONPATH: {path.group(1)}" in draft
    assert 'python -c "import kfaas.from_evidence"' in check
    assert TEXT.index("- name: Check the compiler imports") < TEXT.index("- name: Print current prices")
    assert TEXT.index("- name: Check the compiler imports") < TEXT.index("- name: Draft units")
