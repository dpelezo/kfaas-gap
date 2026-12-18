import json
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows"
TEXT = (ROOT / "compare.yml").read_text(encoding="utf-8")


def _script(step_name):
    body = TEXT[TEXT.index(f"- name: {step_name}") :]
    # the heredoc may be followed by a redirect on the same line ("<<'EOF' >> file")
    return textwrap.dedent(body.split("<<'EOF'", 1)[1].split("\n", 1)[1].split("\n          EOF", 1)[0])


@pytest.mark.parametrize(
    ("before", "after", "error"),
    [
        ("abc", "2", "run numbers"),
        ("1", "", "run numbers"),
        ("7", "7", "two different evaluate runs"),
    ],
)
def test_bad_run_ids_are_refused_before_any_request(before, after, error):
    env = {"BEFORE": before, "AFTER": after, "GH_TOKEN": "fake-token", "REPO": "o/r", "PATH": ""}
    result = subprocess.run(
        [sys.executable, "-I", "-c", _script("Check both runs are successful evaluate runs")],
        env=env,
        capture_output=True,
        text=True,
    )
    assert error in result.stderr


def test_it_is_free_read_only_and_uses_pinned_actions_from_another_workflow():
    assert "secrets." not in TEXT
    assert "workflow_dispatch:" in TEXT
    assert "pull_request" not in TEXT
    assert re.search(r"permissions:\n  contents: read\n  actions: read", TEXT)
    pinned = set(re.findall(r"uses: (\S+@[0-9a-f]{40}) # v", TEXT))
    assert pinned
    assert pinned <= set(re.findall(r"uses: (\S+@[0-9a-f]{40}) # v", (ROOT / "t1-rows.yml").read_text()))
    assert "python3 -m bench.scorer.compare_runs before after compare.json" in TEXT


FILL = "Fill in a missing source from the evaluation's own log (evaluations before #46)"
LOG = """2026-12-14T10:00:00Z ##[group]Run actions/download-artifact@abc
2026-12-14T10:00:00Z with:
2026-12-14T10:00:00Z   name: agent-run
2026-12-14T10:00:00Z   path: run
2026-12-14T10:00:00Z   run-id: 49186609528
2026-12-14T10:00:01Z env:
2026-12-14T10:00:01Z   SPLIT: tuning
"""


def _fill(tmp_path, before_agent="", after_agent="", before_log=LOG, before_source=False):
    for side in ("before", "after"):
        (tmp_path / side / "eval").mkdir(parents=True)
    (tmp_path / "after" / "eval" / "source.json").write_text('{"agent_run_id": "2", "split": "tuning"}')
    if before_source:
        (tmp_path / "before" / "eval" / "source.json").write_text('{"agent_run_id": "1", "split": "tuning"}')
    (tmp_path / "before.log").write_text(before_log)
    env = {"BEFORE_AGENT": before_agent, "AFTER_AGENT": after_agent, "PATH": ""}
    return subprocess.run(
        [sys.executable, "-I", "-c", _script(FILL)], env=env, cwd=tmp_path, capture_output=True, text=True
    )


def test_a_missing_source_is_filled_in_only_from_a_matching_log(tmp_path):
    result = _fill(tmp_path, before_agent="49186609528")
    assert result.returncode == 0, result.stderr
    source = json.loads((tmp_path / "before" / "eval" / "source.json").read_text())
    assert (source["agent_run_id"], source["split"]) == ("49186609528", "tuning")


@pytest.mark.parametrize(
    ("kw", "error"),
    [
        ({}, "give before_agent_run_id"),
        ({"before_agent": "123"}, "not 123"),
        (
            {"before_agent": "49186609528", "before_log": LOG + "2026-12-14T10:00:02Z   SPLIT: held_out\n"},
            "exactly one",
        ),
        ({"before_agent": "49186609528", "before_log": "nothing here\n"}, "downloaded agent run []"),
        ({"before_agent": "1", "before_source": True}, "leave before_agent_run_id empty"),
        ({"after_agent": "2", "before_source": True}, "leave after_agent_run_id empty"),
    ],
)
def test_a_missing_source_is_never_guessed(tmp_path, kw, error):
    result = _fill(tmp_path, **kw)
    assert error in result.stderr, result.stderr
    if "before_source" not in kw:
        assert not (tmp_path / "before" / "eval" / "source.json").exists()


def test_job_logs_are_downloaded_with_curl_not_gh():
    # gh refuses output containing terminal escape sequences, and every job log has them (run 50374759255)
    fill = TEXT[TEXT.index(f"- name: {FILL}") :]
    assert 'curl -fsSL -H "Authorization: Bearer $GH_TOKEN"' in fill
    assert '/actions/jobs/$job/logs" -o "$side.log"' in fill
    assert 'gh api "repos/$REPO/actions/jobs/$job/logs"' not in fill


AGENTS = "Name the agent runs the evaluations judged"


def _agents(tmp_path, before_run, after_run="2"):
    for side, run in (("before", before_run), ("after", after_run)):
        (tmp_path / side / "eval").mkdir(parents=True)
        (tmp_path / side / "eval" / "source.json").write_text(
            json.dumps({"agent_run_id": run, "split": "tuning"})
        )
    return subprocess.run(
        [sys.executable, "-I", "-c", _script(AGENTS)], cwd=tmp_path, capture_output=True, text=True
    )


def test_the_agent_runs_come_from_the_sources_and_feed_the_trace_downloads(tmp_path):
    done = _agents(tmp_path, "49186609528")
    assert done.returncode == 0, done.stderr
    assert done.stdout == "before=49186609528\nafter=2\n"
    step = TEXT[TEXT.index(f"- name: {AGENTS}") : TEXT.index("- name: Compare question by question")]
    for side in ("before", "after"):
        assert f"path: {side}/agent\n          run-id: ${{{{ steps.agents.outputs.{side} }}}}" in step
    assert step.count("name: agent-run") == 2
    assert "compare_runs before after compare.json --traces" in TEXT


def test_a_source_without_a_run_number_gives_no_download(tmp_path):
    done = _agents(tmp_path, "12; rm -rf /")
    assert done.returncode != 0
    assert "not a run number" in done.stderr
    assert done.stdout == ""
