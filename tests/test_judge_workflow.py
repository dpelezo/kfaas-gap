"""The judge workflow is on demand, scorer side only, and keeps the key in the proxy."""

import pathlib
import re

WORKFLOW = pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows" / "judge.yml"
TEXT = WORKFLOW.read_text(encoding="utf-8")


def test_on_demand_only():
    head = TEXT.split("\njobs:\n")[0]
    assert re.search(r"(?m)^on:\n  workflow_dispatch:", head)
    assert not re.search(r"(?m)^  (push|pull_request|schedule):", head)


def test_the_key_reaches_only_the_proxy():
    assert TEXT.count("secrets.OPENROUTER_API_KEY") == 1
    assert "env -u OPENROUTER_API_KEY" in TEXT
    assert "LLM_API_KEY=held-by-proxy" in TEXT
    assert "OPENAI_BASE_URL=http://127.0.0.1:8787/api/v1" in TEXT


def test_the_evaluator_runs_without_correction_and_its_packages_are_pinned():
    assert "--no-correction" in TEXT
    install = TEXT.split("pip install", 1)[1].split("\n      - ", 1)[0]
    packages = re.findall(r"([a-z][a-z0-9-]*)(==[0-9.]+)?", install.replace("--quiet", ""))
    assert packages
    assert all(version for name, version in packages if name not in {"python", "dotenv"}), packages


def test_no_system_side_code_runs_here():
    assert "bench.system" not in TEXT
    assert "kfaas_gaps" not in TEXT


def test_actions_are_pinned_by_commit():
    uses = re.findall(r"uses: (\S+)", TEXT)
    assert uses
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)


def test_the_scorer_expects_every_candidate_in_the_matrix():
    names = re.findall(r"(?m)^          - name: (\S+)$", TEXT)
    expected = re.search(r"t0\.json \\\n\s+(\S+) >", TEXT)
    assert expected is not None
    assert names == expected.group(1).split(",")
    assert len(names) == 4


def test_judges_run_one_at_a_time_with_a_concurrency_input():
    assert "max-parallel: 1" in TEXT
    assert '--max-concurrent "$MAX_CONCURRENT"' in TEXT
    assert "max_concurrent must be a whole number from 1 to 4" in TEXT
