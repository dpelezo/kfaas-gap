"""The evaluate workflow is on demand, scorer side only, judges with T0's winner on tuning only,
and keeps the key in the proxy."""

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = (ROOT / ".github" / "workflows" / "evaluate.yml").read_text(encoding="utf-8")


def test_on_demand_only():
    head = TEXT.split("\njobs:\n")[0]
    assert re.search(r"(?m)^on:\n  workflow_dispatch:", head)
    assert not re.search(r"(?m)^  (push|pull_request|schedule):", head)


def test_the_judge_is_the_one_t0_chose():
    t0 = json.loads((ROOT / "bench" / "results" / "t0.json").read_text(encoding="utf-8"))
    assert f"JUDGE_MODEL: {t0['decision']['model']}" in TEXT


def test_tuning_only():
    assert "SPLIT: tuning" in TEXT
    assert "held_out" not in TEXT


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
