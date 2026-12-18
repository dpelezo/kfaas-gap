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
    return textwrap.dedent(body.split("<<'EOF'\n", 1)[1].split("\n          EOF", 1)[0])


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
