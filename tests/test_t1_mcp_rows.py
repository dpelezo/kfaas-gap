"""bench/scorer/t1_mcp_rows.py and its workflow."""

import json
import pathlib

import pytest
from bench.scorer.t1_mcp_rows import breakdown, main

ROOT = pathlib.Path(__file__).resolve().parents[1]

CAUSES = [
    {"id": "q_a", "question_id": "secret-1", "question_type": "simple", "cause": "retrieval"},
    {"id": "q_b", "question_id": "secret-2", "question_type": "simple", "cause": "retrieval"},
    {"id": "q_c", "question_id": "secret-3", "question_type": "multi", "cause": "model"},
    {"id": "q_d", "question_id": "secret-4", "question_type": "multi", "cause": None},  # judged right
]
DETAILS = [
    {"id": "q_a", "outcome": "labelled", "cause": "retrieval", "named": ["B1"], "calls": 3},
    {"id": "q_b", "outcome": "labelled", "cause": "model", "named": ["A1", "A2"], "calls": 2},
    {"id": "q_c", "outcome": "refused_report", "cause": "none", "named": [], "calls": 4},
]
T1 = [
    {"id": "q_a", "cause": "missing_knowledge"},
    {"id": "q_b", "cause": "retrieval"},
    {"id": "q_c", "cause": "model"},
]


def test_each_failure_beside_the_t1_detector():
    out = breakdown(CAUSES, DETAILS, T1)
    assert out["failed"] == 3
    assert out["mcp"]["agreement"] == 1
    assert out["t1"]["agreement"] == 2
    assert out["compare"] == {"right in both": 0, "gained": 1, "lost": 2, "wrong in both": 0}
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["q_b"]["named_only_retrieved"]
    assert not rows["q_a"]["named_only_retrieved"]
    assert out["mcp_by_truth"]["model -> none (refused_report)"] == 1
    assert out["by_type"] == {"multi": "0/1 (0%; 95% CI 0% to 79%)", "simple": "1/2 (50%; 95% CI 9% to 91%)"}


def test_the_output_names_no_benchmark_question_and_no_type_beside_an_id(tmp_path):
    paths = []
    for name, rows in (("causes", CAUSES), ("details", DETAILS), ("t1", T1)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        paths.append(str(path))
    out = tmp_path / "rows.json"
    main([*paths, str(out)])
    text = out.read_text()
    assert "secret-" not in text
    assert all("question_type" not in r and "simple" not in json.dumps(r) for r in json.loads(text)["rows"])


def test_a_failure_missing_from_either_run_is_refused():
    with pytest.raises(SystemExit, match="no MCP detail or T1 label"):
        breakdown(CAUSES, DETAILS[:2], T1)


def test_the_workflow_is_free_on_demand_and_pinned():
    import re

    text = (ROOT / ".github" / "workflows" / "t1-mcp-rows.yml").read_text()
    assert re.search(r"(?m)^on:\n  workflow_dispatch:", text)
    assert "secrets." not in text  # no model key, no split key
    uses = re.findall(r"uses: (\S+)", text)
    assert uses
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)
    assert "bench.scorer.t1_mcp_rows" in text
