"""tools/mcp_lineage.py: one chain of paid runs per split."""

import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mcp_lineage", ROOT / "tools" / "mcp_lineage.py")
assert _spec
assert _spec.loader
lineage = importlib.util.module_from_spec(_spec)
sys.modules["mcp_lineage"] = lineage  # dataclasses look their module up
_spec.loader.exec_module(lineage)
Run = lineage.Run


def test_a_first_paid_run_is_admitted_only_when_none_has_spent():
    assert lineage.admit([], None) == "the split's first paid run"
    assert (
        lineage.admit([Run(5, False, False)], None) == "the split's first paid run"
    )  # failed before spending
    with pytest.raises(SystemExit, match="nothing to resume"):
        lineage.admit([], 5)


def test_after_a_spent_run_only_a_resume_of_the_chains_end_is_admitted():
    runs = [Run(5, True, True), Run(8, True, True), Run(9, False, False)]
    assert lineage.admit(runs, 8) == "resuming run 8, the end of the chain"
    with pytest.raises(SystemExit, match="can only resume run 8"):
        lineage.admit(runs, None)  # a second fresh run
    with pytest.raises(SystemExit, match="can only resume run 8"):
        lineage.admit(runs, 5)  # an older source, already resumed by 8


def test_a_run_that_spent_without_a_record_stops_the_chain():
    with pytest.raises(SystemExit, match="run 8 may have spent"):
        lineage.admit([Run(5, True, True), Run(8, True, False)], 5)
    with pytest.raises(SystemExit, match="run 8 may have spent"):
        lineage.chain_end([Run(8, True, False)])


def _api(runs):
    """A stand-in for the GitHub API: {id: (title, step started, artifact names)}."""

    def get(path):
        if path.startswith("workflows/"):
            return {"workflow_runs": [{"id": i, "display_title": t} for i, (t, _, _) in runs.items()]}
        run_id = int(path.split("/")[1])
        title, started, names = runs[run_id]
        if path.endswith("/jobs"):
            steps = [
                {"name": "Run the MCP session", "started_at": "t" if started else None, "conclusion": None}
            ]
            return {"jobs": [{"steps": steps}]}
        return {"artifacts": [{"name": n, "expired": False} for n in names]}

    return get


def test_the_command_reads_the_split_runs_and_prints_the_chain_end(capsys):
    runs = {
        5: ("detect-mcp mcp-search-first tuning dry_run=false", True, ["detector-mcp"]),
        6: ("detect-mcp mcp-search-first tuning dry_run=true", True, ["detector-mcp"]),  # a dry run
        7: ("detect-mcp mcp-search-first held_out dry_run=false", True, ["detector-mcp"]),  # another split
        9: ("detect-mcp mcp-search-first tuning dry_run=false", False, []),
    }
    lineage.main(["latest", "mcp-search-first", "tuning", "99"], get=_api(runs))
    assert capsys.readouterr().out.strip() == "5"
    lineage.main(["admit", "mcp-search-first", "tuning", "99", "5"], get=_api(runs))
    assert "resuming run 5" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="can only resume"):
        lineage.main(["admit", "mcp-search-first", "tuning", "5", ""], get=_api({**runs, 3: runs[5]}))
    with pytest.raises(SystemExit, match="usage"):
        lineage.main(["latest", "tuning", "99"], get=_api(runs))


def test_each_condition_keeps_its_own_chain(capsys):
    runs = {
        4: ("detect-mcp tuning dry_run=false", True, ["detector-mcp"]),  # the first condition, untitled then
        8: ("detect-mcp mcp-v0.1.0 tuning dry_run=false", True, ["detector-mcp"]),
    }
    # the first condition's spent tuning runs don't block the second's first paid run
    lineage.main(["admit", "mcp-search-first", "tuning", "99"], get=_api(runs))
    assert "first paid run" in capsys.readouterr().out
    # the first condition's chain, old title included, ends at its latest run
    lineage.main(["latest", "mcp-v0.1.0", "tuning", "99"], get=_api(runs))
    assert capsys.readouterr().out.strip() == "8"
    with pytest.raises(SystemExit, match="nothing to resume"):
        lineage.main(["admit", "mcp-search-first", "tuning", "99", "8"], get=_api(runs))
