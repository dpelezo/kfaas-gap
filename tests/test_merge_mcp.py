"""Resuming a T1-through-MCP run on its unfinished failures (bench/system/merge_mcp.py)."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

pytest.importorskip("mcp")

from bench.system import mcp_detect, merge_mcp  # noqa: E402
from tests.test_mcp_detect import _client, _fake, _naming, _read, _setup, run  # noqa: E402


def _stopping(after: int):
    """A client whose budget is spent after `after` model steps."""
    client = _client(_fake(_naming("A1")))
    real, seen = client.step, []

    def step(messages, tools):
        seen.append(1)
        if len(seen) > after:
            raise mcp_detect.BudgetExceededError("token budget spent")
        return real(messages, tools)

    client.step = step  # type: ignore[method-assign]
    return client


def _first(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    ids = tmp_path / "failed.json"
    ids.write_text(json.dumps(failed))
    first = str(tmp_path / "first")
    summary = run(traces, failed, corpus, first, _stopping(3), 8)  # q1's three steps, then the stop
    return corpus, traces, failed, str(ids), first, summary


def test_an_incomplete_run_resumes_only_its_unfinished_failures(tmp_path):
    corpus, traces, failed, ids, first, summary = _first(tmp_path)
    assert not summary["complete"]
    assert summary["outcomes"]["budget_stop"] == 1
    left = merge_mcp.remaining(ids, first)
    assert left == ["q2"]
    second = str(tmp_path / "second")
    run(traces, left, corpus, second, _client(_fake(_naming("B1"))), 8)
    out = str(tmp_path / "merged")
    merged = merge_mcp.merge(ids, first, second, out)
    assert merged["complete"]
    assert merged["unfinished"] == 0
    assert merged["outcomes"]["labelled"] == 2
    causes = {r["id"]: r["cause"] for r in _read(out, "labels.jsonl")}
    assert causes == {"q1": "model", "q2": "retrieval"}  # q1 is the first run's row, unchanged
    with open(os.path.join(out, "labels.jsonl"), "rb") as fh:
        assert merged["labels_sha256"] == hashlib.sha256(fh.read()).hexdigest()
    first_usage = json.load(open(os.path.join(first, "summary.json")))["usage"]  # noqa: SIM115
    assert merged["usage"]["calls"] == first_usage["calls"] + 3
    assert len(merged["usage"]["parts"]) == 2
    assert merged["merged"] == {"resumed": 1, "runs": [first, second]}
    assert merged["settings"] == summary["settings"]


def test_a_complete_run_is_never_resumed(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    ids = tmp_path / "failed.json"
    ids.write_text(json.dumps(failed))
    done = str(tmp_path / "done")
    run(traces, failed, corpus, done, _client(_fake(_naming("A1"))), 8)
    with pytest.raises(SystemExit, match="complete"):
        merge_mcp.remaining(str(ids), done)


def test_the_merge_refuses_what_doesnt_fit(tmp_path):
    corpus, traces, failed, ids, first, _ = _first(tmp_path)
    wrong_ids = str(tmp_path / "wrong-ids")
    run(traces, ["q1"], corpus, wrong_ids, _client(_fake(_naming("A1"))), 8)
    with pytest.raises(SystemExit, match="other failures"):
        merge_mcp.merge(ids, first, wrong_ids, str(tmp_path / "o1"))
    other_limit = str(tmp_path / "other-limit")
    run(traces, ["q2"], corpus, other_limit, _client(_fake(_naming("A1"))), 9)
    with pytest.raises(SystemExit, match="settings differ: max_calls"):
        merge_mcp.merge(ids, first, other_limit, str(tmp_path / "o2"))
    with open(os.path.join(first, "labels.jsonl"), "a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(SystemExit, match="doesn't name this labels.jsonl"):
        merge_mcp.remaining(ids, first)


def test_the_command_lists_the_remaining_ids(tmp_path, capsys):
    _, _, _, ids, first, _ = _first(tmp_path)
    out = tmp_path / "left.json"
    merge_mcp.main(["--remaining", ids, first, str(out)])
    assert json.loads(out.read_text()) == ["q2"]
    assert "1 unfinished" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="usage"):
        merge_mcp.main(["only", "two"])


def _edit_summary(directory, **changes):
    path = os.path.join(directory, "summary.json")
    summary = json.load(open(path))  # noqa: SIM115
    for key, value in changes.items():
        summary[key] = value
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh)


def test_details_from_another_run_are_refused(tmp_path):
    _, _, _, ids, first, _ = _first(tmp_path)
    with open(os.path.join(first, "details.jsonl"), "a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(SystemExit, match="this details.jsonl"):
        merge_mcp.remaining(ids, first)


def test_a_run_with_unaccounted_cost_or_a_dry_run_isnt_resumed(tmp_path):
    _, _, _, ids, first, summary = _first(tmp_path)
    _edit_summary(first, usage={**summary["usage"], "budget_unenforceable": "no usable cost"})
    with pytest.raises(SystemExit, match="wasn't accounted for"):
        merge_mcp.remaining(ids, first)
    _edit_summary(first, usage=summary["usage"], dry_run=True)
    with pytest.raises(SystemExit, match="dry runs"):
        merge_mcp.remaining(ids, first)


def test_unconfirmed_dollars_carry_across_merges(tmp_path):
    corpus, traces, _, ids, first, summary = _first(tmp_path)
    _edit_summary(first, usage={**summary["usage"], "unconfirmed_cost_usd": 0.2})
    second = str(tmp_path / "second")
    run(traces, ["q2"], corpus, second, _client(_fake(_naming("B1"))), 8)
    merged = merge_mcp.merge(ids, first, second, str(tmp_path / "merged"))
    assert merged["usage"]["unconfirmed_cost_usd"] == 0.2
    assert merged["per_failure_note"].startswith("each failure's last attempt")


def test_outcome_and_unfinished_counts_must_match_the_details(tmp_path):
    _, _, _, ids, first, summary = _first(tmp_path)
    _edit_summary(first, unfinished=0)
    with pytest.raises(SystemExit, match="unfinished count"):
        merge_mcp.remaining(ids, first)
    for outcomes in ({}, None, {**summary["outcomes"], "labelled": 2}):
        _edit_summary(first, unfinished=summary["unfinished"], outcomes=outcomes)
        with pytest.raises(SystemExit, match="outcomes aren't the summary's"):
            merge_mcp.remaining(ids, first)


def test_an_unknown_outcome_is_refused(tmp_path):
    _, _, _, ids, first, _ = _first(tmp_path)
    path = os.path.join(first, "details.jsonl")
    rows = [json.loads(line) for line in open(path)]  # noqa: SIM115
    rows[0]["outcome"] = "gremlins"
    text = "".join(json.dumps(r) + "\n" for r in rows)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    _edit_summary(first, details_sha256=hashlib.sha256(text.encode()).hexdigest())
    with pytest.raises(SystemExit, match="isn't one: 'gremlins'"):
        merge_mcp.remaining(ids, first)
