"""Scorer side: T1 through the MCP server, per question, beside the T1 detector on the same failures.

    python -m bench.scorer.t1_mcp_rows CAUSES_JSONL MCP_DIR T1_DIR TRACES_JSONL OUT_JSON

CAUSES_JSONL is bench.scorer.causes's output for the MCP run (the true causes), with its
causes.summary.json beside it, whose T1 count must match; TRACES_JSONL is the agent run's traces,
which the MCP run must have read, on the sealed corpus; MCP_DIR is
bench/system/mcp_detect.py's output (summary.json, labels.jsonl, details.jsonl); T1_DIR is the T1
detector's (summary.json, labels.jsonl), for the same agent and evaluate runs. Both runs must be
complete, the MCP files the ones its summary names, and no input may list a question twice.

For every scored failure it writes the true cause, the MCP outcome and cause, how many passages
the assistant named and how many tool calls it made, and the T1 detector's cause; then the
question-by-question comparison (right in both, gained, lost, wrong in both), and agreement by
question type with 95% intervals.

Provenance: the MCP run is bound to the traces by its summary. The T1 detector's files and
causes.jsonl record no traces of their own (the T1 runs predate that), so the command can't prove
they come from the same agent and evaluate runs; .github/workflows/t1-mcp-rows.yml does, from both
runs' logs of their source runs, and is how results are made. Run directly, the operator vouches
for them (AGENTS.md: the benchmark tools are run by one trusted operator).

The rows name questions by opaque ID only. Question types appear only as totals, never beside an
ID, and no gold document is named, so the output can go in a public log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

from bench.scorer.causes import SEALED_CORPUS_SHA256
from bench.scorer.stats import fmt, wilson


def _jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _unique(rows: list[dict], what: str) -> None:
    seen = Counter(r["id"] for r in rows)
    twice = sorted(i for i, n in seen.items() if n > 1)
    if twice:
        raise SystemExit(f"{what} lists {twice[0]} more than once")


def _sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_causes(path: str) -> list[dict]:
    """The true causes, only with their summary beside them and every scored failure there."""
    summary_path = os.path.join(os.path.dirname(os.path.abspath(path)), "causes.summary.json")
    if not os.path.exists(summary_path):
        raise SystemExit(f"the true causes need their causes.summary.json beside them, at {summary_path}")
    with open(summary_path, encoding="utf-8") as fh:
        summary = json.load(fh)
    causes = _jsonl(path)
    scored = sum(r["cause"] is not None for r in causes)
    if (summary.get("t1") or {}).get("failed") != scored:
        raise SystemExit(
            f"causes.jsonl scores {scored} failures, its summary {(summary.get('t1') or {}).get('failed')}"
        )
    return causes


def load_mcp(directory: str, traces: str) -> list[dict]:
    """The MCP run's details, only from a complete run whose summary names these files, these
    traces and the sealed corpus."""
    with open(os.path.join(directory, "summary.json"), encoding="utf-8") as fh:
        summary = json.load(fh)
    settings = summary.get("settings") or {}
    if settings.get("corpus_sha256") != SEALED_CORPUS_SHA256:
        raise SystemExit("the MCP run wasn't on the sealed corpus")
    if settings.get("traces_sha256") != _sha256(traces):
        raise SystemExit("the MCP run read other traces than these")
    if summary.get("complete") is not True or summary.get("dry_run"):
        raise SystemExit("the MCP run isn't a complete paid run: not broken down")
    for name, key in (("labels.jsonl", "labels_sha256"), ("details.jsonl", "details_sha256")):
        with open(os.path.join(directory, name), "rb") as fh:
            if summary.get(key) != hashlib.sha256(fh.read()).hexdigest():
                raise SystemExit(f"the MCP summary doesn't name this {name}")
    details = _jsonl(os.path.join(directory, "details.jsonl"))
    if summary.get("failures") != len(details):
        raise SystemExit(
            f"the MCP summary counts {summary.get('failures')} failures, details.jsonl {len(details)}"
        )
    return details


def load_t1(directory: str) -> list[dict]:
    """The T1 detector's labels, only from a complete run."""
    with open(os.path.join(directory, "summary.json"), encoding="utf-8") as fh:
        summary = json.load(fh)
    labels = _jsonl(os.path.join(directory, "labels.jsonl"))
    if summary.get("complete") is not True or summary.get("labelled") != len(labels):
        raise SystemExit("the T1 detector run isn't complete, or its labels aren't all there")
    return labels


def breakdown(causes: list[dict], details: list[dict], t1_labels: list[dict]) -> dict:
    for rows, what in (
        (causes, "the true causes"),
        (details, "the MCP details"),
        (t1_labels, "the T1 labels"),
    ):
        _unique(rows, what)
    scored = [r for r in causes if r["cause"] is not None]
    mcp = {d["id"]: d for d in details}
    t1 = {r["id"]: r["cause"] for r in t1_labels}
    missing = [r["id"] for r in scored if r["id"] not in mcp or r["id"] not in t1]
    if missing:
        raise SystemExit(
            f"{len(missing)} scored failures have no MCP detail or T1 label, for example {missing[0]}"
        )
    rows, compare, by_type = [], Counter(), defaultdict(lambda: [0, 0])
    for r in sorted(scored, key=lambda r: r["id"]):
        d = mcp[r["id"]]
        # a group of the same question shares one conversation: its passages are on the first member
        named = (mcp.get(d.get("same_as"), d) if d.get("same_as") not in (None, r["id"]) else d).get(
            "named"
        ) or []
        mcp_right, t1_right = d["cause"] == r["cause"], t1[r["id"]] == r["cause"]
        compare[
            {(True, True): "right in both", (True, False): "gained", (False, True): "lost"}.get(
                (mcp_right, t1_right), "wrong in both"
            )
        ] += 1
        by_type[r["question_type"]][0] += mcp_right
        by_type[r["question_type"]][1] += 1
        rows.append(
            {
                "id": r["id"],
                "true": r["cause"],
                "mcp": d["cause"],
                "outcome": d["outcome"],
                "named": len(named),
                "named_only_retrieved": bool(named) and all(p.startswith("A") for p in named),
                "calls": d.get("calls"),  # on the conversation's first member only
                "shares_conversation_with": d["same_as"] if d.get("same_as") not in (None, r["id"]) else None,
                "t1": t1[r["id"]],
            }
        )
    n = len(rows)
    right = sum(r["mcp"] == r["true"] for r in rows)
    t1_right = sum(r["t1"] == r["true"] for r in rows)
    lo, hi = wilson(right, n)
    return {
        "failed": n,
        "mcp": {"agreement": right, "text": fmt(right, n), "ci95": [round(lo, 4), round(hi, 4)]},
        "t1": {"agreement": t1_right, "text": fmt(t1_right, n)},
        "compare": {k: compare[k] for k in ("right in both", "gained", "lost", "wrong in both")},
        "mcp_by_truth": dict(Counter(f"{r['true']} -> {r['mcp']} ({r['outcome']})" for r in rows)),
        "by_type": {t: fmt(a, m) for t, (a, m) in sorted(by_type.items())},
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("causes")
    parser.add_argument("mcp_dir")
    parser.add_argument("t1_dir")
    parser.add_argument("traces")
    parser.add_argument("out")
    args = parser.parse_args(argv)
    out = breakdown(load_causes(args.causes), load_mcp(args.mcp_dir, args.traces), load_t1(args.t1_dir))
    tmp = args.out + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, args.out)
    print(f"MCP {out['mcp']['text']}, T1 {out['t1']['text']}: {out['compare']}")


if __name__ == "__main__":
    main()
