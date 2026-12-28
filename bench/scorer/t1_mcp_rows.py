"""Scorer side: T1 through the MCP server, per question, beside the T1 detector on the same failures.

    python -m bench.scorer.t1_mcp_rows CAUSES_JSONL MCP_DETAILS_JSONL T1_LABELS_JSONL OUT_JSON

CAUSES_JSONL is bench.scorer.causes's output for the MCP run (the true causes);
MCP_DETAILS_JSONL is bench/system/mcp_detect.py's details.jsonl; T1_LABELS_JSONL is the T1
detector's labels.jsonl for the same agent and evaluate runs. For every scored failure it writes
the true cause, the MCP outcome and cause, how many passages the assistant named and how many tool
calls it made, and the T1 detector's cause; then the question-by-question comparison (right in
both, gained, lost, wrong in both), and agreement by question type with 95% intervals.

The rows name questions by opaque ID only. Question types appear only as totals, never beside an
ID, and no gold document is named, so the output can go in a public log.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

from bench.scorer.stats import fmt, wilson


def _jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def breakdown(causes: list[dict], details: list[dict], t1_labels: list[dict]) -> dict:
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
                "named": len(d.get("named") or []),
                "named_only_retrieved": bool(d.get("named")) and all(p.startswith("A") for p in d["named"]),
                "calls": d.get("calls"),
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
    parser.add_argument("mcp_details")
    parser.add_argument("t1_labels")
    parser.add_argument("out")
    args = parser.parse_args(argv)
    out = breakdown(_jsonl(args.causes), _jsonl(args.mcp_details), _jsonl(args.t1_labels))
    tmp = args.out + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, args.out)
    print(f"MCP {out['mcp']['text']}, T1 {out['t1']['text']}: {out['compare']}")


if __name__ == "__main__":
    main()
