"""System side: resume a T1-through-MCP run that stopped early, by merging in a second run on its
unfinished failures (bench/plan.md: an incomplete run is resumed only for those, with identical code
and settings).

    python -I -m bench.system.merge_mcp --remaining FAILED_IDS FIRST_DIR OUT_IDS
    python -I -m bench.system.merge_mcp FAILED_IDS FIRST_DIR SECOND_DIR OUT_DIR

The first form lists the first run's unfinished failures (provider_error, budget_stop), only if
that run is incomplete: a complete run is never resumed, so nothing is re-run to change a score.
A second run of bench/system/mcp_detect.py on exactly those, with the same settings, then merges
into one output, as if one run had made it: every other row is the first run's, unchanged.

The merge refuses runs with different settings, a first run on other failures or that's complete,
a second run on anything but what the first left, and files whose labels the summary doesn't name.
The merged summary sums the usage, keeps each run's under "parts", and takes the second run's stop
reason; it is complete under the same rule as one run (at most 5% unfinished).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from typing import Any

from bench.system.mcp_detect import FINAL, UNFINISHED, UNFINISHED_SHARE, WRONG, _spread


def _json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load(directory: str) -> tuple[dict, list[dict], list[dict]]:
    summary = _json(os.path.join(directory, "summary.json"))
    with open(os.path.join(directory, "labels.jsonl"), "rb") as fh:
        if summary.get("labels_sha256") != hashlib.sha256(fh.read()).hexdigest():
            raise SystemExit(f"{directory}: the summary doesn't name these labels")
    labels = _rows(os.path.join(directory, "labels.jsonl"))
    details = _rows(os.path.join(directory, "details.jsonl"))
    if [r["id"] for r in labels] != [r["id"] for r in details]:
        raise SystemExit(f"{directory}: labels and details don't list the same failures")
    if len({r["id"] for r in labels}) != len(labels) or summary.get("failures") != len(labels):
        raise SystemExit(
            f"{directory}: the summary counts {summary.get('failures')} failures, the files {len(labels)}"
        )
    return summary, labels, details


def _failed(path: str) -> list[str]:
    failed = _json(path)
    if not (isinstance(failed, list) and all(isinstance(q, str) for q in failed)) or len(set(failed)) != len(
        failed
    ):
        raise SystemExit("FAILED_IDS must be a JSON list of distinct question IDs")
    return failed


def remaining(failed_path: str, first_dir: str) -> list[str]:
    """The first run's unfinished failures, sorted. Refused for a complete run."""
    failed = _failed(failed_path)
    summary, labels, details = _load(first_dir)
    if {r["id"] for r in labels} != set(failed):
        raise SystemExit("the first run diagnosed another list of failures")
    if summary.get("complete") is not False:
        raise SystemExit(
            "the first run is complete: it isn't resumed, so nothing is re-run to change a score"
        )
    left = sorted(r["id"] for r in details if r["outcome"] in UNFINISHED)
    if not left:
        raise SystemExit("the first run has no unfinished failures")
    return left


def merge(failed_path: str, first_dir: str, second_dir: str, out_dir: str) -> dict[str, Any]:
    failed = _failed(failed_path)
    left = remaining(failed_path, first_dir)
    first, first_labels, first_details = _load(first_dir)
    second, second_labels, second_details = _load(second_dir)
    if sorted(r["id"] for r in second_labels) != left:
        raise SystemExit("the second run diagnosed other failures than the first left unfinished")
    if first["settings"] != second["settings"]:
        differ = sorted(
            k
            for k in {*first["settings"], *second["settings"]}
            if first["settings"].get(k) != second["settings"].get(k)
        )
        raise SystemExit(f"the two runs' settings differ: {', '.join(differ)}")
    if first["dry_run"] or second["dry_run"]:
        raise SystemExit("dry runs aren't resumed")
    done = [f for f in FINAL if os.path.exists(os.path.join(out_dir, f))]
    if done:
        raise SystemExit(f"{out_dir} already holds a run's {done[0]}: use an empty folder")
    redone = {r["id"]: r for r in second_labels}
    redone_details = {r["id"]: r for r in second_details}
    labels = [redone.get(r["id"], r) for r in first_labels]
    details = [redone_details.get(r["id"], r) for r in first_details]
    outcomes = Counter(r["outcome"] for r in details)
    unfinished = sum(outcomes[o] for o in UNFINISHED)
    parts = [first["usage"], second["usage"]]
    usage = {
        "model": first["usage"]["model"],
        **{
            k: sum(p.get(k) or 0 for p in parts)
            for k in ("calls", "prompt_tokens", "completion_tokens", "unconfirmed_tokens")
        },
        "cost_usd": round(sum(p.get("cost_usd") or 0.0 for p in parts), 6),
        "parts": [p for part in parts for p in (part.get("parts") or [part])],  # flat, however many resumes
    }
    text = "".join(json.dumps(r) + "\n" for r in labels)
    spread_rows = [r for r in details if "calls" in r and r["outcome"] not in ("left_out", "budget_stop")]
    summary = {
        "complete": unfinished <= UNFINISHED_SHARE * len(failed),
        "stopped_reason": second.get("stopped_reason"),
        "dry_run": False,
        "failures": len(failed),
        "outcomes": {o: outcomes[o] for o in ("labelled", *WRONG, *UNFINISHED)},
        "unfinished": unfinished,
        "by_cause": dict(Counter(r["cause"] for r in labels)),
        "labels_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "per_failure": _spread(spread_rows),
        "settings": first["settings"],
        "seconds": round((first.get("seconds") or 0) + (second.get("seconds") or 0), 1),
        "max_memory_mb": max(first.get("max_memory_mb") or 0, second.get("max_memory_mb") or 0),
        "token_note": first.get("token_note"),
        "usage": usage,
        "merged": {
            "resumed": len(left),
            "runs": [*first.get("merged", {}).get("runs", [first_dir]), second_dir],
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    for name, body in (
        ("labels.jsonl", text),
        ("details.jsonl", "".join(json.dumps(r) + "\n" for r in details)),
    ):
        tmp = os.path.join(out_dir, name + ".part")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.replace(tmp, os.path.join(out_dir, name))
    with open(os.path.join(out_dir, "summary.json.part"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    os.replace(os.path.join(out_dir, "summary.json.part"), os.path.join(out_dir, "summary.json"))
    return summary


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 4 and args[0] == "--remaining":
        left = remaining(args[1], args[2])
        with open(args[3], "w", encoding="utf-8") as fh:
            json.dump(left, fh)
        print(f"{len(left)} unfinished failures to resume")
        return
    if len(args) != 4:
        raise SystemExit(
            "usage: merge_mcp FAILED_IDS FIRST_DIR SECOND_DIR OUT_DIR"
            ", or merge_mcp --remaining FAILED_IDS FIRST_DIR OUT_IDS"
        )
    summary = merge(*args)
    print(
        f"merged: {summary['unfinished']} of {summary['failures']} unfinished, complete {summary['complete']}"
    )


if __name__ == "__main__":
    main()
