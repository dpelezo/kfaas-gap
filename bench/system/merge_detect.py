"""System side: finish a detect run that stopped early, by merging in a second run on what it left.

    python -I -m bench.system.merge_detect FAILED_IDS FIRST_DIR SECOND_DIR OUT_DIR
    python -I -m bench.system.merge_detect --remaining FAILED_IDS FIRST_DIR OUT_IDS

A detect run that stops (credit, a budget, failed calls) keeps every diagnosis it paid for. The
second form lists the failures it left undiagnosed; a second run with the same settings diagnoses
only those, and the first form merges the two into one output, as if one run had made it.

The merge refuses runs with different settings or checker models, a first run on other failures,
a second run on anything but what the first left, and any diagnosis made twice. The merged
summary sums the usage, keeps each run's own usage under "parts", and takes the second run's errors
and stop reason: it is complete only if every failure has a diagnosis.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from typing import Any


def _json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load(directory: str) -> tuple[dict, list[dict], list[dict]]:
    summary = _json(os.path.join(directory, "summary.json"))
    labels = _rows(os.path.join(directory, "labels.jsonl"))
    details = _rows(os.path.join(directory, "details.jsonl"))
    if [r["id"] for r in labels] != [r["id"] for r in details]:
        raise SystemExit(f"{directory}: labels and details don't list the same diagnoses")
    if len({r["id"] for r in labels}) != len(labels):
        raise SystemExit(f"{directory}: a failure is diagnosed twice")
    if summary.get("labelled") != len(labels):
        raise SystemExit(
            f"{directory}: the summary counts {summary.get('labelled')} diagnoses, the files {len(labels)}"
        )
    return summary, labels, details


def _failed(path: str) -> list[str]:
    failed = _json(path)
    ok = isinstance(failed, list) and all(isinstance(q, str) for q in failed)
    if not ok or len(set(failed)) != len(failed):
        raise SystemExit("FAILED_IDS must be a JSON list of distinct question IDs")
    return failed


def remaining(failed_path: str, first_dir: str) -> list[str]:
    """The failures the first run left undiagnosed, sorted."""
    failed = _failed(failed_path)
    summary, labels, _ = _load(first_dir)
    if summary.get("failed") != len(failed):
        raise SystemExit(
            f"the first run diagnosed a list of {summary.get('failed')} failures, not these {len(failed)}"
        )
    done = {r["id"] for r in labels}
    if not done <= set(failed):
        raise SystemExit("the first run diagnosed failures that aren't in this list")
    return sorted(set(failed) - done)


def merge(failed_path: str, first_dir: str, second_dir: str, out_dir: str) -> dict[str, Any]:
    failed = _failed(failed_path)
    left = remaining(failed_path, first_dir)
    first, first_labels, first_details = _load(first_dir)
    second, second_labels, second_details = _load(second_dir)
    if second.get("failed") != len(left):
        raise SystemExit(
            f"the second run had {second.get('failed')} failures, but the first left {len(left)}"
        )
    if not {r["id"] for r in second_labels} <= set(left):
        raise SystemExit("the second run diagnosed failures the first had already diagnosed, or others")
    errored = {e.get("id") for e in second.get("errors", [])}
    if not errored <= set(left):
        raise SystemExit("the second run lists errors for failures the first didn't leave")
    if first["settings"] != second["settings"]:
        raise SystemExit("the two runs' settings differ")
    if first["usage"]["model"] != second["usage"]["model"]:
        models = f"{first['usage']['model']} and {second['usage']['model']}"
        raise SystemExit(f"the checker models differ: {models}")
    labels, details = first_labels + second_labels, first_details + second_details
    parts = [first["usage"], second["usage"]]
    summary = {
        "failed": len(failed),
        "labelled": len(labels),
        "complete": len(labels) == len(failed),
        "stopped_reason": second.get("stopped_reason"),
        "errors": second.get("errors", []),
        "by_cause": dict(sorted(Counter(r["cause"] for r in labels).items())),
        "checks": sum(len(r["checks"]) for r in details),
        **(
            {"unverified_citations": sum(len(c["unverified"]) for r in details for c in r["checks"])}
            if "unverified_citations" in first
            else {}
        ),
        "questions_with_problems": sum(bool(r["problems"]) for r in details),
        "settings": first["settings"],
        "usage": {
            "model": first["usage"]["model"],
            **{
                k: sum(p.get(k) or 0 for p in parts)
                for k in ("calls", "prompt_tokens", "completion_tokens", "unconfirmed_tokens")
            },
            "cost_usd": round(sum(p.get("cost_usd") or 0.0 for p in parts), 6),
            "parts": parts,
        },
        "merged": {"first_labelled": len(first_labels), "second_labelled": len(second_labels)},
    }
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in (("labels.jsonl", labels), ("details.jsonl", details)):
        tmp = os.path.join(out_dir, name + ".part")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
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
        print(f"{len(left)} failures left undiagnosed")
        return
    if len(args) != 4:
        raise SystemExit(
            "usage: merge_detect FAILED_IDS FIRST_DIR SECOND_DIR OUT_DIR"
            ", or merge_detect --remaining FAILED_IDS FIRST_DIR OUT_IDS"
        )
    summary = merge(*args)
    print(f"merged: {summary['labelled']} of {summary['failed']} failures diagnosed")


if __name__ == "__main__":
    main()
