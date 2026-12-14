"""Scorer side: why the detector got each failed question right or wrong (T1, per question).

    python -m bench.scorer.t1_rows QUESTIONS_JSONL CAUSES_JSONL DETECTOR_DETAILS_JSONL OUT_JSON

CAUSES_JSONL is bench.scorer.causes's output (the true causes); DETECTOR_DETAILS_JSONL is the
detector's details.jsonl (the batches it checked, by document ID). For every failed question it
writes the true cause, the detector's cause, and where the gold documents were in the detector's
search: never shown to its checker, shown in some batch but not cited, or cited.

The output names questions by their opaque IDs and counts gold documents; it never lists gold
document IDs, so it can go in a public log. A gold ID counts as shown if any file with that ID
was shown, as in causes.py.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter


def _jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def where_gold(gold: set[str], checks: list[dict]) -> str:
    """Where the gold documents got to: "cited", "shown" (to the checker, not cited) or "never shown"."""
    shown = {d for c in checks for d in c["doc_ids"]}
    cited = {d for c in checks for d in c["evidence"] + c["partial"]}
    if gold and gold <= cited:
        return "cited"
    if gold & shown:
        return "shown" if gold <= shown else "partly shown"
    return "never shown"


def rows(questions: list[dict], causes: list[dict], details: list[dict]) -> list[dict]:
    gold_of = {q["question_id"]: set(q.get("expected_doc_ids") or []) for q in questions}
    detail_of: dict[str, dict] = {}
    for d in details:
        if d["id"] in detail_of:
            raise SystemExit(f"two detector details for {d['id']}")
        detail_of[d["id"]] = d
    out = []
    for c in causes:
        if c["cause"] is None:
            continue
        d = detail_of.get(c["id"])
        if d is None:
            raise SystemExit(f"the detector has no details for failed question {c['id']}")
        gold = gold_of[c["question_id"]]
        checks = d["checks"]
        answered = next((ch for ch in checks if ch["contains_answer"]), None)
        out.append(
            {
                "id": c["id"],
                "question_type": c["question_type"],
                "true_cause": c["cause"],
                "detector_cause": d["cause"],
                "agree": c["cause"] == d["cause"],
                "gold_documents": len(gold),
                "gold_not_retrieved": c["gold_not_retrieved"],
                "gold": where_gold(gold, checks),
                "batches": {
                    "retrieved": sum(ch["stage"] == "retrieved" for ch in checks),
                    "deeper": sum(ch["stage"] == "deeper" for ch in checks),
                },
                "answered_at": answered["stage"] if answered else None,
                "evidence_gold": len(set(d["evidence"]) & gold),
                "evidence_other": len(set(d["evidence"]) - gold),
            }
        )
    return out


def summary(table: list[dict]) -> dict:
    by: Counter = Counter((r["true_cause"], r["detector_cause"], r["gold"]) for r in table)
    return {
        "failed": len(table),
        "agree": sum(r["agree"] for r in table),
        "by_cause_and_gold": {f"{t} -> {p}, gold {g}": n for (t, p, g), n in sorted(by.items())},
        "answered_with_no_gold_cited": sum(
            r["answered_at"] is not None and r["evidence_gold"] == 0 for r in table
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="T1 per question: where the gold documents got to.")
    parser.add_argument("questions")
    parser.add_argument("causes")
    parser.add_argument("details")
    parser.add_argument("out")
    args = parser.parse_args(argv)
    table = rows(_jsonl(args.questions), _jsonl(args.causes), _jsonl(args.details))
    result = {"summary": summary(table), "rows": table}
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
