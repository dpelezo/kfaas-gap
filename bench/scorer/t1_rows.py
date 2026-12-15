"""Scorer side: why the detector got each failed question right or wrong (T1, per question).

    python -m bench.scorer.t1_rows QUESTIONS_JSONL CAUSES_JSONL DETECTOR_DETAILS_JSONL OUT_JSON

CAUSES_JSONL is bench.scorer.causes's output (the true causes); DETECTOR_DETAILS_JSONL is the
detector's details.jsonl (the batches it checked, by document ID). For every failed question it
writes the true cause, the detector's cause, and where the gold documents were in the detector's
search: how many were shown to its checker and how many it cited (as evidence or partial).

The detector diagnoses every question the evaluator judged wrong; causes.py leaves out a few
(High Level, disputed), so details may hold more IDs than the failed questions. Those extras are
counted, not refused.

The output names questions by their opaque IDs and counts gold documents; it never lists gold
document IDs, so it can go in a public log. A gold ID counts as shown if any file with that ID
was shown, as in causes.py.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter


def _jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def gold_counts(gold: set[str], checks: list[dict]) -> tuple[int, int]:
    """How many gold documents the checker was shown, and how many it cited (evidence or partial)."""
    shown = {d for c in checks for d in c["doc_ids"]}
    cited = {d for c in checks for d in c["evidence"] + c["partial"]}
    return len(gold & shown), len(gold & cited & shown)


# the detector's problem notes, as kinds; anything else is counted, never printed
_PROBLEMS = re.compile(
    r"(retrieved|deeper|complete) check reply was not the requested JSON"
    r"|(retrieved|deeper) check cited ids it wasn't shown, or not as a list"
    r"|(retrieved|deeper) check said yes without citing a document it was shown"
    r"|complete check named ids it wasn't shown as new, or not as a list"
    r"|complete check call failed"
    r"|rewrite call failed"
    r"|rewrite reply was not the requested JSON"
    r"|empty passage; searched with the question"
)


def problem_kinds(problems: object) -> list[str]:
    """The detector's notes as known kinds; an unknown note becomes "other", so no free text
    reaches a public log."""
    if problems is None:
        return []
    if not isinstance(problems, list):
        raise SystemExit("a detector detail's problems isn't a list")
    return [p if isinstance(p, str) and _PROBLEMS.fullmatch(p) else "other" for p in problems]


def where_gold(gold: set[str], checks: list[dict]) -> str:
    """One label: no gold, never shown, or shown (partly or all) with none, some or all cited."""
    if not gold:
        return "no gold"
    shown, cited = gold_counts(gold, checks)
    if shown == 0:
        return "never shown"
    if cited == len(gold):
        return "all cited"
    if cited:
        return "some cited"
    return "all shown, none cited" if shown == len(gold) else "partly shown, none cited"


def rows(questions: list[dict], causes: list[dict], details: list[dict]) -> list[dict]:
    gold_of = {}
    for q in questions:
        if "expected_doc_ids" not in q:
            raise SystemExit(f"question {q.get('question_id')} has no expected_doc_ids")
        gold_of[q["question_id"]] = set(q["expected_doc_ids"] or [])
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
        shown, cited = gold_counts(gold, checks)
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
                "gold_shown": shown,
                "gold_cited": cited,
                "gold": where_gold(gold, checks),
                "batches": {
                    "retrieved": sum(ch["stage"] == "retrieved" for ch in checks),
                    "deeper": sum(ch["stage"] == "deeper" for ch in checks),
                    "complete": sum(ch["stage"] == "complete" for ch in checks),
                },
                "answered_at": answered["stage"] if answered else None,
                "evidence_gold": len(set(d["evidence"]) & gold),
                "problems": problem_kinds(d.get("problems")),
                "evidence_other": len(set(d["evidence"]) - gold),
            }
        )
    return out


def summary(table: list[dict], extra_details: int = 0) -> dict:
    by: Counter = Counter((r["true_cause"], r["detector_cause"], r["gold"]) for r in table)
    return {
        "failed": len(table),
        "agree": sum(r["agree"] for r in table),
        "by_cause_and_gold": {f"{t} -> {p}, gold {g}": n for (t, p, g), n in sorted(by.items())},
        # answered, with gold to cite, but the final evidence held none of it
        "answered_without_gold_evidence": sum(
            r["answered_at"] is not None and r["gold_documents"] > 0 and r["evidence_gold"] == 0
            for r in table
        ),
        "details_not_scored": extra_details,
        # the detector's own problem notes (a fixed vocabulary, no document text), by kind
        "problems": dict(sorted(Counter(p for r in table for p in r["problems"]).items())),
    }


REVIEW_MIN = 5  # fewer IDs than this would let a log pair opaque and benchmark IDs


def benchmark_ids(causes: list[dict], opaque: list[str]) -> list[str]:
    """The benchmark's question IDs for some failed questions, sorted, so the owner can read them
    in the benchmark for a hand review. Sorted, not paired, and at least REVIEW_MIN of them, so a
    log doesn't link an opaque ID to its benchmark ID."""
    wanted = list(dict.fromkeys(opaque))
    if len(wanted) < REVIEW_MIN:
        raise SystemExit(
            f"a review lists at least {REVIEW_MIN} questions, so IDs can't be paired; got {len(wanted)}"
        )
    by_opaque = {c["id"]: c for c in causes}
    missing = [o for o in wanted if o not in by_opaque]
    if missing:
        raise SystemExit(f"not a scored question: {', '.join(missing)}")
    passed = [o for o in wanted if by_opaque[o]["cause"] is None]
    if passed:
        raise SystemExit(f"not a failed question: {', '.join(passed)}")
    return sorted(by_opaque[o]["question_id"] for o in wanted)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="T1 per question: where the gold documents got to.")
    parser.add_argument("questions")
    parser.add_argument("causes")
    parser.add_argument("details")
    parser.add_argument("out")
    parser.add_argument("--review", default="", help="comma-separated opaque IDs to list by benchmark ID")
    args = parser.parse_args(argv)
    causes, details = _jsonl(args.causes), _jsonl(args.details)
    review = benchmark_ids(causes, [o for o in args.review.split(",") if o]) if args.review else []
    table = rows(_jsonl(args.questions), causes, details)
    extra = len({d["id"] for d in details} - {r["id"] for r in table})
    result = {"summary": summary(table, extra), "rows": table}
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(json.dumps(result["summary"], indent=1))
    if review:  # only once the breakdown has accepted its inputs
        print("=== BEGIN review question IDs")
        print("\n".join(review))
        print("=== END")


if __name__ == "__main__":
    main()
