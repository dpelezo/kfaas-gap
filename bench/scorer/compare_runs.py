"""Scorer side: two evaluations of the same split compared question by question.

    python -m bench.scorer.compare_runs BEFORE_DIR AFTER_DIR OUT_JSON

Each directory is an evaluate workflow's "evaluation" artifact: causes/causes.jsonl (one row per
scored question: correct, cause, question type, gold documents not retrieved) and
eval/source.json (the agent run and split it judged). Free: no model calls.

Reports, for the questions scored in both:
- right in both, wrong in both, gained (wrong before, right after) and lost, with an exact
  two-sided McNemar test on the gained and lost;
- every move between outcomes (correct, or the failure's cause), as before -> after counts;
- gained and lost per question type;
- questions whose agent was shown more, or fewer, of their gold documents;
- the opaque IDs of the gained, the lost, and the new model failures (wrong with every gold
  document shown, and not a model failure before), for a hand review.

Refuses runs of different splits, the same agent run twice, rows that aren't one per question,
and runs that didn't score the same questions. Names questions by opaque ID only: no benchmark
question IDs, gold IDs or question text.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from math import comb
from pathlib import Path

from bench.scorer.stats import fmt

OUTCOMES = ("correct", "retrieval", "model", "missing_knowledge")


def _load(run_dir: str) -> tuple[dict, dict[str, dict]]:
    base = Path(run_dir)
    source_path, rows_path = base / "eval" / "source.json", base / "causes" / "causes.jsonl"
    for p in (source_path, rows_path):
        if not p.is_file():
            raise SystemExit(f"{p} is missing: is {run_dir} an evaluate run's evaluation artifact?")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    rows: dict[str, dict] = {}
    for n, line in enumerate(rows_path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        for key, kind in (("question_id", str), ("id", str), ("question_type", str), ("correct", bool)):
            if not isinstance(row.get(key), kind):
                raise SystemExit(f"{rows_path} line {n}: {key} is missing or not a {kind.__name__}")
        if row["question_id"] in rows:
            raise SystemExit(f"{rows_path} line {n}: a question appears twice")
        outcome = outcome_of(row)
        if outcome not in OUTCOMES:
            raise SystemExit(f"{rows_path} line {n}: unknown outcome {outcome!r}")
        rows[row["question_id"]] = row
    return source, rows


def outcome_of(row: dict) -> str:
    return "correct" if row["correct"] else str(row.get("cause"))


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p-value: the discordant pairs as a fair coin's flips."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(before: dict[str, dict], after: dict[str, dict]) -> dict:
    if set(before) != set(after):
        only = len(set(before) ^ set(after))
        raise SystemExit(f"the runs scored different questions ({only} in one run only)")
    pairs = [(before[q], after[q]) for q in sorted(before, key=lambda q: before[q]["id"])]
    n = len(pairs)
    gained = [a["id"] for b, a in pairs if not b["correct"] and a["correct"]]
    lost = [a["id"] for b, a in pairs if b["correct"] and not a["correct"]]
    both = sum(b["correct"] and a["correct"] for b, a in pairs)
    moves = Counter(f"{outcome_of(b)} -> {outcome_of(a)}" for b, a in pairs if outcome_of(b) != outcome_of(a))
    by_type: dict[str, Counter] = {}
    for b, a in pairs:
        c = by_type.setdefault(a["question_type"], Counter())
        c["questions"] += 1
        c["gained"] += not b["correct"] and a["correct"]
        c["lost"] += b["correct"] and not a["correct"]

    counted = [
        (b["gold_not_retrieved"], a["gold_not_retrieved"])
        for b, a in pairs
        if isinstance(b.get("gold_not_retrieved"), int) and isinstance(a.get("gold_not_retrieved"), int)
    ]
    shown_more = sum(after_missing < before_missing for before_missing, after_missing in counted)
    shown_fewer = sum(after_missing > before_missing for before_missing, after_missing in counted)
    new_model = [a["id"] for b, a in pairs if outcome_of(a) == "model" and outcome_of(b) != "model"]
    return {
        "questions": n,
        "before_correct": fmt(sum(b["correct"] for b, _ in pairs), n),
        "after_correct": fmt(sum(a["correct"] for _, a in pairs), n),
        "right_in_both": both,
        "wrong_in_both": n - both - len(gained) - len(lost),
        "gained": len(gained),
        "lost": len(lost),
        "mcnemar_exact_p": round(mcnemar_exact(len(gained), len(lost)), 4),
        "moves": dict(sorted(moves.items())),
        "by_type": {t: dict(c) for t, c in sorted(by_type.items())},
        "shown_more_gold": shown_more,
        "shown_fewer_gold": shown_fewer,
        "ids": {"gained": gained, "lost": lost, "new_model_failures": new_model},
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Compare two evaluations question by question (free).")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("out")
    args = parser.parse_args(argv)
    (src_b, before), (src_a, after) = _load(args.before), _load(args.after)
    if src_b.get("split") != src_a.get("split"):
        raise SystemExit(f"the runs judged different splits: {src_b.get('split')} and {src_a.get('split')}")
    if src_b.get("agent_run_id") == src_a.get("agent_run_id"):
        raise SystemExit("both evaluations judged the same agent run")
    result = {
        "split": src_a.get("split"),
        "before_agent_run": src_b.get("agent_run_id"),
        "after_agent_run": src_a.get("agent_run_id"),
    } | compare(before, after)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(tmp, args.out)
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
