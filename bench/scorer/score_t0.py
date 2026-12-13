"""Scorer side: T0, the judge contest. Which candidate judge agrees best with the owner's labels?

Rules, fixed in bench/plan.md before the run:
- Reference: bench/scorer/t0_labels.json, the owner's hand labels (correct or incorrect).
- Measure: agreement of each candidate's `answer_correct` with the labels, with its 95%
  (Wilson) interval.
- Floor: at least 90% agreement, with the lower bound at 80% or more.
- Winner: the highest agreement over the floor. Candidates whose intervals overlap the best
  one's count as tied, and the cheapest of those per full run wins.

    python -m bench.scorer.score_t0 LABELS JUDGES_DIR QUESTIONS_JSONL OUT_JSON EXPECTED

EXPECTED is the comma-separated candidate names the contest ran; a missing one is not scored.

JUDGES_DIR holds one folder per candidate, each with candidate.json ({"name", "model"}), the
evaluator's results.json and the budget proxy's calls.jsonl. A candidate is scored only if its
run is verifiable: every call went through, under the budget, to the candidate's own model,
the replies came from that model, and the evaluator gave a verdict, with its reason, for
exactly the labelled questions. (The
evaluator turns a judge call that keeps failing into "not correct" with an empty reason; that
is no verdict.) The winner is decided only when every candidate was scored.

Full-run cost is estimated as this run's reported cost times (500 questions + every answer
fact in the questions file) / the calls this run made, since the evaluator makes one call per
question and one per answer fact.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from bench.scorer.budget_proxy import report
from bench.scorer.stats import fmt, wilson

FLOOR_SHARE, FLOOR_LOWER = 0.90, 0.80


def full_run_calls(questions_path: str) -> int:
    with open(questions_path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return len(rows) + sum(len(r.get("answer_facts") or []) for r in rows)


def check_candidate(folder: str, labels: dict[str, bool]) -> dict[str, Any]:
    """One candidate's verdicts, agreement and cost, or the reasons it can't be scored."""
    with open(os.path.join(folder, "candidate.json"), encoding="utf-8") as fh:
        candidate = json.load(fh)
    problems: list[str] = []
    out: dict[str, Any] = {"name": candidate["name"], "model": candidate["model"]}
    try:
        calls = report(os.path.join(folder, "calls.jsonl"))
    except FileNotFoundError:
        return {**out, "scored": False, "problems": ["no call log: the judge made no calls"]}
    out["calls"] = calls
    if calls["refused"] or calls["failed"] or calls["no_usage"]:
        problems.append(
            f"{calls['refused']} calls refused by the budget, {calls['failed']} failed, "
            f"{calls['no_usage']} without token counts"
        )
    if calls["requested_models"] != [candidate["model"]]:
        problems.append(f"calls asked for {calls['requested_models']}, not only {candidate['model']}")
    wanted = candidate["model"].rsplit("/", 1)[-1]
    others = [m for m in calls["reply_models"] if not m.rsplit("/", 1)[-1].startswith(wanted)]
    if others:
        problems.append(f"replies came from {others}, not {candidate['model']}")
    verdicts: dict[str, bool] = {}
    try:
        with open(os.path.join(folder, "results.json"), encoding="utf-8") as fh:
            results = json.load(fh)
    except FileNotFoundError:
        results = {"questions": []}
        problems.append("the evaluator wrote no results")
    no_verdict = []
    for row in results.get("questions", []):
        qid = row.get("question_id")
        if qid in verdicts:
            problems.append(f"two verdicts for {qid}")
            continue
        reason = row.get("correctness_reasoning")
        if not isinstance(row.get("answer_correct"), bool) or not (
            isinstance(reason, str) and reason.strip()
        ):
            no_verdict.append(qid)
            continue
        verdicts[qid] = row["answer_correct"]
    if no_verdict:
        problems.append(
            f"no verdict (judge call failed) for {len(no_verdict)} questions, e.g. {no_verdict[0]}"
        )
    missing = sorted(set(labels) - set(verdicts) - set(no_verdict))
    extra = sorted(set(verdicts) - set(labels))
    if missing or extra:
        problems.append(f"verdicts don't cover the labels ({len(missing)} missing, {len(extra)} extra)")
    if problems:
        return {**out, "scored": False, "problems": problems}
    agree = sum(verdicts[q] == labels[q] for q in labels)
    n = len(labels)
    lo, hi = wilson(agree, n)
    confusion = {
        "both correct": sum(labels[q] and verdicts[q] for q in labels),
        "both incorrect": sum(not labels[q] and not verdicts[q] for q in labels),
        "judge correct, label incorrect": sum(verdicts[q] and not labels[q] for q in labels),
        "judge incorrect, label correct": sum(labels[q] and not verdicts[q] for q in labels),
    }
    return {
        **out,
        "scored": True,
        "agreement": agree,
        "n": n,
        "share": round(agree / n, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "text": fmt(agree, n),
        "over_floor": agree / n >= FLOOR_SHARE and lo >= FLOOR_LOWER,
        "confusion": confusion,
        "disagreements": sorted(q for q in labels if verdicts[q] != labels[q]),
    }


def decide(candidates: list[dict[str, Any]], full_calls: int) -> dict[str, Any]:
    cost: dict[str, float | None] = {}
    for c in candidates:
        if c["scored"]:
            known = c["calls"]["ok"] and not c["calls"]["calls_without_cost"]
            estimate = c["calls"]["cost_usd"] * full_calls / c["calls"]["ok"] if known else None
            cost[c["name"]] = estimate
            c["full_run_cost_usd_estimate"] = None if estimate is None else round(estimate, 2)
    unscored = [c["name"] for c in candidates if not c["scored"]]
    if unscored:
        return {"winner": None, "why": f"not every candidate was scored: {', '.join(unscored)}"}
    over = [c for c in candidates if c["over_floor"]]
    if not over:
        return {
            "winner": None,
            "why": "no candidate cleared the floor; the owner decides what next (bench/plan.md)",
        }
    best = max(over, key=lambda c: c["share"])
    tied = [c for c in over if c["ci95"][1] >= best["ci95"][0]]
    if len(tied) > 1 and any(cost[c["name"]] is None for c in tied):
        return {
            "winner": None,
            "best_agreement": best["name"],
            "tied_with_best": [c["name"] for c in tied],
            "why": "tied candidates include one whose cost wasn't reported, so the cheapest can't be told",
        }
    winner = min(tied, key=lambda c: (cost[c["name"]] or 0.0, -c["share"]))
    return {
        "winner": winner["name"],
        "model": winner["model"],
        "best_agreement": best["name"],
        "tied_with_best": [c["name"] for c in tied],
        "why": "cheapest per full run among the candidates tied with the best"
        if len(tied) > 1
        else "highest agreement over the floor",
    }


def main(labels_path: str, judges_dir: str, questions_path: str, out_path: str, expected: str) -> None:
    with open(labels_path, encoding="utf-8") as fh:
        labels: dict[str, bool] = json.load(fh)["labels"]
    names = [n for n in expected.split(",") if n]
    if not names:
        raise SystemExit("name the candidates the contest ran")
    candidates: list[dict[str, Any]] = []
    for name in names:
        folder = os.path.join(judges_dir, name)
        if not os.path.isfile(os.path.join(folder, "candidate.json")):
            candidates.append(
                {"name": name, "scored": False, "problems": ["no results: the judge's job left none"]}
            )
            continue
        candidates.append(check_candidate(folder, labels))
    full_calls = full_run_calls(questions_path)
    result = {
        "test": "T0",
        "floor": f"at least {FLOOR_SHARE:.0%} agreement, lower bound at least {FLOOR_LOWER:.0%}",
        "labels": len(labels),
        "full_run_calls": full_calls,
        "decision": decide(candidates, full_calls),
        "candidates": candidates,
    }
    with open(out_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(out_path + ".tmp", out_path)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    main(*sys.argv[1:6])
