"""Scorer side: the true cause of every failed question (T1, T2), and T1's score for a detector.

Rules, fixed in bench/plan.md before any run:
- a question failed when the benchmark evaluator (with the T0 judge) judged it not correct;
- its cause, in this order: missing knowledge (a failed Info Not Found question), retrieval
  (a gold document not among the documents the agent retrieved), model (every gold document
  retrieved, still wrong);
- High Level questions (no gold documents) and questions on the disputed list are excluded;
- a gold id counts as retrieved if any file with that id was retrieved (four ids name two files).

    python -m bench.scorer.causes ANSWER_KEY_DIR TRACES_JSONL EVAL_RESULTS_JSON OUT_DIR
        [--split held_out] [--detector LABELS_JSONL]

Writes OUT_DIR/causes.jsonl (scorer side only: never give it to the system side) and
OUT_DIR/causes.summary.json, with T2's measurement and, given detector labels, T1's score.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from bench.scorer.stats import fmt, wilson

CAUSES = ("missing_knowledge", "retrieval", "model")
EXCLUDED_TYPES = frozenset({"high_level"})
NOT_ANSWERABLE = "info_not_found"
DISPUTED = Path(__file__).with_name("disputed.json")
T1_AGREEMENT, T1_LOWER_BOUND = 0.70, 0.60


def _jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def retrieved_ids(trace: dict) -> set[str]:
    """Document ids the agent retrieved, from the trace's retrieval span."""
    for obs in trace.get("observations", []):
        if obs.get("type") == "SPAN" and obs.get("name") == "retrieve":
            return {d["doc_id"] for d in obs["output"]["documents"]}
    raise SystemExit(f"trace {trace.get('id')} has no retrieval span")


def cause_of(question: dict, correct: bool, retrieved: set[str]) -> str | None:
    """None when the question didn't fail; otherwise one of CAUSES."""
    if correct:
        return None
    if question["question_type"] == NOT_ANSWERABLE:
        return "missing_knowledge"
    gold = set(question.get("expected_doc_ids") or [])
    if not gold:
        raise ValueError(f"{question['question_id']} is answerable but has no gold documents")
    return "retrieval" if gold - retrieved else "model"


def ground_truth(
    questions: list[dict], mapping: dict, traces: list[dict], results: dict, split: str, disputed: set[str]
) -> list[dict]:
    """One row per scored question in the split. Refuses a run with any question missing."""
    by_original = {q["question_id"]: q for q in questions}
    traces_by_opaque: dict[str, dict] = {}
    for t in traces:
        opaque = t["input"]["question_id"]
        if opaque in traces_by_opaque:
            raise SystemExit(f"two traces for {opaque}")
        traces_by_opaque[opaque] = t
    verdicts = {r["question_id"]: r for r in results["questions"]}
    rows = []
    missing_traces, missing_verdicts = [], []
    for opaque, m in sorted(mapping.items()):
        qid = m["question_id"]
        if split != "all" and m["split"] != split:
            continue
        q = by_original[qid]
        if q["question_type"] in EXCLUDED_TYPES or qid in disputed:
            continue
        if opaque not in traces_by_opaque:
            missing_traces.append(qid)
            continue
        if qid not in verdicts:
            missing_verdicts.append(qid)
            continue
        correct = bool(verdicts[qid]["answer_correct"])
        retrieved = retrieved_ids(traces_by_opaque[opaque])
        gold = set(q.get("expected_doc_ids") or [])
        rows.append(
            {
                "question_id": qid,
                "id": opaque,
                "question_type": q["question_type"],
                "split": m["split"],
                "correct": correct,
                "cause": cause_of(q, correct, retrieved),
                "gold_documents": len(gold),
                "gold_not_retrieved": len(gold - retrieved),
            }
        )
    if missing_traces or missing_verdicts:
        raise SystemExit(
            f"incomplete run: {len(missing_traces)} questions without a trace, "
            f"{len(missing_verdicts)} without an evaluator verdict (for example "
            f"{(missing_traces + missing_verdicts)[0]})"
        )
    return rows


def t2_summary(rows: list[dict]) -> dict:
    """T2: among failed answerable questions, the share whose cause is retrieval."""

    def share(group: list[dict]) -> dict:
        failed = [r for r in group if r["cause"] in ("retrieval", "model")]
        k = sum(r["cause"] == "retrieval" for r in failed)
        if not failed:
            return {"retrieval": 0, "failed_answerable": 0}
        lo, hi = wilson(k, len(failed))
        return {
            "retrieval": k,
            "failed_answerable": len(failed),
            "share": round(k / len(failed), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "text": fmt(k, len(failed)),
        }

    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    overall = share(rows)
    return {
        "overall": overall,
        "by_type": {t: share(g) for t, g in sorted(by_type.items()) if t != NOT_ANSWERABLE},
        "prediction": "more than half",
        "prediction_held": overall.get("share", 0) > 0.5,
    }


def t1_score(rows: list[dict], labels: list[dict]) -> dict:
    """T1: the detector's cause labels against the ground truth, on failed questions."""
    predicted: dict[str, str] = {}
    for label in labels:
        if label["cause"] not in CAUSES:
            raise SystemExit(f"detector label {label['cause']!r} for {label['id']} is not one of {CAUSES}")
        if label["id"] in predicted:
            raise SystemExit(f"two detector labels for {label['id']}")
        predicted[label["id"]] = label["cause"]
    failed = [r for r in rows if r["cause"] is not None]
    unlabelled = [r["id"] for r in failed if r["id"] not in predicted]
    if unlabelled:
        raise SystemExit(
            f"the detector left {len(unlabelled)} failed questions unlabelled (for example {unlabelled[0]})"
        )
    agree = sum(predicted[r["id"]] == r["cause"] for r in failed)
    n = len(failed)
    if n == 0:
        raise SystemExit("no failed questions to score")
    lo, hi = wilson(agree, n)
    confusion: Counter = Counter((r["cause"], predicted[r["id"]]) for r in failed)
    return {
        "agreement": agree,
        "failed": n,
        "share": round(agree / n, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "text": fmt(agree, n),
        "pass": agree / n >= T1_AGREEMENT and lo >= T1_LOWER_BOUND,
        "bar": f"at least {T1_AGREEMENT:.0%}, lower bound at least {T1_LOWER_BOUND:.0%}",
        "confusion": {f"{truth} -> {pred}": c for (truth, pred), c in sorted(confusion.items())},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="True causes of failures (T1, T2).")
    parser.add_argument("answer_key_dir")
    parser.add_argument("traces")
    parser.add_argument("eval_results")
    parser.add_argument("out_dir")
    parser.add_argument("--split", default="held_out", choices=["all", "tuning", "held_out"])
    parser.add_argument("--detector", help='the detector\'s labels: one {"id", "cause"} per line')
    args = parser.parse_args(argv)
    questions = _jsonl(f"{args.answer_key_dir}/questions.jsonl")
    with open(f"{args.answer_key_dir}/split.json", encoding="utf-8") as fh:
        mapping = json.load(fh)["questions"]
    with open(args.eval_results, encoding="utf-8") as fh:
        results = json.load(fh)
    with open(DISPUTED, encoding="utf-8") as fh:
        disputed = set(json.load(fh))
    rows = ground_truth(questions, mapping, _jsonl(args.traces), results, args.split, disputed)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "causes.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary = {
        "split": args.split,
        "scored": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "failed_by_cause": dict(Counter(r["cause"] for r in rows if r["cause"])),
        "t2": t2_summary(rows),
    }
    if args.detector:
        summary["t1"] = t1_score(rows, _jsonl(args.detector))
    with open(os.path.join(args.out_dir, "causes.summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
