"""Scorer side: the true cause of every failed question (T1, T2), and T1's score for a detector.

Rules, fixed in bench/plan.md before any run:
- a question failed when the benchmark evaluator (with the T0 judge) judged it not correct;
- its cause, in this order: missing knowledge (a failed Info Not Found question), retrieval
  (a gold document not among the documents the agent retrieved), model (every gold document
  retrieved, still wrong);
- High Level questions (no gold documents) and questions on the disputed list are excluded;
- a gold id counts as retrieved if any file with that id was retrieved (four ids name two files).

    python -m bench.scorer.causes ANSWER_KEY_DIR RUN_DIR EVAL_INPUT EVAL_RESULTS OUT_DIR
        [--split held_out] [--detector LABELS_JSONL [--mcp]]

RUN_DIR is the baseline agent's output (answers.jsonl, traces.jsonl, summary.json); EVAL_INPUT is
what bench.scorer.to_evaluator wrote for the evaluator; EVAL_RESULTS is the evaluator's results.

Only a verifiable run is scored: the agent's summary says complete; the evaluator input was made
from this run's answers (by hash); the verdicts cover exactly the evaluated questions, once each,
as JSON booleans; split.json covers the whole answer key; and every selected question, excluded
ones too, has a trace and a verdict. T1's pass mark applies to held-out only.

Writes OUT_DIR/causes.jsonl (scorer side only: never give it to the system side) and
OUT_DIR/causes.summary.json, each atomically and only after every check has passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from bench.scorer.stats import fmt, wilson
from bench.scorer.to_evaluator import file_sha256

CAUSES = ("missing_knowledge", "retrieval", "model")
# a detector that couldn't finish a failure labels it "none": a miss, never left out (bench/plan.md,
# T1 through the MCP server)
UNLABELLED = "none"
SEALED_CORPUS_SHA256 = "b6479f8b8068794552c225638c2fbd30acf5bb30eefa1bdc36f132bc4b6f09dd"  # phase0.md
EXCLUDED_TYPES = frozenset({"high_level"})
NOT_ANSWERABLE = "info_not_found"
DISPUTED = Path(__file__).with_name("disputed.json")
T1_AGREEMENT, T1_LOWER_BOUND = 0.70, 0.60
PASS_SPLIT = "held_out"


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


def read_verdicts(results: dict) -> dict[str, bool]:
    """question_id -> answer_correct, refusing repeats, anything that isn't a JSON boolean, and a
    verdict without its reason: the evaluator turns a judge call that keeps failing into "not
    correct" with an empty reason, which is no verdict."""
    verdicts: dict[str, bool] = {}
    for r in results["questions"]:
        qid, value = r["question_id"], r.get("answer_correct")
        if qid in verdicts:
            raise SystemExit(f"the evaluator results give {qid} more than one verdict")
        if not isinstance(value, bool):
            raise SystemExit(f"the verdict for {qid} is {value!r}, not true or false")
        reason = r.get("correctness_reasoning")
        if not (isinstance(reason, str) and reason.strip()):
            raise SystemExit(f"no verdict for {qid}: the judge call failed (empty reason)")
        verdicts[qid] = value
    return verdicts


def check_run(run_dir: str, eval_input: str, verdicts: dict[str, bool]) -> None:
    """The agent run finished, the evaluator input came from its answers, and the verdicts cover
    exactly the evaluated questions."""
    with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as fh:
        summary = json.load(fh)
    if summary.get("complete") is not True:
        raise SystemExit(
            f"the agent run in {run_dir} isn't complete (summary says complete: {summary.get('complete')})"
        )
    with open(eval_input + ".source.json", encoding="utf-8") as fh:
        source = json.load(fh)
    if source.get("answers_sha256") != file_sha256(os.path.join(run_dir, "answers.jsonl")):
        raise SystemExit("the evaluator input was made from different answers than this run's")
    if source.get("eval_input_sha256") != file_sha256(eval_input):
        raise SystemExit("the evaluator input changed after it was made")
    evaluated = {r["question_id"] for r in _jsonl(eval_input)}
    if set(verdicts) != evaluated:
        raise SystemExit(
            f"the verdicts don't match the evaluated questions ({len(set(verdicts) - evaluated)} extra, "
            f"{len(evaluated - set(verdicts))} missing)"
        )


def ground_truth(
    questions: list[dict],
    mapping: dict,
    traces: list[dict],
    verdicts: dict[str, bool],
    split: str,
    disputed: set[str],
) -> list[dict]:
    """One row per scored question in the split. Refuses a run with any selected question missing."""
    by_original = {q["question_id"]: q for q in questions}
    mapped = {m["question_id"] for m in mapping.values()}
    if mapped != set(by_original):
        raise SystemExit(
            f"split.json doesn't match the answer key ({len(set(by_original) - mapped)} questions missing, "
            f"{len(mapped - set(by_original))} unknown); remake the split"
        )
    traces_by_opaque: dict[str, dict] = {}
    for t in traces:
        opaque = t["input"]["question_id"]
        if opaque in traces_by_opaque:
            raise SystemExit(f"two traces for {opaque}")
        traces_by_opaque[opaque] = t
    selected = {o: m for o, m in mapping.items() if split == "all" or m["split"] == split}
    missing_traces = [m["question_id"] for o, m in selected.items() if o not in traces_by_opaque]
    missing_verdicts = [m["question_id"] for m in selected.values() if m["question_id"] not in verdicts]
    if missing_traces or missing_verdicts:
        raise SystemExit(
            f"incomplete run: {len(missing_traces)} questions without a trace, "
            f"{len(missing_verdicts)} without an evaluator verdict (for example "
            f"{(missing_traces + missing_verdicts)[0]})"
        )
    rows = []
    for opaque, m in sorted(selected.items()):
        qid = m["question_id"]
        q = by_original[qid]
        if q["question_type"] in EXCLUDED_TYPES or qid in disputed:
            continue
        correct = verdicts[qid]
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
    return rows


def t2_summary(rows: list[dict]) -> dict:
    """T2: among failed answerable questions, the share whose cause is retrieval."""

    def share(group: list[dict]) -> dict:
        failed = [r for r in group if r["cause"] in ("retrieval", "model")]
        k = sum(r["cause"] == "retrieval" for r in failed)
        if not failed:
            return {"retrieval": 0, "failed_answerable": 0, "share": None}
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
        # None when no answerable question failed: the prediction wasn't measured
        "prediction_held": None if overall["share"] is None else overall["share"] > 0.5,
    }


def check_finished(labels_path: str, traces_path: str) -> None:
    """Labels from the MCP harness (bench/system/mcp_detect.py), or any with "none", score only beside
    their run's summary, and only if that run finished, on the sealed corpus, over these traces, and
    the summary names these exact labels: an unfinished failure is recorded, never scored as if the
    run were complete."""
    path = os.path.join(os.path.dirname(os.path.abspath(labels_path)), "summary.json")
    if not os.path.exists(path):
        raise SystemExit(f"labels with {UNLABELLED!r} need their run's summary.json beside them, at {path}")
    with open(path, encoding="utf-8") as fh:
        summary = json.load(fh)
    if summary.get("complete") is not True:
        raise SystemExit(
            f"the detector run isn't complete ({summary.get('unfinished')} unfinished): not scored"
        )
    with open(labels_path, "rb") as fh:
        if summary.get("labels_sha256") != hashlib.sha256(fh.read()).hexdigest():
            raise SystemExit("these labels aren't the ones the summary beside them was written for")
    settings = summary.get("settings") or {}
    with open(traces_path, "rb") as fh:
        if settings.get("traces_sha256") != hashlib.sha256(fh.read()).hexdigest():
            raise SystemExit("the labels were made from other traces than this agent run's")
    corpus = settings.get("corpus_sha256")
    if corpus != SEALED_CORPUS_SHA256:
        raise SystemExit(
            f"the detector ran on corpus {str(corpus)[:12]}, not the sealed {SEALED_CORPUS_SHA256[:12]}"
        )


def t1_score(rows: list[dict], labels: list[dict], split: str) -> dict:
    """T1: the detector's cause labels against the ground truth, on failed questions."""
    predicted: dict[str, str] = {}
    for label in labels:
        if label["cause"] not in (*CAUSES, UNLABELLED):
            raise SystemExit(
                f"detector label {label['cause']!r} for {label['id']} is not one of {(*CAUSES, UNLABELLED)}"
            )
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
    meets = agree / n >= T1_AGREEMENT and lo >= T1_LOWER_BOUND
    return {
        "split": split,
        "agreement": agree,
        "failed": n,
        "share": round(agree / n, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "text": fmt(agree, n),
        # the pass mark is for held-out only; a tuning or pooled score gets no verdict
        "pass": meets if split == PASS_SPLIT else None,
        "bar": f"at least {T1_AGREEMENT:.0%}, lower bound at least {T1_LOWER_BOUND:.0%}, on held-out",
        "confusion": {f"{truth} -> {pred}": c for (truth, pred), c in sorted(confusion.items())},
    }


def _write_atomic(path: str, text: str) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="True causes of failures (T1, T2).")
    parser.add_argument("answer_key_dir")
    parser.add_argument("run_dir")
    parser.add_argument("eval_input")
    parser.add_argument("eval_results")
    parser.add_argument("out_dir")
    parser.add_argument("--split", default="held_out", choices=["all", "tuning", "held_out"])
    parser.add_argument("--detector", help='the detector\'s labels: one {"id", "cause"} per line')
    parser.add_argument(
        "--mcp", action="store_true", help="the labels are the MCP harness's: check their run's summary"
    )
    args = parser.parse_args(argv)
    questions = _jsonl(f"{args.answer_key_dir}/questions.jsonl")
    with open(f"{args.answer_key_dir}/split.json", encoding="utf-8") as fh:
        mapping = json.load(fh)["questions"]
    with open(args.eval_results, encoding="utf-8") as fh:
        verdicts = read_verdicts(json.load(fh))
    with open(DISPUTED, encoding="utf-8") as fh:
        disputed = set(json.load(fh))
    check_run(args.run_dir, args.eval_input, verdicts)
    traces = _jsonl(os.path.join(args.run_dir, "traces.jsonl"))
    rows = ground_truth(questions, mapping, traces, verdicts, args.split, disputed)
    summary = {
        "split": args.split,
        "scored": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "failed_by_cause": dict(Counter(r["cause"] for r in rows if r["cause"])),
        "t2": t2_summary(rows),
    }
    if args.detector:
        labels = _jsonl(args.detector)
        if args.mcp or any(label.get("cause") == UNLABELLED for label in labels):
            check_finished(args.detector, os.path.join(args.run_dir, "traces.jsonl"))
        summary["t1"] = t1_score(rows, labels, args.split)
    # everything is checked before anything is written, so a refusal leaves no mixed outputs
    os.makedirs(args.out_dir, exist_ok=True)
    _write_atomic(os.path.join(args.out_dir, "causes.jsonl"), "".join(json.dumps(r) + "\n" for r in rows))
    _write_atomic(os.path.join(args.out_dir, "causes.summary.json"), json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
