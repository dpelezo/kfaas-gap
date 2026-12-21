"""Scorer side: two evaluations of the same split compared question by question.

    python -m bench.scorer.compare_runs BEFORE_DIR AFTER_DIR OUT_JSON [--traces]

Each directory is an evaluate workflow's "evaluation" artifact: causes/causes.jsonl (one row per
scored question: correct, cause, question type, gold documents not retrieved), eval/source.json
(the agent run and split it judged) and eval/calls.jsonl (the judge calls). Free: no model calls.

Reports, for the questions scored in both:
- right in both, wrong in both, gained (wrong before, right after) and lost, with an exact
  two-sided McNemar test on the gained and lost;
- every move between outcomes (correct, or the failure's cause), as before -> after counts;
- gained and lost per question type;
- questions whose agent was shown more, or fewer, of their gold documents;
- the opaque IDs of the gained, the lost, and the new model failures (wrong with every gold
  document shown, and not a model failure before), for a hand review;
- with --traces, which replies stopped at the answer-token limit: each directory then also holds
  its agent run's traces.jsonl in agent/ (the agent-run artifact), matched to the rows by the
  opaque ID the agent saw. Every compared question needs exactly one trace; traces of questions the
  evaluation didn't score are counted, not used.

Refuses: runs of different splits or judges (as requested, or by the version that answered); the
same agent run twice; a source without a split or a run number; rows that aren't one per question
and per opaque ID, that contradict the source's split, or whose correct flag and cause disagree; and
runs whose questions differ in set, opaque ID, type or number of gold documents. Names questions by
opaque ID only (checked against its form): no benchmark question IDs, gold IDs or question text.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from math import comb
from pathlib import Path

from bench.scorer.budget_proxy import report as calls_report
from bench.scorer.causes import CAUSES
from bench.scorer.stats import fmt

SPLITS = ("tuning", "held_out")
OPAQUE_ID = re.compile(r"q_[0-9a-f]{12}")


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _load(run_dir: str) -> tuple[dict, dict[str, dict]]:
    base = Path(run_dir)
    source_path, rows_path = base / "eval" / "source.json", base / "causes" / "causes.jsonl"
    calls_path = base / "eval" / "calls.jsonl"
    for p in (source_path, rows_path, calls_path):
        if not p.is_file():
            raise SystemExit(f"{p} is missing: is {run_dir} an evaluate run's evaluation artifact?")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source.get("split") not in SPLITS or not str(source.get("agent_run_id", "")).isdigit():
        raise SystemExit(f"{source_path} needs a split ({' or '.join(SPLITS)}) and an agent run number")
    calls = calls_report(str(calls_path))
    source["judges"] = calls["requested_models"]
    source["judge_versions"] = calls["reply_models"]  # the models that answered
    rows: dict[str, dict] = {}
    opaque: set[str] = set()
    for n, line in enumerate(rows_path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        where = f"{rows_path} line {n}"
        for key, kind in (("question_id", str), ("id", str), ("question_type", str), ("correct", bool)):
            if not isinstance(row.get(key), kind):
                raise SystemExit(f"{where}: {key} is missing or not a {kind.__name__}")
        if not OPAQUE_ID.fullmatch(row["id"]):
            raise SystemExit(f"{where}: id is not an opaque ID")
        for key in ("gold_documents", "gold_not_retrieved"):
            if not _count(row.get(key)):
                raise SystemExit(f"{where}: {key} is missing or not a whole number")
        if row.get("split") != source["split"]:
            raise SystemExit(f"{where}: the row's split isn't the source's {source['split']}")
        if row["correct"] != (row.get("cause") is None) or (row.get("cause") not in (None, *CAUSES)):
            raise SystemExit(f"{where}: correct and cause disagree, or the cause is unknown")
        if row["question_id"] in rows or row["id"] in opaque:
            raise SystemExit(f"{where}: a question appears twice")
        rows[row["question_id"]] = row
        opaque.add(row["id"])
    return source, rows


def _cut_replies(run_dir: str) -> dict[str, bool]:
    """Opaque ID -> whether the answer reply stopped at the token limit (finish_reason "length")."""
    path = Path(run_dir) / "agent" / "traces.jsonl"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: --traces needs the agent run's traces in agent/")
    cut: dict[str, bool] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        trace = json.loads(line)
        where = f"{path} line {n}"
        opaque = (trace.get("input") or {}).get("question_id")
        if not isinstance(opaque, str) or not OPAQUE_ID.fullmatch(opaque):
            raise SystemExit(f"{where}: input.question_id is not an opaque ID")
        answers = [
            o
            for o in trace.get("observations") or []
            if o.get("type") == "GENERATION" and o.get("name") == "answer"
        ]
        if len(answers) != 1:
            raise SystemExit(f"{where}: expected one answer generation, found {len(answers)}")
        if opaque in cut:
            raise SystemExit(f"{where}: a second trace for {opaque}")
        metadata = answers[0].get("metadata")
        finish = metadata.get("finish_reason") if isinstance(metadata, dict) else None
        if not isinstance(finish, str):
            raise SystemExit(f"{where}: the answer generation for {opaque} has no finish_reason")
        cut[opaque] = finish == "length"
    return cut


def token_limit(
    before: dict[str, dict], after: dict[str, dict], cut_b: dict[str, bool], cut_a: dict[str, bool]
) -> dict:
    """Replies cut at the answer-token limit, overall and among the lost and the model failures."""
    ids = sorted(r["id"] for r in after.values())
    # an agent run also answers questions the evaluation doesn't score (excluded types), so traces
    # may hold more IDs than the comparison: those are counted, and a missing one is refused
    extra = {}
    for name, cut in (("before", cut_b), ("after", cut_a)):
        missing = set(ids) - set(cut)
        if missing:
            raise SystemExit(f"the {name} traces miss {len(missing)} compared questions")
        extra[name] = len(set(cut) - set(ids))
    by_id_b = {r["id"]: r for r in before.values()}
    by_id_a = {r["id"]: r for r in after.values()}
    lost = [i for i in ids if by_id_b[i]["correct"] and not by_id_a[i]["correct"]]
    model_after = [i for i in ids if outcome_of(by_id_a[i]) == "model"]
    new_model = [i for i in model_after if outcome_of(by_id_b[i]) != "model"]
    gained = [i for i in ids if not by_id_b[i]["correct"] and by_id_a[i]["correct"]]

    def share(group: list[str], c: dict[str, bool]) -> str:
        return f"{sum(c[i] for i in group)}/{len(group)}"

    return {
        "traces_not_compared": extra,
        "cut_before": share(ids, cut_b),
        "cut_after": share(ids, cut_a),
        "cut_after_among_lost": share(lost, cut_a),
        "cut_after_among_gained": share(gained, cut_a),
        "cut_after_among_model_failures": share(model_after, cut_a),
        "cut_after_among_new_model_failures": share(new_model, cut_a),
        "cut_before_among_model_failures_before": share(
            [i for i in ids if outcome_of(by_id_b[i]) == "model"], cut_b
        ),
        "ids_cut_after": [i for i in ids if cut_a[i]],
    }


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
    for q in before:
        for key in ("id", "question_type", "gold_documents"):
            if before[q][key] != after[q][key]:
                raise SystemExit(f"question {before[q]['id']}: its {key} differs between the runs")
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

    shown_more = sum(a["gold_not_retrieved"] < b["gold_not_retrieved"] for b, a in pairs)
    shown_fewer = sum(a["gold_not_retrieved"] > b["gold_not_retrieved"] for b, a in pairs)
    new_model = [a["id"] for b, a in pairs if outcome_of(a) == "model" and outcome_of(b) != "model"]
    return {
        "questions": n,
        "before_correct": fmt(sum(b["correct"] for b, _ in pairs), n),
        "after_correct": fmt(sum(a["correct"] for _, a in pairs), n),
        "right_in_both": both,
        "wrong_in_both": n - both - len(gained) - len(lost),
        "gained": len(gained),
        "lost": len(lost),
        "mcnemar_exact_p": float(f"{mcnemar_exact(len(gained), len(lost)):.3g}"),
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
    parser.add_argument("--traces", action="store_true", help="also report replies cut at the token limit")
    args = parser.parse_args(argv)
    (src_b, before), (src_a, after) = _load(args.before), _load(args.after)
    if src_b.get("split") != src_a.get("split"):
        raise SystemExit(f"the runs judged different splits: {src_b.get('split')} and {src_a.get('split')}")
    if src_b["agent_run_id"] == src_a["agent_run_id"]:
        raise SystemExit("both evaluations judged the same agent run")
    if not src_b["judges"] or src_b["judges"] != src_a["judges"]:
        raise SystemExit(f"the runs used different judges: {src_b['judges']} and {src_a['judges']}")
    # one version each, and the same one: two runs that both mix versions aren't comparable either
    if len(src_b["judge_versions"]) != 1 or src_b["judge_versions"] != src_a["judge_versions"]:
        raise SystemExit(
            "different versions of the judge answered: "
            f"{src_b['judge_versions']} and {src_a['judge_versions']}"
        )
    if src_a["judge_versions"] == ["None"]:  # calls_report's text for a reply that named no model
        raise SystemExit("the judge's replies don't say which version answered")
    result = {
        "split": src_a.get("split"),
        "before_agent_run": src_b.get("agent_run_id"),
        "after_agent_run": src_a.get("agent_run_id"),
        "judge": src_a["judges"],
    } | compare(before, after)
    if args.traces:
        result["token_limit"] = token_limit(
            before, after, _cut_replies(args.before), _cut_replies(args.after)
        )
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(tmp, args.out)
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
