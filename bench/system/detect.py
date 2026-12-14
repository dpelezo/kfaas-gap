"""System side: run the gap detector over an agent run's failed questions (for T1).

    PYTHONPATH=src uv run python -m bench.system.detect TRACES FAILED_IDS INDEX OUT_DIR

TRACES is the agent's traces.jsonl. FAILED_IDS is a JSON list of the opaque question IDs whose
answers were judged wrong: the failure signal a deployed agent gets from users or a judge. It
holds no causes, gold documents or question types. INDEX is the keyword index the agent used.

Writes OUT_DIR/labels.jsonl ({"id", "cause"} per failed question, what the T1 scorer reads),
OUT_DIR/details.jsonl (each diagnosis: evidence IDs, the checks with their one-line reasons, the
rewritten queries, problems; no document text) and OUT_DIR/summary.json (counts and model usage).
Each is written atomically. A spent or unenforceable budget stops the run with complete: false.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from collections import Counter
from typing import Any, Protocol

from kfaas_gaps.detector import BATCH, DEEP_K, DOC_WORDS, REWRITE_K, REWRITES, Chat, Fetch, Search, diagnose
from kfaas_gaps.keyword_index import Hit, KeywordIndex
from kfaas_gaps.llm import BudgetExceededError, BudgetUnenforceableError, ChatClient, LLMError


class Client(Chat, Protocol):
    def usage_report(self) -> dict[str, Any]: ...


def _hits(trace: dict) -> list[Hit]:
    for obs in trace.get("observations", []):
        if obs.get("type") == "SPAN" and obs.get("name") == "retrieve":
            return [
                Hit(
                    d["doc_id"],
                    d.get("source", ""),
                    d["path"],
                    d.get("date", ""),
                    d.get("title", ""),
                    d.get("score", 0.0),
                )
                for d in obs["output"]["documents"]
            ]
    raise SystemExit(f"trace {trace.get('id')} has no retrieval span")


def _write(path: str, text: str) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)


def run(
    traces_path: str, failed: list[str], search: Search, fetch: Fetch, client: Client, out_dir: str
) -> dict:
    traces: dict[str, dict] = {}
    with open(traces_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                trace = json.loads(line)
                qid = trace["input"]["question_id"]
                if qid in traces:
                    raise SystemExit(f"two traces for {qid}")
                traces[qid] = trace
    if len(set(failed)) != len(failed):
        raise SystemExit("the failed IDs repeat")
    missing = [q for q in failed if q not in traces]
    if missing:
        raise SystemExit(f"{len(missing)} failed questions have no trace, for example {missing[0]}")
    labels, details, errors = [], [], []
    stopped = None
    for qid in sorted(failed):
        trace = traces[qid]
        try:
            d = diagnose(trace["input"]["question"], _hits(trace), search, fetch, client)
        except (BudgetExceededError, BudgetUnenforceableError) as err:
            stopped = str(err)
            break
        except LLMError as err:
            errors.append({"id": qid, "error": str(err)[:300]})
            continue
        labels.append({"id": qid, "cause": d.cause})
        details.append({"id": qid, **dataclasses.asdict(d)})
    os.makedirs(out_dir, exist_ok=True)
    _write(os.path.join(out_dir, "labels.jsonl"), "".join(json.dumps(r) + "\n" for r in labels))
    _write(os.path.join(out_dir, "details.jsonl"), "".join(json.dumps(r) + "\n" for r in details))
    summary = {
        "failed": len(failed),
        "labelled": len(labels),
        "complete": len(labels) == len(failed),
        "stopped_reason": stopped,
        "errors": errors,
        "by_cause": dict(sorted(Counter(r["cause"] for r in labels).items())),
        "checks": sum(len(r["checks"]) for r in details),
        "questions_with_problems": sum(bool(r["problems"]) for r in details),
        "settings": {
            "doc_words": DOC_WORDS,
            "batch": BATCH,
            "deep_k": DEEP_K,
            "rewrites": REWRITES,
            "rewrite_k": REWRITE_K,
        },
        "usage": client.usage_report(),
    }
    _write(os.path.join(out_dir, "summary.json"), json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Diagnose an agent run's failed questions.")
    parser.add_argument("traces")
    parser.add_argument("failed_ids")
    parser.add_argument("index")
    parser.add_argument("out_dir")
    args = parser.parse_args(argv)
    with open(args.failed_ids, encoding="utf-8") as fh:
        failed = json.load(fh)
    if not (isinstance(failed, list) and all(isinstance(q, str) for q in failed)):
        raise SystemExit("FAILED_IDS must be a JSON list of question IDs")
    index = KeywordIndex(args.index)
    summary = run(args.traces, failed, index.search, index.text, ChatClient.from_env(), args.out_dir)
    json.dump(summary, sys.stdout, indent=1)
    print()
    if not summary["complete"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
