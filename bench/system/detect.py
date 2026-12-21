"""System side: run the gap detector over an agent run's failed questions (for T1).

    PYTHONPATH=src uv run python -m bench.system.detect TRACES FAILED_IDS INDEX OUT_DIR

TRACES is the agent's traces.jsonl. FAILED_IDS is a JSON list of the opaque question IDs whose
answers were judged wrong: the failure signal a deployed agent gets from users or a judge. It
holds no causes, gold documents or question types. INDEX is the keyword index the agent used.

Writes OUT_DIR/labels.jsonl ({"id", "cause"} per failed question, what the T1 scorer reads),
OUT_DIR/details.jsonl (each diagnosis: evidence and partly relevant IDs per check, the rewritten
queries, problems; no document text and no free-form model text) and OUT_DIR/summary.json
(counts and model usage). Labels and details are appended to .part files as each diagnosis is
made, and renamed when the run ends, so an interrupted run keeps what it paid for. A spent or
unenforceable budget stops the run with complete: false and exit status 2. A question whose
model call fails is listed in errors and skipped; the T1 scorer refuses only if it's one it
counts. With --quotes, every citation needs a quote that code finds in the cited document
(kfaas_gaps.detector); details record which citations failed, by document ID, never the quote.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from collections import Counter
from typing import Any, Protocol

from kfaas_gaps.detector import (
    BATCH,
    CARRY,
    COMPLETE_K,
    DEEP_K,
    DEEPER_WORDS,
    MIN_QUOTE_WORDS,
    QUOTE_CHECK_TOKENS,
    RETRIEVED_WORDS,
    REWRITE_K,
    REWRITES,
    Chat,
    Fetch,
    Search,
    diagnose,
)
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


def _short_error(err: LLMError) -> str:
    """The client's own words for what failed. In its messages, what the provider said comes after
    the first ": ", and that isn't ours to publish. HTTP 0 is no reply: there the rest is the
    Python error's name, such as TimeoutError."""
    text, _, rest = str(err).partition(": ")
    return f"{text}: {rest}" if text.endswith("HTTP 0") and rest.isidentifier() else text


def _write(path: str, text: str) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)


def run(
    traces_path: str,
    failed: list[str],
    search: Search,
    fetch: Fetch,
    client: Client,
    out_dir: str,
    deep: Search | None = None,
    deep_k: int = DEEP_K,
    deep_settings: dict | None = None,
    deep_fetch: Fetch | None = None,
    quotes: bool = False,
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
    os.makedirs(out_dir, exist_ok=True)
    labels_path, details_path = os.path.join(out_dir, "labels.jsonl"), os.path.join(out_dir, "details.jsonl")
    labels: list[dict] = []
    details: list[dict] = []
    errors: list[dict] = []
    stopped = None
    # each diagnosis is appended as it's made, so an interrupted run keeps what it paid for
    with (
        open(labels_path + ".part", "w", encoding="utf-8") as lf,
        open(details_path + ".part", "w", encoding="utf-8") as df,
    ):
        for qid in sorted(failed):
            trace = traces[qid]
            try:
                d = diagnose(
                    trace["input"]["question"],
                    _hits(trace),
                    search,
                    fetch,
                    client,
                    deep,
                    deep_k,
                    deep_fetch,
                    quotes=quotes,
                )
            except (BudgetExceededError, BudgetUnenforceableError) as err:
                stopped = str(err)
                break
            except LLMError as err:
                errors.append({"id": qid, "error": _short_error(err)})
                continue
            labels.append({"id": qid, "cause": d.cause})
            details.append({"id": qid, **dataclasses.asdict(d)})
            lf.write(json.dumps(labels[-1]) + "\n")
            df.write(json.dumps(details[-1]) + "\n")
            lf.flush()
            df.flush()
    os.replace(labels_path + ".part", labels_path)
    os.replace(details_path + ".part", details_path)
    summary = {
        "failed": len(failed),
        "labelled": len(labels),
        "complete": len(labels) == len(failed),
        "stopped_reason": stopped,
        "errors": errors,
        "by_cause": dict(sorted(Counter(r["cause"] for r in labels).items())),
        "checks": sum(len(r["checks"]) for r in details),
        **(
            {"unverified_citations": sum(len(c["unverified"]) for r in details for c in r["checks"])}
            if quotes
            else {}
        ),
        "questions_with_problems": sum(bool(r["problems"]) for r in details),
        "settings": {
            "deeper_search": deep_settings or {"kind": "keyword"},
            "deep_k": deep_k,
            "retrieved_words": RETRIEVED_WORDS,
            "deeper_words": DEEPER_WORDS,
            "batch": BATCH,
            "carry": CARRY,
            "rewrites": REWRITES,
            "rewrite_k": REWRITE_K,
            "complete_k": min(COMPLETE_K, deep_k),
            **(
                {"quotes": {"min_words": MIN_QUOTE_WORDS, "check_tokens": QUOTE_CHECK_TOKENS}}
                if quotes
                else {}
            ),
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
    parser.add_argument("--vectors", help="vector shards: the deeper search pools keyword and vector results")
    parser.add_argument("--corpus-sha256", help="the sealed corpus the shards must be built on")
    parser.add_argument("--reranker", default="", help="a fastembed cross-encoder to order the pool")
    parser.add_argument("--pool", type=int, default=40, help="candidates from each search")
    parser.add_argument("--deep-k", type=int, default=DEEP_K, help="deeper documents read per question")
    parser.add_argument(
        "--vectors-run", default="", help="the vectors run the shards came from, for the record"
    )
    parser.add_argument(
        "--quotes", action="store_true", help="every citation needs a quote found in its document"
    )
    args = parser.parse_args(argv)
    if args.deep_k < 1 or args.pool < 1:
        raise SystemExit("--deep-k and --pool must be at least 1")
    if args.vectors and args.deep_k > 2 * args.pool:
        raise SystemExit(
            f"--deep-k {args.deep_k} reads past the pool: keyword and vector give at most {2 * args.pool}"
        )
    if args.reranker and not args.vectors:
        raise SystemExit("--reranker needs --vectors")
    if args.vectors and not args.corpus_sha256:
        raise SystemExit("--vectors needs --corpus-sha256")
    with open(args.failed_ids, encoding="utf-8") as fh:
        failed = json.load(fh)
    if not (isinstance(failed, list) and all(isinstance(q, str) for q in failed)):
        raise SystemExit("FAILED_IDS must be a JSON list of question IDs")
    index = KeywordIndex(args.index)
    client = ChatClient.from_env()  # before loading models, so a bad setting fails fast
    deep, deep_settings = None, None
    deep_fetch = None
    if args.vectors:
        from kfaas_gaps.deep_search import HybridSearch
        from kfaas_gaps.rerank import fastembed_reranker, supported_rerankers
        from kfaas_gaps.vector_index import VectorIndex
        from kfaas_gaps.vectors import fastembed_embedder

        if args.reranker and args.reranker not in supported_rerankers():
            raise SystemExit(f"not a fastembed reranker: {args.reranker}")
        embedder = fastembed_embedder()
        vectors = VectorIndex.load(args.vectors, args.corpus_sha256, embedder.model_sha256)
        if vectors.documents() != index.count():
            raise SystemExit(
                f"the vector index has {vectors.documents()} files and the keyword index {index.count()}; "
                "they weren't built on the same corpus"
            )
        reranker = fastembed_reranker(args.reranker) if args.reranker else None
        deep = HybridSearch(index, vectors, embedder.embed, reranker, args.pool)
        deep_fetch = deep.fetch
        deep_settings = {
            "kind": "keyword+vector",
            "pool": args.pool,
            "reranker": args.reranker or None,
            "vectors_run": args.vectors_run or None,
            "corpus_sha256": args.corpus_sha256,
            "embedding_model_sha256": embedder.model_sha256,
        }
    summary = run(
        args.traces,
        failed,
        index.search,
        index.text,
        client,
        args.out_dir,
        deep,
        args.deep_k,
        deep_settings,
        deep_fetch,
        quotes=args.quotes,
    )
    json.dump(summary, sys.stdout, indent=1)
    print()
    if summary["stopped_reason"]:
        sys.exit(2)  # a budget stop; questions that failed one by one are left for the scorer to judge


if __name__ == "__main__":
    main()
