"""The baseline agent: a plain RAG agent whose failures the gap detector diagnoses.

System side: reads only the public question file (opaque id, question, split), the
keyword index and the model. For each question it retrieves the top-k documents, asks the
model to answer from them alone, and writes:

- answers.jsonl: {"id", "answer", "document_ids"}; the scorer maps ids back for the
  benchmark's evaluator
- traces.jsonl: one trace per question, shaped like Langfuse's data model (a trace with a
  retrieval SPAN and a GENERATION with model, usage and timing), which is the input the
  gap detector reads
- summary.json: counts, token use, cost and whether the run is complete; written last

Resumable: questions already answered are skipped, and an unfinished last line is cut.
A spent token budget stops the run cleanly with complete: false.

    python -m bench.system.baseline_agent PUBLIC_QUESTIONS INDEX OUT_DIR [--split held_out] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from kfaas_gaps.keyword_index import Hit, KeywordIndex
from kfaas_gaps.llm import BudgetExceededError, ChatClient, LLMError, Reply

TOP_K = 10
MAX_DOC_WORDS = 1500
MAX_ANSWER_TOKENS = 800
NOT_FOUND = "The information is not found in the company records."

SYSTEM_PROMPT = f"""You answer questions about a company using only its internal documents, given below.

Rules:
- Use only facts stated in the documents. Don't guess or use outside knowledge.
- If the documents don't contain the answer, the answer is exactly: "{NOT_FOUND}"
- When documents disagree, prefer the most recent one and say what changed.
- Be complete but concise.

Reply with JSON only, no other text:
{{"answer": "<your answer>", "document_ids": ["<id of each document your answer relies on>"]}}"""


@dataclass(frozen=True)
class Retrieved:
    hit: Hit
    text: str
    truncated: bool


Search = Callable[[str, int], list[Hit]]
Fetch = Callable[[str, str], str]


def retrieve(question: str, search: Search, fetch: Fetch, k: int = TOP_K) -> list[Retrieved]:
    docs = []
    for hit in search(question, k):
        words = fetch(hit.doc_id, hit.path).split()
        docs.append(Retrieved(hit, " ".join(words[:MAX_DOC_WORDS]), len(words) > MAX_DOC_WORDS))
    return docs


def build_messages(question: str, docs: list[Retrieved]) -> list[dict[str, str]]:
    blocks = []
    for n, d in enumerate(docs, 1):
        h = d.hit
        note = " (cut to its first 1,500 words)" if d.truncated else ""
        blocks.append(
            f"[document {n}] id={h.doc_id} source={h.source} date={h.date or 'unknown'}{note}\n{d.text}"
        )
    context = "\n\n".join(blocks) if blocks else "(no documents were found)"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Documents:\n\n{context}\n\nQuestion: {question}"},
    ]


_JSON_OBJECT = re.compile(r"\{.*\}", re.S)


def parse_reply(content: str, retrieved_ids: set[str]) -> tuple[str, list[str], list[str]]:
    """(answer, cited ids that were retrieved, problems). Never raises on a bad reply."""
    problems: list[str] = []
    match = _JSON_OBJECT.search(content)
    data: Any = None
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return content.strip(), [], ["reply was not the requested JSON"]
    cited = data.get("document_ids") or []
    if not isinstance(cited, list):
        cited, problems = [], ["document_ids was not a list"]
    kept = []
    for doc_id in cited:
        if isinstance(doc_id, str) and doc_id in retrieved_ids and doc_id not in kept:
            kept.append(doc_id)
        else:
            problems.append(f"dropped a cited id that wasn't retrieved: {str(doc_id)[:60]}")
    return data["answer"].strip(), kept, problems


def make_trace(
    item: dict,
    docs: list[Retrieved],
    messages: list[dict[str, str]],
    reply: Reply | None,
    answer: str,
    cited: list[str],
    problems: list[str],
    error: str | None,
) -> dict:
    trace_id = str(uuid.uuid4())
    retrieval = {
        "id": str(uuid.uuid4()),
        "traceId": trace_id,
        "type": "SPAN",
        "name": "retrieve",
        "input": {"query": item["question"], "k": TOP_K, "index": "keyword-bm25"},
        "output": {
            "documents": [
                {
                    "doc_id": d.hit.doc_id,
                    "path": d.hit.path,
                    "source": d.hit.source,
                    "date": d.hit.date,
                    "title": d.hit.title,
                    "score": round(d.hit.score, 4),
                    "truncated": d.truncated,
                }
                for d in docs
            ]
        },
    }
    generation = {
        "id": str(uuid.uuid4()),
        "traceId": trace_id,
        "type": "GENERATION",
        "name": "answer",
        "model": None,
        "input": messages,
        "output": reply.content if reply else None,
        "usage": reply.usage if reply else {},
        "metadata": {
            "finish_reason": reply.finish_reason if reply else None,
            "provider": reply.provider if reply else None,
            "seconds": reply.seconds if reply else None,
            "problems": problems,
        },
        "level": "ERROR" if error else "DEFAULT",
        "statusMessage": error,
    }
    return {
        "id": trace_id,
        "name": "baseline-agent",
        "input": {"question_id": item["id"], "question": item["question"]},
        "output": {"answer": answer, "document_ids": cited} if not error else None,
        "metadata": {"split": item["split"]},
        "observations": [retrieval, generation],
    }


def _cut_unfinished(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "rb+") as fh:
        data = fh.read()
        if data and not data.endswith(b"\n"):
            fh.seek(0)
            fh.truncate(data.rfind(b"\n") + 1)


def _done_ids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {json.loads(line)["id"] for line in fh if line.endswith("\n")}


def run(
    questions_path: str,
    search: Search,
    fetch: Fetch,
    client: ChatClient,
    out_dir: str,
    split: str = "all",
    limit: int = 0,
) -> dict:
    if split not in ("all", "tuning", "held_out"):
        raise ValueError(f"split must be all, tuning or held_out, not {split!r}")
    if limit < 0:
        raise ValueError(f"limit must be 0 (all) or more, got {limit}")
    os.makedirs(out_dir, exist_ok=True)
    answers_path, traces_path = os.path.join(out_dir, "answers.jsonl"), os.path.join(out_dir, "traces.jsonl")
    summary_path = os.path.join(out_dir, "summary.json")
    if os.path.exists(summary_path):
        os.unlink(summary_path)
    for path in (answers_path, traces_path):
        _cut_unfinished(path)
    with open(questions_path, encoding="utf-8") as fh:
        items = [json.loads(line) for line in fh]
    selected = [q for q in items if split == "all" or q["split"] == split]
    if limit:
        selected = selected[:limit]
    done = _done_ids(answers_path)
    started = time.monotonic()
    answered = errors = parse_problems = 0
    stopped_by_budget = False
    with (
        open(answers_path, "a", encoding="utf-8") as answers,
        open(traces_path, "a", encoding="utf-8") as traces,
    ):
        for item in selected:
            if item["id"] in done:
                continue
            docs = retrieve(item["question"], search, fetch)
            messages = build_messages(item["question"], docs)
            reply: Reply | None = None
            error: str | None = None
            try:
                reply = client.chat(messages, max_tokens=MAX_ANSWER_TOKENS)
            except BudgetExceededError:
                stopped_by_budget = True
                break
            except LLMError as err:
                error = str(err)
            if reply is not None:
                answer, cited, problems = parse_reply(reply.content, {d.hit.doc_id for d in docs})
                if reply.truncated:
                    problems.append("reply stopped at the token limit")
            else:
                answer, cited, problems = "", [], []
            trace = make_trace(item, docs, messages, reply, answer, cited, problems, error)
            trace["observations"][1]["model"] = client.model
            traces.write(json.dumps(trace, ensure_ascii=False) + "\n")
            traces.flush()
            if error:
                errors += 1
                continue
            parse_problems += bool(problems)
            answers.write(
                json.dumps({"id": item["id"], "answer": answer, "document_ids": cited}, ensure_ascii=False)
                + "\n"
            )
            answers.flush()
            answered += 1
    total_done = len(_done_ids(answers_path))
    summary = {
        "split": split,
        "limit": limit,
        "selected": len(selected),
        "answered_total": total_done,
        "answered_this_run": answered,
        "errors_this_run": errors,
        "replies_with_problems_this_run": parse_problems,
        "stopped_by_budget": stopped_by_budget,
        "complete": total_done == len(selected),
        "seconds": round(time.monotonic() - started, 1),
        "top_k": TOP_K,
        "max_doc_words": MAX_DOC_WORDS,
        "usage": client.usage_report(),
    }
    with open(summary_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    os.replace(summary_path + ".tmp", summary_path)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the baseline agent over the public questions.")
    parser.add_argument("questions")
    parser.add_argument("index")
    parser.add_argument("out_dir")
    parser.add_argument("--split", default="all", choices=["all", "tuning", "held_out"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    index = KeywordIndex(args.index)
    summary = run(
        args.questions, index.search, index.text, ChatClient.from_env(), args.out_dir, args.split, args.limit
    )
    json.dump(summary, sys.stdout, indent=1)
    print()
    if not summary["complete"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
