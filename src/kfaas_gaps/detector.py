"""The gap detector: why did an agent fail a question?

Given a failed question, the documents the agent retrieved and its answer, the detector decides
the cause, in the same order as the benchmark's ground truth (bench/plan.md):

- model: the retrieved documents already hold what the question needs; the model didn't use it.
- retrieval: they don't, but a deeper search of the same index finds documents that do. The
  knowledge exists; the agent's retrieval missed it.
- missing_knowledge: neither the retrieved documents nor the deeper search hold it. This is the
  only cause that calls for new knowledge.

A model reads the documents in batches and says whether they hold the information needed. It is
asked about the documents, not about the answer's wording, so it needs no gold answer: the
detector sees only what a deployed agent's operator has (the trace and the index).

The deeper search runs the question itself further down the ranking, plus up to REWRITES
keyword queries the model writes from the question, so a vocabulary mismatch can still be found.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from kfaas_gaps.keyword_index import Hit


class _Reply(Protocol):
    @property
    def content(self) -> str: ...


class Chat(Protocol):
    """What the detector needs of a model client (kfaas_gaps.llm.ChatClient has it)."""

    def chat(self, messages: list[dict[str, str]], max_tokens: int = ...) -> _Reply: ...


CAUSES = ("model", "retrieval", "missing_knowledge")
DOC_WORDS = 800  # words of each document shown to the checker
BATCH = 10  # documents per check
DEEP_K = 40  # how far down the question's own ranking the deeper search reads
REWRITES = 2  # extra keyword queries written from the question
REWRITE_K = 10  # documents per extra query
CHECK_TOKENS = 300
REWRITE_TOKENS = 200

Search = Callable[[str, int], list[Hit]]
Fetch = Callable[[str, str], str]

CHECK_PROMPT = """You check whether company documents contain the information needed to answer a question.

Read the question and the documents. Decide whether these documents, taken together, contain the
facts needed to answer the question fully and correctly. Judge only from the documents. Don't
judge any answer's wording, and don't use outside knowledge. A document that is merely on the
same topic, without the specific facts asked for, doesn't count.

Reply with JSON only, no other text:
{"contains_answer": true or false,
 "document_ids": ["<id of each document holding needed facts>"],
 "reason": "<one sentence>"}"""

REWRITE_PROMPT = """You write search queries for a keyword search engine over company documents.

Write {n} different short keyword queries that would find the documents answering the question.
Use other words than the question where it helps: synonyms, likely names of systems, teams, documents
or error messages. Don't answer the question.

Reply with JSON only, no other text:
{{"queries": ["<query>", ...]}}"""

_JSON_OBJECT = re.compile(r"\{.*\}", re.S)


@dataclass(frozen=True)
class Check:
    """One look at a batch of documents."""

    stage: str  # "retrieved" or "deeper"
    doc_ids: list[str]
    contains_answer: bool
    evidence: list[str]
    reason: str


@dataclass
class Diagnosis:
    cause: str
    evidence: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _json(content: str) -> dict[str, Any] | None:
    match = _JSON_OBJECT.search(content or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _documents_block(hits: list[Hit], fetch: Fetch) -> str:
    blocks = []
    for h in hits:
        words = fetch(h.doc_id, h.path).split()
        note = f" (cut to its first {DOC_WORDS} words)" if len(words) > DOC_WORDS else ""
        blocks.append(
            f"[document] id={h.doc_id} source={h.source} date={h.date or 'unknown'}{note}\n"
            + " ".join(words[:DOC_WORDS])
        )
    return "\n\n".join(blocks)


def check_batch(
    question: str, hits: list[Hit], stage: str, fetch: Fetch, client: Chat
) -> tuple[Check, list[str]]:
    """Ask whether a batch of documents holds what the question needs. Unparseable replies count
    as "no" and are reported as problems, so a bad reply can't invent evidence."""
    ids = [h.doc_id for h in hits]
    messages = [
        {"role": "system", "content": CHECK_PROMPT},
        {"role": "user", "content": f"Question: {question}\n\nDocuments:\n\n{_documents_block(hits, fetch)}"},
    ]
    reply = client.chat(messages, max_tokens=CHECK_TOKENS)
    data = _json(reply.content)
    problems: list[str] = []
    if data is None or not isinstance(data.get("contains_answer"), bool):
        problems.append(f"{stage} check reply was not the requested JSON")
        return Check(stage, ids, False, [], ""), problems
    evidence = [d for d in data.get("document_ids") or [] if isinstance(d, str) and d in ids]
    dropped = [d for d in data.get("document_ids") or [] if not (isinstance(d, str) and d in ids)]
    if dropped:
        problems.append(f"{stage} check cited ids it wasn't shown")
    reason = data.get("reason")
    reason = reason if isinstance(reason, str) else ""
    return Check(stage, ids, data["contains_answer"], evidence, reason[:300]), problems


def rewrite_queries(question: str, client: Chat, n: int = REWRITES) -> tuple[list[str], list[str]]:
    if n < 1:
        return [], []
    reply = client.chat(
        [
            {"role": "system", "content": REWRITE_PROMPT.format(n=n)},
            {"role": "user", "content": f"Question: {question}"},
        ],
        max_tokens=REWRITE_TOKENS,
    )
    data = _json(reply.content)
    queries = data.get("queries") if data else None
    if not isinstance(queries, list):
        return [], ["rewrite reply was not the requested JSON"]
    return [q.strip() for q in queries if isinstance(q, str) and q.strip()][:n], []


def deeper_hits(question: str, retrieved: list[str], search: Search, queries: list[str]) -> list[Hit]:
    """Documents the agent didn't see: the question's own ranking down to DEEP_K, then each
    rewritten query's top REWRITE_K, without repeats, in that order."""
    seen = set(retrieved)
    out: list[Hit] = []
    for hit in search(question, DEEP_K):
        if hit.doc_id not in seen:
            seen.add(hit.doc_id)
            out.append(hit)
    for query in queries:
        for hit in search(query, REWRITE_K):
            if hit.doc_id not in seen:
                seen.add(hit.doc_id)
                out.append(hit)
    return out


def diagnose(question: str, retrieved: list[Hit], search: Search, fetch: Fetch, client: Chat) -> Diagnosis:
    """The cause of one failed question, with the checks that decided it."""
    diagnosis = Diagnosis(cause="missing_knowledge")
    for start in range(0, len(retrieved), BATCH):
        check, problems = check_batch(question, retrieved[start : start + BATCH], "retrieved", fetch, client)
        diagnosis.checks.append(check)
        diagnosis.problems += problems
        if check.contains_answer:
            diagnosis.cause, diagnosis.evidence = "model", check.evidence
            return diagnosis
    queries, problems = rewrite_queries(question, client)
    diagnosis.queries, diagnosis.problems = queries, diagnosis.problems + problems
    deeper = deeper_hits(question, [h.doc_id for h in retrieved], search, queries)
    for start in range(0, len(deeper), BATCH):
        check, problems = check_batch(question, deeper[start : start + BATCH], "deeper", fetch, client)
        diagnosis.checks.append(check)
        diagnosis.problems += problems
        if check.contains_answer:
            diagnosis.cause, diagnosis.evidence = "retrieval", check.evidence
            return diagnosis
    return diagnosis
