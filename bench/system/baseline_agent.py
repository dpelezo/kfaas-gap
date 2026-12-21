"""The baseline agent: a plain RAG agent whose failures the gap detector diagnoses.

System side: reads only the public question file (opaque id, question, split), the
keyword index and the model. For each question it retrieves the top-k documents, asks the
model to answer from them alone, and writes:

- answers.jsonl: {"id", "answer", "document_ids"}; the scorer maps ids back for the
  benchmark's evaluator
- traces.jsonl: one trace per question, shaped like Langfuse's data model (a trace with a
  retrieval SPAN and a GENERATION with model, usage and timing), which is the input the
  gap detector reads
- errors.jsonl: one row per failed model call (a log; the question is retried on resume)
- run.json: the settings the run started with; a resume with different settings is refused
- summary.json: counts, token use, cost and whether the run is complete; written last

Optional (`--extra-fields N --field-index FIELD_SQLITE`, off by default): after the top-k keyword
files, add up to N files from a search over titles and path words (kfaas_gaps.field_index) whose
documents aren't already shown. Each document in the trace says which search found it ("via").

Optional (`--reflect`, off by default, tuning only; issue #60): after the answer above (the
draft), one more call names the first fact the question needs that the documents don't state, as
a keyword query. When the query isn't empty, the first file of each of up to 5 documents it finds
that aren't already shown is added, and the question is answered again over all of them. The
trace's one retrieval span lists every document the final answer saw ("via": keyword or reflect);
its generations are "draft" (only when it was replaced), "reflect" and "answer".

Optional (`--vectors DIR --corpus-sha256 HASH`, off by default, tuning only; kfaas #10): the top-k
documents come from keyword and vector search fused by reciprocal rank (kfaas_gaps.hybrid_docs),
one file per document, instead of keyword search alone.

Resumable: on start, answers and traces are reconciled to the questions that have both (so
each answered question has exactly one trace), and only the rest are asked. A spent token
budget stops the run cleanly with complete: false.

From the repo root:

    PYTHONPATH=src uv run python -m bench.system.baseline_agent PUBLIC_QUESTIONS INDEX OUT_DIR \
        [--split held_out] [--limit N] [--extra-fields N --field-index FIELD_SQLITE | --reflect]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from bench.system.units import HybridUnits, Unit, UnitIndex, check_max_bm25
from bench.system.units import file_id as units_file_id
from bench.system.units import load as load_units
from kfaas_gaps.field_index import FieldIndex
from kfaas_gaps.keyword_index import Hit, KeywordIndex
from kfaas_gaps.llm import BudgetExceededError, BudgetUnenforceableError, ChatClient, LLMError, Reply

TOP_K = 10
MAX_DOC_WORDS = 1500
MAX_ANSWER_TOKENS = 800
MAX_EXTRA_FIELDS = 10
EXTRA_DEPTH = 200  # title-and-path hits searched for up to N documents not already shown
NOT_FOUND = "The information is not found in the company records."
REFLECT_EXTRA = 5  # documents a reflection query may add
REFLECT_DEPTH = 200  # keyword hits searched for them
MAX_REFLECT_TOKENS = 200
MAX_QUERY_CHARS = 200
UNITS_K = 5  # Knowledge Units shown beside the documents (fix condition 1, kfaas #10)
_JSON_OBJECT = re.compile(r"\{.*\}", re.S)

SYSTEM_PROMPT = f"""You answer questions about a company using only its internal documents, given below.

Rules:
- Use only facts stated in the documents. Don't guess or use outside knowledge.
- If the documents don't contain the answer, the answer is exactly: "{NOT_FOUND}"
- When documents disagree, prefer the most recent one and say what changed.
- Be complete but concise.

Reply with JSON only, no other text:
{{"answer": "<your answer>", "document_ids": ["<id of each document your answer relies on>"]}}"""

# fixed in kfaas #10 before the run; added to the system prompt only when units are served
UNITS_PROMPT = """
Some questions also come with facts drafted from the company's documents, each with the document it
comes from and that document's exact words. Use a fact only when its quote supports it. When you
use one, list its document's id among the document ids your answer relies on."""

# fixed in kfaas #10 before the run (the prompt condition): replaces SYSTEM_PROMPT + UNITS_PROMPT when
# units are served with units_prompt "facts-first", so the rules cover facts as well as documents
FACTS_FIRST_PROMPT = f"""You answer questions about a company using only facts drafted from its
internal documents and the documents themselves, given below.

Rules:
- Use only what the facts and documents state. Don't guess or use outside knowledge.
- Each fact comes with the document it was drafted from and that document's exact words.
  Use a fact when its quote supports it.
- When a fact states the answer, answer with it directly, even if its document isn't among
  the documents below.
- Only if neither the facts nor the documents contain the answer, the answer is exactly:
  "{NOT_FOUND}"
- When sources disagree, prefer the most recent one and say what changed.
- Be complete but concise.

Reply with JSON only, no other text:
{{"answer": "<your answer>",
 "document_ids": ["<id of each document your answer relies on, including each used fact's document>"]}}"""
UNITS_PROMPTS = ("default", "facts-first")

# fixed in issue #60 before the run; changing it is a new condition
REFLECT_PROMPT = """You check a draft answer to a question about a company against the internal documents it was written from, given below.

Find the first fact the question needs that the documents don't state: a claim in the draft that no document supports, or, if the draft says the information is not found, the information that is missing. Write a short keyword search query, at most 12 words, that would find a document stating that fact.

If the documents state every fact the question needs, the query is empty.

Reply with JSON only, no other text:
{"missing": "<the fact, or empty>", "query": "<the search query, or empty>"}"""  # noqa: E501


@dataclass(frozen=True)
class Retrieved:
    hit: Hit
    text: str
    truncated: bool
    via: str = "keyword"


Search = Callable[[str, int], list[Hit]]
Step = tuple[str, list[dict[str, str]], "Reply | None", list[str]]  # name, messages, reply, problems
Fetch = Callable[[str, str], str]


def retrieve(
    question: str,
    search: Search,
    fetch: Fetch,
    k: int = TOP_K,
    extra_search: Search | None = None,
    extra: int = 0,
) -> list[Retrieved]:
    """The top k keyword files, then the first title-and-path file of each of up to `extra`
    documents that aren't among the keyword files."""
    hits = [(h, "keyword") for h in search(question, k)]
    if extra:
        if extra_search is None:
            raise ValueError("extra files need a title-and-path search")
        shown = {h.doc_id for h, _ in hits}
        hits += [(h, "title_path") for h in _new_documents(extra_search(question, EXTRA_DEPTH), shown, extra)]
    return [_fetched(hit, via, fetch) for hit, via in hits]


def _new_documents(hits: list[Hit], shown: set[str], n: int) -> list[Hit]:
    """The first file of each of up to n documents not in `shown` (which it updates), in rank order."""
    added: list[Hit] = []
    for h in hits:
        if len(added) == n:
            break
        if h.doc_id not in shown:
            shown.add(h.doc_id)
            added.append(h)
    return added


def _fetched(hit: Hit, via: str, fetch: Fetch) -> Retrieved:
    words = fetch(hit.doc_id, hit.path).split()
    return Retrieved(hit, " ".join(words[:MAX_DOC_WORDS]), len(words) > MAX_DOC_WORDS, via)


def reflect_more(query: str, search: Search, fetch: Fetch, docs: list[Retrieved]) -> list[Retrieved]:
    """Up to REFLECT_EXTRA documents the reflection query finds that aren't among `docs`."""
    shown = {d.hit.doc_id for d in docs}
    return [
        _fetched(h, "reflect", fetch)
        for h in _new_documents(search(query, REFLECT_DEPTH), shown, REFLECT_EXTRA)
    ]


def _facts(units: list[Unit]) -> str:
    return "\n\n".join(
        f'[fact {n}] from document id={u.doc_id}\n{u.statement}\nQuote: "{u.quote}"'
        for n, u in enumerate(units, 1)
    )


def _context(docs: list[Retrieved]) -> str:
    blocks = []
    for n, d in enumerate(docs, 1):
        h = d.hit
        note = " (cut to its first 1,500 words)" if d.truncated else ""
        blocks.append(
            f"[document {n}] id={h.doc_id} source={h.source} date={h.date or 'unknown'}{note}\n{d.text}"
        )
    return "\n\n".join(blocks) if blocks else "(no documents were found)"


def build_messages(
    question: str, docs: list[Retrieved], units: list[Unit] | None = None, facts_first: bool = False
) -> list[dict[str, str]]:
    """With `units` (even none found), the system prompt gains UNITS_PROMPT, or with `facts_first`
    is FACTS_FIRST_PROMPT instead; found units are listed before the documents."""
    if facts_first and units is None:
        raise ValueError("facts_first needs units")
    if units is None:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Documents:\n\n{_context(docs)}\n\nQuestion: {question}"},
        ]
    facts = f"Facts:\n\n{_facts(units)}\n\n" if units else ""
    return [
        {
            "role": "system",
            "content": FACTS_FIRST_PROMPT if facts_first else SYSTEM_PROMPT + "\n" + UNITS_PROMPT,
        },
        {"role": "user", "content": f"{facts}Documents:\n\n{_context(docs)}\n\nQuestion: {question}"},
    ]


def build_reflect_messages(question: str, docs: list[Retrieved], draft: str) -> list[dict[str, str]]:
    user = f"Documents:\n\n{_context(docs)}\n\nQuestion: {question}\n\nDraft answer: {draft}"
    return [{"role": "system", "content": REFLECT_PROMPT}, {"role": "user", "content": user}]


def parse_reflection(content: str) -> tuple[str, list[str]]:
    """(query, problems): the reflection's query, whitespace collapsed and capped, or "" for none.
    A reply that isn't the requested JSON gives no query. Never raises."""
    match = _JSON_OBJECT.search(content)
    try:
        data: Any = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("query"), str):
        return "", ["reflection was not the requested JSON"]
    return " ".join(data["query"].split())[:MAX_QUERY_CHARS].rstrip(), []


_FINISH = re.compile(r"[a-z_]{1,32}")


def _finish_label(value: Any) -> str:
    """A provider's finish_reason as a safe log label: plain lowercase words, else "other"."""
    if value is None:
        return "none"
    return value if isinstance(value, str) and _FINISH.fullmatch(value) else "other"


def _reasoning_tokens(usage: Any) -> int:
    """Reasoning tokens a reply reports (usage.completion_tokens_details.reasoning_tokens), else 0."""
    details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    value = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return value if isinstance(value, int) and value >= 0 else 0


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
    cited = data.get("document_ids")
    if not isinstance(cited, list):
        cited, problems = [], ["document_ids was missing or not a list"]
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
    extra: int = 0,
    steps: tuple[Step, ...] = (),
    reflect_query: str | None = None,
    last: str = "answer",
    index: str = "keyword-bm25",
) -> dict:
    """`steps` are the generations before the last one (the draft, the reflection); `reflect_query`
    is the reflection's query when reflection is on ("" for none). `last` names the last generation:
    "answer", or the call that failed (an error trace for a failed reflection says "reflect"). `index`
    names the document search."""
    trace_id = str(uuid.uuid4())
    query: dict[str, Any] = {"query": item["question"], "k": TOP_K, "index": index}
    if extra:
        query["extra"] = {"k": extra, "index": "title-path-bm25"}
    if reflect_query is not None:
        query["reflect"] = {"query": reflect_query, "k": REFLECT_EXTRA, "index": "keyword-bm25"}
    tagged = bool(extra) or reflect_query is not None
    retrieval = {
        "id": str(uuid.uuid4()),
        "traceId": trace_id,
        "type": "SPAN",
        "name": "retrieve",
        "input": query,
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
                    **({"via": d.via} if tagged else {}),
                }
                for d in docs
            ]
        },
    }
    generations = [_generation(trace_id, *step, None) for step in steps]
    generations.append(_generation(trace_id, last, messages, reply, problems, error))
    return {
        "id": trace_id,
        "name": "baseline-agent",
        "input": {"question_id": item["id"], "question": item["question"]},
        "output": {"answer": answer, "document_ids": cited} if not error else None,
        "metadata": {"split": item["split"]},
        "observations": [retrieval, *generations],
    }


def _generation(
    trace_id: str,
    name: str,
    messages: list[dict[str, str]],
    reply: Reply | None,
    problems: list[str],
    error: str | None,
) -> dict:
    return {
        "id": str(uuid.uuid4()),
        "traceId": trace_id,
        "type": "GENERATION",
        "name": name,
        "model": None,
        "input": messages,
        "output": reply.content if reply else None,
        "usage": reply.usage if reply else {},
        "metadata": {
            "finish_reason": reply.finish_reason if reply else None,
            "provider": reply.provider if reply else None,
            "reported_model": reply.model if reply else None,
            "seconds": reply.seconds if reply else None,
            "problems": problems,
        },
        "level": "ERROR" if error else "DEFAULT",
        "statusMessage": error,
    }


def _cut_unfinished(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "rb+") as fh:
        data = fh.read()
        if data and not data.endswith(b"\n"):
            fh.seek(0)
            fh.truncate(data.rfind(b"\n") + 1)


def _rows(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.endswith("\n")]


def _rewrite(path: str, rows: list[dict]) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)


def reconcile(answers_path: str, traces_path: str) -> set[str]:
    """Keep only questions with both an answer and a trace (the first of each); return their ids."""
    for path in (answers_path, traces_path):
        _cut_unfinished(path)
    answers, traces = _rows(answers_path), _rows(traces_path)
    answered = {a["id"] for a in answers}
    traced = {t["input"]["question_id"] for t in traces}
    keep = answered & traced
    seen_a: set[str] = set()
    seen_t: set[str] = set()
    kept_answers = [a for a in answers if a["id"] in keep and not (a["id"] in seen_a or seen_a.add(a["id"]))]
    kept_traces = [
        t
        for t in traces
        if t["input"]["question_id"] in keep
        and not (t["input"]["question_id"] in seen_t or seen_t.add(t["input"]["question_id"]))
    ]
    if len(kept_answers) != len(answers):
        _rewrite(answers_path, kept_answers)
    if len(kept_traces) != len(traces):
        _rewrite(traces_path, kept_traces)
    return keep


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _set_model(trace: dict, model: str) -> None:
    for obs in trace["observations"]:
        if obs["type"] == "GENERATION":
            obs["model"] = model


def _recording_settings(client: ChatClient) -> dict:
    """How replies were made: live, record or replay. A replay names its recording, by content."""
    made = {"mode": "live" if client.recording == "off" else client.recording}
    if client.recording == "replay" and client.recording_path:
        made["sha256"] = _sha256(client.recording_path)
    return {"recording": made}


def select(items: list[dict], split: str, limit: int) -> list[dict]:
    """The questions a run answers: the split's, or its first `limit`."""
    selected = [q for q in items if split == "all" or q["split"] == split]
    return selected[:limit] if limit else selected


def check_settings(path: str, settings: dict) -> None:
    """Record a new run's settings, or refuse to resume one that started with different settings."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            recorded = json.load(fh)
        changed = sorted(k for k in set(recorded) | set(settings) if recorded.get(k) != settings.get(k))
        if changed:
            raise SystemExit(
                f"this output folder was started with different settings ({', '.join(changed)}); "
                "use a new folder, so one run never mixes answers from two set-ups"
            )
        return
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=1)
    os.replace(path + ".tmp", path)


def run(
    questions_path: str,
    search: Search,
    fetch: Fetch,
    client: ChatClient,
    out_dir: str,
    split: str = "all",
    limit: int = 0,
    index_id: str = "",
    extra_search: Search | None = None,
    extra_fields: int = 0,
    field_index_id: str = "",
    reflect: bool = False,
    units: UnitIndex | HybridUnits | None = None,
    units_id: str = "",
    units_max_bm25: float | None = None,
    units_k: int = UNITS_K,
    units_rank_id: str = "",
    units_prompt: str = "default",
    doc_search: dict | None = None,
    index_sha256: str = "",
) -> dict:
    if units is not None and (reflect or extra_fields):
        raise ValueError("units, reflect and extra_fields are separate conditions: use one")
    if units is not None and split != "tuning":
        raise ValueError("units are unreviewed drafts: a tuning experiment only (kfaas #10)")
    if units is not None and not units_id:
        raise ValueError("units need the serve file's id")
    if units_max_bm25 is not None and units is None:
        raise ValueError("units_max_bm25 needs units")
    if units_max_bm25 is not None:
        check_max_bm25(units_max_bm25)  # before run.json records it, so a corrected retry can resume
    if doc_search is not None and split != "tuning":
        raise ValueError("doc_search is a tuning experiment: held_out keeps the frozen condition")
    if doc_search is not None and (reflect or extra_fields):
        raise ValueError("doc_search, reflect and extra_fields are separate conditions: use one")
    index_name = doc_search["kind"] if doc_search is not None else "keyword-bm25"
    if units_prompt not in UNITS_PROMPTS:
        raise ValueError(f"units_prompt must be one of {UNITS_PROMPTS}, got {units_prompt!r}")
    if units_prompt != "default" and units is None:
        raise ValueError("units_prompt needs units")
    if not 1 <= units_k <= 20:
        raise ValueError(f"units_k must be 1 to 20, got {units_k}")
    if isinstance(units, HybridUnits) != bool(units_rank_id):
        raise ValueError("hybrid units need units_rank_id (the embedding model's identity), and only they")
    if isinstance(units, HybridUnits) and units_max_bm25 is not None:
        raise ValueError("a bm25 floor and hybrid ranking are separate conditions: use one")
    if reflect and extra_fields:
        raise ValueError("reflect and extra_fields are separate conditions: use one")
    if reflect and split != "tuning":
        raise ValueError("reflect is a tuning experiment: held_out keeps the frozen condition")
    if not 0 <= extra_fields <= MAX_EXTRA_FIELDS:
        raise ValueError(f"extra_fields must be 0 to {MAX_EXTRA_FIELDS}, got {extra_fields}")
    if extra_fields and (extra_search is None or not field_index_id):
        raise ValueError("extra_fields needs a title-and-path search and its index id")
    if extra_fields and split != "tuning":
        raise ValueError("extra_fields is a tuning experiment: held_out keeps the frozen condition")
    if split not in ("all", "tuning", "held_out"):
        raise ValueError(f"split must be all, tuning or held_out, not {split!r}")
    if bool(index_id) != bool(index_sha256):
        raise ValueError(
            "index_id and index_sha256 go together: a name and size can't tell two indexes apart"
        )
    if limit < 0:
        raise ValueError(f"limit must be 0 (all) or more, got {limit}")
    os.makedirs(out_dir, exist_ok=True)
    answers_path, traces_path = os.path.join(out_dir, "answers.jsonl"), os.path.join(out_dir, "traces.jsonl")
    errors_path, summary_path = os.path.join(out_dir, "errors.jsonl"), os.path.join(out_dir, "summary.json")
    check_settings(
        os.path.join(out_dir, "run.json"),
        {
            "model": client.model,
            "base_url": client.base_url,
            "extra_body": client.extra_body,
            "top_k": TOP_K,
            "max_doc_words": MAX_DOC_WORDS,
            "max_answer_tokens": MAX_ANSWER_TOKENS,
            "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
            "index": index_id,
            **({"index_sha256": index_sha256} if index_sha256 else {}),
            **_recording_settings(client),
            "questions_sha256": _sha256(questions_path),
            # recorded only when on, so a default run's settings are unchanged
            **({"extra_fields": extra_fields, "field_index": field_index_id} if extra_fields else {}),
            **({"doc_search": doc_search} if doc_search is not None else {}),
            **(
                {
                    "reflect": {
                        "extra": REFLECT_EXTRA,
                        "depth": REFLECT_DEPTH,
                        "max_tokens": MAX_REFLECT_TOKENS,
                        "prompt_sha256": hashlib.sha256(REFLECT_PROMPT.encode()).hexdigest(),
                    }
                }
                if reflect
                else {}
            ),
            **(
                {
                    "units": {
                        "k": units_k,
                        "file": units_id,
                        "prompt_sha256": hashlib.sha256(
                            (FACTS_FIRST_PROMPT if units_prompt == "facts-first" else UNITS_PROMPT).encode()
                        ).hexdigest(),
                        # only when not the default, so earlier runs' records are unchanged
                        **({"prompt": units_prompt} if units_prompt != "default" else {}),
                        # only with a floor, so a run without one records what condition 1 recorded
                        **({"max_bm25": units_max_bm25} if units_max_bm25 is not None else {}),
                        # only when hybrid, so a keyword run records what earlier runs recorded
                        **({"rank": "hybrid-rrf", "model": units_rank_id} if units_rank_id else {}),
                    }
                }
                if units is not None
                else {}
            ),
        },
    )
    if os.path.exists(summary_path):
        os.unlink(summary_path)
    with open(questions_path, encoding="utf-8") as fh:
        items = [json.loads(line) for line in fh]
    selected = select(items, split, limit)
    done = reconcile(answers_path, traces_path)
    _cut_unfinished(errors_path)  # appended to below, so a half-written last line would corrupt the next
    started = time.monotonic()
    answered = errors = parse_problems = empty_answers = reasoning_tokens = 0
    finish_reasons: Counter[str] = Counter()
    empty_by_finish: Counter[str] = Counter()
    reasoning_in_empty = 0
    problem_kinds: Counter[str] = Counter()
    reflections: Counter[str] = Counter()
    unit_counts: Counter[str] = Counter()
    stopped_by_budget = False
    stopped_reason: str | None = None
    with (
        open(answers_path, "a", encoding="utf-8") as answers,
        open(traces_path, "a", encoding="utf-8") as traces,
        open(errors_path, "a", encoding="utf-8") as error_log,
    ):
        for item in selected:
            if item["id"] in done:
                continue
            docs = retrieve(item["question"], search, fetch, extra_search=extra_search, extra=extra_fields)
            served = (
                units.search(item["question"], units_k, max_bm25=units_max_bm25)
                if units is not None
                else None
            )
            messages = build_messages(
                item["question"], docs, served, facts_first=units_prompt == "facts-first"
            )
            reply: Reply | None = None
            error: str | None = None
            steps: list[Step] = []
            reflect_query: str | None = None
            added: list[Retrieved] = []
            last = "answer"  # the call in flight: an error is logged against it, with its messages
            try:
                reply = client.chat(messages, max_tokens=MAX_ANSWER_TOKENS)
                if reflect:
                    draft = reply
                    draft_answer, _, draft_problems = parse_reply(draft.content, {d.hit.doc_id for d in docs})
                    reply = None  # until the reflection is done, the draft isn't the answer
                    steps = [("draft", messages, draft, draft_problems)]
                    rmessages = build_reflect_messages(item["question"], docs, draft_answer)
                    last, draft_messages, messages = "reflect", messages, rmessages
                    rreply = client.chat(rmessages, max_tokens=MAX_REFLECT_TOKENS)
                    last, messages = "answer", draft_messages
                    reflect_query, rproblems = parse_reflection(rreply.content)
                    steps.append(("reflect", rmessages, rreply, rproblems))
                    added = reflect_more(reflect_query, search, fetch, docs) if reflect_query else []
                    if added:
                        docs = docs + added
                        messages = build_messages(item["question"], docs)
                        reply = client.chat(messages, max_tokens=MAX_ANSWER_TOKENS)
                    else:
                        # the draft is final: it is the answer, not a step before it
                        steps, reply = steps[1:], draft
            except BudgetExceededError as err:  # the token budget or the cost cap: the message says which
                stopped_by_budget = True
                stopped_reason = str(err)
                break
            except BudgetUnenforceableError as err:
                # the budget can't be kept: stop the run instead of sending the remaining questions
                stopped_reason = str(err)
                trace = make_trace(
                    item,
                    docs,
                    messages,
                    None,
                    "",
                    [],
                    [],
                    str(err),
                    extra_fields,
                    tuple(steps),
                    reflect_query,
                    last,
                    index=index_name,
                )
                _set_model(trace, client.model)
                error_log.write(json.dumps(trace, ensure_ascii=False) + "\n")
                error_log.flush()
                errors += 1
                break
            except LLMError as err:
                error = str(err)
            if reply is not None:
                allowed = {d.hit.doc_id for d in docs} | {u.doc_id for u in served or []}
                answer, cited, problems = parse_reply(reply.content, allowed)
                if reply.truncated:
                    problems.append("reply stopped at the token limit")
            else:
                answer, cited, problems = "", [], []
            trace = make_trace(
                item,
                docs,
                messages,
                reply,
                answer,
                cited,
                problems,
                error,
                extra_fields,
                tuple(steps),
                reflect_query,
                last if error else "answer",
                index=index_name,
            )
            _set_model(trace, client.model)
            if served is not None:
                trace["observations"][0]["output"]["units"] = [u.id for u in served]
            if error:
                error_log.write(json.dumps(trace, ensure_ascii=False) + "\n")
                error_log.flush()
                errors += 1
                continue
            traces.write(json.dumps(trace, ensure_ascii=False) + "\n")
            traces.flush()
            parse_problems += bool(problems)
            assert reply is not None
            finish = _finish_label(reply.finish_reason)
            finish_reasons[finish] += 1
            problem_kinds.update(p.split(":", 1)[0] for p in problems)
            if reflect:
                # answered questions only, like the counters above: queries + empty_queries = answered
                reflections["queries" if reflect_query else "empty_queries"] += 1
                reflections["not_json"] += any(s[0] == "reflect" and s[3] for s in steps)
                reflections["documents_added"] += len(added)
                reflections["queries_adding_nothing"] += bool(reflect_query) and not added
            if served is not None:
                # answered questions only: with_units + without_units = answered
                unit_counts["with_units" if served else "without_units"] += 1
                unit_counts["units_served"] += len(served)
                unit_doc_ids = {u.doc_id for u in served} - {d.hit.doc_id for d in docs}
                unit_counts["answers_citing_a_unit_only_document"] += bool(unit_doc_ids & set(cited))
            reasoning = _reasoning_tokens(reply.usage)
            reasoning_tokens += reasoning
            if not answer:
                empty_answers += 1
                empty_by_finish[finish] += 1
                reasoning_in_empty += reasoning
            answers.write(
                json.dumps({"id": item["id"], "answer": answer, "document_ids": cited}, ensure_ascii=False)
                + "\n"
            )
            answers.flush()
            answered += 1
    have = reconcile(answers_path, traces_path)
    selected_ids = {q["id"] for q in selected}
    summary = {
        "split": split,
        "limit": limit,
        "selected": len(selected_ids),
        "answered_total": len(selected_ids & have),
        "answered_this_run": answered,
        "errors_this_run": errors,
        "replies_with_problems_this_run": parse_problems,
        # counts only (no model text), so the job log shows why replies went wrong
        "replies_this_run": {
            "finish_reasons": dict(sorted(finish_reasons.items())),
            "problems": dict(sorted(problem_kinds.items())),
            "empty_answers": empty_answers,
            "empty_answers_by_finish_reason": dict(sorted(empty_by_finish.items())),
            "reasoning_tokens": reasoning_tokens,
            "reasoning_tokens_in_empty_answers": reasoning_in_empty,
        },
        "stopped_by_budget": stopped_by_budget,
        "stopped_reason": stopped_reason,
        "complete": selected_ids <= have,
        "seconds": round(time.monotonic() - started, 1),
        "top_k": TOP_K,
        "max_doc_words": MAX_DOC_WORDS,
        "doc_search": index_name,
        **({"extra_fields": extra_fields} if extra_fields else {}),
        **(
            {
                "reflect_this_run": {
                    k: reflections[k]
                    for k in (
                        "queries",
                        "empty_queries",
                        "not_json",
                        "documents_added",
                        "queries_adding_nothing",
                    )
                }
            }
            if reflect
            else {}
        ),
        **(
            {
                "units_this_run": {
                    k: unit_counts[k]
                    for k in (
                        "with_units",
                        "without_units",
                        "units_served",
                        "answers_citing_a_unit_only_document",
                    )
                },
                "units_k": units_k,
                "units_max_bm25": units_max_bm25,
                "units_rank": "hybrid-rrf" if units_rank_id else "keyword",
                "units_prompt": units_prompt,
            }
            if units is not None
            else {}
        ),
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
    parser.add_argument("--extra-fields", type=int, default=0, help="title-and-path files added (0 = off)")
    parser.add_argument("--field-index", default="", help="the title-and-path index, for --extra-fields")
    parser.add_argument(
        "--reflect", action="store_true", help="reflect on the draft and search once more (issue #60)"
    )
    parser.add_argument(
        "--units", default="", help="a serve file of Knowledge Units (kfaas #10, tuning only)"
    )
    parser.add_argument(
        "--units-max-bm25",
        type=float,
        default=None,
        help="serve a unit only when its bm25 is at most this (negative; fix condition 2, kfaas #10)",
    )
    parser.add_argument("--units-k", type=int, default=UNITS_K, help="units served per question (1 to 20)")
    parser.add_argument(
        "--units-rank",
        choices=["keyword", "hybrid"],
        default="keyword",
        help="hybrid: fuse keyword and dense-vector rankings (local bge-small; kfaas #10)",
    )
    parser.add_argument(
        "--units-prompt",
        choices=list(UNITS_PROMPTS),
        default="default",
        help="facts-first: rules that cover facts as well as documents (the prompt condition, kfaas #10)",
    )
    parser.add_argument(
        "--vectors",
        default="",
        help="the vectors workflow's shards: search documents by keyword and vector, fused (kfaas #10)",
    )
    parser.add_argument("--corpus-sha256", default="", help="the sealed corpus the shards belong to")
    parser.add_argument("--vectors-run", default="", help="the vectors run, recorded with the settings")
    args = parser.parse_args(argv)
    if bool(args.vectors) != bool(args.corpus_sha256):
        parser.error("--vectors and --corpus-sha256 go together")
    if args.units_prompt != "default" and not args.units:
        parser.error("--units-prompt needs --units")
    if args.units_max_bm25 is not None and not args.units:
        parser.error("--units-max-bm25 needs --units")
    if (args.units_rank != "keyword" or args.units_k != UNITS_K) and not args.units:
        parser.error("--units-rank and --units-k need --units")
    if args.units_rank == "hybrid" and args.units_max_bm25 is not None:
        parser.error("--units-max-bm25 and --units-rank hybrid are separate conditions: use one")
    if args.extra_fields and not args.field_index:
        parser.error("--extra-fields needs --field-index")
    units: UnitIndex | HybridUnits | None = UnitIndex(load_units(args.units)) if args.units else None
    units_rank_id = ""
    embedder = None
    if args.vectors or args.units_rank == "hybrid":
        from kfaas_gaps.vectors import MODEL, fastembed_embedder

        embedder = fastembed_embedder()  # before any paid call, so a missing model fails fast
        if units is not None and args.units_rank == "hybrid":
            from kfaas_gaps.vector_index import BGE_PREFIX

            units = HybridUnits(units, embedder.embed, BGE_PREFIX, embedder.count_tokens)
            units_rank_id = f"{MODEL}:{embedder.model_sha256}"
    index = KeywordIndex(args.index)
    index_id = f"{os.path.basename(args.index)}:{os.path.getsize(args.index)}"
    search, doc_search = index.search, None
    if args.vectors and embedder is not None:
        from kfaas_gaps.hybrid_docs import FUSION_DEPTH, RRF_K, HybridDocs
        from kfaas_gaps.vector_index import VectorIndex

        vectors = VectorIndex.load(args.vectors, args.corpus_sha256, embedder.model_sha256)
        docs = HybridDocs(index, vectors, embedder.embed)
        with open(args.questions, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        docs.prefetch([q["question"] for q in select(rows, args.split, args.limit)])
        search = docs.search
        doc_search = {
            "kind": "hybrid-rrf",
            "rrf_k": RRF_K,
            "depth": FUSION_DEPTH,
            "vectors_run": args.vectors_run or None,
            "corpus_sha256": args.corpus_sha256,
            "embedding_model_sha256": embedder.model_sha256,
        }
    fields = FieldIndex(args.index, args.field_index) if args.extra_fields else None
    field_index_id = (
        f"{os.path.basename(args.field_index)}:{os.path.getsize(args.field_index)}" if fields else ""
    )
    summary = run(
        args.questions,
        search,
        index.text,
        ChatClient.from_env(),
        args.out_dir,
        args.split,
        args.limit,
        index_id=index_id,
        extra_search=fields.search if fields else None,
        extra_fields=args.extra_fields,
        field_index_id=field_index_id,
        reflect=args.reflect,
        units=units,
        units_id=units_file_id(args.units) if args.units else "",
        units_max_bm25=args.units_max_bm25,
        units_k=args.units_k,
        units_rank_id=units_rank_id,
        units_prompt=args.units_prompt,
        doc_search=doc_search,
        index_sha256=_sha256(args.index),
    )
    json.dump(summary, sys.stdout, indent=1)
    print()
    if not summary["complete"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
