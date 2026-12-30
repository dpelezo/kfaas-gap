"""System side: T1 through the MCP server (bench/plan.md), the method `kfaas-gap mcp` ships.

    PYTHONPATH=src uv run python -m bench.system.mcp_detect TRACES FAILED_IDS CORPUS OUT_DIR \
        --max-calls N [--dry-run]

TRACES is the agent's traces.jsonl, FAILED_IDS the JSON list of the opaque question IDs judged
wrong (from the scorer-side failures job: no causes, gold documents or question types), CORPUS the
sealed corpus.jsonl. The corpus becomes pages in memory, one per document, named by its corpus path
and cut into parts by `docs_folder.split`, as `docs_folder.load` does for a folder's files.

The session (kfaas_gaps.assistant) and the MCP server (kfaas_gaps.mcp_server) are used as they
are: the plan is built with `report.prepare`, as `find_wrong_answers` builds it, once, and kept in
one Session for the whole run. Each failure gets a fresh conversation with the assistant model,
offered only `diagnose_wrong_answer` and `make_gap_report`, whose schemas and descriptions, and
the server's instructions, come from `make_server`. Every tool call goes through the server, so a
refusal reaches the assistant as the server words it. The assistant names passages; the session's
own rule turns them into a cause. The assistant never writes a label.

Outcomes, one per failure:
- labelled: make_gap_report succeeded; the cause is the session's
- limit, no_report, refused_report, left_out: a wrong label ("none"), never a reason to re-run
- provider_error (after one retry) and budget_stop: unfinished. More than 5% of the failures
  unfinished makes the run incomplete.

Writes OUT_DIR/labels.jsonl ({"id", "cause"}: what bench/scorer/causes.py --detector reads),
OUT_DIR/details.jsonl (per failure: outcome, tool calls, tokens, the passages named; no document
text, no model text) and OUT_DIR/summary.json (settings, counts, usage), labels and details
appended to .part files as each failure ends and renamed when the run does.

--dry-run calls no model: a scripted assistant takes the longest legal path on every failure
(every passage cut short read in full, one extra search, nothing named), to measure tool calls and
prompt size before a paid run. Its token counts are estimates at 4 characters a token.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import resource
import shutil
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from kfaas_gaps.assistant import Session
from kfaas_gaps.docs_folder import Page, split
from kfaas_gaps.import_traces import load_records
from kfaas_gaps.llm import (
    BudgetExceededError,
    BudgetUnenforceableError,
    ChatClient,
    LLMError,
    Reply,
)
from kfaas_gaps.mcp_server import make_server
from kfaas_gaps.report import OUT, Plan, prepare

OFFERED = ("diagnose_wrong_answer", "make_gap_report")
UNLABELLED = "none"  # a wrong label: bench/scorer/causes.py counts it as a miss
UNFINISHED_SHARE = 0.05
MAX_TOKENS = 2_000  # per reply: the assistant writes tool calls, not prose
TEMPERATURE = 0.0
DRY_RUN_MAX_CALLS = 100
RETRY_SECONDS = 5.0
# the sealed corpus (bench/results/phase0.md): the command refuses any other
SEALED_CORPUS_SHA256 = "b6479f8b8068794552c225638c2fbd30acf5bb30eefa1bdc36f132bc4b6f09dd"
CONDITIONS = ("mcp-v0.1.0", "mcp-search-first", "mcp-vector-search")
VECTOR_CONDITION = "mcp-vector-search"  # the one that searches with vectors (bench/plan.md)
OPENING = (
    "find_wrong_answers has already run. Diagnose this one wrong answer with diagnose_wrong_answer, "
    "then call make_gap_report once, with your finding for it alone.\ntrace_id: {trace_id}"
)
FINAL = ("summary.json", "labels.jsonl", "details.jsonl")
WRONG = ("limit", "no_report", "refused_report", "left_out")
UNFINISHED = ("provider_error", "budget_stop")


class ProviderError(Exception):
    """A model call that failed after its retry: the failure is unfinished."""


class ToolClient(ChatClient):
    """The repo's client, with tools: the same budget, cost cap, retries and usage counts."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.retries = 0  # one policy: the harness retries each model step once (Harness._model)
        if self.recording != "off":
            raise LLMError("tool calls aren't recorded or replayed")
        if "tools" in self.extra_body or "tool_choice" in self.extra_body:
            raise LLMError("LLM_EXTRA_BODY can't set tools or tool_choice; those come from the harness")

    def step(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[Reply, dict]:
        """One reply, and its message with any tool calls."""
        if self.unenforceable is not None:
            raise BudgetUnenforceableError(f"no further calls: {self.unenforceable}")
        sent = json.dumps(messages, ensure_ascii=False) + json.dumps(tools, ensure_ascii=False)
        estimate = -(-len(sent) // 2) + MAX_TOKENS  # high, as the client's own estimate is
        self._check_fits(estimate)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
        }
        body.update(self.extra_body)
        started = time.monotonic()
        data = self._post(body, estimate)
        reply = self._read(data, time.monotonic() - started)
        return reply, data["choices"][0]["message"]


def file_sha256(path: str) -> str:
    """The sealed corpus's identity, as tools/export_corpus.py records it."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pages(corpus: str, doc_of: dict[str, str] | None = None) -> list[Page]:
    """One page per corpus document, named by its path, in parts as a docs folder's files are.
    With doc_of, also fills it with each page's corpus document ID by path."""
    pages: list[Page] = []
    with open(corpus, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.endswith("\n"):
                raise SystemExit(f"{corpus} line {n} is cut short")
            row = json.loads(line)
            parts = split(row["text"])
            if parts:
                pages.append(Page(row["path"], row.get("title") or row["path"], tuple(parts)))
                if doc_of is not None:
                    doc_of[row["path"]] = row["doc_id"]
    if len({p.path for p in pages}) != len(pages):
        raise SystemExit(f"{corpus} holds two documents with one path")
    pages.sort(key=lambda p: p.path)
    return pages


def make_plan(traces: str, failed: list[str], pages: list[Page]) -> tuple[Plan, dict[str, str]]:
    """The plan find_wrong_answers would make for these failures, and each trace's question ID."""
    records = load_records(traces)
    trace_of: dict[str, str] = {}
    for r in records:
        qid = (r.get("input") or {}).get("question_id")
        if not isinstance(qid, str) or not isinstance(r.get("id"), str):
            raise SystemExit("a trace has no question_id or no id")
        if qid in trace_of:
            raise SystemExit(f"question {qid} has two traces")
        trace_of[qid] = r["id"]
    missing = [q for q in failed if q not in trace_of]
    if missing:
        raise SystemExit(f"{len(missing)} failed questions have no trace, for example {missing[0]}")
    plan = prepare(records, pages, [trace_of[q] for q in failed])
    return plan, {trace_of[q]: q for q in failed}


def offered_tools(server: Any, loop: asyncio.AbstractEventLoop) -> list[dict[str, Any]]:
    """The two tools, as the server lists them, in the shape a chat endpoint takes."""
    listed = {t.name: t for t in loop.run_until_complete(server.list_tools())}
    missing = [name for name in OFFERED if name not in listed]
    if missing:
        raise SystemExit(f"the MCP server has no tool {missing[0]}")
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": listed[name].description or "",
                "parameters": listed[name].input_schema,
            },
        }
        for name in OFFERED
    ]


def call_tool(server: Any, loop: asyncio.AbstractEventLoop, name: str, args: dict) -> tuple[bool, str]:
    """(is_error, text): a tool's reply, or its refusal as the server words it."""
    try:
        result = loop.run_until_complete(server.call_tool(name, args))
    except Exception as err:  # the MCP library may be imported only by mcp_server.py
        if type(err).__name__ != "ToolError":
            raise
        return True, str(err)
    text = "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")
    return bool(getattr(result, "is_error", False)), text


@dataclass
class Outcome:
    outcome: str
    calls: int = 0
    cause: str = UNLABELLED
    named: list[str] = field(default_factory=list)


@dataclass
class Harness:
    server: Any
    loop: asyncio.AbstractEventLoop
    client: ToolClient
    tools: list[dict[str, Any]]
    instructions: str
    max_calls: int
    report_json: str
    session: Any = None  # to read which pages each failure was shown
    doc_of: dict[str, str] = field(default_factory=dict)  # corpus path -> document ID
    calls: int = 0  # in the current conversation, so a failure can say how far it got
    prompts: list[int] = field(default_factory=list)  # each model step's prompt tokens, this conversation

    def _model(self, messages: list[dict[str, Any]]) -> dict:
        for attempt in (0, 1):
            before = self.client.prompt_tokens
            try:
                return self.client.step(messages, self.tools)[1]
            except (BudgetExceededError, BudgetUnenforceableError):
                raise
            except LLMError as err:
                if attempt:
                    raise ProviderError(str(err)) from None
                self.client.sleep(RETRY_SECONDS)
            finally:
                # every attempt the provider billed, failed ones too, counted once
                if self.client.prompt_tokens > before:
                    self.prompts.append(self.client.prompt_tokens - before)
        raise AssertionError("unreachable")

    def _scoped(self, name: str, args: Any, ids: list[str]) -> str:
        """Why a call reaches outside this conversation's failure, or ""."""
        if not isinstance(args, dict):
            return ""  # the server refuses it
        if name == "diagnose_wrong_answer":
            asked = [args.get("trace_id")]
        else:
            findings = args.get("findings")
            asked = (
                [f.get("trace_id") for f in findings if isinstance(f, dict)]
                if isinstance(findings, list)
                else []
            )
        if any(isinstance(a, str) and a not in ids for a in asked):
            return f"Error: this conversation is about trace_id {ids[0]} only"
        return ""

    def converse(self, ids: list[str]) -> Outcome:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.instructions},
            {"role": "user", "content": OPENING.format(trace_id=ids[0])},
        ]
        self.calls, calls, refused = 0, 0, False
        self.prompts = []
        while True:
            if calls >= self.max_calls:
                return Outcome("limit", calls)
            message = self._model(messages)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                return Outcome("refused_report" if refused else "no_report", calls)
            messages.append(
                {"role": "assistant", "content": message.get("content"), "tool_calls": tool_calls}
            )
            for tc in tool_calls:
                if calls >= self.max_calls:
                    return Outcome("limit", calls)
                calls += 1
                self.calls = calls
                fn = tc.get("function") or {}
                name = fn.get("name")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args, is_error, text = None, True, "Error: the tool call's arguments aren't JSON"
                else:
                    if name not in OFFERED:
                        is_error, text = True, f"Error: no tool {json.dumps(name)} in this conversation"
                    elif out_of_scope := self._scoped(name, args, ids):
                        is_error, text = True, out_of_scope
                    else:
                        is_error, text = call_tool(self.server, self.loop, name, args)
                if name == "make_gap_report":
                    if not is_error and isinstance(args, dict):
                        return self._labelled(ids, args, calls)
                    refused = True
                messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": text})

    def documents(self, trace_id: str, names: list[str] | None = None) -> list[str]:
        """The corpus document IDs of the pages a failure was shown, or of the passages named.
        System side: pages the assistant saw, not the answer key."""
        seen = getattr(self.session, "_seen", {}).get(trace_id) if self.session else None
        if seen is None:
            return []
        by_name = {name: part for part, name in seen.names.items()}
        parts = (
            [by_name[n] for n in names if n in by_name]
            if names is not None
            else [p for p, n in seen.sent.items() if n > 0]
        )
        paths = {self.session._page_of[p].path for p in parts}
        return sorted({self.doc_of[path] for path in paths if path in self.doc_of})

    def _labelled(self, ids: list[str], args: dict, calls: int) -> Outcome:
        with open(self.report_json, encoding="utf-8") as fh:
            rows = {r["id"]: r for r in json.load(fh)["questions"]}
        causes = {rows[i]["cause"] for i in ids}
        if len(causes) != 1:
            raise SystemExit(f"the report gave {ids[0]}'s question more than one cause")
        named = next(f["passages"] for f in args["findings"])
        return Outcome("labelled", calls, causes.pop(), list(named))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def run(
    traces: str,
    failed: list[str],
    corpus: str,
    out_dir: str,
    client: ToolClient,
    max_calls: int,
    corpus_sha256: str,
    dry_run: bool = False,
    condition: str = "mcp-search-first",
    vectors_dir: str = "",
    vectors_run: str = "",
    embedder: Any = None,
) -> dict[str, Any]:
    """With vectors_dir (the third condition only), the session's extra search pools keyword and
    vector search over those shards' vectors, resolved to its parts (kfaas_gaps.part_vectors).
    `embedder` stands in for the real model in tests."""
    if (condition == VECTOR_CONDITION) != bool(vectors_dir) or bool(vectors_dir) != bool(vectors_run):
        raise SystemExit(
            f"--vectors and --vectors-run are for {VECTOR_CONDITION}, and that condition needs both"
        )
    out_dir = os.path.abspath(out_dir)
    done = [f for f in FINAL if os.path.exists(os.path.join(out_dir, f))]
    if done:
        raise SystemExit(f"{out_dir} already holds a run's {done[0]}: use an empty folder")
    os.makedirs(out_dir, exist_ok=True)
    started = time.monotonic()
    actual, traces_sha256 = file_sha256(corpus), file_sha256(traces)  # before the folder changes
    if actual != corpus_sha256:
        raise SystemExit(f"the corpus is {actual[:12]}, not the sealed {corpus_sha256[:12]}")
    doc_of: dict[str, str] = {}
    pages = load_pages(corpus, doc_of)
    plan, question_of = make_plan(traces, failed, pages)
    make_vectors, vector_settings = None, None
    if vectors_dir:
        make_vectors, vector_settings = shard_vectors(
            vectors_dir, corpus_sha256, pages, vectors_run, embedder
        )
    session = Session(docs=os.path.basename(corpus), vectors=make_vectors)
    loop = asyncio.new_event_loop()
    here = os.getcwd()
    work = tempfile.mkdtemp(prefix="mcp-detect-")
    try:
        session._use(plan, False)  # what find_wrong_answers does with the plan it makes
        loaded = round(time.monotonic() - started, 1)
        server = make_server(session=session)
        tools = offered_tools(server, loop)
        instructions = server.instructions or ""
        os.chdir(work)  # the server saves its report in the working folder
        harness = Harness(
            server,
            loop,
            client,
            tools,
            instructions,
            max_calls,
            os.path.join(work, OUT, "report.json"),
            session,
            doc_of,
        )
        return _diagnose(
            plan,
            question_of,
            harness,
            client,
            out_dir,
            failed,
            max_calls,
            dry_run,
            started,
            loaded,
            {
                "condition": condition,
                "extra_search": vector_settings or {"kind": "keyword"},
                "pages": len(pages),
                "corpus_sha256": actual,
                "traces_sha256": traces_sha256,
            },
        )
    finally:
        os.chdir(here)
        loop.close()
        session.close()
        shutil.rmtree(work, ignore_errors=True)


def shard_vectors(
    vectors_dir: str, corpus_sha256: str, pages: list[Page], vectors_run: str, embedder: Any = None
) -> tuple[Any, dict[str, Any]]:
    """The session's vectors from kfaas_gaps.vectors' shards: checked against the sealed corpus and
    the query model, resolved to these pages' parts, and refused unless every page has vectors."""
    from urllib.parse import quote

    from kfaas_gaps.assistant import VECTOR_POOL, VECTOR_READ
    from kfaas_gaps.detector import REWRITE_K
    from kfaas_gaps.part_vectors import from_shards
    from kfaas_gaps.vector_index import VectorIndex
    from kfaas_gaps.vectors import fastembed_embedder

    embedder = embedder or fastembed_embedder()
    index = VectorIndex.load(vectors_dir, corpus_sha256, embedder.model_sha256, verify=True)
    have = {path for _, path in index.files()}
    missing = [p.path for p in pages if p.path not in have]
    if missing:
        raise SystemExit(f"{len(missing)} pages have no vectors, for example {missing[0]}")
    vectors = from_shards(index, pages, embedder.embed, embedder.model_sha256)
    kept = {key.partition("#")[0] for shard in vectors.index.shards for key in shard.docs.tolist()}
    lost = [p.path for p in pages if quote(p.path, safe="/") not in kept]
    if lost:
        raise SystemExit(
            f"{len(lost)} pages have no vector left after resolving to parts, for example {lost[0]}"
        )
    chunks = sum(len(s.docs) for s in vectors.index.shards)
    every = sum(len(s.docs) for s in index.shards)

    def make(session_pages: list[Page]) -> Any:
        if session_pages is not pages:
            raise SystemExit("the session's pages aren't the ones the vectors were resolved to")
        return vectors

    settings = {
        "kind": "keyword+vector",
        "question": {"keyword": VECTOR_POOL, "vector": VECTOR_POOL, "read": VECTOR_READ},
        "also_search": {"keyword": REWRITE_K, "vector": REWRITE_K},
        "vectors_run": vectors_run,
        "embedding_model_sha256": embedder.model_sha256,
        "chunks": chunks,
        "chunks_left_out": every - chunks,
    }
    return make, settings


def _diagnose(
    plan: Plan,
    question_of: dict[str, str],
    harness: Harness,
    client: ToolClient,
    out_dir: str,
    failed: list[str],
    max_calls: int,
    dry_run: bool,
    started: float,
    loaded: float,
    corpus: dict[str, Any],
) -> dict[str, Any]:
    tools, instructions = harness.tools, harness.instructions
    labels_part, details_part = (
        os.path.join(out_dir, f) for f in ("labels.jsonl.part", "details.jsonl.part")
    )
    outcomes: Counter = Counter()
    causes: Counter = Counter()
    per_failure: list[dict[str, Any]] = []
    stopped: str | None = None
    with (
        open(labels_part, "w", encoding="utf-8") as labels,
        open(details_part, "w", encoding="utf-8") as details,
    ):

        def record(trace_ids: list[str], got: Outcome, used: dict[str, int]) -> None:
            for i, trace_id in enumerate(trace_ids):
                qid = question_of[trace_id]
                labels.write(json.dumps({"id": qid, "cause": got.cause}) + "\n")
                row: dict[str, Any] = {
                    "id": qid,
                    "outcome": got.outcome,
                    "cause": got.cause,
                    "same_as": question_of[trace_ids[0]],
                }
                if i == 0:  # one conversation: its calls, tokens and documents once
                    row.update({"calls": got.calls, "named": got.named, **used})
                    row["shown_docs"] = harness.documents(trace_ids[0])
                    row["named_docs"] = (
                        harness.documents(trace_ids[0], got.named) if got.outcome == "labelled" else []
                    )
                details.write(json.dumps(row) + "\n")
                outcomes[got.outcome] += 1
                causes[got.cause] += 1
            labels.flush()
            details.flush()

        for r in plan.left_out:
            record([r["id"]], Outcome("left_out"), {})
        for group in Session._groups(plan):
            ids = [q.id for q in group]
            before = (client.prompt_tokens, client.completion_tokens, client.calls)
            harness.prompts = []  # a failure skipped after a budget stop spent nothing
            if stopped:
                got = Outcome("budget_stop")
            else:
                try:
                    got = harness.converse(ids)
                except (BudgetExceededError, BudgetUnenforceableError) as err:
                    stopped, got = str(err), Outcome("budget_stop", harness.calls)
                except ProviderError:
                    got = Outcome("provider_error", harness.calls)
            used = {
                "prompt_tokens": client.prompt_tokens - before[0],
                "completion_tokens": client.completion_tokens - before[1],
                "model_calls": client.calls - before[2],
                "cache_equivalent_tokens": cache_equivalent(harness.prompts),
            }
            record(ids, got, used)
            if got.outcome not in ("left_out", "budget_stop"):
                per_failure.append({"calls": got.calls, **used})
    with open(labels_part, "rb") as fh:
        labels_sha256 = hashlib.sha256(fh.read()).hexdigest()  # binds the summary to these labels
    with open(details_part, "rb") as fh:
        details_sha256 = hashlib.sha256(fh.read()).hexdigest()  # and to these details
    for part in (labels_part, details_part):
        os.replace(part, part.removesuffix(".part"))
    unfinished = sum(outcomes[o] for o in UNFINISHED)
    summary = {
        "complete": unfinished <= UNFINISHED_SHARE * len(failed),
        "stopped_reason": stopped,
        "dry_run": dry_run,
        "failures": len(failed),
        "outcomes": {o: outcomes[o] for o in ("labelled", *WRONG, *UNFINISHED)},
        "unfinished": unfinished,
        "by_cause": dict(causes),
        "labels_sha256": labels_sha256,
        "details_sha256": details_sha256,
        "per_failure": _spread(per_failure),
        "settings": {
            "method": "kfaas_gaps.assistant.Session behind kfaas_gaps.mcp_server.make_server",
            "model": client.model,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "extra_body": client.extra_body,
            "max_calls": max_calls,
            "prompt_caching": "automatic" if "cache_control" in client.extra_body else "none",
            "opening_sha256": _sha(OPENING),
            "instructions_sha256": _sha(instructions),
            "tools_sha256": _sha(json.dumps(tools, sort_keys=True)),
            **corpus,
        },
        "seconds_to_load": loaded,
        "seconds": round(time.monotonic() - started, 1),
        "max_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "token_note": "estimated at 4 characters a token (dry run)"
        if dry_run
        else "as the replies report them",
        "usage": client.usage_report(),
    }
    with open(os.path.join(out_dir, "summary.json.part"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    os.replace(os.path.join(out_dir, "summary.json.part"), os.path.join(out_dir, "summary.json"))
    return summary


def cache_equivalent(prompts: list[int]) -> int:
    """A conversation's prompt tokens priced as input tokens if automatic caching holds the prompt so
    far: each step reads the last step's prompt from the cache (0.1x the input price) and writes the
    rest (1.25x). An estimate: it assumes every step finds the cache, within its 5 minutes."""
    total, last = 0.0, 0
    for prompt in prompts:
        read = min(last, prompt)
        total += 0.1 * read + 1.25 * (prompt - read)
        last = prompt
    return round(total)


def _spread(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per failure: the most and the mean of tool calls and tokens."""
    out: dict[str, Any] = {"failures": len(rows)}
    for key in ("calls", "prompt_tokens", "cache_equivalent_tokens", "completion_tokens"):
        values = [r[key] for r in rows]
        out[key] = {
            "most": max(values, default=0),
            "mean": round(sum(values) / len(values), 1) if values else 0,
        }
    return out


# the dry run's scripted assistant


def _reply(call: tuple[str, dict], payload: bytes) -> bytes:
    name, args = call
    arguments = json.dumps(args)
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{_sha(payload.decode())[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }
    usage = {"prompt_tokens": math.ceil(len(payload) / 4), "completion_tokens": math.ceil(len(arguments) / 4)}
    return json.dumps(
        {
            "choices": [{"message": message, "finish_reason": "tool_calls"}],
            "usage": usage,
            "provider": "dry-run",
        }
    ).encode()


def scripted(url: str, headers: dict[str, str], payload: bytes, timeout: float) -> tuple[int, bytes]:
    """The longest legal path: read everything cut short, one extra search, then name nothing."""
    messages = json.loads(payload)["messages"]
    found = re.search(r"^trace_id: (.+)$", messages[1]["content"], re.MULTILINE)
    assert found, "the opening names no trace_id"
    trace_id = found.group(1)
    results = [m["content"] for m in messages if m["role"] == "tool"]
    calls = [
        json.loads(tc["function"]["arguments"])
        for m in messages
        if m["role"] == "assistant"
        for tc in m.get("tool_calls", [])
    ]
    diagnose = "diagnose_wrong_answer"
    if not results:
        return 200, _reply((diagnose, {"trace_id": trace_id}), payload)
    last = results[-1]
    if "more=true" in last and not last.startswith("Error"):
        return 200, _reply((diagnose, {"trace_id": trace_id, "more": True}), payload)
    if not any(c.get("also_search") for c in calls):
        asked = re.search(r" question: (\".*\")$", results[0], re.MULTILINE)
        words = json.loads(asked.group(1)).split() if asked else ["answer"]
        third = max(1, math.ceil(len(words) / 3))
        searches = [" ".join(words[i : i + third]) for i in range(0, len(words), third)][:3]
        return 200, _reply((diagnose, {"trace_id": trace_id, "also_search": searches}), payload)
    return 200, _reply(("make_gap_report", {"findings": [{"trace_id": trace_id, "passages": []}]}), payload)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="T1 through the MCP server: diagnose failed questions.")
    parser.add_argument("traces")
    parser.add_argument("failed_ids")
    parser.add_argument("corpus")
    parser.add_argument("out_dir")
    parser.add_argument("--max-calls", type=int, help="tool calls per conversation (dry run: 100)")
    parser.add_argument("--dry-run", action="store_true", help="a scripted assistant, no model, no key")
    parser.add_argument(
        "--corpus-sha256", required=True, help="the sealed corpus's hash; any other is refused"
    )
    parser.add_argument(
        "--condition",
        default="mcp-search-first",
        choices=CONDITIONS,
        help="the bench/plan.md condition this run belongs to, recorded in its settings",
    )
    parser.add_argument("--vectors", default="", help=f"vector shards, for {VECTOR_CONDITION} only")
    parser.add_argument(
        "--vectors-run", default="", help="the vectors run the shards came from, for the record"
    )
    args = parser.parse_args(argv)
    if args.corpus_sha256 != SEALED_CORPUS_SHA256:
        raise SystemExit(f"--corpus-sha256 must be the sealed corpus, {SEALED_CORPUS_SHA256[:12]}")
    with open(args.failed_ids, encoding="utf-8") as fh:
        failed = json.load(fh)
    if not (isinstance(failed, list) and failed and all(isinstance(q, str) for q in failed)):
        raise SystemExit("FAILED_IDS must be a non-empty JSON list of question IDs")
    if len(set(failed)) != len(failed):
        raise SystemExit("FAILED_IDS lists a question twice")
    if args.dry_run:
        client = ToolClient(model="dry-run/scripted", api_key="", transport=scripted)
        max_calls = args.max_calls or DRY_RUN_MAX_CALLS
    else:
        if not args.max_calls or args.max_calls < 1:
            raise SystemExit("a paid run needs --max-calls, as bench/plan.md fixes it")
        client = ToolClient.from_env()  # its retries are the harness's (ToolClient.__post_init__)
        assert isinstance(client, ToolClient)
        max_calls = args.max_calls
    summary = run(
        args.traces,
        failed,
        args.corpus,
        args.out_dir,
        client,
        max_calls,
        args.corpus_sha256,
        args.dry_run,
        args.condition,
        args.vectors,
        args.vectors_run,
    )
    json.dump(
        {k: summary[k] for k in ("complete", "stopped_reason", "outcomes", "per_failure")},
        sys.stdout,
        indent=1,
    )
    print()
    if summary["stopped_reason"] or not summary["complete"]:
        sys.exit(2)
    if args.dry_run and summary["outcomes"]["labelled"] != len(failed):
        # a dry run measures the longest legal path: one that didn't reach the report measured nothing
        not_done = len(failed) - summary["outcomes"]["labelled"]
        raise SystemExit(
            f"the dry run didn't finish {not_done} of {len(failed)} failures (see details.jsonl)"
        )


if __name__ == "__main__":
    main()
