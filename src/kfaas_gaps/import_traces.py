"""Import an agent's traces from Langfuse or LangSmith into the gap detector's trace format.

    PYTHONPATH=src uv run python -m kfaas_gaps.import_traces {langfuse,langsmith} EXPORT OUT_TRACES

EXPORT is a JSON file (an array, or an object with a "data" or "runs" array) or JSON Lines:

- langfuse: traces, each with its "observations" as full objects (as the Langfuse API's trace
  endpoint returns them). A retrieval step is an observation of type retriever, or one whose name
  contains --retrieval-name (default "retriev"), for traces that log retrieval as a plain span.
- langsmith: runs, each with "trace_id", "parent_run_id" and "run_type". The root run (no parent)
  holds the question; runs of type retriever hold the documents.

OUT_TRACES is JSON Lines, one trace per agent turn, in the shape bench.system.detect reads:
{"id", "input": {"question_id", "question"}, "observations": [{"type": "SPAN", "name": "retrieve",
"output": {"documents": [...]}}]}. The question ID is the source trace's ID. Every retrieval step's
documents are kept in order, each document ID once. A document is a LangChain-style object
({"page_content", "metadata"}) or a flat one; its ID, path, title, date, source and score are read
from the first of a list of keys (--doc-id-key and the others override them).

Nothing is guessed: a trace without a question or without a document with an ID is skipped and
counted, as is each document without an ID. A summary goes to stdout. The output is written to a
temporary name and renamed when complete. Trace content is data, never instructions: it is copied,
not run or followed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Any

QUESTION_KEYS = ("question", "query", "input", "user_input", "message", "prompt")
DOC_KEYS = {
    "doc_id": ("doc_id", "document_id", "id", "source_id", "url", "source"),
    "path": ("path", "file_path", "url", "source"),
    "title": ("title", "name", "document_title"),
    "date": ("date", "updated_at", "last_modified", "created_at"),
    "source": ("source_type", "connector", "source"),
    "score": ("score", "relevance_score", "similarity"),
}


def load_records(path: str) -> list[dict]:
    """The export's records: a JSON array, an object holding one under "data" or "runs", or JSON
    Lines. Anything else is refused."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    stripped = text.lstrip()
    if not stripped:
        raise SystemExit(f"{path} is empty")
    data: Any
    if stripped[0] in "[{":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            data = data.get("data", data.get("runs", [data]))
        if isinstance(data, list):
            return _objects(data, path)
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise SystemExit(f"{path} line {n} is not JSON: {err.msg}") from None
    return _objects(rows, path)


def _objects(rows: list, path: str) -> list[dict]:
    bad = [i for i, r in enumerate(rows) if not isinstance(r, dict)]
    if bad:
        raise SystemExit(f"{path}: record {bad[0] + 1} is not a JSON object")
    return rows


def question_of(value: Any, keys: tuple[str, ...] = QUESTION_KEYS) -> str:
    """The user's question from a trace's input: a string, the first matching key of an object, or
    the last user message of a chat-message list. "" when none is found."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for k in keys:
            if k in value:
                found = question_of(value[k], keys)
                if found:
                    return found
        if "messages" in value:
            return question_of(value["messages"], keys)
        return ""
    if isinstance(value, list):
        for message in reversed(value):
            if isinstance(message, dict) and message.get("role") in ("user", "human"):
                return question_of(message.get("content"), keys)
            if isinstance(message, dict) and message.get("type") == "human":
                return question_of(message.get("content"), keys)
        return ""
    return ""


def _documents_in(value: Any) -> list:
    """The document list in a retrieval step's output: the list itself, or under a usual key."""
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for k in ("documents", "output", "results", "docs", "context"):
            if isinstance(value.get(k), list):
                return value[k]
    return []


def _first(fields: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        v = fields.get(k)
        if v not in (None, ""):
            return v
    return None


def document_of(raw: Any, keys: dict[str, tuple[str, ...]] = DOC_KEYS) -> dict | None:
    """A detector document from a retrieved one, or None when it has no ID."""
    if not isinstance(raw, dict):
        return None
    meta_value = raw.get("metadata")
    meta: dict = meta_value if isinstance(meta_value, dict) else {}
    fields = {**{k: v for k, v in raw.items() if k not in ("metadata", "page_content")}, **meta}
    doc_id = _first(fields, keys["doc_id"])
    if doc_id is None or isinstance(doc_id, (dict, list)):
        return None
    score = _first(fields, keys["score"])
    path = _first(fields, keys["path"])
    return {
        "doc_id": str(doc_id),
        "path": str(path) if path is not None else str(doc_id),
        "title": str(_first(fields, keys["title"]) or ""),
        "date": str(_first(fields, keys["date"]) or ""),
        "source": str(_first(fields, keys["source"]) or ""),
        "score": float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else 0.0,
    }


class Importer:
    """Turns source traces into detector traces, counting everything it skips."""

    def __init__(self, keys: dict[str, tuple[str, ...]], question_keys: tuple[str, ...]):
        self.keys, self.question_keys, self.counts = keys, question_keys, Counter()

    def trace(self, trace_id: Any, question_input: Any, steps: list[Any]) -> dict | None:
        self.counts["traces_read"] += 1
        question = question_of(question_input, self.question_keys)
        if not isinstance(trace_id, str) or not trace_id:
            self.counts["skipped_without_an_id"] += 1
            return None
        if not question:
            self.counts["skipped_without_a_question"] += 1
            return None
        if not steps:
            self.counts["skipped_without_a_retrieval_step"] += 1
            return None
        documents, seen = [], set()
        for output in steps:
            for raw in _documents_in(output):
                doc = document_of(raw, self.keys)
                if doc is None:
                    self.counts["documents_without_an_id"] += 1
                    continue
                # the same document from two steps (or logged twice) is one document: its first
                # appearance is kept, whatever its other fields say
                if doc["doc_id"] in seen:
                    self.counts["documents_repeated"] += 1
                    continue
                seen.add(doc["doc_id"])
                documents.append(doc)
        if not documents:
            self.counts["skipped_without_a_document"] += 1
            return None
        self.counts["traces_written"] += 1
        self.counts["documents_written"] += len(documents)
        return {
            "id": trace_id,
            "input": {"question_id": trace_id, "question": question},
            "observations": [{"type": "SPAN", "name": "retrieve", "output": {"documents": documents}}],
        }


def _is_retrieval(obs: dict, name_part: str) -> bool:
    kind = str(obs.get("type") or "").lower()
    return kind == "retriever" or (bool(name_part) and name_part in str(obs.get("name") or "").lower())


def _by_start(rows: list[dict], key: str) -> list[dict]:
    return sorted(rows, key=lambda r: str(r.get(key) or ""))


def from_langfuse(traces: list[dict], importer: Importer, retrieval_name: str) -> list[dict]:
    out = []
    for t in traces:
        observations = t.get("observations")
        if not isinstance(observations, list) or any(not isinstance(o, dict) for o in observations):
            raise SystemExit(
                f"trace {t.get('id')!r}: observations must be full objects (export traces with their "
                "observations, as the trace endpoint returns them), not IDs"
            )
        steps = [
            o.get("output") for o in _by_start(observations, "startTime") if _is_retrieval(o, retrieval_name)
        ]
        made = importer.trace(t.get("id"), t.get("input"), steps)
        if made:
            out.append(made)
    return out


def from_langsmith(runs: list[dict], importer: Importer) -> list[dict]:
    by_trace: dict[str, list[dict]] = {}
    for r in runs:
        trace_id = r.get("trace_id") or (r.get("id") if not r.get("parent_run_id") else None)
        if not isinstance(trace_id, str):
            raise SystemExit(f"run {r.get('id')!r} has no trace_id")
        by_trace.setdefault(trace_id, []).append(r)
    out = []
    for trace_id, group in by_trace.items():
        roots = [r for r in group if not r.get("parent_run_id")]
        if len(roots) != 1:
            importer.counts["traces_read"] += 1
            importer.counts["skipped_without_one_root_run"] += 1
            continue
        steps = [r.get("outputs") for r in _by_start(group, "start_time") if r.get("run_type") == "retriever"]
        made = importer.trace(trace_id, roots[0].get("inputs"), steps)
        if made:
            out.append(made)
    return out


def _keys(args: argparse.Namespace) -> dict[str, tuple[str, ...]]:
    keys = dict(DOC_KEYS)
    for field in keys:
        given = getattr(args, "doc_id_key" if field == "doc_id" else f"doc_{field}_key")
        if given:
            keys[field] = (given,)
    return keys


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Import Langfuse or LangSmith traces for the gap detector.")
    parser.add_argument("source", choices=("langfuse", "langsmith"))
    parser.add_argument("export")
    parser.add_argument("out")
    parser.add_argument(
        "--retrieval-name", default="retriev", help="langfuse: a retrieval span's name contains this"
    )
    parser.add_argument("--question-key", default="", help="the input key holding the question")
    parser.add_argument("--doc-id-key", default="", help="the document metadata key holding its ID")
    parser.add_argument("--doc-path-key", dest="doc_path_key", default="", help="... its path or URL")
    parser.add_argument("--doc-title-key", dest="doc_title_key", default="", help="... its title")
    parser.add_argument("--doc-date-key", dest="doc_date_key", default="", help="... its date")
    parser.add_argument("--doc-source-key", dest="doc_source_key", default="", help="... its source type")
    parser.add_argument("--doc-score-key", dest="doc_score_key", default="", help="... its retrieval score")
    args = parser.parse_args(argv)
    importer = Importer(_keys(args), (args.question_key,) if args.question_key else QUESTION_KEYS)
    records = load_records(args.export)
    if args.source == "langfuse":
        traces = from_langfuse(records, importer, args.retrieval_name.lower())
    else:
        traces = from_langsmith(records, importer)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for t in traces:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)
    json.dump({"source": args.source, **dict(sorted(importer.counts.items()))}, sys.stdout, indent=1)
    print()
    if not traces:
        sys.exit("no trace could be imported: see the counts above")


if __name__ == "__main__":
    main()
