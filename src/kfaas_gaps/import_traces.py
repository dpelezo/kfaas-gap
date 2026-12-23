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
documents are kept in order, each file (ID and path) once. A document needs a path, as the
detector fetches it from the index by ID and path; --id-is-path uses the ID when the index stores
documents under their IDs. A document is a LangChain-style object
({"page_content", "metadata"}) or a flat one; its ID, path, title, date, source and score are read
from the first of a list of keys (--doc-id-key and the others override them).

Nothing is guessed: a trace without a question or without a usable document is skipped and
counted, as is each document without an ID or a path, and each LangSmith run without a trace ID.
When nothing can be imported, the command exits non-zero and leaves an existing output alone.
A summary goes to stdout. The output is written to a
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
            if isinstance(message, dict) and (
                message.get("role") in ("user", "human") or message.get("type") == "human"
            ):
                return _text_of(message.get("content"))
        return ""
    return ""


def _text_of(content: Any) -> str:
    """A message's text: a string, or the text of its content blocks ({"type": "text", "text"} or
    plain strings), joined."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            b if isinstance(b, str) else b.get("text", "")
            for b in content
            if isinstance(b, str) or (isinstance(b, dict) and b.get("type") in ("text", None))
        ]
        return " ".join(p.strip() for p in parts if isinstance(p, str) and p.strip())
    return ""


OUTPUT_KEYS = ("documents", "output", "results", "docs", "context")


def _documents_in(value: Any, depth: int = 3) -> list:
    """The document list in a retrieval step's output: the list itself, or under a usual key,
    looking through up to `depth` wrapper objects ({"output": {"documents": [...]}})."""
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and depth > 0:
        for k in OUTPUT_KEYS:
            if isinstance(value.get(k), list):
                return value[k]
        for k in OUTPUT_KEYS:
            if isinstance(value.get(k), dict):
                found = _documents_in(value[k], depth - 1)
                if found:
                    return found
    return []


def _first(fields: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        v = fields.get(k)
        if v not in (None, ""):
            return v
    return None


def document_of(
    raw: Any, keys: dict[str, tuple[str, ...]] = DOC_KEYS, id_is_path: bool = False
) -> dict | None:
    """A detector document from a retrieved one. None when it has no ID, or no path unless
    `id_is_path` says the index stores each document under its ID: the detector fetches a document
    by ID and path, so a made-up path would fail there, not here."""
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
    if path is None or isinstance(path, (dict, list)):
        if not id_is_path:
            return None
        path = doc_id
    return {
        "doc_id": str(doc_id),
        "path": str(path),
        "title": str(_first(fields, keys["title"]) or ""),
        "date": str(_first(fields, keys["date"]) or ""),
        "source": str(_first(fields, keys["source"]) or ""),
        "score": float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else 0.0,
    }


class Importer:
    """Turns source traces into detector traces, counting everything it skips."""

    def __init__(
        self, keys: dict[str, tuple[str, ...]], question_keys: tuple[str, ...], id_is_path: bool = False
    ):
        self.keys, self.question_keys, self.id_is_path, self.counts = (
            keys,
            question_keys,
            id_is_path,
            Counter(),
        )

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
                doc = document_of(raw, self.keys, self.id_is_path)
                if doc is None:
                    has_id = document_of(raw, self.keys, id_is_path=True) is not None
                    self.counts["documents_without_a_path" if has_id else "documents_without_an_id"] += 1
                    continue
                # a file is its ID and path, as the detector and the index know it: the same file
                # from two steps is kept once; another file of the same document is kept too
                if (doc["doc_id"], doc["path"]) in seen:
                    self.counts["documents_repeated"] += 1
                    continue
                seen.add((doc["doc_id"], doc["path"]))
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


def is_search_run(run: dict, name_part: str = "") -> bool:
    """Whether a LangSmith run is a retrieval step: by its type, or, when the user names their
    agent's search, by that name alone. A named tool often holds a retriever run inside it, and
    reading both would count one search twice."""
    if name_part:
        return name_part.lower() in str(run.get("name") or "").lower()
    return run.get("run_type") == "retriever"


def from_langsmith(runs: list[dict], importer: Importer, retrieval_name: str = "") -> list[dict]:
    by_trace: dict[str, list[dict]] = {}
    for r in runs:
        trace_id = r.get("trace_id") or (r.get("id") if not r.get("parent_run_id") else None)
        if not isinstance(trace_id, str) or not trace_id:
            importer.counts["runs_without_a_trace_id"] += 1  # can't be grouped: left out, not guessed
            continue
        by_trace.setdefault(trace_id, []).append(r)
    out = []
    for trace_id, group in by_trace.items():
        roots = [r for r in group if not r.get("parent_run_id")]
        if len(roots) != 1:
            importer.counts["traces_read"] += 1
            importer.counts["skipped_without_one_root_run"] += 1
            continue
        steps = [r.get("outputs") for r in _by_start(group, "start_time") if is_search_run(r, retrieval_name)]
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
    parser.add_argument(
        "--id-is-path",
        action="store_true",
        help="the index stores each document under its ID: use it as the path",
    )
    args = parser.parse_args(argv)
    importer = Importer(
        _keys(args), (args.question_key,) if args.question_key else QUESTION_KEYS, args.id_is_path
    )
    records = load_records(args.export)
    if args.source == "langfuse":
        traces = from_langfuse(records, importer, args.retrieval_name.lower())
    else:
        traces = from_langsmith(records, importer)
    json.dump({"source": args.source, **dict(sorted(importer.counts.items()))}, sys.stdout, indent=1)
    print()
    if not traces:
        # nothing to write: an existing output stays as it was
        sys.exit("no trace could be imported: see the counts above")
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for t in traces:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)


if __name__ == "__main__":
    main()
