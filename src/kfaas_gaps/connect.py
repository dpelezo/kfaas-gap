"""Read an agent's wrong answers straight from Langfuse or LangSmith, instead of from an export.

Only reads. The keys come from the environment, under the names each tool's own SDK uses, and go
only to that tool's address, over https, never through a redirect:

    LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL (default https://cloud.langfuse.com)
    LANGSMITH_API_KEY, LANGSMITH_ENDPOINT (default https://api.smith.langchain.com),
    LANGSMITH_WORKSPACE_ID (only for a key that covers several workspaces)

`Wrong` says which score marks a wrong answer, as the user wrote it: "user_feedback<1",
"correctness=incorrect". Nothing is assumed about what a score means. The traces come back in the
same shape as an export, so everything after this is shared with the file route. They're kept in
memory only.

Endpoints: Langfuse GET /api/public/v3/scores and /api/public/v2/observations, and, where the
second doesn't exist (self-hosted v3), /api/public/traces/{id}. LangSmith GET /api/v2/sessions and
POST /api/v2/runs/query.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

from kfaas_gaps.import_traces import is_search_run
from kfaas_gaps.llm import _OPENER, RETRY_STATUS
from kfaas_gaps.trace_docs import parsed

# (method, url, headers, body, timeout) -> (status, Retry-After, reply). Swapped out in tests.
Transport = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, str, bytes]]

SCORED_LATER = timedelta(days=90)  # a score can be given this long after the answer
RETRIES = 4
LONGEST_WAIT = 60.0
MOST_STEPS = 2000  # retrieval steps read for their documents when there's no docs folder
MOST_PAGES = 100  # of one list: 10,000 Langfuse scores, or 100,000 LangSmith answers
_LOCAL = ("localhost", "127.0.0.1", "::1")


class ConnectError(Exception):
    """The tool couldn't be read. The message never holds a key or the tool's own reply."""


class NotFoundError(ConnectError):
    """HTTP 404: this version of the tool doesn't have the endpoint, or the trace isn't there."""


def _urllib_transport(
    method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float
) -> tuple[int, str, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with _OPENER.open(request, timeout=timeout) as reply:
            return reply.status, "", reply.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Retry-After") or "", b""


@dataclass
class Api:
    """One tool's API: JSON in and out, with retries when it's busy."""

    name: str
    base: str
    headers: dict[str, str] = field(repr=False)
    keys: str = ""  # the environment variables to check when the key is refused
    transport: Transport = field(default=_urllib_transport, repr=False)
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False)

    @property
    def host(self) -> str:
        return urlsplit(self.base).hostname or self.base

    def get(self, path: str, **params: Any) -> dict[str, Any]:
        query = urlencode({k: v for k, v in params.items() if v is not None})
        return self._send("GET", path + (f"?{query}" if query else ""), None)

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._send("POST", path, json.dumps(body).encode())

    def _send(self, method: str, path: str, body: bytes | None) -> dict[str, Any]:
        headers = {**self.headers, "Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        status, after, raw = 0, "", b""
        for attempt in range(RETRIES + 1):
            try:
                status, after, raw = self.transport(method, self.base + path, headers, body, 60.0)
            except (OSError, HTTPException):  # a timeout, no connection, or a reply cut off
                status, after, raw = 0, "", b""
            if (status == 0 or status in RETRY_STATUS) and attempt < RETRIES:
                wait = float(after) if after.isdigit() else 2.0 * 2**attempt
                self.sleep(min(wait, LONGEST_WAIT))
                continue
            break
        if status == 200:
            try:
                data = json.loads(raw)
            except ValueError:
                data = None
            if not isinstance(data, dict):
                raise ConnectError(f"{self.name} sent a reply that isn't the expected JSON")
            return data
        if status in (401, 403):
            raise ConnectError(f"{self.name} refused the key (HTTP {status}): check {self.keys}")
        if status == 404:
            raise NotFoundError(f"{self.name} has nothing at {path.partition('?')[0]} (HTTP 404)")
        if status == 0:
            raise ConnectError(f"{self.host} couldn't be reached")
        raise ConnectError(f"{self.name} answered HTTP {status}")


def is_set(name: str) -> bool:
    """Whether a variable holds a value. An MCP client passes on "${NAME}" itself when it isn't set."""
    value = (os.environ.get(name) or "").strip()
    return bool(value) and not value.startswith("${")


def _env(name: str) -> str:
    """A key from the environment. Anything that can't be a header is refused here, because the
    HTTP library would put the whole value in its error."""
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise ConnectError(f"set {name}")
    if value.startswith("${"):
        raise ConnectError(f"{name} wasn't filled in: your assistant passed on {value}, not the key")
    if not re.fullmatch(r"[!-~]+", value):
        raise ConnectError(f"{name} has a space or a character a key can't have")
    return value


def _base(name: str, default: str, endings: tuple[str, ...]) -> str:
    """The tool's address: https, or http on this computer only, since the key travels with it."""
    base = (os.environ.get(name) or default).strip().rstrip("/")
    url = urlsplit(base)
    if url.username or url.password or url.query or url.fragment or not url.hostname:
        raise ConnectError(f"{name} must be a plain address, such as {default}")
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in _LOCAL):
        raise ConnectError(f"{name} must start with https://, so your key isn't sent in the open")
    for ending in endings:
        base = base.removesuffix(ending)
    return base


def langfuse_api(**extra: Any) -> Api:
    pair = f"{_env('LANGFUSE_PUBLIC_KEY')}:{_env('LANGFUSE_SECRET_KEY')}"
    old = os.environ.get("LANGFUSE_HOST") and not os.environ.get("LANGFUSE_BASE_URL")
    base = _base(
        "LANGFUSE_HOST" if old else "LANGFUSE_BASE_URL", "https://cloud.langfuse.com", ("/api/public",)
    )
    headers = {"Authorization": "Basic " + base64.b64encode(pair.encode()).decode()}
    keys = "LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL (each region has its own)"
    return Api("Langfuse", base, headers, keys, **extra)


def langsmith_api(**extra: Any) -> Api:
    headers = {"X-API-Key": _env("LANGSMITH_API_KEY")}
    if os.environ.get("LANGSMITH_WORKSPACE_ID"):
        headers["X-Tenant-Id"] = _env("LANGSMITH_WORKSPACE_ID")
    base = _base("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com", ("/api/v1", "/api"))
    keys = "LANGSMITH_API_KEY and LANGSMITH_ENDPOINT (each region has its own)"
    return Api("LangSmith", base, headers, keys, **extra)


_RULE = re.compile(r"\s*(.+?)\s*(<=|>=|<|>|=)\s*(.+?)\s*")


@dataclass(frozen=True)
class Wrong:
    """Which score marks a wrong answer. True counts as 1 and false as 0: LangSmith returns a
    yes-or-no score that way, so telling them apart would make "correct=false" match nothing."""

    name: str
    op: str
    value: float | bool | str

    @classmethod
    def parse(cls, text: str) -> Wrong:
        found = _RULE.fullmatch(text)
        if not found:
            raise ConnectError(f'"{text}" isn\'t a rule such as "user_feedback<1" or "correctness=incorrect"')
        name, op, raw = found.groups()
        value: float | bool | str
        try:
            value = float(raw)
        except ValueError:
            value = {"true": True, "false": False}.get(raw.lower(), raw)
        if op != "=" and (isinstance(value, (str, bool)) or value != value):
            raise ConnectError(f'"{op}" needs a number after it, not "{raw}"')
        return cls(name, op, value)

    def __str__(self) -> str:
        value = f"{self.value:g}" if isinstance(self.value, float) else str(self.value)
        return f"{self.name}{self.op}{value.lower() if isinstance(self.value, bool) else value}"

    def holds(self, value: Any) -> bool:
        if self.op == "=":
            return type(value) is not type(None) and value == self.value
        if not isinstance(value, (int, float)) or isinstance(self.value, str):
            return False
        return {
            "<": value < self.value,
            "<=": value <= self.value,
            ">": value > self.value,
            ">=": value >= self.value,
        }[self.op]


@dataclass
class Fetched:
    records: list[dict]  # in the shape of an export
    missing: list[dict[str, str]]  # questions whose trace couldn't be read, as the report lists them
    matched: int  # answers marked wrong, before the limit
    more: bool = False  # reading stopped at the limit, so there are more than `matched`
    note: str = ""  # when no answer matched: what was there instead


def _time(when: datetime) -> str:
    return when.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pages(fetch: Callable[[str | None], tuple[Any, Any]]) -> Iterator[dict]:
    """Every row of a paged list. A page can be empty and still have a next one. A list longer than
    MOST_PAGES is refused, not cut: part of it could leave out the newest answers."""
    cursor, seen = None, set()
    for _ in range(MOST_PAGES):
        rows, cursor = fetch(cursor)
        if not isinstance(rows, list):
            raise ConnectError("a list was expected in the reply")
        yield from (r for r in rows if isinstance(r, dict))
        if not cursor:
            return
        if cursor in seen:
            raise ConnectError("the reply's pages repeat")
        seen.add(cursor)
    raise ConnectError("there's too much to read in this time: try fewer --days")


def _choose(ids: list[str], limit: int) -> list[str]:
    return list(dict.fromkeys(ids))[:limit]


def _missing(trace_id: str, reason: str) -> dict[str, str]:
    return {"id": trace_id, "question": "", "reason": reason}


# Langfuse


def _langfuse_wrong(api: Api, wrong: Wrong, since: datetime) -> tuple[list[str], int]:
    """The traces a score marks wrong, newest first, and how many scores have that name."""

    def page(cursor: str | None) -> tuple[Any, Any]:
        data = api.get(
            "/api/public/v3/scores",
            name=wrong.name,
            fromTimestamp=_time(since),
            fields="subject",
            limit=100,
            cursor=cursor,
        )
        return data.get("data"), (data.get("meta") or {}).get("cursor")

    found, named = [], 0
    try:
        for score in _pages(page):
            subject = score.get("subject")
            # the name is checked again: a comma in it is a list to the API
            if not isinstance(subject, dict) or score.get("name") != wrong.name:
                continue
            named += 1
            trace_id = {"trace": subject.get("id"), "observation": subject.get("traceId")}.get(
                str(subject.get("kind"))
            )
            if isinstance(trace_id, str) and wrong.holds(score.get("value")):
                found.append((str(score.get("timestamp") or ""), trace_id))
    except NotFoundError:
        raise ConnectError(
            "this Langfuse can't list scores this way (self-hosted needs v3.179 or later). "
            "Use --failed with a list of trace IDs"
        ) from None
    return [trace_id for _, trace_id in sorted(found, key=lambda f: f[0], reverse=True)], named


def _langfuse_trace(api: Api, trace_id: str, since: datetime, until: datetime) -> dict | None:
    def page(cursor: str | None) -> tuple[Any, Any]:
        data = api.get(
            "/api/public/v2/observations",
            traceId=trace_id,
            fields="core,basic,io",
            fromStartTime=_time(since),
            toStartTime=_time(until),
            limit=1000,
            cursor=cursor,
        )
        return data.get("data"), (data.get("meta") or {}).get("cursor")

    rows = [r for r in _pages(page) if r.get("traceId") == trace_id]
    if not rows:
        return None
    roots = [r for r in rows if r.get("isRootObservation") is True]
    if len(roots) != 1:
        roots = [r for r in rows if not r.get("parentObservationId")]
    return {
        "id": trace_id,
        # with no single root there's no telling which input is the question: it's left out later
        "input": parsed(roots[0].get("input")) if len(roots) == 1 else None,
        "output": parsed(roots[0].get("output")) if len(roots) == 1 else None,
        "observations": [{**r, "output": parsed(r.get("output"))} for r in rows],
    }


def _langfuse_old_trace(api: Api, trace_id: str) -> dict | None:
    try:
        trace = api.get(f"/api/public/traces/{quote(trace_id, safe='')}")
    except NotFoundError:
        return None
    return trace if trace.get("id") == trace_id else None


Step = tuple[str, Any]  # a retrieval step's ID, and what it returned


def _newest(steps: Iterator[Any], most: int) -> tuple[list[Any], bool]:
    """The first `most` of a list that comes newest first, and whether there were more."""
    out: list[Any] = []
    for step in steps:
        if len(out) == most:
            return out, True
        out.append(step)
    return out, False


def langfuse_steps(
    api: Api, since: datetime, name_part: str, most: int = MOST_STEPS
) -> tuple[list[Step], bool]:
    """What the agent's retrieval steps returned, newest first. Steps are found by their type
    and by their name, as in an export."""
    until = datetime.now(UTC) + timedelta(minutes=5)

    def page(cursor: str | None, **which: str) -> tuple[Any, Any]:
        data = api.get(
            "/api/public/v2/observations",
            **which,
            fields="core,basic,io",
            fromStartTime=_time(since),
            toStartTime=_time(until),
            limit=100,
            cursor=cursor,
        )
        return data.get("data"), (data.get("meta") or {}).get("cursor")

    named = json.dumps([{"type": "string", "column": "name", "operator": "contains", "value": name_part}])
    ways: list[dict[str, str]] = [{"type": "RETRIEVER"}, *([{"filter": named}] if name_part else [])]
    rows: dict[str, dict] = {}
    more = False
    try:
        for which in ways:
            try:
                got, cut = _newest(_pages(lambda cursor, which=which: page(cursor, **which)), most)
            except NotFoundError:
                raise
            except ConnectError:
                if not rows:
                    raise
                continue  # the steps found by type are still good
            rows |= {str(r.get("id")): r for r in got}
            more = more or cut
    except NotFoundError:
        raise ConnectError(
            "this Langfuse can't list retrieval steps (self-hosted needs v4). Add your docs with --docs"
        ) from None
    newest = sorted(rows.items(), key=lambda r: str(r[1].get("startTime") or ""), reverse=True)
    return [(i, parsed(r.get("output"))) for i, r in newest[:most]], more or len(newest) > most


def fetch_langfuse(
    api: Api, wrong: Wrong | None, failed: list[str] | None, since: datetime, limit: int
) -> Fetched:
    marked, note = list(failed or []), ""
    if wrong:
        marked, named = _langfuse_wrong(api, wrong, since)
        note = (
            f"{_count(named, 'score')} named {json.dumps(wrong.name)}, and none is wrong by that rule."
            if named
            else f"No score is named {json.dumps(wrong.name)}. Names have to match exactly."
        )
    until = datetime.now(UTC) + timedelta(minutes=5)
    out = Fetched([], [], len(set(marked)), note=note)
    old = False
    for trace_id in _choose(marked, limit):
        trace = None
        if not old:
            try:
                trace = _langfuse_trace(api, trace_id, since - SCORED_LATER, until)
            except NotFoundError:
                old = True  # self-hosted v3
        if old:
            trace = _langfuse_old_trace(api, trace_id)
        if trace:
            out.records.append(trace)
        else:
            out.missing.append(_missing(trace_id, "its trace wasn't found in Langfuse"))
    return out


# LangSmith


def _runs(api: Api, body: dict[str, Any], size: int = 1000) -> Iterator[dict]:
    def page(cursor: str | None) -> tuple[Any, Any]:
        data = api.post(
            "/api/v2/runs/query", {**body, "page_size": size, **({"cursor": cursor} if cursor else {})}
        )
        return data.get("items"), data.get("next_cursor")

    return _pages(page)


def _project(api: Api, name: str) -> str:
    try:
        found = api.get("/api/v2/sessions", name=name, page_size=1).get("items")
    except NotFoundError:
        raise ConnectError(
            "this LangSmith doesn't have the API this needs (self-hosted needs v0.16 or later). "
            "Use --traces with an export"
        ) from None
    for row in found if isinstance(found, list) else []:
        if isinstance(row, dict) and row.get("name") == name and isinstance(row.get("id"), str):
            return row["id"]
    raise ConnectError(f'no LangSmith project is named "{name}"')


def _feedback_holds(wrong: Wrong, stats: Any) -> bool:
    """Whether a root run's feedback marks it wrong: by its score (the average, when several people
    scored it), or by one of its labels."""
    row = stats.get(wrong.name) if isinstance(stats, dict) else None
    if not isinstance(row, dict) or not row.get("n"):
        return False
    labels = row.get("values")
    if isinstance(wrong.value, str):
        return isinstance(labels, dict) and bool(labels.get(wrong.value))
    return wrong.holds(row.get("avg"))


def langsmith_steps(
    api: Api,
    project: str,
    since: datetime,
    name_part: str = "",
    types: set[str] | None = None,
    most: int = MOST_STEPS,
) -> tuple[list[Step], bool]:
    """What the agent's searches returned, newest first. `name_part` is the user's name for the
    search, and `types` the run types it has in the wrong answers' traces, so only those are read."""
    where = {"project_ids": [_project(api, project)], "min_start_time": _time(since)}
    selects = ["ID", "NAME", "RUN_TYPE", "START_TIME", "OUTPUTS"]
    rows: list[dict] = []
    more = False
    for run_type in sorted(types) if name_part and types else ["retriever"]:
        # few to a page: each holds whole documents
        runs = _runs(api, {**where, "run_type": run_type.upper(), "selects": selects}, 100)
        got, cut = _newest((r for r in runs if not name_part or is_search_run(r, name_part)), most)
        rows += got
        more = more or cut
    rows.sort(key=lambda r: str(r.get("start_time") or ""), reverse=True)
    return [(str(r.get("id")), r.get("outputs")) for r in rows[:most]], more or len(rows) > most


def _count(n: int, thing: str) -> str:
    return f"{n} {thing}" if n == 1 else f"{n} {thing}s"


@dataclass
class _Feedback:
    """What one feedback name holds over many answers."""

    answers: int = 0
    scored: int = 0
    total: float = 0.0
    labels: Counter = field(default_factory=Counter)

    def add(self, row: Any) -> None:
        self.answers += 1
        if not isinstance(row, dict):
            return
        n, average, labels = row.get("n"), row.get("avg"), row.get("values")
        if isinstance(n, int) and isinstance(average, (int, float)):
            self.scored += n
            self.total += n * average
        if isinstance(labels, dict):
            self.labels.update({str(k): v for k, v in labels.items() if isinstance(v, int)})

    def __str__(self) -> str:
        parts = [str(self.answers)]
        if self.scored:
            parts.append(f"average {self.total / self.scored:.2g}")
        if self.labels:
            parts.append("labels " + ", ".join(f"{json.dumps(k)} {n}" for k, n in self.labels.most_common(5)))
        return "; ".join(parts)


SCORES_READ = 1000  # answers (LangSmith) or scores (Langfuse) read to list what scores there are


def _listed(names: dict[str, _Feedback]) -> str:
    """Names come from the project, so they're quoted, which also keeps control characters out."""
    most = sorted(names.items(), key=lambda n: -n[1].answers)[:10]
    return ", ".join(f"{json.dumps(n)} ({f})" for n, f in most)


def langfuse_scores(api: Api, since: datetime) -> str:
    """The scores in the newest answers, for the user to say which one marks a wrong answer."""

    def page(cursor: str | None) -> tuple[Any, Any]:
        data = api.get("/api/public/v3/scores", fromTimestamp=_time(since), limit=100, cursor=cursor)
        return data.get("data"), (data.get("meta") or {}).get("cursor")

    names: dict[str, _Feedback] = {}
    try:
        for score in _newest(_pages(page), SCORES_READ)[0]:
            value = score.get("value")
            row = {"values": {value: 1}} if isinstance(value, str) else {"n": 1, "avg": value}
            names.setdefault(str(score.get("name")), _Feedback()).add(row)
    except NotFoundError:
        raise ConnectError(
            "this Langfuse can't list scores this way (self-hosted needs v3.179 or later). "
            "Use --failed with a list of trace IDs"
        ) from None
    return _listed(names)


def langsmith_scores(api: Api, project: str, since: datetime) -> str:
    where = {"project_ids": [_project(api, project)], "min_start_time": _time(since), "is_root": True}
    names: dict[str, _Feedback] = {}
    for run in _newest(_runs(api, {**where, "selects": ["ID", "FEEDBACK_STATS"]}), SCORES_READ)[0]:
        stats = run.get("feedback_stats")
        for key, row in (stats if isinstance(stats, dict) else {}).items():
            names.setdefault(str(key), _Feedback()).add(row)
    return _listed(names)


def _why_none(name: str, answers: int, names: dict[str, _Feedback]) -> str:
    """Why no answer matched, so the user knows what to change. Names come from the project, so
    they're quoted, which also keeps control characters out of the terminal."""
    if not answers:
        return "The project has no answers in that time. Try more --days, or check the project's name."
    if not names:
        return (
            f"It has {_count(answers, 'answer')}, and none has feedback. Add some in LangSmith, or use "
            "--failed with a file of trace IDs."
        )
    if name in names:
        have = f"{names[name].answers} of {_count(answers, 'answer')} have {json.dumps(name)}"
        return f"{have}, and none is wrong by that rule. What it holds: {names[name]}."
    return (
        f"It has {_count(answers, 'answer')}, and none has {json.dumps(name)}. "
        f"Feedback found: {_listed(names)}."
    )


def fetch_langsmith(
    api: Api, project: str, wrong: Wrong | None, failed: list[str] | None, since: datetime, limit: int
) -> Fetched:
    where: dict[str, Any] = {"project_ids": [_project(api, project)], "min_start_time": _time(since)}
    marked = list(failed or [])
    answers = 0
    names: dict[str, _Feedback] = {}
    if wrong:
        roots = _runs(api, {**where, "is_root": True, "selects": ["ID", "TRACE_ID", "FEEDBACK_STATS"]})
        # newest first, so reading stops once there are more than enough
        for run in roots:
            trace_id = str(run.get("trace_id") or run.get("id"))
            stats = run.get("feedback_stats")
            answers += 1
            for key, row in (stats if isinstance(stats, dict) else {}).items():
                names.setdefault(str(key), _Feedback()).add(row)
            if _feedback_holds(wrong, stats) and trace_id not in marked:
                marked.append(trace_id)
                if len(marked) > limit:
                    break
    out = Fetched([], [], len(set(marked)), more=bool(wrong) and len(marked) > limit)
    if wrong and not marked:
        out.note = _why_none(wrong.name, answers, names)
    selects = ["ID", "NAME", "TRACE_ID", "PARENT_RUN_IDS", "RUN_TYPE", "START_TIME", "INPUTS", "OUTPUTS"]
    for trace_id in _choose(marked, limit):
        runs = [
            {
                **r,
                "run_type": str(r.get("run_type") or "").lower(),
                "parent_run_id": (r.get("parent_run_ids") or [None])[-1],
            }
            for r in _runs(api, {**where, "trace_id": trace_id, "selects": selects})
            if r.get("trace_id") == trace_id
        ]
        if runs:
            out.records += runs
        else:
            out.missing.append(
                _missing(trace_id, "its trace wasn't found in the project, in the days searched")
            )
    return out
