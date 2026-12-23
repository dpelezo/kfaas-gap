"""Read an agent's wrong answers from its Langfuse or LangSmith project, for the command and the MCP server.

`say` gets what the user should know as it goes: where the answers are read from, and whether some
were left out. Nothing is printed here, because the MCP server's output is its connection.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from kfaas_gaps.connect import (
    Fetched,
    Step,
    Wrong,
    fetch_langfuse,
    fetch_langsmith,
    langfuse_api,
    langfuse_steps,
    langsmith_api,
    langsmith_steps,
)
from kfaas_gaps.import_traces import is_search_run
from kfaas_gaps.report import LANGFUSE_NAME, count


def project_name(given: str) -> str:
    return given or os.environ.get("LANGSMITH_PROJECT") or "default"


def read_project(
    source: str,
    project: str,
    wrong: Wrong | None,
    failed: list[str] | None,
    days: int,
    limit: int,
    retrieval_name: str,
    has_docs: bool,
    say: Callable[[str], None],
) -> tuple[Fetched, list[Step], bool]:
    """The wrong answers' traces. Without a docs folder, also what the agent's retrieval steps
    returned, and whether there were more than were read."""
    since = datetime.now(UTC) - timedelta(days=days)
    project = project_name(project)
    if source == "langfuse":
        api = langfuse_api()
        say(f"Reading from {api.host}.")
        got = fetch_langfuse(api, wrong, failed, since, limit)
    else:
        api = langsmith_api()
        say(f'Reading project "{project}" from {api.host}.')
        got = fetch_langsmith(api, project, wrong, failed, since, limit)
    if not got.matched:
        raise SystemExit(f'no answer in the last {days} days matches "{wrong}". {got.note}')
    if got.matched > limit:
        which = "newest" if wrong else "first"
        found = f"More than {limit}" if got.more else got.matched
        say(f"{found} wrong answers found. Using the {which} {limit}: --limit changes that.")
    if not got.records:
        raise SystemExit(f"none of the {count(got.matched, 'trace')} could be read: try more --days")
    if has_docs:
        return got, [], False
    if source == "langfuse":
        return got, *langfuse_steps(api, since, retrieval_name or LANGFUSE_NAME)
    types = {r["run_type"] for r in got.records if retrieval_name and is_search_run(r, retrieval_name)}
    return got, *langsmith_steps(api, project, since, retrieval_name, types)
