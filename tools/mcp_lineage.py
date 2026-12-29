"""T1 through the MCP server runs once per condition and split (bench/plan.md): one chain of paid
runs, each a resume of the one before. This decides whether a paid run of detect-mcp.yml may start.

    python3 -I tools/mcp_lineage.py admit CONDITION SPLIT CURRENT_RUN_ID [RESUME_RUN_ID]
    python3 -I tools/mcp_lineage.py latest CONDITION SPLIT CURRENT_RUN_ID

Needs GH_TOKEN and REPO. Standard library only. A run belongs to a condition and split by its
title; runs from before the condition input count as mcp-v0.1.0's. A paid run "spent" if its
model step ("Run the MCP session") started. Every spent run must have uploaded its record (the detector-mcp
artifact); one that may have spent without leaving one stops the chain for the owner to look at.
`admit` allows a first run only when none has spent, and otherwise only a resume of the latest
spent run. `latest` prints the latest spent run, the chain's end: what held-out's gate must name.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

STEP = "Run the MCP session"
RECORD = "detector-mcp"


@dataclass(frozen=True)
class Run:
    id: int
    spent: bool  # its model step started
    recorded: bool  # it uploaded its record


def titles(condition: str, split: str) -> set[str]:
    """The titles of a condition's paid runs on a split."""
    named = {f"detect-mcp {condition} {split} dry_run=false"}
    if condition == "mcp-v0.1.0":
        named.add(f"detect-mcp {split} dry_run=false")  # titled before the condition input
    return named


def chain_end(runs: list[Run]) -> int | None:
    """The latest run that spent, or None. Refuses a chain with a run that spent without a record."""
    unrecorded = [r.id for r in runs if r.spent and not r.recorded]
    if unrecorded:
        raise SystemExit(
            f"run {max(unrecorded)} may have spent without leaving its record: the owner decides how to go on"
        )
    spent = [r.id for r in runs if r.spent]
    return max(spent) if spent else None


def admit(runs: list[Run], resume: int | None) -> str:
    end = chain_end(runs)
    if end is None:
        if resume is not None:
            raise SystemExit(
                f"run {resume} isn't a paid run of this split that spent: there's nothing to resume"
            )
        return "the split's first paid run"
    if resume != end:
        raise SystemExit(
            f"this split already ran (latest run {end}): a paid run now can only resume run {end}, "
            "so the condition stays one run"
        )
    return f"resuming run {end}, the end of the chain"


Get = Callable[[str], dict]


def runs_of(get: Get, condition: str, split: str, current: int) -> list[Run]:
    out: list[Run] = []
    page = 1
    while True:
        listed = get(f"workflows/detect-mcp.yml/runs?per_page=100&page={page}")["workflow_runs"]
        for r in listed:
            if r["id"] == current or r.get("display_title") not in titles(condition, split):
                continue
            steps = [s for j in get(f"runs/{r['id']}/jobs")["jobs"] for s in j.get("steps", [])]
            spent = any(
                s["name"] == STEP and s.get("started_at") and s.get("conclusion") != "skipped" for s in steps
            )
            artifacts = get(f"runs/{r['id']}/artifacts")["artifacts"]
            recorded = any(a["name"] == RECORD and not a.get("expired") for a in artifacts)
            out.append(Run(r["id"], spent, recorded))
        if len(listed) < 100:
            return out
        page += 1


def _api() -> Get:
    base = f"https://api.github.com/repos/{os.environ['REPO']}/actions"

    def get(path: str) -> dict:
        request = urllib.request.Request(
            f"{base}/{path}", headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}"}
        )
        with urllib.request.urlopen(request, timeout=60) as r:
            return json.load(r)

    return get


def main(argv: list[str] | None = None, get: Get | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if (
        len(args) not in (4, 5)
        or args[0] not in ("admit", "latest")
        or (args[0] == "latest" and len(args) != 4)
    ):
        raise SystemExit(
            "usage: mcp_lineage.py admit CONDITION SPLIT CURRENT_RUN_ID [RESUME_RUN_ID]"
            " | latest CONDITION SPLIT CURRENT_RUN_ID"
        )
    command, condition, split, current = args[0], args[1], args[2], int(args[3])
    runs = runs_of(get or _api(), condition, split, current)
    if command == "latest":
        end = chain_end(runs)
        if end is None:
            raise SystemExit(f"no paid {condition} {split} run has spent")
        print(end)
        return
    print(admit(runs, int(args[4]) if len(args) == 5 and args[4] else None))


if __name__ == "__main__":
    main()
