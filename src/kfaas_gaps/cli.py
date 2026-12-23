"""The kfaas-gap command.

    python kfaas-gap sample
    python kfaas-gap report --traces export.json --docs ./docs --failed wrong.txt
    python kfaas-gap report --from langfuse --docs ./docs --wrong "user_feedback<1"

Without --docs, `report` uses the document text in your traces: what the agent has found before.

`sample` needs no key and makes no network call. `report` reads your files, or your Langfuse or
LangSmith project, says what it can diagnose and what it will send where, and asks before the first
paid call (`--yes` skips the question; `--dry-run` stops there).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from kfaas_gaps.connect import (
    ConnectError,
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
from kfaas_gaps.docs_folder import load
from kfaas_gaps.import_traces import is_search_run, load_records
from kfaas_gaps.llm import ChatClient, LLMError
from kfaas_gaps.report import (
    LANGFUSE_NAME,
    REACHED,
    SKIP_REASONS,
    Plan,
    Report,
    count,
    diagnose_all,
    prepare,
    prepare_from_traces,
    steps_seen,
    write,
)
from kfaas_gaps.sample_chat import SAMPLE, SampleChat

OUT = "kfaas-gap-report"
OUT_HELP = "where to save the report"


def read_failed(path: str) -> list[str]:
    """Trace IDs from a JSON list, or one per line."""
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read()
    if text.lstrip().startswith("["):
        try:
            ids = json.loads(text)
        except json.JSONDecodeError as err:
            raise SystemExit(f"{path} is not a valid JSON list: {err.msg}") from None
        if not all(isinstance(i, str) for i in ids):
            raise SystemExit(f"{path} must be a list of trace IDs in quotes")
        return ids
    return [line.strip() for line in text.splitlines() if line.strip()]


def _say(text: str) -> None:
    print(text, flush=True)


def _describe(plan: Plan, from_traces: bool, records: list[dict]) -> None:
    if from_traces:
        newest = "the newest " if plan.cut else ""
        found = f"{count(len(plan.pages), 'document')} in {newest}{count(plan.searches, 'search')}"
        _say(f"No --docs, so this uses the text in your traces: {found}.")
        if plan.unread:
            _say(f"Skipped {count(plan.unread, 'other trace')} exported without full observations.")
    else:
        _say(f"{count(len(plan.pages), 'page')} of docs read.")
    if plan.prefix:
        _say(f'Matched your traces to the folder by ignoring "{plan.prefix}/" at the start of each path.')
    _say(f"{count(len(plan.questions), 'question')} can be diagnosed, {len(plan.left_out)} can't.")
    for row in plan.left_out[:5]:
        _say(f"  {row['id']}: {row['reason']}")
    if len(plan.left_out) > 5:
        _say(f"  and {len(plan.left_out) - 5} more" + (", listed in the report." if plan.questions else "."))
    why = SKIP_REASONS["skipped_without_a_retrieval_step"]
    no_search = {r["id"] for r in plan.left_out if r["reason"] == why}
    if no_search:
        _say(f"Steps in the {count(len(no_search), 'trace')} with no retrieval step:")
        _say(f"  {steps_seen(records, no_search)}")
        _say("If one of them is your agent's search, run this again with --retrieval-name and its name.")


def _keep(report: Report, out: str) -> None:
    write(report, out)


def spent(usage: dict[str, Any]) -> str:
    """What the run cost, saying so when a price is missing or a timed-out call may add to it."""
    replies, unpriced = usage["calls"], usage.get("unpriced_calls", 0)
    of = f"{replies} model {'reply' if replies == 1 else 'replies'}"
    if unpriced >= replies:
        tokens = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        said = f"{tokens:,} tokens for {of} (the provider gave no price)"
    elif unpriced:
        said = (
            f"${usage.get('cost_usd', 0):.4f} for {replies - unpriced} of {of} (the rest came with no price)"
        )
    else:
        said = f"${usage.get('cost_usd', 0):.4f} for {of}"
    dollars, tokens = usage.get("unconfirmed_cost_usd"), usage.get("unconfirmed_tokens")
    if dollars or tokens:
        more = f"${dollars:.4f}" if dollars else f"{tokens:,} tokens"
        said += f", and up to about {more} more for calls that timed out and may have been billed"
    return said


def _finish(report: Report, out: str) -> int:
    page = write(report, out)
    for cause, n in report.counts().items():
        _say(f"  {cause.replace('_', ' ')}: {n}")
        if cause == "model":
            for saw, (name, _) in REACHED.items():
                some = sum(r["model_saw_it"] == saw for r in report.rows)
                if some:
                    _say(f"    {name[0].lower()}{name[1:]}: {some}")
    if report.questions() < len(report.rows):
        _say(f"Different questions: {report.questions()} (some were asked more than once).")
    if report.usage.get("calls"):
        _say(f"Cost: {spent(report.usage)}.")
    if report.stopped:
        _say(f"Incomplete: {report.stopped}.")
    _say(f"Report: {os.path.abspath(page)}")
    return 2 if report.stopped or not report.rows else 0


def sample(args: argparse.Namespace) -> int:
    pages, _ = load(os.path.join(SAMPLE, "docs"))
    plan = prepare(load_records(os.path.join(SAMPLE, "traces.json")), pages, None)
    report = diagnose_all(plan, SampleChat())
    report.sample = True
    _say("Sample report, from made-up docs and scripted model replies.")
    return _finish(report, args.out)


def _fetch(args: argparse.Namespace, failed: list[str] | None) -> tuple[Fetched, list[Step], bool]:
    """The wrong answers' traces, read from the user's own project. Without --docs, also what its
    retrieval steps returned, and whether there were more than were read."""
    wrong = Wrong.parse(args.wrong) if args.wrong else None
    since = datetime.now(UTC) - timedelta(days=args.days)
    project = args.project or os.environ.get("LANGSMITH_PROJECT") or "default"
    if args.source == "langfuse":
        api = langfuse_api()
        _say(f"Reading from {api.host}.")
        got = fetch_langfuse(api, wrong, failed, since, args.limit)
    else:
        api = langsmith_api()
        _say(f'Reading project "{project}" from {api.host}.')
        got = fetch_langsmith(api, project, wrong, failed, since, args.limit)
    if not got.matched:
        raise SystemExit(f'no answer in the last {args.days} days matches "{args.wrong}". {got.note}')
    if got.matched > args.limit:
        which = "newest" if wrong else "first"
        found = f"More than {args.limit}" if got.more else got.matched
        _say(f"{found} wrong answers found. Using the {which} {args.limit}: --limit changes that.")
    if not got.records:
        raise SystemExit(f"none of the {count(got.matched, 'trace')} could be read: try more --days")
    if args.docs:
        return got, [], False
    if args.source == "langfuse":
        return got, *langfuse_steps(api, since, args.retrieval_name or LANGFUSE_NAME)
    name = args.retrieval_name
    types = {r["run_type"] for r in got.records if name and is_search_run(r, name)}
    return got, *langsmith_steps(api, project, since, name, types)


def _check(args: argparse.Namespace) -> None:
    if args.wrong and not args.source:
        raise SystemExit("--wrong needs --from. With an export, use --failed or --all-failed")
    if args.all_failed and args.source:
        raise SystemExit("--all-failed needs --traces. With --from, use --wrong or --failed")
    if not 1 <= args.days <= 365:
        raise SystemExit("--days must be from 1 to 365")
    if args.limit < 1:
        raise SystemExit("--limit must be at least 1")


def report(args: argparse.Namespace) -> int:
    _check(args)
    failed = read_failed(args.failed) if args.failed else None
    pages, left_out = load(args.docs) if args.docs else ([], {})
    for what, n in sorted(left_out.items()):
        _say(f"Skipped {n} {what}.")
    names = args.retrieval_name, args.question_key
    if args.source:
        if failed is not None and not failed:
            raise SystemExit("the list of wrong answers is empty")
        try:
            got, steps, cut = _fetch(args, failed)
        except ConnectError as err:
            raise SystemExit(str(err)) from None
        records = got.records
        if args.docs:
            plan = prepare(got.records, pages, None, *names)
        else:
            plan = prepare_from_traces(got.records, None, steps, cut, *names)
        plan.left_out += got.missing
    else:
        records = load_records(args.traces)
        if args.docs:
            plan = prepare(records, pages, failed, *names)
        else:
            plan = prepare_from_traces(records, failed, None, False, *names)
    _describe(plan, not args.docs, records)
    if not plan.questions:
        raise SystemExit("nothing to diagnose: see the reasons above")
    _say(f"At most {plan.most_checks()} model calls, plus retries of any that fail.")
    if args.dry_run:
        return 0
    try:
        client = ChatClient.from_env()
    except LLMError as err:
        raise SystemExit(str(err)) from None
    except ValueError:
        raise SystemExit("LLM_TOKEN_BUDGET must be a whole number") from None
    host = urlsplit(client.base_url).hostname or "the endpoint in LLM_BASE_URL"
    what = "text from your docs" if args.docs else "the text your agent found"
    _say(f"This sends the questions and {what} to {host} ({client.model}), on your key.")
    if client.budget is None and client.cost_cap is None:
        _say("No spending limit is set. LLM_COST_CAP_USD or LLM_TOKEN_BUDGET sets one.")
    if not args.yes:
        if not sys.stdin.isatty():
            raise SystemExit("add --yes to go ahead without being asked")
        if input("Go ahead? [y/N] ").strip().lower() not in ("y", "yes"):
            _say("Nothing was sent.")
            return 1
    made = diagnose_all(
        plan, client, lambda n: _say(f"Diagnosing {n}"), lambda so_far: _keep(so_far, args.out)
    )
    return _finish(made, args.out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kfaas-gap", description="Find out why your AI agent gets questions wrong."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("sample", help="make a sample report: no key, no network, free")
    s.add_argument("--out", default=OUT, metavar="FOLDER", help=OUT_HELP)
    s.set_defaults(run=sample)
    r = commands.add_parser("report", help="make a report from your traces and docs")
    where = r.add_mutually_exclusive_group(required=True)
    where.add_argument("--traces", metavar="FILE", help="a Langfuse or LangSmith export")
    where.add_argument(
        "--from", dest="source", choices=("langfuse", "langsmith"), help="read your project directly instead"
    )
    r.add_argument(
        "--docs", metavar="FOLDER", help="the docs your agent searches (default: the text in its traces)"
    )
    which = r.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--failed", metavar="FILE", help="trace IDs the agent got wrong: a JSON list, or one per line"
    )
    which.add_argument("--all-failed", action="store_true", help="every trace in the export was wrong")
    which.add_argument(
        "--wrong", metavar="RULE", help='with --from: the score that marks a wrong answer, "user_feedback<1"'
    )
    r.add_argument("--days", type=int, default=7, help="with --from: how far back to look (default 7)")
    r.add_argument("--limit", type=int, default=50, help="with --from: most questions to read (default 50)")
    r.add_argument("--project", default="", help="LangSmith project name (default LANGSMITH_PROJECT)")
    r.add_argument("--out", default=OUT, metavar="FOLDER", help=OUT_HELP)
    r.add_argument(
        "--dry-run", action="store_true", help="check everything and stop: free, nothing goes to a model"
    )
    r.add_argument("--yes", action="store_true", help="don't ask before the paid calls")
    r.add_argument(
        "--retrieval-name",
        default="",
        metavar="NAME",
        help="your agent's search step, if it's logged as a tool",
    )
    r.add_argument("--question-key", default="", help="the input field that holds the question")
    r.set_defaults(run=report)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except OSError as err:
        raise SystemExit(f"can't read or write {err.filename}: {err.strerror}") from None


if __name__ == "__main__":
    sys.exit(main())
