"""The kfaas-gap command.

    python kfaas-gap sample
    python kfaas-gap report --traces export.json --docs ./docs --failed wrong.txt

`sample` needs no key and makes no network call. `report` reads your files, says what it can
diagnose and what it will send where, and asks before the first paid call (`--yes` skips the
question; `--dry-run` stops there).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from urllib.parse import urlsplit

from kfaas_gaps.docs_folder import load
from kfaas_gaps.import_traces import load_records
from kfaas_gaps.llm import ChatClient, LLMError
from kfaas_gaps.report import Plan, Report, count, diagnose_all, prepare, write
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


def _describe(plan: Plan) -> None:
    _say(f"{count(len(plan.pages), 'page')} of docs read.")
    if plan.prefix:
        _say(f'Matched your traces to the folder by ignoring "{plan.prefix}/" at the start of each path.')
    _say(f"{count(len(plan.questions), 'question')} can be diagnosed, {len(plan.left_out)} can't.")
    for row in plan.left_out[:5]:
        _say(f"  {row['id']}: {row['reason']}")
    if len(plan.left_out) > 5:
        _say(f"  and {len(plan.left_out) - 5} more, listed in the report.")


def _keep(report: Report, out: str) -> None:
    write(report, out)


def _finish(report: Report, out: str) -> int:
    page = write(report, out)
    for cause, n in report.counts().items():
        _say(f"  {cause.replace('_', ' ')}: {n}")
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


def report(args: argparse.Namespace) -> int:
    failed = read_failed(args.failed) if args.failed else None
    pages, left_out = load(args.docs)
    for what, n in sorted(left_out.items()):
        _say(f"Skipped {n} {what}.")
    plan = prepare(load_records(args.traces), pages, failed, args.retrieval_name, args.question_key)
    _describe(plan)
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
    _say(f"This sends the questions and text from your docs to {host} ({client.model}), on your key.")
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
    r.add_argument("--traces", required=True, metavar="FILE", help="a Langfuse or LangSmith export")
    r.add_argument("--docs", required=True, metavar="FOLDER", help="the docs your agent searches")
    which = r.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--failed", metavar="FILE", help="trace IDs the agent got wrong: a JSON list, or one per line"
    )
    which.add_argument("--all-failed", action="store_true", help="every trace in the export was wrong")
    r.add_argument("--out", default=OUT, metavar="FOLDER", help=OUT_HELP)
    r.add_argument("--dry-run", action="store_true", help="check the files and stop: free, nothing is sent")
    r.add_argument("--yes", action="store_true", help="don't ask before the paid calls")
    r.add_argument(
        "--retrieval-name", default="retriev", help="Langfuse: a retrieval step's name contains this"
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
