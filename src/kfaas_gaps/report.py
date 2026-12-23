"""One report on why an agent failed, from its traces and, when there is one, a folder of docs.

`prepare` reads both and works out, for free, which failed questions can be diagnosed. A question is
left out, with its reason, when its trace can't be read or when any document the agent retrieved
can't be tied to a page: judging it on part of what the agent saw could name the wrong cause.
Without a folder, `prepare_from_traces` uses the passages the traces hold (kfaas_gaps.trace_docs).
`diagnose_all` runs the detector (paid, unless given a stand-in client) and `write` saves
index.html, a page with no scripts and nothing loaded from elsewhere, and report.json.

Both files hold the questions and page names, so they're as private as the traces. Neither holds
document text.
"""

from __future__ import annotations

import html
import json
import os
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from kfaas_gaps.detector import BATCH, DEEP_K, REWRITE_K, REWRITES, Chat, diagnose
from kfaas_gaps.docs_folder import Page, match
from kfaas_gaps.import_traces import (
    DOC_KEYS,
    QUESTION_KEYS,
    Importer,
    from_langfuse,
    from_langsmith,
    question_of,
)
from kfaas_gaps.keyword_index import Hit, KeywordIndex, build
from kfaas_gaps.llm import BudgetExceededError, BudgetUnenforceableError, LLMError
from kfaas_gaps.trace_docs import Passages

LANGFUSE_NAME = "retriev"  # a Langfuse step whose name contains this is a search, unless the user names one
REPO = "https://github.com/dpelezo/kfaas-gap"
CAUSE_ORDER = ("retrieval", "model", "missing_knowledge")
CAUSE_TEXT = {
    "retrieval": (
        "Search missed the page",
        "The answer looks to be in your docs, but the agent's search didn't bring back that page.",
        "Improve search for these questions. Adding more docs won't help.",
    ),
    "model": (
        "The agent had the page",
        "The agent was given a page that looks to hold the answer, and still got it wrong.",
        "Check the prompt or the model. Read these yourself first: this is the cause named least reliably.",
    ),
    "missing_knowledge": (
        "Not found in the docs",
        "Neither the pages the agent read nor a deeper search held the answer.",
        "Write the missing page, once you've checked that it isn't there under other words.",
    ),
}
# without a docs folder: what's searched is only what the agent has found before
TRACES_TEXT = {
    "retrieval": (
        "Search missed it",
        "The answer looks to be in text your agent found for another question, but not for this one.",
        "Improve search for these questions. Adding more docs won't help.",
    ),
    "model": (
        "The agent had the answer",
        "The agent was given text that looks to hold the answer, and still got it wrong.",
        "Check the prompt or the model. Read these yourself first: this is the cause named least reliably.",
    ),
    "missing_knowledge": (
        "Not in anything your agent found",
        "No text your agent has found holds the answer. The answer may still be in your docs, on a page "
        "search has never brought back.",
        "Look for each answer in your docs. If it's there, search missed it. If it isn't, write it.",
    ),
}
# bench/results/t1-held-out.md, "T1: where the detector went wrong"; its settings are in bench/plan.md
ACCURACY = (
    "This report's own setup hasn't been measured. In our benchmark's final test, kfaas-gap named the right "
    "cause for 81 of 140 failures (58%; 95% CI 50% to 66%). When it said search missed the page, it was "
    "right 73 of 90 times (81%; 72% to 88%). When it said the agent had the page, it was right 8 of 32 "
    "times (25%; 13% to 42%). That test searched by keyword and by meaning, 100 documents deep. This "
    "report searches by keyword only, 40 deep, so it can miss more. That test also had no failures whose "
    "answer was missing from the docs."
)
HOW_FOLDER = (
    "A model read the pages your agent retrieved, then searched your docs further, to see where each answer "
    "is. It works by page: if your agent got the right page but the wrong passage of it, that shows as "
    "&ldquo;The agent had the page&rdquo;."
)
HOW_TRACES = (
    "A model read the text your agent retrieved for each question, then searched everything your agent "
    "retrieved for other questions, to see where each answer is."
)
SKIP_REASONS = {
    "skipped_without_an_id": "its trace has no ID",
    "skipped_without_a_question": "no question was found in its trace",
    "skipped_without_a_retrieval_step": "its trace has no retrieval step",
    "skipped_without_a_document": "its retrieval step lists no usable document",
    "skipped_without_one_root_run": "its trace doesn't have exactly one root run",
}

CUT_SHORT = "the run was cut short"


@dataclass
class Question:
    id: str
    text: str
    retrieved: list[Page]
    parts: list[str]  # IDs of the parts the agent was given: whole pages, or passages from traces


@dataclass
class Plan:
    questions: list[Question]
    left_out: list[dict[str, str]]
    prefix: str
    pages: list[Page]
    searches: int = 0  # without a docs folder: the retrieval steps the passages came from
    cut: bool = False  # there were more of them than were read
    unread: int = 0  # traces that couldn't be read for their documents

    def most_checks(self) -> int:
        """The most model calls the detector can make, not counting retries: for every
        question, every retrieved part, the deeper search, the rewrite and its results."""
        after = -(-DEEP_K // BATCH) + 1 + -(-REWRITES * REWRITE_K // BATCH)
        return sum(-(-len(q.parts) // BATCH) + after for q in self.questions)


@dataclass
class Report:
    rows: list[dict[str, Any]] = field(default_factory=list)
    left_out: list[dict[str, str]] = field(default_factory=list)
    stopped: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    pages: int = 0
    sample: bool = False
    searches: int = 0
    cut: bool = False

    def text(self) -> dict[str, tuple[str, str, str]]:
        return TRACES_TEXT if self.searches else CAUSE_TEXT

    def counts(self) -> dict[str, int]:
        found = Counter(r["cause"] for r in self.rows)
        return {c: found[c] for c in CAUSE_ORDER}


def source_of(records: list[dict]) -> str:
    """Which tool an export came from, by the fields only that tool has."""
    langfuse = any("observations" in r for r in records)
    langsmith = any("run_type" in r for r in records)
    if langfuse == langsmith:
        raise SystemExit(
            'can\'t tell where this export came from. Langfuse traces need their "observations", and '
            'LangSmith runs their "run_type"'
        )
    return "langfuse" if langfuse else "langsmith"


def _by_trace(records: list[dict], source: str) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    for n, r in enumerate(records):
        if source == "langfuse":
            trace_id = r.get("id")
            if isinstance(trace_id, str) and trace_id in groups:
                raise SystemExit(f"the export holds trace {trace_id} twice")
        else:
            trace_id = r.get("trace_id") or (r.get("id") if not r.get("parent_run_id") else None)
        groups.setdefault(
            trace_id if isinstance(trace_id, str) and trace_id else f"(record {n + 1})", []
        ).append(r)
    return list(groups.items())


def steps_seen(records: list[dict], trace_ids: set[str]) -> str:
    """The steps in these traces, and how many of the traces have each: what to look at when none is
    a search we recognise. Names come from the traces, so they're quoted."""
    source = source_of(records)
    seen: Counter = Counter()
    for trace_id, group in _by_trace(records, source):
        if trace_id in trace_ids:
            rows = group[0].get("observations") if source == "langfuse" else group
            kind = "type" if source == "langfuse" else "run_type"
            steps = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
            seen.update({(str(r.get(kind) or "step").lower(), str(r.get("name") or "")) for r in steps})
    listed = [
        f"{json.dumps(kind)[1:-1]} {json.dumps(name)} ({n})" for (kind, name), n in seen.most_common(12)
    ]
    more = f", and {len(seen) - 12} more" if len(seen) > 12 else ""
    return (", ".join(listed) or "none") + more


def _failed(groups: list[tuple[str, list[dict]]], failed: list[str] | None) -> list[tuple[str, list[dict]]]:
    """The traces the agent got wrong: those listed, or all of them when there's no list."""
    if failed is None:
        return groups
    if not failed:
        raise SystemExit("the list of wrong answers is empty")
    wanted = set(failed)
    unknown = sorted(wanted - {trace_id for trace_id, _ in groups})
    if unknown:
        raise SystemExit(f"{len(unknown)} IDs aren't in the export, for example {unknown[0]}")
    return [g for g in groups if g[0] in wanted]


def prepare(
    records: list[dict],
    pages: list[Page],
    failed: list[str] | None,
    retrieval_name: str = "",
    question_key: str = "",
) -> Plan:
    """What can be diagnosed. `failed` lists the trace IDs the agent got wrong; None means every
    trace in the export was wrong."""
    if not pages:
        raise SystemExit("the docs folder has no page to read")
    source = source_of(records)
    groups = _failed(_by_trace(records, source), failed)
    traces: list[dict] = []
    left_out: list[dict[str, str]] = []
    for trace_id, group in groups:
        # one importer per trace, so what it skipped is known for this question
        importer = Importer(DOC_KEYS, (question_key,) if question_key else QUESTION_KEYS, id_is_path=True)
        made = (
            from_langfuse(group, importer, (retrieval_name or LANGFUSE_NAME).lower())
            if source == "langfuse"
            else from_langsmith(group, importer, retrieval_name)
        )
        if not made:
            why = next((text for k, text in SKIP_REASONS.items() if importer.counts[k]), "it has no trace ID")
            left_out.append({"id": trace_id, "question": "", "reason": why})
        elif importer.counts["documents_without_an_id"]:
            left_out.append(
                {
                    "id": trace_id,
                    "question": made[0]["input"]["question"],
                    "reason": "the agent retrieved a document with no ID, path or URL",
                }
            )
        else:
            traces.append(made[0])
    names = {t["id"]: [(d["path"], d["doc_id"]) for d in _documents(t)] for t in traces}
    matched, prefix = match({n for docs in names.values() for n in docs}, pages)
    questions = []
    for t in traces:
        text, docs = t["input"]["question"], names[t["id"]]
        lost = [d for d in docs if d not in matched]
        if lost:
            left_out.append(
                {
                    "id": t["id"],
                    "question": text,
                    "reason": f"{len(lost)} of {len(docs)} documents the agent retrieved aren't in the docs "
                    f"folder, for example {lost[0][0]}",
                }
            )
            continue
        # several passages of one page are one page here
        found = list(dict.fromkeys(matched[d] for d in docs))
        questions.append(Question(t["id"], text, found, [i for p in found for i in p.part_ids()]))
    return Plan(questions, left_out, prefix, pages)


class _Steps(Importer):
    """Keeps a trace's retrieval steps as they are, with the documents' text."""

    def trace(self, trace_id: Any, question_input: Any, steps: list[Any]) -> dict | None:
        question = question_of(question_input, self.question_keys)
        return {"id": trace_id, "question": question, "steps": steps}


def prepare_from_traces(
    records: list[dict],
    failed: list[str] | None,
    more: list[tuple[str, Any]] | None = None,
    cut: bool = False,
    retrieval_name: str = "",
    question_key: str = "",
) -> Plan:
    """What can be diagnosed with no docs folder. The documents are the passages in every trace of
    `records`, failed or not, and in `more`, other retrieval steps (their IDs and what they returned)."""
    source = source_of(records)
    groups = _by_trace(records, source)
    wanted = {trace_id for trace_id, _ in _failed(groups, failed)}
    passages = Passages()
    read: set[str] = set()
    unread = 0
    questions: list[tuple[str, str, list[tuple[str, int]]]] = []
    left_out: list[dict[str, str]] = []
    for trace_id, group in groups:
        steps = _Steps(DOC_KEYS, (question_key,) if question_key else QUESTION_KEYS)
        try:
            made = (
                from_langfuse(group, steps, (retrieval_name or LANGFUSE_NAME).lower())
                if source == "langfuse"
                else from_langsmith(group, steps, retrieval_name)
            )
        except SystemExit:
            if trace_id in wanted:
                raise
            unread += 1  # only wanted for its documents: the others can still be used
            continue
        read |= {
            str(r["id"]) for r in (group[0]["observations"] if source == "langfuse" else group) if r.get("id")
        }
        found = [passages.search(output) for output in made[0]["steps"]] if made else []
        if trace_id not in wanted:
            continue
        listed, bare = sum(f[1] for f in found), sum(f[2] for f in found)
        why = ""
        if trace_id.startswith("(record "):
            why = SKIP_REASONS["skipped_without_an_id"]
        elif not made:
            why = SKIP_REASONS["skipped_without_one_root_run"]
        elif not made[0]["question"]:
            why = SKIP_REASONS["skipped_without_a_question"]
        elif not made[0]["steps"]:
            why = SKIP_REASONS["skipped_without_a_retrieval_step"]
        elif not listed:
            why = "its retrieval step lists no document"
        elif bare:
            why = f"{bare} of {listed} documents the agent retrieved are in the trace without their text"
        question = made[0]["question"] if made else ""
        if why:
            left_out.append({"id": trace_id, "question": question, "reason": why})
        else:
            places = list(dict.fromkeys(p for f in found for p in f[0]))
            questions.append((trace_id, question, places))
    for step_id, output in more or []:
        if step_id not in read:  # the wrong answers' own steps are in both
            passages.search(output)
    pages = passages.pages()
    page_at = {p.path: p for p in pages}
    ids = {p.path: p.part_ids() for p in pages}  # only now: a page's IDs depend on all its passages
    ready = [
        Question(
            trace_id,
            text,
            list(dict.fromkeys(page_at[path] for path, _ in places)),
            [ids[path][n] for path, n in places],
        )
        for trace_id, text, places in questions
    ]
    return Plan(ready, left_out, "", pages, passages.searches, cut, unread)


def _documents(trace: dict) -> list[dict]:
    return trace["observations"][0]["output"]["documents"]


def _short(err: LLMError) -> str:
    """What failed, without the provider's own words, which come after the first colon."""
    return str(err).partition(": ")[0]


def diagnose_all(
    plan: Plan,
    client: Chat,
    progress: Callable[[str], None] = lambda _: None,
    keep: Callable[[Report], None] = lambda _: None,
) -> Report:
    """Run the detector on every question. A spent budget or Ctrl-C stops the run and keeps what was
    done; a question whose model call fails is left out and the rest go on. `keep` gets the report
    after every question, with its cost so far and marked incomplete, so a crash doesn't lose what was
    paid for."""
    report = Report(left_out=list(plan.left_out), stopped=CUT_SHORT, pages=len(plan.pages))
    report.searches, report.cut = plan.searches, plan.cut
    usage = getattr(client, "usage_report", None)

    def save() -> None:
        report.usage = usage() if usage else {}
        keep(report)

    page_of = {i: p for p in plan.pages for i in p.part_ids()}
    with tempfile.TemporaryDirectory(prefix="kfaas-gap-") as tmp:
        corpus, db = os.path.join(tmp, "corpus.jsonl"), os.path.join(tmp, "index.sqlite")
        with open(corpus, "w", encoding="utf-8") as fh:
            for page in plan.pages:
                for part_id, text in zip(page.part_ids(), page.parts, strict=True):
                    row = {
                        "doc_id": part_id,
                        "source": "docs",
                        "path": part_id,
                        "date": "",
                        "title": page.title,
                    }
                    fh.write(json.dumps({**row, "text": text}) + "\n")
        build(corpus, db)
        index = KeywordIndex(db)
        try:
            for n, q in enumerate(plan.questions, 1):
                progress(f"{n} of {len(plan.questions)}")
                try:
                    d = diagnose(
                        q.text,
                        [Hit(i, "docs", i, "", page_of[i].title, 0.0) for i in q.parts],
                        index.search,
                        index.text,
                        client,
                    )
                except (BudgetExceededError, BudgetUnenforceableError) as err:
                    report.stopped = str(err)
                    break
                except KeyboardInterrupt:
                    report.stopped = "stopped by you"
                    break
                except LLMError as err:
                    report.left_out.append({"id": q.id, "question": q.text, "reason": _short(err)})
                    save()
                    continue
                report.rows.append(
                    {
                        "id": q.id,
                        "question": q.text,
                        "cause": d.cause,
                        "evidence": _pages([page_of[i] for i in d.evidence]),
                        "retrieved": _pages(q.retrieved),
                        "problems": d.problems,
                    }
                )
                save()
            else:
                report.stopped = None
        finally:
            index.close()
    done = {r["id"] for r in report.rows} | {r["id"] for r in report.left_out}
    if report.stopped:
        report.left_out += [
            {"id": q.id, "question": q.text, "reason": "the run stopped before this question"}
            for q in plan.questions
            if q.id not in done
        ]
    report.usage = usage() if usage else {}
    return report


def _pages(pages: list[Page]) -> list[dict[str, str]]:
    return [{"path": p.path, "title": p.title} for p in dict.fromkeys(pages)]


def as_json(report: Report) -> dict[str, Any]:
    return {
        "sample": report.sample,
        "complete": report.stopped is None and not report.left_out,
        "stopped_reason": report.stopped,
        "pages_searched": report.pages,
        "docs_from": "traces" if report.searches else "folder",
        "searches_read": report.searches,
        "by_cause": report.counts(),
        "questions": report.rows,
        "not_diagnosed": report.left_out,
        "usage": report.usage,
        "accuracy_note": ACCURACY,
    }


_POLICY = "default-src 'none'; style-src 'unsafe-inline'"
_STYLE = """
:root{--bg:#fff;--ink:#1d1b19;--soft:#625c55;--line:#e3ded8;--tint:#faf7f3;--accent:#c2410c}
@media(prefers-color-scheme:dark){:root{--bg:#191817;--ink:#f2eee9;--soft:#b3aba2;--line:#3a3633;
--tint:#232120;--accent:#fb923c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:820px;margin:0 auto;padding:40px 20px 72px}
h1{font-size:clamp(28px,5vw,40px);line-height:1.15;margin:0 0 12px;text-wrap:balance}
h2{font-size:22px;line-height:1.3;margin:48px 0 6px}h3{font-size:17px;line-height:1.4;margin:0 0 8px}
p{margin:0 0 12px}.soft{color:var(--soft)}a{color:var(--accent)}
.note{background:var(--tint);border-left:3px solid var(--accent);padding:12px 16px;margin:20px 0}
.note p:last-child{margin:0}.counts{list-style:none;padding:0;margin:28px 0;border-top:1px solid var(--line)}
.counts li{border-bottom:1px solid var(--line)}.counts a{display:flex;gap:16px;align-items:baseline;
padding:12px 0;color:inherit;text-decoration:none}.counts a:hover span{text-decoration:underline}
.counts b{font-size:26px;min-width:1.4ch;font-variant-numeric:tabular-nums}
article{border-top:1px solid var(--line);padding:18px 0;overflow-wrap:anywhere}
dl{margin:0;display:grid;grid-template-columns:150px 1fr;gap:4px 16px;font-size:15px}
dt{color:var(--soft)}dd{margin:0}ul.pages{list-style:none;margin:0;padding:0}
code{font-size:13px;color:var(--soft)}
@media(max-width:560px){dl{grid-template-columns:1fr}dd{margin-bottom:8px}}
"""


def _page_list(pages: list[dict[str, str]]) -> str:
    items = "".join(f"<li>{_e(p['title'])} <code>{_e(p['path'])}</code></li>" for p in pages)
    return f'<ul class="pages">{items}</ul>'


def _e(text: str) -> str:
    return html.escape(str(text), quote=True)


def count(n: int, thing: str) -> str:
    many = thing + ("es" if thing.endswith("ch") else "s")
    return f"{n} {thing}" if n == 1 else f"{n} {many}"


def _headline(report: Report) -> str:
    total, counts = len(report.rows), report.counts()
    if not total:
        return "No question could be diagnosed"
    top = max(CAUSE_ORDER, key=lambda c: counts[c])  # a tie goes to the first
    said = {
        "retrieval": "were likely search missing the right page",
        "model": "were likely the agent not using a page it had",
        "missing_knowledge": "asked for something we didn't find in the docs",
    }[top]
    if report.searches:
        said = {
            "retrieval": "were likely search missing text it had found before",
            "model": "were likely the agent not using text it was given",
            "missing_knowledge": "weren't answered by anything your agent has found",
        }[top]
    if list(counts.values()).count(counts[top]) > 1:
        return f"{total} wrong answers, sorted by likely cause"
    return f"{counts[top]} of {total} wrong answers {said}"


def render(report: Report) -> str:
    """The report as one page. Everything from the traces and docs is escaped, and the page's own
    policy blocks scripts and anything loaded from elsewhere."""
    counts = report.counts()
    out = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{_POLICY}">',
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Gap report</title>',
        f"<style>{_STYLE}</style></head><body><main><h1>{_e(_headline(report))}</h1>",
        f'<p class="soft">{count(len(report.rows), "question")} diagnosed against '
        f"{count(report.pages, 'document' if report.searches else 'page')} "
        f"{'from your traces' if report.searches else 'of docs'}.</p>",
    ]
    if report.sample:
        out.append(
            '<div class="note"><p><strong>This is a sample.</strong> The docs and questions are made up, and '
            "the model's replies are scripted, so it shows the report and not how accurate it is.</p></div>"
        )
    if report.stopped:
        out.append(
            f'<div class="note"><p><strong>This run is incomplete:</strong> {_e(report.stopped)}.</p></div>'
        )
    if report.searches:
        newest = "the newest " if report.cut else ""
        out.append(
            '<div class="note"><p><strong>This report only knows what your agent has found.</strong> It read '
            f"{newest}{count(report.searches, 'search')} from your traces, not your docs. A page your agent "
            "has never brought back can't show up here. Run it again with your docs for the full picture."
            "</p></div>"
        )
    out.append('<ul class="counts">')
    out += [
        f'<li><a href="#{c}"><b>{counts[c]}</b><span>{report.text()[c][0]}</span></a></li>'
        for c in CAUSE_ORDER
    ]
    if report.left_out:
        out.append(
            f'<li><a href="#left-out"><b>{len(report.left_out)}</b><span>Not diagnosed</span></a></li>'
        )
    out.append(f'</ul><div class="note"><p><strong>These are likely causes.</strong> {ACCURACY}</p></div>')
    for cause in CAUSE_ORDER:
        title, what, fix = report.text()[cause]
        rows = [r for r in report.rows if r["cause"] == cause]
        out.append(f'<section id="{cause}"><h2>{title} ({len(rows)})</h2>')
        if rows:
            out.append(f"<p>{what}</p><p><strong>What to do:</strong> {fix}</p>")
        else:
            out.append('<p class="soft">None of these questions.</p>')
        for r in rows:
            out.append(f"<article><h3>{_e(r['question'])}</h3><dl>")
            if r["evidence"]:
                out.append(f"<dt>Likely answer</dt><dd>{_page_list(r['evidence'])}</dd>")
            out.append(f"<dt>The agent read</dt><dd>{_page_list(r['retrieved'])}</dd>")
            if r["problems"]:
                out.append(f"<dt>Check by hand</dt><dd>{_e('; '.join(r['problems']))}</dd>")
            out.append(f"<dt>Trace</dt><dd><code>{_e(r['id'])}</code></dd></dl></article>")
        out.append("</section>")
    if report.left_out:
        out.append(
            f'<section id="left-out"><h2>Not diagnosed ({len(report.left_out)})</h2>'
            "<p>These have no cause here, because part of what's needed was missing.</p>"
        )
        for r in report.left_out:
            out.append(
                f"<article><h3>{_e(r['question'] or 'Question not found')}</h3><dl><dt>Why</dt>"
                f"<dd>{_e(r['reason'])}</dd><dt>Trace</dt><dd><code>{_e(r['id'])}</code></dd></dl></article>"
            )
        out.append("</section>")
    out.append(
        f"<section><h2>How to read this</h2><p>{HOW_TRACES if report.searches else HOW_FOLDER}</p>"
        "<p>This file holds your users' questions. Share it as carefully as your traces.</p>"
        f'<p class="soft">Made with <a href="{REPO}">kfaas-gap</a>, open source under Apache 2.0.</p>'
        "</section></main></body></html>\n"
    )
    return "".join(out)


def write(report: Report, out_dir: str) -> str:
    """Save report.json and index.html, each complete or not at all. Returns the page's path."""
    os.makedirs(out_dir, exist_ok=True)
    page = os.path.join(out_dir, "index.html")
    data = json.dumps(as_json(report), indent=1, ensure_ascii=False) + "\n"
    for path, text in ((os.path.join(out_dir, "report.json"), data), (page, render(report))):
        with open(path + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(path + ".tmp", path)
    return page
