"""One report on why an agent failed, from its traces and, when there is one, a folder of docs.

`prepare` reads both and works out, for free, which failed questions can be diagnosed. A question is
left out, with its reason, when its trace can't be read or when any document the agent retrieved
can't be tied to a page: judging it on part of what the agent saw could name the wrong cause.
Without a folder, `prepare_from_traces` uses the passages the traces hold (kfaas_gaps.trace_docs).
`diagnose_all` runs the detector (paid, unless given a stand-in client) and `write` saves
index.html, a page with no scripts and nothing loaded from elsewhere, and report.json.

Both files hold the questions, the agent's answers and page names, so they're as private as the
traces. Neither holds document text.
"""

from __future__ import annotations

import html
import json
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from kfaas_gaps.answers import Given, answer_of, given_for_answer, reached, same_question, short
from kfaas_gaps.detector import BATCH, DEEP_K, REWRITE_K, REWRITES, Chat, Diagnosis, diagnose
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

OUT = "kfaas-gap-report"  # the folder a report is saved in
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
# "The agent had it", told apart by whether its model was given what search found (kfaas_gaps.answers)
REACHED = {
    "no": (
        "The model never saw it",
        "Search found the text, but it isn't in what the model that wrote the answer was given. Check the "
        "code that passes search results to it. If a step summarises them first, check what it leaves out.",
    ),
    "partly": (
        "The model saw only part of it",
        "The model that wrote the answer was given some of this text, not all of it. Check whether the "
        "part with the answer was cut short, dropped or never returned.",
    ),
    "unknown": (
        "Can't tell whether the model saw it",
        "The trace doesn't hold what the model was given, or the text is too short to look for. Open the "
        "trace and check that first.",
    ),
    "yes": (
        "The model saw it and didn't use it",
        "The text was in what the model was given. Tell the prompt to answer only from the search results "
        "and to say when they don't hold the answer, or try another model.",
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
HOW_ASSISTANT = (
    "Your coding assistant read the text your agent retrieved for each question, and what a further search "
    "of {where} found, and named the passages that hold each answer. kfaas-gap worked out the cause from "
    "those. Another assistant or model can judge differently."
)
MODEL_CARE = "Read these yourself first: this is the cause named least reliably."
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
    answer: str = ""  # what the agent said
    given: Given | None = None  # what the model that wrote it was given

    def key(self) -> tuple[str, tuple[str, ...]]:
        """Two questions with one key get one diagnosis: the same words, and the same documents in
        any order."""
        return same_question(self.text), tuple(sorted(set(self.parts)))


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
        return sum(-(-len(parts) // BATCH) + after for _, parts in {q.key() for q in self.questions})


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
    by_assistant: bool = False  # the user's own coding assistant judged it, not a paid model

    def questions(self) -> int:
        """Different questions among the diagnosed: many answers can be to one."""
        return len({same_question(r["question"]) for r in self.rows})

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
    group_of = dict(groups)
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
                    f"folder, for example {json.dumps(lost[0][0], ensure_ascii=False)}",
                }
            )
            continue
        # several passages of one page are one page here
        found = list(dict.fromkeys(matched[d] for d in docs))
        answer, given = _said(group_of[t["id"]], source)
        parts = [i for p in found for i in p.part_ids()]
        questions.append(Question(t["id"], text, found, parts, answer, given))
    return Plan(questions, left_out, prefix, pages)


class _Steps(Importer):
    """Keeps a trace's retrieval steps as they are, with the documents' text."""

    def trace(self, trace_id: Any, question_input: Any, steps: list[Any]) -> dict | None:
        question = question_of(question_input, self.question_keys)
        return {"id": trace_id, "question": question, "steps": steps}


def _said(group: list[dict], source: str) -> tuple[str, Given]:
    """What the agent answered in this trace, and what the model that wrote it was given."""
    if source == "langfuse":
        output, steps = group[0].get("output"), group[0]["observations"]
    else:
        output, steps = next((r for r in group if not r.get("parent_run_id")), {}).get("outputs"), group
    answer = answer_of(output)
    return answer, given_for_answer(steps, answer)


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
    group_of = dict(groups)
    ready = [
        Question(
            trace_id,
            text,
            list(dict.fromkeys(page_at[path] for path, _ in places)),
            [ids[path][n] for path, n in places],
            *_said(group_of[trace_id], source),
        )
        for trace_id, text, places in questions
    ]
    return Plan(ready, left_out, "", pages, passages.searches, cut, unread)


def _documents(trace: dict) -> list[dict]:
    return trace["observations"][0]["output"]["documents"]


def _short(err: LLMError) -> str:
    """What failed, without the provider's own words, which come after the first colon."""
    return str(err).partition(": ")[0]


@contextmanager
def indexed(pages: list[Page]) -> Iterator[KeywordIndex]:
    """A keyword index of these pages, one document per part, deleted afterwards."""
    with tempfile.TemporaryDirectory(prefix="kfaas-gap-") as tmp:
        corpus, db = os.path.join(tmp, "corpus.jsonl"), os.path.join(tmp, "index.sqlite")
        with open(corpus, "w", encoding="utf-8") as fh:
            for page in pages:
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
            yield index
        finally:
            index.close()


def row_of(
    q: Question,
    same_as: str,
    cause: str,
    evidence: list[str],
    problems: list[str],
    text_at: dict[str, str],
    page_of: dict[str, Page],
) -> dict[str, Any]:
    """One diagnosed answer, as the report keeps it. `evidence` holds the parts with the answer, and
    `same_as` the trace whose diagnosis this is: its own, or an earlier one."""
    return {
        "id": q.id,
        "same_as": same_as,
        "question": q.text,
        "answer": short(q.answer),
        "cause": cause,
        "model_saw_it": reached([text_at[i] for i in evidence], q.given) if cause == "model" else None,
        "evidence": _pages([page_of[i] for i in evidence]),
        "retrieved": _pages(q.retrieved),
        "problems": problems,
    }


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
    text_at = {i: text for p in plan.pages for i, text in zip(p.part_ids(), p.parts, strict=True)}
    asked: dict[tuple[str, tuple[str, ...]], tuple[str, Diagnosis]] = {}
    with indexed(plan.pages) as index:
        for n, q in enumerate(plan.questions, 1):
            progress(f"{n} of {len(plan.questions)}")
            try:
                first, d = asked.get(q.key()) or (
                    q.id,
                    diagnose(
                        q.text,
                        [Hit(i, "docs", i, "", page_of[i].title, 0.0) for i in q.parts],
                        index.search,
                        index.text,
                        client,
                    ),
                )
                asked[q.key()] = first, d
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
            report.rows.append(row_of(q, first, d.cause, d.evidence, d.problems, text_at, page_of))
            save()
        else:
            report.stopped = None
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
        "judged_by": "assistant" if report.by_assistant else "model",
        "by_cause": report.counts(),
        "different_questions": report.questions(),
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
.group{margin:24px 0 12px}.said li+li{margin-top:8px}h3 .soft{font-weight:400;font-size:15px}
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
    if top == "model" and all(r["model_saw_it"] == "no" for r in report.rows if r["cause"] == top):
        said = "were likely text search found but the model never saw"
    if list(counts.values()).count(counts[top]) > 1:
        return f"{total} wrong answers, sorted by likely cause"
    return f"{counts[top]} of {total} wrong answers {said}"


def _articles(rows: list[dict[str, Any]]) -> str:
    """One entry per question: answers to the same words, with the same documents, share one."""
    alike: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        alike.setdefault(r["same_as"], []).append(r)
    out = []
    for same in alike.values():
        r = same[0]
        asked = f' <span class="soft">asked {len(same)} times</span>' if len(same) > 1 else ""
        out.append(f"<article><h3>{_e(r['question'])}{asked}</h3><dl>")
        said = list(dict.fromkeys(s["answer"] for s in same if s["answer"]))
        items = "".join(f"<li>{_e(a)}</li>" for a in said) or "<li>Not found in the trace</li>"
        out.append(f'<dt>The agent said</dt><dd><ul class="pages said">{items}</ul></dd>')
        if r["evidence"]:
            out.append(f"<dt>Likely answer in</dt><dd>{_page_list(r['evidence'])}</dd>")
        out.append(f"<dt>Search returned</dt><dd>{_page_list(r['retrieved'])}</dd>")
        problems = list(dict.fromkeys(p for s in same for p in s["problems"]))
        if problems:
            out.append(f"<dt>Check by hand</dt><dd>{_e('; '.join(problems))}</dd>")
        traces = "<br>".join(f"<code>{_e(s['id'])}</code>" for s in same)
        out.append(f"<dt>{'Traces' if len(same) > 1 else 'Trace'}</dt><dd>{traces}</dd></dl></article>")
    return "".join(out)


def render(report: Report) -> str:
    """The report as one page. Everything from the traces and docs is escaped, and the page's own
    policy blocks scripts and anything loaded from elsewhere."""
    counts = report.counts()
    out = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{_POLICY}">',
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Gap report</title>',
        f"<style>{_STYLE}</style></head><body><main><h1>{_e(_headline(report))}</h1>",
        f'<p class="soft">{count(len(report.rows), "wrong answer")} to '
        f"{count(report.questions(), 'different question')}, diagnosed against "
        f"{count(report.pages, 'document' if report.searches else 'page')} "
        f"{'from your traces' if report.searches else 'of docs'}.</p>",
    ]
    if report.sample:
        out.append(
            '<div class="note"><p><strong>This is a sample.</strong> The docs and questions are made up'
            + ("" if report.by_assistant else ", and the model's replies are scripted")
            + ", so it shows the report and not how accurate it is.</p></div>"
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
        if not rows:
            out.append('<p class="soft">None of these questions.</p>')
        elif cause != "model":
            out.append(f"<p>{what}</p><p><strong>What to do:</strong> {fix}</p>{_articles(rows)}")
        else:
            out.append(f"<p>{what} {MODEL_CARE}</p>")
            for saw, (name, todo) in REACHED.items():
                some = [r for r in rows if r["model_saw_it"] == saw]
                if some:
                    out.append(f'<p class="group"><strong>{name} ({len(some)}).</strong> {todo}</p>')
                    out.append(_articles(some))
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
    how = HOW_TRACES if report.searches else HOW_FOLDER
    if report.by_assistant:
        where = "what your agent has found before" if report.searches else "your docs"
        how = HOW_ASSISTANT.format(where=where)
    out.append(
        f"<section><h2>How to read this</h2><p>{how}</p>"
        "<p>This file holds your users' questions and your agent's answers. Share it as carefully as "
        "your traces.</p>"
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
