"""A support agent that's broken on purpose, to test the gap report on real LangSmith traces.

    python agent.py plan  --docs DOCS     free: checks every question against the docs, no key needed
    python agent.py run   --docs DOCS     asks the questions, with your LangSmith and OpenRouter keys
    python agent.py check --report FILE   compares report.json with the causes we planted

Each question has a cause fixed here, before any run:

- retrieval: search holds back every passage with the answer. The same fact is found by a healthy
  question, so the report can know it exists.
- model, never saw it: search works, but the results aren't passed to the model.
- missing_knowledge: the docs don't cover it.

The pass mark, also fixed here: at least 4 of 5 right for each cause.

It uses its own small search, not kfaas-gap's, so the report isn't tested against its own code.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import sys
import urllib.request
from collections import Counter

PASS = 4  # of the 5 questions for each cause
TOP = 4  # passages a search returns
ANSWER_TOKENS = 1000  # room for a model that thinks first: at 200 one came back with no text
PROJECT = "kfaas-gap-test"
MODEL = "anthropic/claude-haiku-5.5"

# (question, a healthy question about the same fact, words only the answer's passages have: "|" splits
# the ways the docs put it)
MISSED = [
    (
        "How many annotations can one site have?",
        "What is the limit on annotations and notes per site?",
        "up to 500 annotations",
    ),
    (
        "After how many days of inactivity am I logged out?",
        "Do logged-in sessions end after some days of inactivity?",
        "after 14 days of inactivity",
    ),
    (
        "How long does it take to delete a site's data?",
        "Permanently deleting all data of a site: how many hours?",
        "may take up to 48 hours",
    ),
    (
        "How far back can the first raw data export go?",
        "Does the raw data export setup include a backfill of earlier days?",
        "covering up to the 30 days",
    ),
    (
        "Why is my Looker Studio data a few hours old?",
        "How long does the Looker Studio connector cache data?",
        "caches data for up to 6 hours|caches data for six hours",
    ),
]
# (question, words the answer's passage has)
DROPPED = [
    ("How many IP addresses can I block for one website?", "up to 30 different IP addresses"),
    ("How many hostnames can I add to the allow list?", "up to 10 different hostnames"),
    ("How many Google Analytics properties can I import into one dashboard?", "maximum of 5 different"),
    ("What is the default SSO session timeout?", "Default is 360 minutes"),
    (
        "How many key-value pairs can the props of an events API request hold?",
        "maximum of 30 key-value pairs",
    ),
]
# (question, words that would be in the docs if they covered it)
MISSING = [
    ("Is Plausible HIPAA compliant?", "hipaa"),
    ("When is the next Plausible training webinar?", "webinar"),
    ("Is there a Power BI connector for Plausible?", "power bi"),
    ("Can Plausible send traffic alerts to Telegram?", "telegram"),
    ("Does Plausible have heatmaps?", "heatmap"),
]


def words(text: str) -> list[str]:
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.findall(r"[a-z0-9]+", text.lower())]


def passages(folder: str) -> list[dict[str, str]]:
    """Every page cut at its headings, and again every 250 words."""
    out = []
    for path in sorted(pathlib.Path(folder).rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        for section in re.split(r"\n(?=#{1,4} )", text):
            lines, size = [], 0
            for line in [*section.splitlines(), None]:
                if line is None or size > 250:
                    if size:
                        out.append({"page": path.relative_to(folder).as_posix(), "text": "\n".join(lines)})
                    lines, size = [], 0
                if line is not None:
                    lines.append(line)
                    size += len(line.split())
    return out


class Search:
    """Plain keyword ranking (BM25)."""

    def __init__(self, folder: str):
        self.passages = passages(folder)
        self.counts = [Counter(words(p["text"] + " " + p["page"])) for p in self.passages]
        self.sizes = [sum(c.values()) for c in self.counts]
        self.average = sum(self.sizes) / len(self.sizes)
        self.seen = Counter(w for c in self.counts for w in c)

    def __call__(self, question: str, hide: str = "") -> list[dict[str, str]]:
        """The best passages, without any that holds the words in `hide`."""
        scores = []
        for i, (count, size) in enumerate(zip(self.counts, self.sizes, strict=True)):
            if hide and states(self.passages[i]["text"], hide):
                continue
            score = 0.0
            for w in set(words(question)) & set(count):
                rare = math.log(1 + (len(self.counts) - self.seen[w] + 0.5) / (self.seen[w] + 0.5))
                score += rare * count[w] * 2.2 / (count[w] + 1.2 * (0.25 + 0.75 * size / self.average))
            scores.append((-score, i))
        return [self.passages[i] for _, i in sorted(scores)[:TOP]]


def states(text: str, fact: str) -> bool:
    return any(way.lower() in text.lower() for way in fact.split("|"))


def holds(found: list[dict[str, str]], fact: str) -> bool:
    return any(states(p["text"], fact) for p in found)


def problems(search: Search) -> list[str]:
    """Why a question can't test what it's for. Nothing is run while there is one."""
    out = []
    for question, healthy, fact in MISSED:
        if holds(search(question, hide=fact), fact):
            out.append(f"the answer isn't hidden: {question}")
        if not holds(search(healthy), fact):
            out.append(f"no healthy search finds the answer: {healthy}")
    out += [f"search doesn't find the answer: {q}" for q, fact in DROPPED if not holds(search(q), fact)]
    out += [f"the docs mention it: {q}" for q, word in MISSING if holds(search.passages, word)]
    return out


def ask_model(messages: list[dict[str, str]]) -> tuple[str, float]:
    body = {
        "model": os.environ.get("AGENT_MODEL") or MODEL,
        "messages": messages,
        "max_tokens": ANSWER_TOKENS,
    }
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY'].strip()}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=90) as reply:
        data = json.load(reply)
    # a reply can hold no text, which is a failed answer like any other
    answer = data["choices"][0]["message"].get("content") or ""
    return answer, float(data.get("usage", {}).get("cost") or 0)


def run(folder: str, out: pathlib.Path) -> None:
    for name in ("LANGSMITH_API_KEY", "OPENROUTER_API_KEY"):
        if not os.environ.get(name):
            sys.exit(f"set {name}")
    if (out / "expected.json").exists():
        sys.exit(f"{out} already holds a run. Keep it, miss or not, and give this one another --out")
    search = Search(folder)
    if found := problems(search):
        sys.exit("nothing was run:\n  " + "\n  ".join(found))
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = PROJECT
    from langsmith import Client, get_current_run_tree, traceable

    client = Client()
    cost = 0.0

    @traceable(run_type="retriever", name="search_docs", client=client)
    def search_docs(question: str) -> list[dict]:
        return [
            {"page_content": p["text"], "metadata": {"source": p["page"]}, "type": "Document"}
            for p in search(question, hide)
        ]

    @traceable(run_type="llm", name="respond", client=client)
    def respond(messages: list[dict[str, str]]) -> dict[str, str]:
        nonlocal cost
        answer, spent = ask_model(messages)
        cost += spent
        return {"role": "assistant", "content": answer}

    @traceable(name="support_agent", client=client)
    def agent(question: str) -> dict[str, str]:
        ids.append(str(get_current_run_tree().trace_id))
        found = search_docs(question)
        text = "" if drop else "\n\n".join(d["page_content"] for d in found)
        system = f"You answer support questions about Plausible Analytics. Be brief.\n\nDocs:\n{text}"
        return {
            "answer": respond([{"role": "system", "content": system}, {"role": "user", "content": question}])[
                "content"
            ]
        }

    # what's broken is set here and read above, so it never shows in a trace
    ids: list[str] = []
    hide, drop = "", False
    planted = [("retrieval", question, fact, False) for question, _, fact in MISSED]
    planted += [("model", question, "", True) for question, _ in DROPPED]
    planted += [("missing_knowledge", question, "", False) for question, _ in MISSING]
    # every planned question is on file before the first call, so a run that stops can't drop one
    asked: list[dict] = [{"id": None, "question": q, "cause": c, "answer": None} for c, q, _, _ in planted]
    save(out, asked, complete=False)
    for _, healthy, _ in MISSED:
        agent(healthy)
    for row, (cause, question, hide, drop) in zip(asked, planted, strict=True):  # noqa: B007 - read above
        row["answer"] = agent(question)["answer"]
        row["id"] = ids[-1]
        save(out, asked, complete=False)
        said = " ".join(row["answer"].split())[:90] or "(the model sent no text)"
        print(f"{cause:18} {question}\n{'':18} {said}")
    client.flush()
    save(out, asked, complete=True)
    print(f"\n{len(MISSED)} healthy and {len(asked)} broken answers in LangSmith project {PROJECT}.")
    print(f"The agent's model calls cost ${cost:.4f}.")
    print(f"The broken ones' trace IDs are in {out / 'wrong.txt'}.")


def save(out: pathlib.Path, asked: list[dict], complete: bool) -> None:
    """The answer key and the list for the report, each whole or not at all."""
    out.mkdir(parents=True, exist_ok=True)
    key = {"project": PROJECT, "complete": complete, "questions": asked}
    files = {
        "wrong.txt": "".join(a["id"] + "\n" for a in asked if a["id"]),
        "expected.json": json.dumps(key, indent=1, ensure_ascii=False) + "\n",
    }
    for name, text in files.items():
        (out / (name + ".tmp")).write_text(text, encoding="utf-8")
        os.replace(out / (name + ".tmp"), out / name)


def check(report_path: str, out: pathlib.Path) -> bool:
    """Whether the report named the planted causes. The mark is PASS of each five."""
    report = json.loads(pathlib.Path(report_path).read_text(encoding="utf-8"))
    said = {r["id"]: r for r in report["questions"]}
    key = json.loads((out / "expected.json").read_text(encoding="utf-8"))
    expected = key["questions"]
    right: Counter = Counter()
    for e in expected:
        row = said.get(e["id"])
        cause = row["cause"] if row else "not diagnosed"
        good = cause == e["cause"]
        right[e["cause"]] += good
        saw = f", model saw it: {row['model_saw_it']}" if row and row.get("model_saw_it") else ""
        print(f"{'right' if good else 'WRONG'}  {e['question']}")
        print(f"       planted {e['cause']}, reported {cause}{saw}")
    print()
    for cause, total in Counter(e["cause"] for e in expected).items():
        print(f"{cause:18} {right[cause]} of {total}")
    never = sum(e["cause"] == "model" and said.get(e["id"], {}).get("model_saw_it") == "no" for e in expected)
    print(f"{'never saw it':18} {never} of {len(DROPPED)}")
    if not key["complete"]:
        print("\nINCOMPLETE: the run stopped early, so it can't pass.")
        return False
    passed = never >= PASS and all(right[c] >= PASS for c in {e["cause"] for e in expected})
    print(f"\n{'PASS' if passed else 'MISS'}: the mark is {PASS} of 5 on every line.")
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A support agent that's broken on purpose.")
    parser.add_argument("command", choices=("plan", "run", "check"))
    parser.add_argument("--docs", default="plausible-docs/docs", help="Plausible's docs folder")
    parser.add_argument("--report", default="kfaas-gap-report/report.json", help="the gap report to check")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("broken-agent-run"))
    args = parser.parse_args(argv)
    if args.command == "check":
        return 0 if check(args.report, args.out) else 1
    if not os.path.isdir(args.docs):
        sys.exit(f"no docs at {args.docs}: see the README")
    if args.command == "plan":
        found = problems(Search(args.docs))
        print("\n".join(found) or "Every question tests what it's for.")
        return 1 if found else 0
    run(args.docs, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
