"""Scorer side: where gold documents are lost under keyword search, and whether titles and paths help.

    python -m bench.scorer.fields ANSWER_KEY_DIR KEYWORD_SQLITE SIDE_SQLITE OUT_JSON [--split tuning]

Free (no model calls). Each variant changes one thing against the baseline, the benchmark agent's
search (`KeywordIndex.search`: BM25 over title and text, title weighted 2.0):

- `title_weight_5` and `title_weight_10`: the same search with the title weighted more.
- `title_and_path`: a search over each file's title and path words only (a side index).
  Most files are Slack threads whose title is only the channel name; the path holds the topic.
- `baseline_fused_with_title_and_path`: the baseline and the title-and-path search merged by
  reciprocal rank fusion (RRF_K).

For each variant, `recall` counts questions with every and with at least one gold document in the
top 10, 50 and 100 documents, overall and per question type. `gold_loss` follows each gold
document of the baseline at the agent's depth (10): not in the index, not in the top 200, ranked
11 to 200, or shown; and of those shown, how many were cut at the agent's MAX_DOC_WORDS before a
gold answer fact that the full file states. "Shown but the answer was still wrong" is the model
cause, counted by bench.scorer.causes from a run's evaluation.

SIDE_SQLITE is built from the keyword index on the first run (about a minute) and reused after.
Counts only: no IDs, question or document text.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from collections.abc import Callable

from bench.scorer.evidence import fact_terms, found_in
from bench.scorer.reach import keyword_ranks, load_questions
from bench.scorer.stats import wilson
from bench.system.baseline_agent import MAX_DOC_WORDS, TOP_K
from kfaas_gaps.keyword_index import KeywordIndex, nfkc, to_match

DEPTH = 200
CUTOFFS = (10, 50, 100)
RRF_K = 60
_SEP = re.compile(r"[/_\-.]+")


def path_words(path: str) -> str:
    """A file path as words: separators become spaces and the extension is dropped."""
    stem = path[: -len(".json")] if path.endswith(".json") else path
    return _SEP.sub(" ", stem).strip()


def build_side(index_path: str, side_path: str, batch: int = 20000) -> int:
    """A contentless FTS5 index of each file's title and path words, sharing the keyword index's
    rowids. Built to a temporary file and moved into place only when complete."""
    tmp = f"{side_path}.{os.getpid()}.building"
    src = sqlite3.connect(f"file:{os.path.abspath(index_path)}?mode=ro", uri=True)
    con = sqlite3.connect(tmp)
    try:
        con.execute(
            "CREATE VIRTUAL TABLE side USING fts5(title, path, content='', tokenize='porter unicode61')"
        )
        n = 0
        rows = src.execute("SELECT rowid, title, path FROM doc_store ORDER BY rowid")
        while chunk := rows.fetchmany(batch):
            con.executemany(
                "INSERT INTO side(rowid, title, path) VALUES (?,?,?)",
                [(r, nfkc(t), nfkc(path_words(p))) for r, t, p in chunk],
            )
            n += len(chunk)
        con.commit()
        con.execute("INSERT INTO side(side) VALUES ('optimize')")
        con.commit()
    except BaseException:
        con.close()
        os.unlink(tmp)
        raise
    finally:
        src.close()
    con.close()
    os.replace(tmp, side_path)
    return n


class Searches:
    """The variants' searches, each returning document IDs in hit order (files; an ID can repeat)."""

    def __init__(self, index_path: str, side_path: str):
        self.index = KeywordIndex(index_path)
        self._con = sqlite3.connect(f"file:{os.path.abspath(index_path)}?mode=ro", uri=True)
        self._con.execute("ATTACH DATABASE ? AS s", (f"file:{os.path.abspath(side_path)}?mode=ro",))

    def side_count(self) -> int:
        """Files in the side index (its highest rowid: rowids run 1 to N, as in the keyword index)."""
        row = self._con.execute("SELECT COUNT(*), MAX(rowid) FROM s.side").fetchone()
        return row[0] if row[0] == (row[1] or 0) else -1

    def baseline(self, question: str, k: int) -> list[str]:
        return [h.doc_id for h in self.index.search(question, k)]

    def weighted(self, question: str, k: int, title_weight: float) -> list[str]:
        match = to_match(question)
        if not match:
            return []
        rows = self._con.execute(
            f"SELECT d.doc_id FROM (SELECT rowid, bm25(docs, {float(title_weight)!r}, 1.0) AS sc FROM docs "
            "WHERE docs MATCH ? ORDER BY sc, rowid LIMIT ?) AS top "
            "JOIN doc_store AS d ON d.rowid = top.rowid ORDER BY top.sc, top.rowid",
            (match, k),
        )
        return [r[0] for r in rows]

    def title_and_path(self, question: str, k: int) -> list[str]:
        match = to_match(question)
        if not match:
            return []
        rows = self._con.execute(
            "SELECT d.doc_id FROM (SELECT rowid, bm25(side) AS sc FROM s.side "
            "WHERE side MATCH ? ORDER BY sc, rowid LIMIT ?) AS top "
            "JOIN doc_store AS d ON d.rowid = top.rowid ORDER BY top.sc, top.rowid",
            (match, k),
        )
        return [r[0] for r in rows]


def rrf(*hit_lists: list[str], k: int = RRF_K) -> list[str]:
    """Documents ordered by reciprocal rank fusion of each list's first-hit positions. Ties go to
    the earlier position in the first list, then the document ID, so the order is fixed."""
    ranks = [keyword_ranks([_Doc(d) for d in hits]) for hits in hit_lists]
    docs = set().union(*ranks)
    first = ranks[0] if ranks else {}

    def key(doc: str) -> tuple:
        score = sum(1.0 / (k + r[doc]) for r in ranks if doc in r)
        return (-score, first.get(doc, len(first) + DEPTH), doc)

    return sorted(docs, key=key)


class _Doc:
    __slots__ = ("doc_id",)

    def __init__(self, doc_id: str):
        self.doc_id = doc_id


def recall(questions: list[dict], ordered: list[list[str]]) -> dict:
    """Questions with every and with at least one gold document in the top N distinct documents."""

    def counts(rows: list[tuple[set[str], list[str]]]) -> dict:
        out = {}
        for n in CUTOFFS:
            tops = [(g, set(o[:n])) for g, o in rows]
            out[str(n)] = {"every": sum(g <= t for g, t in tops), "any": sum(bool(g & t) for g, t in tops)}
        return out

    rows = [(set(q["expected_doc_ids"]), o) for q, o in zip(questions, ordered, strict=True)]
    by_type: dict[str, list] = {}
    for q, row in zip(questions, rows, strict=True):
        by_type.setdefault(q.get("question_type") or "unknown", []).append(row)
    return {
        "all": counts(rows),
        "by_type": {t: {"questions": len(r)} | counts(r) for t, r in sorted(by_type.items())},
    }


def against_baseline(questions: list[dict], base: list[list[str]], other: list[list[str]]) -> dict:
    """Per question, against the baseline: questions that gain or lose every gold document in the
    top N, and the variant's share with its 95% interval."""
    out = {}
    for n in CUTOFFS:
        was = [set(q["expected_doc_ids"]) <= set(b[:n]) for q, b in zip(questions, base, strict=True)]
        now = [set(q["expected_doc_ids"]) <= set(o[:n]) for q, o in zip(questions, other, strict=True)]
        lo, hi = wilson(sum(now), len(now)) if now else (0.0, 0.0)
        out[str(n)] = {
            "every": sum(now),
            "interval_95": [round(lo, 3), round(hi, 3)],
            "gained": sum(b < a for a, b in zip(now, was, strict=True)),
            "lost": sum(a < b for a, b in zip(now, was, strict=True)),
        }
    return out


EXTRA = (2, 3, 5)


def plus_extra(questions: list[dict], base: list[list[str]], extra: list[list[str]]) -> dict:
    """The agent's top TOP_K plus the other search's top N documents not already in it: questions
    with every gold document, those it gains over the top TOP_K alone (it can't lose any), and the
    mean documents shown. More documents means a longer prompt, so this is a separate factor."""
    golds = [set(q["expected_doc_ids"]) for q in questions]
    alone = [g <= set(b[:TOP_K]) for g, b in zip(golds, base, strict=True)]
    out = {}
    for n in EXTRA:
        shown = [
            set(b[:TOP_K]) | set([d for d in e if d not in set(b[:TOP_K])][:n])
            for b, e in zip(base, extra, strict=True)
        ]
        now = [g <= s for g, s in zip(golds, shown, strict=True)]
        lo, hi = wilson(sum(now), len(now)) if now else (0.0, 0.0)
        out[f"top_{TOP_K}_plus_{n}"] = {
            "every": sum(now),
            "interval_95": [round(lo, 3), round(hi, 3)],
            "gained": sum(a and not b for a, b in zip(now, alone, strict=True)),
            "mean_documents": round(sum(map(len, shown)) / len(shown), 1) if shown else 0.0,
        }
    return out


def distinct(hits: list[str]) -> list[str]:
    return list(dict.fromkeys(hits))


def gold_loss(
    questions: list[dict],
    baseline_hits: list[list[str]],
    in_index: Callable[[str], bool],
    files_of: Callable[[str], list[str]],
) -> dict:
    """Each gold document's fate under the baseline at the agent's depth, by question type."""
    stages = ("not_in_index", "not_in_top_200", "ranked_11_to_200", "shown")
    total = dict.fromkeys(stages, 0) | {"shown_but_cut_before_a_fact": 0}
    by_type: dict[str, dict[str, int]] = {}
    for q, hits in zip(questions, baseline_hits, strict=True):
        row = by_type.setdefault(q.get("question_type") or "unknown", dict.fromkeys(stages, 0))
        ranks = keyword_ranks([_Doc(d) for d in hits])
        terms = [fact_terms(f) for f in q.get("answer_facts") or []]
        for doc in q["expected_doc_ids"]:
            if not in_index(doc):
                stage = "not_in_index"
            elif doc not in ranks:
                stage = "not_in_top_200"
            elif ranks[doc] > TOP_K:
                stage = "ranked_11_to_200"
            else:
                stage = "shown"
                total["shown_but_cut_before_a_fact"] += _cut_before_a_fact(files_of(doc), terms)
            total[stage] += 1
            row[stage] += 1
    return total | {"by_type": dict(sorted(by_type.items()))}


def _cut_before_a_fact(files: list[str], terms: list[set[str]]) -> bool:
    """Whether some fact is found in a file in full but not in the file's first MAX_DOC_WORDS words."""
    for text in files:
        words = text.split()
        if len(words) <= MAX_DOC_WORDS:
            continue
        head = " ".join(words[:MAX_DOC_WORDS])
        if any(t and found_in(t, text) and not found_in(t, head) for t in terms):
            return True
    return False


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Gold-document loss and title/path variants (free).")
    parser.add_argument("answer_key_dir")
    parser.add_argument("index")
    parser.add_argument("side")
    parser.add_argument("out")
    parser.add_argument("--split", default="tuning", choices=["tuning"])
    args = parser.parse_args(argv)
    questions, without_gold = load_questions(args.answer_key_dir, args.split)
    built = None
    if not os.path.exists(args.side):
        built = build_side(args.index, args.side)
    s = Searches(args.index, args.side)
    files = s.index.count()
    side_files = s.side_count()
    if side_files != files:
        raise SystemExit(
            f"the side index has {side_files} files and the keyword index {files}: "
            f"it was built from another index; remove {args.side} to rebuild it"
        )
    texts = [q["question"] for q in questions]
    base = [s.baseline(t, DEPTH) for t in texts]
    side = [s.title_and_path(t, DEPTH) for t in texts]
    variants = {
        "baseline": [distinct(h) for h in base],
        "title_weight_5": [distinct(s.weighted(t, DEPTH, 5.0)) for t in texts],
        "title_weight_10": [distinct(s.weighted(t, DEPTH, 10.0)) for t in texts],
        "title_and_path": [distinct(h) for h in side],
        "baseline_fused_with_title_and_path": [rrf(b, p) for b, p in zip(base, side, strict=True)],
    }

    def files_of(doc_id: str) -> list[str]:
        return [s.index.text(doc_id, p) for p in s.index.paths(doc_id)]

    result = {
        "split": args.split,
        "questions_with_gold": len(questions),
        "questions_without_gold": without_gold,
        "files_in_index": files,
        "files_in_side_index": built if built is not None else "reused",
        "agent_depth": TOP_K,
        "agent_max_doc_words": MAX_DOC_WORDS,
        "gold_loss_baseline": gold_loss(questions, base, lambda d: bool(s.index.paths(d)), files_of),
        "recall": {name: recall(questions, ordered) for name, ordered in variants.items()},
        "agent_context_plus_title_and_path": plus_extra(
            questions, variants["baseline"], variants["title_and_path"]
        ),
        "against_baseline": {
            name: against_baseline(questions, variants["baseline"], ordered)
            for name, ordered in variants.items()
        },
    }
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
