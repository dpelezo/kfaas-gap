"""Scorer side: where gold documents are lost under keyword search, and whether titles and paths help.

    python -m bench.scorer.fields ANSWER_KEY_DIR KEYWORD_SQLITE SIDE_SQLITE OUT_JSON [--split tuning]

Free (no model calls). Each variant changes one thing against the baseline, the benchmark agent's
search (`KeywordIndex.search`: BM25 over title and text, title weighted 2.0):

- `title_weight_5` and `title_weight_10`: the same search with the title weighted more.
- `title_only`: a search over titles alone, in its own table of the side index (the control for
  the next one, so paths affect neither its matches nor its ranking).
- `title_and_path`: the side index's search over each file's title and path words. Most files
  are Slack threads whose title is only the channel name; the path holds the topic.
- `baseline_fused_with_title_and_path`: the baseline and the title-and-path search merged by
  reciprocal rank fusion (RRF_K).

"Top N" is the first N file hits, as the agent receives them (an ID with two files in the top 10
is one document shown), for every variant: fusion ranks files too. `recall`
counts questions with every and with at least one gold document in the top 10, 50 and 100,
overall and per question type, with 95% intervals; `against_baseline` adds per-question gains and
losses. `agent_context_plus_title_and_path` adds the side search's first N new documents (one
file each) to the
agent's top 10, against a control of the same number of files from the baseline's own next hits;
`agent_context_plus_title_only` does the same with the title-only search.

`gold_loss_baseline` follows each gold document at the agent's depth (10): not in the index, not
in the top 200, ranked 11 to 200, or shown; and, of those shown, whether the lexical fact check of
bench.scorer.evidence finds a gold answer fact in a shown file in full but not in its first
MAX_DOC_WORDS words (a lower bound: paraphrased facts aren't found). "Shown but the answer was
still wrong" is the model cause, counted by bench.scorer.causes from a run's evaluation.

SIDE_SQLITE is built from the keyword index on the first run and reused after, only if its
fingerprint of the keyword index's rowids, IDs, titles and paths still matches. The keyword index
must hold the full corpus (511,962 files). Counts only: no
IDs, question or document text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sqlite3
from collections.abc import Callable

from bench.scorer.evidence import MIN_TERMS, fact_terms, found_in
from bench.scorer.reach import keyword_ranks, load_questions
from bench.scorer.score_t6 import EXPECTED_DOCUMENTS
from bench.scorer.stats import wilson
from bench.system.baseline_agent import MAX_DOC_WORDS, TOP_K
from kfaas_gaps.keyword_index import KeywordIndex, nfkc, to_match

DEPTH = 200
CUTOFFS = (10, 50, 100)
EXTRA = (2, 3, 5)
RRF_K = 60
SIDE_VERSION = "title-path-v2"
_SEP = re.compile(r"[/_\-.]+")

File = tuple[str, str]  # (document ID, path): a search hit is a file, and an ID can have several


def path_words(path: str) -> str:
    """A file path as words: separators become spaces and the extension is dropped."""
    stem = path[: -len(".json")] if path.endswith(".json") else path
    return _SEP.sub(" ", stem).strip()


def _uri(path: str, mode: str = "ro") -> str:
    """A SQLite file URI; as_uri() percent-encodes the path, so "?" or "#" in a name stay literal."""
    return f"{pathlib.Path(path).resolve().as_uri()}?mode={mode}"


def source_fingerprint(con: sqlite3.Connection) -> str:
    """A hash of every file's rowid, document ID, title and path in the keyword index, in rowid
    order: the side index joins on rowid, so it is valid only for exactly this content."""
    digest = hashlib.sha256(SIDE_VERSION.encode())
    for row in con.execute("SELECT rowid, doc_id, title, path FROM doc_store ORDER BY rowid"):
        digest.update(json.dumps(row, ensure_ascii=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def build_side(index_path: str, side_path: str, batch: int = 20000) -> int:
    """A contentless FTS5 index of each file's title and path words, sharing the keyword index's
    rowids, with the source's fingerprint. Built to a temporary file and moved into place only
    when complete."""
    tmp = f"{side_path}.{os.getpid()}.building"
    src = sqlite3.connect(_uri(index_path), uri=True)
    con = sqlite3.connect(tmp)
    try:
        con.execute(
            "CREATE VIRTUAL TABLE side USING fts5(title, path, content='', tokenize='porter unicode61')"
        )
        con.execute(
            "CREATE VIRTUAL TABLE side_title USING fts5(title, content='', tokenize='porter unicode61')"
        )
        con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        n = 0
        rows = src.execute("SELECT rowid, title, path FROM doc_store ORDER BY rowid")
        while chunk := rows.fetchmany(batch):
            con.executemany(
                "INSERT INTO side(rowid, title, path) VALUES (?,?,?)",
                [(r, nfkc(t), nfkc(path_words(p))) for r, t, p in chunk],
            )
            con.executemany(
                "INSERT INTO side_title(rowid, title) VALUES (?,?)", [(r, nfkc(t)) for r, t, _ in chunk]
            )
            n += len(chunk)
        con.execute("INSERT INTO meta VALUES ('source_fingerprint', ?)", (source_fingerprint(src),))
        con.commit()
        con.execute("INSERT INTO side(side) VALUES ('optimize')")
        con.execute("INSERT INTO side_title(side_title) VALUES ('optimize')")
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
    """The variants' searches. Each returns files in hit order, as the agent receives them."""

    def __init__(self, index_path: str, side_path: str):
        self.index = KeywordIndex(index_path)
        self._con = sqlite3.connect(_uri(index_path), uri=True)
        self._con.execute("ATTACH DATABASE ? AS s", (_uri(side_path),))

    def check_side(self) -> None:
        """Refuse a side index built from different content (or with no fingerprint)."""
        try:
            row = self._con.execute("SELECT value FROM s.meta WHERE key = 'source_fingerprint'").fetchone()
        except sqlite3.OperationalError:
            row = None
        if row is None or row[0] != source_fingerprint(self._con):
            raise SystemExit(
                "the side index wasn't built from this keyword index (its fingerprint differs or is "
                "missing); remove it to rebuild"
            )

    def baseline(self, question: str, k: int) -> list[File]:
        return [(h.doc_id, h.path) for h in self.index.search(question, k)]

    def _run(self, sql: str, match: str, k: int) -> list[File]:
        rows = self._con.execute(
            f"SELECT d.doc_id, d.path FROM ({sql} ORDER BY sc, rowid LIMIT ?) AS top "
            "JOIN doc_store AS d ON d.rowid = top.rowid ORDER BY top.sc, top.rowid",
            (match, k),
        )
        return [(r[0], r[1]) for r in rows]

    def weighted(self, question: str, k: int, title_weight: float) -> list[File]:
        match = to_match(question)
        if not match:
            return []
        weight = float(title_weight)
        return self._run(
            f"SELECT rowid, bm25(docs, {weight!r}, 1.0) AS sc FROM docs WHERE docs MATCH ?", match, k
        )

    def title_and_path(self, question: str, k: int) -> list[File]:
        match = to_match(question)
        if not match:
            return []
        return self._run("SELECT rowid, bm25(side) AS sc FROM s.side WHERE side MATCH ?", match, k)

    def title_only(self, question: str, k: int) -> list[File]:
        """The control for title_and_path: titles alone, in their own table, so neither matching nor
        BM25's length normalisation sees the paths."""
        match = to_match(question)
        if not match:
            return []
        return self._run(
            "SELECT rowid, bm25(side_title) AS sc FROM s.side_title WHERE side_title MATCH ?", match, k
        )


def docs(hits: list[File]) -> list[str]:
    """Each file hit's document ID, in hit order (an ID repeats when several of its files hit)."""
    return [d for d, _ in hits]


def rrf(*hit_lists: list[File], k: int = RRF_K) -> list[File]:
    """Files ordered by reciprocal rank fusion of their positions in each list, so the fused list
    uses file slots like the baseline. Ties go to the earlier position in the first list, then
    the file, so the order is fixed."""
    ranks = [{f: i for i, f in reversed(list(enumerate(hits, 1)))} for hits in hit_lists]
    found = set().union(*ranks)
    first = ranks[0] if ranks else {}

    def key(f: File) -> tuple:
        score = sum(1.0 / (k + r[f]) for r in ranks if f in r)
        return (-score, first.get(f, len(first) + DEPTH), f)

    return sorted(found, key=key)


class _Doc:
    __slots__ = ("doc_id",)

    def __init__(self, doc_id: str):
        self.doc_id = doc_id


def _share(k: int, n: int) -> dict:
    lo, hi = wilson(k, n) if n else (0.0, 0.0)
    return {"every": k, "interval_95": [round(lo, 3), round(hi, 3)]}


def recall(questions: list[dict], ordered: list[list[str]]) -> dict:
    """Questions with every and with at least one gold document in the first N hits, overall
    and per question type, each share with its 95% interval."""

    def counts(rows: list[tuple[set[str], list[str]]]) -> dict:
        out = {}
        for n in CUTOFFS:
            tops = [(g, set(o[:n])) for g, o in rows]
            every = sum(g <= t for g, t in tops)
            out[str(n)] = _share(every, len(rows)) | {"any": sum(bool(g & t) for g, t in tops)}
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
    first N hits, and the variant's share with its 95% interval."""
    out = {}
    for n in CUTOFFS:
        was = [set(q["expected_doc_ids"]) <= set(b[:n]) for q, b in zip(questions, base, strict=True)]
        now = [set(q["expected_doc_ids"]) <= set(o[:n]) for q, o in zip(questions, other, strict=True)]
        out[str(n)] = _share(sum(now), len(now)) | {
            "gained": sum(b < a for a, b in zip(now, was, strict=True)),
            "lost": sum(a < b for a, b in zip(now, was, strict=True)),
        }
    return out


def plus_extra(questions: list[dict], base: list[list[str]], extra: list[list[str]]) -> dict:
    """The agent's first TOP_K file hits plus the other search's first file of each of up to N
    documents not already shown, against a control of the same number of files from the baseline
    alone (its next hits). Both can only gain over the first TOP_K. `mean_files` counts file slots;
    `control_short` counts questions where the baseline ran out of hits before matching them."""
    golds = [set(q["expected_doc_ids"]) for q in questions]
    alone = [g <= set(b[:TOP_K]) for g, b in zip(golds, base, strict=True)]
    out = {}
    for n in EXTRA:
        shown, control, slots, short = [], [], [], 0
        for b, e in zip(base, extra, strict=True):
            head = b[:TOP_K]
            added = [d for d in dict.fromkeys(e) if d not in set(head)][:n]
            shown.append(set(head) | set(added))
            control.append(set(b[: len(head) + len(added)]))
            slots.append(len(head) + len(added))
            short += len(b) < len(head) + len(added)
        now = [g <= s for g, s in zip(golds, shown, strict=True)]
        same = [g <= s for g, s in zip(golds, control, strict=True)]
        out[f"top_{TOP_K}_plus_{n}"] = _share(sum(now), len(now)) | {
            "gained": sum(a and not b for a, b in zip(now, alone, strict=True)),
            "mean_files": round(sum(slots) / len(slots), 1) if slots else 0.0,
            "control_same_files_from_baseline": _share(sum(same), len(same))
            | {"gained": sum(a and not b for a, b in zip(same, alone, strict=True)), "control_short": short},
        }
    return out


def gold_loss(
    questions: list[dict],
    baseline_hits: list[list[File]],
    in_index: Callable[[str], bool],
    text_of: Callable[[str, str], str],
) -> dict:
    """Each gold document's fate under the baseline at the agent's depth, overall and by type."""
    stages = ("not_in_index", "not_in_top_200", "ranked_11_to_200", "shown", "shown_but_cut_before_a_fact")
    total = dict.fromkeys(stages, 0)
    by_type: dict[str, dict[str, int]] = {}
    for q, hits in zip(questions, baseline_hits, strict=True):
        row = by_type.setdefault(q.get("question_type") or "unknown", dict.fromkeys(stages, 0))
        ranks = keyword_ranks([_Doc(d) for d in docs(hits)])
        terms = [t for t in (fact_terms(f) for f in q.get("answer_facts") or []) if len(t) >= MIN_TERMS]
        for doc in q["expected_doc_ids"]:
            if not in_index(doc):
                stage = "not_in_index"
            elif doc not in ranks:
                stage = "not_in_top_200"
            elif ranks[doc] > TOP_K:
                stage = "ranked_11_to_200"
            else:
                stage = "shown"
                shown_files = [text_of(d, p) for d, p in hits[:TOP_K] if d == doc]
                if _cut_before_a_fact(shown_files, terms):
                    total["shown_but_cut_before_a_fact"] += 1
                    row["shown_but_cut_before_a_fact"] += 1
            total[stage] += 1
            row[stage] += 1
    return total | {"by_type": dict(sorted(by_type.items()))}


def _cut_before_a_fact(files: list[str], terms: list[set[str]]) -> bool:
    """Whether the lexical fact check (bench.scorer.evidence) finds some fact in a shown file in
    full but not in its first MAX_DOC_WORDS words. Paraphrased facts aren't found, so this is a
    lower bound."""
    for text in files:
        words = text.split()
        if len(words) <= MAX_DOC_WORDS:
            continue
        head = " ".join(words[:MAX_DOC_WORDS])
        if any(found_in(t, text) and not found_in(t, head) for t in terms):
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
    files = KeywordIndex(args.index).count()
    if files != EXPECTED_DOCUMENTS:
        raise SystemExit(f"the keyword index has {files} files, not the full corpus's {EXPECTED_DOCUMENTS}")
    built = None
    if not os.path.exists(args.side):
        built = build_side(args.index, args.side)
    s = Searches(args.index, args.side)
    s.check_side()
    texts = [q["question"] for q in questions]
    base = [s.baseline(t, DEPTH) for t in texts]
    side_files = [s.title_and_path(t, DEPTH) for t in texts]
    side = [docs(h) for h in side_files]
    variants = {
        "baseline": [docs(h) for h in base],
        "title_weight_5": [docs(s.weighted(t, DEPTH, 5.0)) for t in texts],
        "title_weight_10": [docs(s.weighted(t, DEPTH, 10.0)) for t in texts],
        "title_only": [docs(s.title_only(t, DEPTH)) for t in texts],
        "title_and_path": side,
        "baseline_fused_with_title_and_path": [
            docs(rrf(b, p)) for b, p in zip(base, side_files, strict=True)
        ],
    }
    result = {
        "split": args.split,
        "questions_with_gold": len(questions),
        "questions_without_gold": without_gold,
        "files_in_index": files,
        "files_in_side_index": built if built is not None else "reused",
        "agent_depth": TOP_K,
        "agent_max_doc_words": MAX_DOC_WORDS,
        "cutoffs_count": "file hits, as the agent receives them, for every variant",
        "gold_loss_baseline": gold_loss(
            questions, base, lambda d: bool(s.index.paths(d)), lambda d, p: s.index.text(d, p)
        ),
        "recall": {name: recall(questions, ordered) for name, ordered in variants.items()},
        "agent_context_plus_title_and_path": plus_extra(questions, variants["baseline"], side),
        "agent_context_plus_title_only": plus_extra(questions, variants["baseline"], variants["title_only"]),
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
