"""Keyword index over a document corpus: SQLite FTS5 with BM25 ranking.

Stands in for a customer's existing search index. `build` is run once by the
customer side; `KeywordIndex` opens it read-only, as the gap detector would.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.]*[A-Za-z0-9]|[A-Za-z0-9]")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "did",
        "does",
        "do",
        "our",
        "we",
        "you",
        "your",
        "they",
        "their",
        "there",
        "been",
        "any",
        "all",
        "can",
    ]
)


def build(corpus_path: str, db_path: str, batch: int = 5000) -> int:
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute(
        "CREATE VIRTUAL TABLE docs USING fts5("
        "doc_id UNINDEXED, source UNINDEXED, path UNINDEXED, date UNINDEXED, title, text, "
        "tokenize='porter unicode61')"
    )
    rows, n = [], 0
    with open(corpus_path, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            rows.append((d["doc_id"], d["source"], d["path"], d["date"], d["title"], d["text"]))
            if len(rows) >= batch:
                con.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?)", rows)
                n += len(rows)
                rows = []
    if rows:
        con.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?)", rows)
        n += len(rows)
    con.commit()
    con.execute("INSERT INTO docs(docs) VALUES ('optimize')")
    con.commit()
    con.close()
    return n


def to_match(query: str) -> str:
    """Turn free text into an FTS5 OR query of quoted terms (no operator injection)."""
    terms = [t for t in (m.group(0).lower() for m in _WORD.finditer(query)) if t not in _STOP]
    seen = list(dict.fromkeys(terms))
    return " OR ".join('"' + t.replace('"', "") + '"' for t in seen)


@dataclass(frozen=True)
class Hit:
    doc_id: str
    source: str
    path: str
    date: str
    title: str
    score: float


class KeywordIndex:
    """Read-only access to a built index."""

    def __init__(self, db_path: str):
        self._con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        match = to_match(query)
        if not match:
            return []
        rows = self._con.execute(
            "SELECT doc_id, source, path, date, title, bm25(docs, 0, 0, 0, 0, 2.0, 1.0) AS s "
            "FROM docs WHERE docs MATCH ? ORDER BY s LIMIT ?",
            (match, k),
        ).fetchall()
        return [Hit(*r[:5], score=-r[5]) for r in rows]

    def text(self, doc_id: str, path: str | None = None) -> str:
        """A document's title and text. Some IDs belong to more than one file, so an
        ambiguous ID without a path raises instead of returning one file at random."""
        if path is not None:
            rows = self._con.execute(
                "SELECT title, text FROM docs WHERE doc_id = ? AND path = ?", (doc_id, path)
            ).fetchall()
        else:
            rows = self._con.execute(
                "SELECT title, text, path FROM docs WHERE doc_id = ?", (doc_id,)
            ).fetchall()
            if len(rows) > 1:
                paths = ", ".join(r[2] for r in rows)
                raise LookupError(f"document id {doc_id} belongs to {len(rows)} files ({paths}); pass a path")
        if not rows:
            raise LookupError(f"no document with id {doc_id}" + (f" at {path}" if path else ""))
        return f"{rows[0][0]}\n{rows[0][1]}"
