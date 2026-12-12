"""Keyword index over a document corpus: SQLite FTS5 with BM25 ranking.

Stands in for a customer's existing search index. `build` is run once by the
customer side; `KeywordIndex` opens it read-only, as the gap detector would.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sqlite3
import unicodedata
from dataclasses import dataclass

# Words in any script, as the unicode61 tokenizer sees them (letters and digits).
_WORD = re.compile(r"[^\W_]+")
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


def nfkc(text: str) -> str:
    """Index and query text are normalised the same way, so equivalent spellings match."""
    return unicodedata.normalize("NFKC", text)


def build(corpus_path: str, db_path: str, batch: int = 5000) -> int:
    """Build the index into a temporary file and move it into place only when complete."""
    if os.path.exists(db_path):
        raise FileExistsError(f"{db_path} already exists; remove it to rebuild")
    tmp = f"{db_path}.{os.getpid()}.building"
    if os.path.exists(tmp):
        os.unlink(tmp)
    try:
        n = _build_into(corpus_path, tmp, batch)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    try:
        os.link(tmp, db_path)  # atomic create: never replaces an index another build finished first
    except FileExistsError:
        raise FileExistsError(f"{db_path} was created by another build while this one ran") from None
    finally:
        os.unlink(tmp)
    return n


def _build_into(corpus_path: str, db_path: str, batch: int) -> int:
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
            rows.append((d["doc_id"], d["source"], d["path"], d["date"], nfkc(d["title"]), nfkc(d["text"])))
            if len(rows) >= batch:
                con.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?)", rows)
                n += len(rows)
                rows = []
    if rows:
        con.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?)", rows)
        n += len(rows)
    # FTS5 columns can't be indexed, so a plain table maps (doc_id, path) to the FTS rowid.
    con.execute(
        "CREATE TABLE doc_keys (doc_rowid INTEGER PRIMARY KEY, doc_id TEXT NOT NULL, path TEXT NOT NULL)"
    )
    con.execute("INSERT INTO doc_keys SELECT rowid, doc_id, path FROM docs")
    con.execute("CREATE INDEX doc_keys_by_id ON doc_keys (doc_id, path)")
    con.commit()
    con.execute("INSERT INTO docs(docs) VALUES ('optimize')")
    con.commit()
    con.close()
    return n


def to_match(query: str) -> str:
    """Turn free text into an FTS5 OR query of quoted terms (no operator injection)."""
    text = nfkc(query)  # composed accents and compatibility forms: "cafe\u0301" -> "café", "ﬃ" -> "ffi"
    terms = [t for t in (m.group(0).lower() for m in _WORD.finditer(text)) if t not in _STOP]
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
        path = pathlib.Path(db_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"no index at {path}")
        # as_uri() percent-encodes the path, so a "?" or "#" in a file name can't drop mode=ro.
        self._con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, check_same_thread=False)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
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
            keys = self._con.execute(
                "SELECT doc_rowid, path FROM doc_keys WHERE doc_id = ? AND path = ?", (doc_id, path)
            ).fetchall()
        else:
            keys = self._con.execute(
                "SELECT doc_rowid, path FROM doc_keys WHERE doc_id = ?", (doc_id,)
            ).fetchall()
            if len(keys) > 1:
                paths = ", ".join(k[1] for k in keys)
                raise LookupError(f"document id {doc_id} belongs to {len(keys)} files ({paths}); pass a path")
        if not keys:
            raise LookupError(f"no document with id {doc_id}" + (f" at {path}" if path else ""))
        title, text = self._con.execute(
            "SELECT title, text FROM docs WHERE rowid = ?", (keys[0][0],)
        ).fetchone()
        return f"{title}\n{text}"
