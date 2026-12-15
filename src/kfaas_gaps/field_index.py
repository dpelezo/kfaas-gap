"""A search over each file's title and path words, beside the keyword index.

Most files in a chat-heavy corpus are threads whose title is only the channel name, while the
path holds the topic (`slack/eng-ml/1919-retention-policy-tracker.json`). The keyword index ranks
title and body together, so a short field that names the topic is outweighed by long bodies.
This index holds only titles and path words, in a contentless FTS5 table that shares the keyword
index's rowids, and its results are returned as the keyword index's Hits.

The index records a fingerprint of the keyword index's rowids, IDs, titles and paths, and refuses
to open against a different keyword index: rowids would point to the wrong files.

    build_field_index(KEYWORD_SQLITE, FIELD_SQLITE)   # about a minute for 512K files
    FieldIndex(KEYWORD_SQLITE, FIELD_SQLITE).search(question, k)
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sqlite3

from kfaas_gaps.keyword_index import Hit, nfkc, to_match

VERSION = "title-path-v1"
_SEP = re.compile(r"[/_\-.]+")


def path_words(path: str) -> str:
    """A file path as words: separators become spaces and the extension is dropped."""
    stem = path[: -len(".json")] if path.endswith(".json") else path
    return _SEP.sub(" ", stem).strip()


def _uri(path: str) -> str:
    """A read-only SQLite file URI; as_uri() percent-encodes the path, so "?" or "#" stay literal."""
    return f"{pathlib.Path(path).resolve().as_uri()}?mode=ro"


def fingerprint(con: sqlite3.Connection, schema: str = "main") -> str:
    """A hash of every file's rowid, document ID, title and path in a keyword index, in rowid order."""
    digest = hashlib.sha256(VERSION.encode())
    for row in con.execute(f"SELECT rowid, doc_id, title, path FROM {schema}.doc_store ORDER BY rowid"):
        digest.update(json.dumps(row, ensure_ascii=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def build_field_index(keyword_path: str, out_path: str, batch: int = 20000) -> int:
    """Build the title-and-path index for a keyword index. Written to a temporary file and moved
    into place only when complete. Returns the number of files indexed."""
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; remove it to rebuild")
    tmp = f"{out_path}.{os.getpid()}.building"
    src = sqlite3.connect(_uri(keyword_path), uri=True)
    con = sqlite3.connect(tmp)
    try:
        con.execute(
            "CREATE VIRTUAL TABLE fields USING fts5(title, path, content='', tokenize='porter unicode61')"
        )
        con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        n = 0
        rows = src.execute("SELECT rowid, title, path FROM doc_store ORDER BY rowid")
        while chunk := rows.fetchmany(batch):
            con.executemany(
                "INSERT INTO fields(rowid, title, path) VALUES (?,?,?)",
                [(r, nfkc(t), nfkc(path_words(p))) for r, t, p in chunk],
            )
            n += len(chunk)
        con.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [("version", VERSION), ("files", str(n)), ("source_fingerprint", fingerprint(src))],
        )
        con.commit()
        con.execute("INSERT INTO fields(fields) VALUES ('optimize')")
        con.commit()
    except BaseException:
        con.close()
        os.unlink(tmp)
        raise
    finally:
        src.close()
    con.close()
    try:
        os.link(tmp, out_path)  # unlike a rename, fails if another build published first
    finally:
        os.unlink(tmp)
    return n


class FieldIndex:
    """Read-only title-and-path search, returning the keyword index's Hits."""

    def __init__(self, keyword_path: str, field_path: str):
        self._con = sqlite3.connect(_uri(keyword_path), uri=True, check_same_thread=False)
        self._con.execute("ATTACH DATABASE ? AS f", (_uri(field_path),))
        try:
            meta = dict(self._con.execute("SELECT key, value FROM f.meta").fetchall())
        except sqlite3.DatabaseError:
            meta = {}
        if meta.get("version") != VERSION or meta.get("source_fingerprint") != fingerprint(self._con):
            self._con.close()
            raise ValueError(f"{field_path} wasn't built from {keyword_path} with this version; rebuild it")
        self.files = int(meta["files"])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        match = to_match(query)
        if not match:
            return []
        rows = self._con.execute(
            "SELECT d.doc_id, d.source, d.path, d.date, d.title, top.s "
            "FROM (SELECT rowid, bm25(fields) AS s FROM f.fields WHERE fields MATCH ? "
            "ORDER BY s, rowid LIMIT ?) AS top "
            "JOIN doc_store AS d ON d.rowid = top.rowid ORDER BY top.s, top.rowid",
            (match, k),
        ).fetchall()
        return [Hit(*r[:5], score=-r[5]) for r in rows]
