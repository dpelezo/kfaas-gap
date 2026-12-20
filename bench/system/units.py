"""System side: Knowledge Units an agent can search beside its documents (fix condition 1).

A serve file is JSONL, one unit per line: {"id", "doc_id", "path", "statement", "quote"}, as the
private kfaas compiler writes it from the documents a gap detector cited. The units are drafts,
used only on the tuning split. The index is in memory: keyword search (bm25, the same query
building as the document index) over each unit's statement and quote.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass

from kfaas_gaps.keyword_index import nfkc, to_match

_FIELDS = ("id", "doc_id", "path", "statement", "quote")


@dataclass(frozen=True)
class Unit:
    id: str
    doc_id: str
    path: str
    statement: str
    quote: str


def load(path: str) -> list[Unit]:
    units: list[Unit] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != set(_FIELDS):
                raise ValueError(f"serve line {n}: expected exactly the fields {', '.join(_FIELDS)}")
            if not all(isinstance(row[f], str) and row[f].strip() for f in _FIELDS):
                raise ValueError(f"serve line {n}: every field must be non-empty text")
            if row["id"] in seen:
                raise ValueError(f"serve line {n}: unit {row['id'][:60]} repeats")
            seen.add(row["id"])
            units.append(Unit(**{f: row[f] for f in _FIELDS}))
    return units


def file_id(path: str) -> str:
    with open(path, "rb") as fh:
        return "sha256:" + hashlib.sha256(fh.read()).hexdigest()


def check_max_bm25(max_bm25: float) -> None:
    """A score floor is a finite negative number: bm25 is lower for a better match."""
    if not (math.isfinite(max_bm25) and max_bm25 < 0):
        raise ValueError(
            f"max_bm25 must be a negative number (bm25 is lower for a better match), got {max_bm25}"
        )


class UnitIndex:
    def __init__(self, units: list[Unit]):
        self.units = units
        self._con = sqlite3.connect(":memory:", check_same_thread=False)
        self._con.execute("CREATE VIRTUAL TABLE u USING fts5(statement, quote, tokenize='porter unicode61')")
        self._con.executemany(
            "INSERT INTO u(rowid, statement, quote) VALUES (?,?,?)",
            [(n, nfkc(x.statement), nfkc(x.quote)) for n, x in enumerate(units)],
        )

    def search(self, query: str, k: int, max_bm25: float | None = None) -> list[Unit]:
        """The best `k` units for `query` by bm25 (statement weighted 2, quote 1; lower is better).
        With `max_bm25`, a unit scoring above it isn't returned (fix condition 2: serve a unit only
        when it matches the question well), so fewer than `k`, or none, may come back."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if max_bm25 is not None:
            check_max_bm25(max_bm25)
        match = to_match(query)
        if not match:
            return []
        rows = self._con.execute(
            "SELECT rowid, bm25(u, 2.0, 1.0) AS score FROM u WHERE u MATCH ? ORDER BY score, rowid LIMIT ?",
            (match, k),
        ).fetchall()
        return [self.units[r[0]] for r in rows if max_bm25 is None or r[1] <= max_bm25]
