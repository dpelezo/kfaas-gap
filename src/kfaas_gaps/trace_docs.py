"""An agent's documents, collected from its own traces, for when there's no docs folder.

Traces usually hold the text of every passage the agent's search returned. Put together over many
questions, those passages are the part of its knowledge the agent has shown it can find. So a
passage found for one question and missed for another shows search missing it. What no trace holds
can't be told apart from what doesn't exist, and the report has to say so.

A passage is known by its document's name and its text. Overlapping passages are kept apart: each
is what the agent was really shown.
"""

from __future__ import annotations

import json
from typing import Any

from kfaas_gaps.docs_folder import Page, split
from kfaas_gaps.import_traces import _documents_in, document_of

TEXT_KEYS = ("page_content", "pageContent", "text", "content", "body")


def parsed(value: Any) -> Any:
    """An observation's input or output. Langfuse can give it as text: JSON is read, and anything else,
    including a lone number, stays the text it is."""
    if isinstance(value, str):
        try:
            data = json.loads(value)
        except ValueError:
            return value
        return data if isinstance(data, (dict, list, str)) else value
    return value


def _text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw.strip()
    if not isinstance(raw, dict):
        return ""
    meta = raw.get("metadata")
    for fields in (raw, meta if isinstance(meta, dict) else {}):
        for key in TEXT_KEYS:
            value = fields.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


class Passages:
    """Every distinct passage, by document, and where each one's parts are."""

    def __init__(self) -> None:
        self.searches = 0  # retrieval steps read that held a passage's text
        self._parts: dict[str, list[str]] = {}
        self._titles: dict[str, str] = {}
        self._places: dict[tuple[str, str], list[tuple[str, int]]] = {}
        self._unnamed: dict[str, str] = {}

    def _add(self, raw: Any) -> list[tuple[str, int]] | None:
        text = _text(raw)
        if not text:
            return None
        doc = document_of(raw, id_is_path=True)
        if doc:
            path, title = doc["path"], doc["title"]
        else:
            path = self._unnamed.setdefault(text, f"unnamed {len(self._unnamed) + 1}")
            title = "Document with no name"
        if (path, text) not in self._places:
            held = self._parts.setdefault(path, [])
            pieces = split(text)
            self._places[path, text] = [(path, len(held) + n) for n in range(len(pieces))]
            held += pieces
        if title and not self._titles.get(path):
            self._titles[path] = title
        return self._places[path, text]

    def search(self, output: Any) -> tuple[list[tuple[str, int]], int, int]:
        """One retrieval step: its passages' places, how many documents it listed, and how many of
        those came without their text."""
        documents = _documents_in(parsed(output))
        added = [self._add(raw) for raw in documents]
        self.searches += any(added)
        return [p for places in added if places for p in places], len(documents), added.count(None)

    def pages(self) -> list[Page]:
        return [Page(p, self._titles.get(p) or p, tuple(parts)) for p, parts in self._parts.items()]
