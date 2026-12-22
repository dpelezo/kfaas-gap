"""A folder of documentation, read as the detector's corpus, and matched to an agent's traces.

`load` reads the text files under a folder (Markdown, plain text, reStructuredText and HTML). A
long page is split into parts of at most PART_WORDS words, because the detector shows a checker
only the start of a long document: every part is searched and shown on its own, and evidence is
reported by page.

`match` ties each document in a trace to a page. Traces name documents by file path or URL, usually
with something in front of the folder's own paths ("/srv/app/docs/", "https://help.example.com/").
One such prefix is chosen for the whole export: the one that ties the most documents to pages. A
document that fits no page, or more than one, is left unmatched. It's never guessed. A URL's host is part
of the prefix, so two sites' pages aren't mixed up.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import quote, unquote, urlsplit

EXTENSIONS = (".md", ".mdx", ".markdown", ".txt", ".rst", ".html", ".htm")
PART_WORDS = 700  # under the 800 words of a deeper document the detector shows (DEEPER_WORDS)
_SKIP_FOLDERS = frozenset({"node_modules", "__pycache__"})
_HEADING = re.compile(r"#{1,6}\s+(.+?)\s*#*\s*$")
_FRONT_TITLE = re.compile(r"title:\s*(.+?)\s*$", re.I)


@dataclass(frozen=True)
class Page:
    path: str  # relative to the folder, with forward slashes
    title: str
    parts: tuple[str, ...]

    def part_ids(self) -> list[str]:
        """One ID per part, safe to show a model: no spaces or line breaks."""
        base = quote(self.path, safe="/")
        return [base] if len(self.parts) == 1 else [f"{base}#{n}" for n in range(1, len(self.parts) + 1)]


class _Text(HTMLParser):
    """The visible text of an HTML page, one line per block, and its title."""

    BLOCKS = frozenset(
        ["p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"]
        + ["pre", "table", "ul", "ol", "dt", "dd"]
    )
    HIDDEN = frozenset({"script", "style", "template"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.title = ""
        self._hidden = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.HIDDEN:
            self._hidden += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCKS:
            self.out.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.HIDDEN:
            self._hidden = max(0, self._hidden - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCKS:
            self.out.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._hidden:
            self.out.append(data)


def split(text: str, limit: int = PART_WORDS) -> list[str]:
    """The text in parts of at most `limit` words, cut at line ends, and at a heading when the part
    is at least half full. No word is lost or repeated."""
    parts: list[str] = []
    lines: list[str] = []
    count = 0

    def flush() -> None:
        nonlocal lines, count
        if count:
            parts.append("\n".join(lines).strip())
        lines, count = [], 0

    for line in text.splitlines():
        words = line.split()
        if count + len(words) > limit or (_HEADING.match(line) and count >= limit // 2):
            flush()
        while len(words) > limit:
            parts.append(" ".join(words[:limit]))
            words = words[limit:]
            line = " ".join(words)
        lines.append(line)
        count += len(words)
    flush()
    return parts


def _title(text: str, path: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:30]:
            if line.strip() == "---":
                break
            found = _FRONT_TITLE.match(line)
            if found:
                return found.group(1).strip("\"'")
    for line in lines:
        found = _HEADING.match(line)
        if found:
            return found.group(1)
    return os.path.splitext(os.path.basename(path))[0]


def load(folder: str) -> tuple[list[Page], Counter]:
    """Every readable page under the folder, by path, and counts of what was left out. Hidden files
    and folders are skipped. Links inside the folder are never followed. The folder you name may be a
    link itself: you chose it."""
    if not os.path.isdir(folder):
        raise SystemExit(f"{folder} is not a folder")
    pages: list[Page] = []
    left_out: Counter = Counter()
    for base, folders, files in os.walk(folder):
        folders[:] = sorted(f for f in folders if not f.startswith(".") and f not in _SKIP_FOLDERS)
        for name in sorted(files):
            full = os.path.join(base, name)
            if name.startswith("."):
                continue
            if os.path.islink(full):
                left_out["links"] += 1
                continue
            if not name.lower().endswith(EXTENSIONS):
                left_out["other file types"] += 1
                continue
            path = os.path.relpath(full, folder).replace(os.sep, "/")
            try:
                with open(full, encoding="utf-8-sig") as fh:
                    text = fh.read()
            except UnicodeDecodeError:
                left_out["files that aren't UTF-8 text"] += 1
                continue
            title = ""
            if name.lower().endswith((".html", ".htm")):
                parser = _Text()
                parser.feed(text)
                parser.close()
                text, title = "".join(parser.out), " ".join(parser.title.split())
            parts = split(text)
            if not parts:
                left_out["empty files"] += 1
                continue
            pages.append(Page(path, title or _title(text, path), tuple(parts)))
    pages.sort(key=lambda p: p.path)
    return pages, left_out


Steps = tuple[str, ...]


def _steps(name: str) -> tuple[Steps, str]:
    """A path or URL in one comparable form, and the file extension it has to agree with.

    A URL's steps start with its host, so pages of another site don't match by path alone. Queries,
    fragments, known extensions and index pages are dropped. A file path's extension has to be the
    page's; a URL's doesn't, as sites serve guide.md at /guide or /guide.html."""
    url = urlsplit(name) if "://" in name else None
    path = url.path if url else name.split("#")[0].split("?")[0]
    steps = [s for s in unquote(path).replace("\\", "/").split("/") if s not in ("", ".")]
    ext = ""
    if steps:
        stem, found = os.path.splitext(steps[-1])
        if found.lower() in EXTENSIONS:
            steps[-1], ext = stem, "" if url else found.lower()
        if steps[-1].lower() == "index":
            steps.pop()
    host = [url.hostname] if url and url.hostname else []
    return tuple(s.casefold() for s in host + steps), ext


def match(names: Iterable[tuple[str, ...]], pages: list[Page]) -> tuple[dict[tuple[str, ...], Page], str]:
    """The page each document is, and the prefix taken off its name. `names` holds one tuple per
    document: what the trace calls it, best first (its path, then its ID)."""
    by_steps: dict[Steps, Page | None] = {}
    for page in pages:
        key = _steps(page.path)[0]
        by_steps[key] = None if key in by_steps else page  # two pages with one name: ambiguous

    def page_at(steps: Steps, ext: str) -> Page | None:
        page = by_steps.get(steps)
        return page if page and (not ext or page.path.lower().endswith(ext)) else None

    def under(prefix: Steps, doc: list[tuple[Steps, str]]) -> Page | None:
        n = len(prefix)
        found = (page_at(steps[n:], ext) for steps, ext in doc if steps[:n] == prefix)
        return next((page for page in found if page), None)

    wanted = {doc: [_steps(n) for n in doc] for doc in names}
    votes: Counter = Counter()
    for doc in wanted.values():
        votes.update({steps[:i] for steps, ext in doc for i in range(len(steps)) if page_at(steps[i:], ext)})
    if not votes:
        return {}, ""
    most = max(votes.values())
    tied = sorted((p for p, n in votes.items() if n == most), key=lambda p: (len(p), p))
    prefix = tied[0]
    matched: dict[tuple[str, ...], Page] = {}
    for name, doc in wanted.items():
        page = under(prefix, doc)
        # equally supported prefixes that disagree about this document settle nothing
        if page and all(under(p, doc) in (None, page) for p in tied):
            matched[name] = page
    return matched, "/".join(prefix)
