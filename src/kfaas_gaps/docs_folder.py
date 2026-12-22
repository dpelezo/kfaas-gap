"""A folder of documentation, read as the detector's corpus, and matched to an agent's traces.

`load` reads the text files under a folder (Markdown, plain text, reStructuredText and HTML). A
long page is split into parts of at most PART_WORDS words, because the detector shows a checker
only the start of a long document: every part is searched and shown on its own, and evidence is
reported by page.

`match` ties each document in a trace to a page. Traces name documents by file path or URL, usually
with something in front of the folder's own paths ("/srv/app/docs/", "https://help.example.com/").
One such prefix is chosen for the whole export: the one that ties the most documents to pages. A
document that fits no page, or more than one, is left unmatched. It's never guessed.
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
    and folders are skipped, and links are never followed, so nothing outside the folder is read."""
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


def _key(name: str) -> str:
    """A path or URL in one comparable form: no host, query, fragment, extension or index page."""
    name = urlsplit(name).path if "://" in name else name.split("#")[0].split("?")[0]
    steps = [s for s in unquote(name).replace("\\", "/").split("/") if s not in ("", ".")]
    if steps:
        stem, ext = os.path.splitext(steps[-1])
        if ext.lower() in EXTENSIONS:
            steps[-1] = stem
        if steps[-1].lower() == "index":
            steps.pop()
    return "/".join(steps).casefold()


def match(names: Iterable[tuple[str, ...]], pages: list[Page]) -> tuple[dict[tuple[str, ...], Page], str]:
    """The page each document is, and the prefix taken off its name. `names` holds one tuple per
    document: what the trace calls it, best first (its path, then its ID)."""
    by_key: dict[str, Page | None] = {}
    for page in pages:
        key = _key(page.path)
        by_key[key] = None if key in by_key else page  # two pages with one name: ambiguous
    wanted = {doc: [_key(n) for n in doc] for doc in names}
    votes: Counter = Counter()
    for keys in wanted.values():
        prefixes = set()
        for key in keys:
            steps = key.split("/")
            prefixes |= {"/".join(steps[:i]) for i in range(len(steps)) if "/".join(steps[i:]) in by_key}
        votes.update(prefixes)
    if not votes:
        return {}, ""
    # most documents first; then the shortest prefix, so more of each name has to agree
    prefix = min(votes, key=lambda p: (-votes[p], len(p), p))
    start = prefix + "/" if prefix else ""
    matched: dict[tuple[str, ...], Page] = {}
    for doc, keys in wanted.items():
        for key in keys:
            page = by_key.get(key[len(start) :]) if key.startswith(start) else None
            if page is not None:
                matched[doc] = page
                break
    return matched, prefix
