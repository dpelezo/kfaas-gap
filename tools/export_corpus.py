"""Export the EnterpriseRAG-Bench corpus from a git clone into one JSONL file.

Reads only blobs under generated_data/sources/. Writes one line per document:
{"doc_id", "source", "path", "title", "text", "date"}. Never reads question or gold files.

Resumable: documents already in the output (or in its .partN files) are skipped.
Run as two parts on two cores: `export_corpus.py REPO OUT 0 2` and `... 1 2`, then
append OUT.part0 and OUT.part1 to OUT.

Usage: python -I tools/export_corpus.py REPO OUT [PART PARTS]
"""

from __future__ import annotations

import ast
import glob
import json
import os
import subprocess
import sys

PREFIX = "generated_data/sources/"
DATE_FIELDS = (
    "last_updated",
    "updated_at",
    "last_message_ts",
    "last_email_at",
    "merged_at",
    "closed_at",
    "created_at",
    "date",
    "first_message_ts",
)


def as_list(value: object) -> list[object]:
    """A field that is a list, or a string holding a Python-style list, as a list."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return [value]
        return parsed if isinstance(parsed, list) else [value]
    return [value]


def to_record(path: str, raw: bytes) -> dict[str, str]:
    """One benchmark document as a corpus record. Raises ValueError or KeyError if unreadable."""
    doc = json.loads(raw)
    title = str(doc.get(doc.get("title_field_name", ""), "") or "")
    parts: list[str] = []
    for field in as_list(doc.get("content_field_names", "[]")):
        value = doc.get(str(field))
        if value is None:
            continue
        if field == "messages":
            parts.extend(str(v) for v in as_list(value))
        else:
            parts.append(str(value))
    date = next((str(doc[f]) for f in DATE_FIELDS if doc.get(f)), "")
    rel = path.removeprefix(PREFIX)
    return {
        "doc_id": doc["dataset_doc_uuid"],
        "source": rel.split("/", 1)[0],
        "path": rel,
        "title": title,
        "text": "\n".join(parts),
        "date": date,
    }


def already_exported(out: str) -> set[str]:
    done: set[str] = set()
    for existing in [out, *glob.glob(out + ".part*")]:
        if os.path.exists(existing):
            with open(existing, encoding="utf-8") as fh:
                done |= {json.loads(line)["path"] for line in fh if line.endswith("\n")}
    return done


def main(repo: str, out: str, part: int = 0, parts: int = 1) -> None:
    done = already_exported(out)
    print(f"resuming after {len(done)} documents", file=sys.stderr)
    listing = subprocess.run(
        ["git", "-C", repo, "ls-tree", "-r", "--name-only", "HEAD", PREFIX],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    names = [n for n in listing if n.endswith(".json") and n.removeprefix(PREFIX) not in done]
    size = -(-len(names) // parts)
    names = names[part * size : (part + 1) * size]
    target = out if parts == 1 else f"{out}.part{part}"
    # A large delta cache matters: Slack files are stored as long delta chains.
    proc = subprocess.Popen(
        ["git", "-C", repo, "-c", "core.deltaBaseCacheLimit=2g", "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    if proc.stdin is None or proc.stdout is None:
        raise RuntimeError("could not open pipes to git cat-file")
    bad = 0
    with open(target, "a", encoding="utf-8") as fh:
        for i, name in enumerate(names):
            proc.stdin.write(f"HEAD:{name}\n".encode())
            proc.stdin.flush()
            header = proc.stdout.readline().split()
            if len(header) != 3:
                raise RuntimeError(f"git cat-file gave no object for {name}: {header!r}")
            body = proc.stdout.read(int(header[2]))
            proc.stdout.read(1)
            try:
                fh.write(json.dumps(to_record(name, body), ensure_ascii=False) + "\n")
            except (ValueError, KeyError):
                bad += 1
            if i % 50000 == 0:
                print(i, file=sys.stderr, flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"exported {len(names) - bad} of {len(names)} remaining; unreadable {bad}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:5]))
