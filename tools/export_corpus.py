"""Export the EnterpriseRAG-Bench corpus from a git clone into one JSONL file.

Reads only blobs under generated_data/sources/. Writes one line per document:
{"doc_id", "source", "path", "title", "text", "date"}. Never reads question or gold files.

- The benchmark revision is fixed when an export starts: OUT.manifest.json records the
  commit, and a resume against a different commit is refused.
- Work is split into parts over the complete, stable listing, so parts can start, stop and
  resume in any order without skipping files. Run two parts on two cores:
  `export_corpus.py REPO OUT 0 2` and `... 1 2`, then `export_corpus.py --merge REPO OUT 2`.
- A resume first cuts an unfinished last line from its own part file.

Usage:
  python -I tools/export_corpus.py REPO OUT [PART PARTS]
  python -I tools/export_corpus.py --merge REPO OUT PARTS   (merges, then seals)
  python -I tools/export_corpus.py --seal REPO OUT [COMMIT] (seals a single-part export; COMMIT
                                                             only for a corpus without its manifest)
"""

from __future__ import annotations

import ast
import hashlib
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
    if not isinstance(doc, dict):
        raise ValueError(f"expected a JSON object, got {type(doc).__name__}")
    if not isinstance(doc.get("dataset_doc_uuid"), str) or not doc["dataset_doc_uuid"]:
        raise ValueError("dataset_doc_uuid is missing, empty or not a string")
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


def resolve_commit(repo: str, rev: str = "HEAD") -> str:
    """The full commit ID a revision (HEAD, a branch, a tag or an abbreviated ID) points to."""
    return subprocess.run(
        ["git", "-C", repo, "rev-parse", "--verify", f"{rev}^{{commit}}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def check_manifest(out: str, commit: str, parts: int) -> None:
    """Record commit and part count for a new export (atomically, so parallel first starts are
    safe); refuse to resume an export made from another commit or with another part count."""
    manifest = out + ".manifest.json"
    tmp = f"{manifest}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"commit": commit, "parts": parts, "prefix": PREFIX}, fh)
    try:
        os.link(tmp, manifest)  # fails if another worker created it first
    except FileExistsError:
        pass
    finally:
        os.unlink(tmp)
    with open(manifest, encoding="utf-8") as fh:
        recorded = json.load(fh)
    if recorded["commit"] != commit:
        raise SystemExit(
            f"{out} was started from commit {recorded['commit']}, but the repo is now at {commit}; "
            "start a new export instead of resuming"
        )
    if recorded["parts"] != parts:
        raise SystemExit(f"{out} was started with {recorded['parts']} parts; resume it with the same number")


def list_blobs(repo: str, commit: str) -> list[tuple[str, str]]:
    """(path, blob id) for every .json file under PREFIX, read NUL-delimited so no path is quoted."""
    raw = subprocess.run(
        ["git", "-C", repo, "ls-tree", "-r", "-z", commit, "--", PREFIX],
        capture_output=True,
        check=True,
    ).stdout
    blobs = []
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        meta, _, path_bytes = entry.partition(b"\t")
        kind, oid = meta.split()[1:3]
        path = path_bytes.decode("utf-8")
        if kind == b"blob" and path.endswith(".json"):
            blobs.append((path, oid.decode()))
    return sorted(blobs)


def part_of(items: list[tuple[str, str]], part: int, parts: int) -> list[tuple[str, str]]:
    """The fixed slice of the complete listing that belongs to one part."""
    if not 0 <= part < parts:
        raise ValueError(f"part must be between 0 and {parts - 1}, got {part}")
    size = -(-len(items) // parts)
    return items[part * size : (part + 1) * size]


def cut_unfinished_line(path: str) -> int:
    """Drop a last line that has no newline (an interrupted write). Returns bytes removed."""
    if not os.path.exists(path):
        return 0
    with open(path, "rb+") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        if size == 0:
            return 0
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) == b"\n":
            return 0
        pos = size - 1
        while pos > 0:
            step = min(65536, pos)
            fh.seek(pos - step)
            chunk = fh.read(step)
            nl = chunk.rfind(b"\n")
            if nl != -1:
                keep = pos - step + nl + 1
                fh.truncate(keep)
                return size - keep
            pos -= step
        fh.truncate(0)
        return size


def _lines(path: str) -> list[str]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [line.rstrip("\n") for line in fh if line.endswith("\n")]


def read_lines(path: str) -> set[str]:
    return set(_lines(path))


def exported_paths(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {json.loads(line)["path"] for line in fh if line.endswith("\n")}


def target_for(out: str, part: int, parts: int) -> str:
    return out if parts == 1 else f"{out}.part{part}"


def export(repo: str, out: str, part: int = 0, parts: int = 1) -> tuple[int, int]:
    """Export one part. Returns (exported now, unreadable)."""
    commit = resolve_commit(repo)
    check_manifest(out, commit, parts)
    target = target_for(out, part, parts)
    for log in (target, target + ".unreadable"):
        removed = cut_unfinished_line(log)
        if removed:
            print(f"cut an unfinished last line ({removed} bytes) from {log}", file=sys.stderr)
    done = exported_paths(target) | read_lines(target + ".unreadable")
    todo = [
        (p, oid)
        for p, oid in part_of(list_blobs(repo, commit), part, parts)
        if p.removeprefix(PREFIX) not in done
    ]
    print(f"part {part}/{parts}: {len(done)} done, {len(todo)} to export", file=sys.stderr)
    # A large delta cache matters: Slack files are stored as long delta chains.
    proc = subprocess.Popen(
        ["git", "-C", repo, "-c", "core.deltaBaseCacheLimit=2g", "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    if proc.stdin is None or proc.stdout is None:
        raise RuntimeError("could not open pipes to git cat-file")
    bad = 0
    unreadable_log = target + ".unreadable"
    try:
        with open(target, "a", encoding="utf-8") as fh, open(unreadable_log, "a", encoding="utf-8") as bad_fh:
            for i, (path, oid) in enumerate(todo):
                proc.stdin.write(f"{oid}\n".encode())
                proc.stdin.flush()
                header = proc.stdout.readline().split()
                if len(header) != 3 or header[1] != b"blob":
                    raise RuntimeError(f"git cat-file gave no blob for {path}: {header!r}")
                body = proc.stdout.read(int(header[2]))
                proc.stdout.read(1)
                try:
                    fh.write(json.dumps(to_record(path, body), ensure_ascii=False) + "\n")
                except (ValueError, KeyError, TypeError):
                    bad += 1
                    bad_fh.write(path.removeprefix(PREFIX) + "\n")
                if i % 50000 == 0:
                    print(i, file=sys.stderr, flush=True)
    finally:
        proc.stdin.close()
        proc.wait()
    return len(todo) - bad, bad


def merge(repo: str, out: str, parts: int) -> tuple[int, set[str]]:
    """Join part files into OUT. Refuses unless every file of the recorded commit is in its
    part exactly once, either exported or listed as unreadable. Returns (documents, unreadable paths)."""
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists; refusing to merge over it")
    with open(out + ".manifest.json", encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest["parts"] != parts:
        raise SystemExit(f"{out} was exported in {manifest['parts']} parts, not {parts}")
    listing = list_blobs(repo, manifest["commit"])
    seen: set[str] = set()
    unreadable: set[str] = set()
    with open(out + ".tmp", "w", encoding="utf-8") as dst:
        for part in range(parts):
            src = target_for(out, part, parts)
            expected = {p.removeprefix(PREFIX) for p, _ in part_of(listing, part, parts)}
            got: set[str] = set()
            with open(src, encoding="utf-8") as fh:
                for line in fh:
                    if not line.endswith("\n"):
                        raise SystemExit(f"{src} ends with an unfinished line; resume that part first")
                    path = json.loads(line)["path"]
                    if path in seen or path in got:
                        raise SystemExit(f"{path} appears more than once")
                    got.add(path)
                    dst.write(line)
            bad_list = _lines(src + ".unreadable")
            bad = set(bad_list)
            if len(bad) != len(bad_list):
                raise SystemExit(f"{src}.unreadable lists a file more than once")
            if got & bad:
                raise SystemExit(f"{src}: {len(got & bad)} files are both exported and listed as unreadable")
            unreadable |= bad
            missing = expected - got - bad
            if missing or (got | bad) - expected:
                raise SystemExit(
                    f"{src} doesn't match its slice: {len(missing)} missing, "
                    f"{len((got | bad) - expected)} unexpected; resume that part first"
                )
            seen |= got
    os.replace(out + ".tmp", out)
    return len(seen), unreadable


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


RECORD_FIELDS = ("doc_id", "source", "path", "title", "text", "date")


def check_record(record: object) -> str:
    """A corpus record's path, after checking every field the index and scorers rely on."""
    if not isinstance(record, dict):
        raise ValueError("record is not a JSON object")
    for field in RECORD_FIELDS:
        if not isinstance(record.get(field), str):
            raise ValueError(f"field {field!r} is missing or not a string")
    if not record["doc_id"] or not record["path"]:
        raise ValueError("doc_id and path must not be empty")
    for field in RECORD_FIELDS:
        try:
            record[field].encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"field {field!r} isn't valid Unicode (an unpaired surrogate)") from None
    return record["path"]


def seal(
    repo: str, out: str, unreadable: set[str] | frozenset[str] = frozenset(), commit: str | None = None
) -> dict[str, object]:
    """Check that OUT holds every file of the export's commit exactly once (unreadable ones
    aside) and that every record is well-formed, then record its document count and content
    hash in OUT.manifest.json. Scorers accept only a corpus whose hash matches a sealed manifest.

    The commit comes from the export's manifest. A corpus without one can be sealed only by
    naming its commit explicitly; the manifest then says so."""
    manifest_path = out + ".manifest.json"
    manifest: dict[str, object] = {"prefix": PREFIX}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
    recorded = manifest.get("commit")
    if commit is not None:
        try:
            commit = resolve_commit(repo, commit)
        except subprocess.CalledProcessError:
            raise SystemExit(f"{commit} is not a commit in {repo}") from None
    if recorded is None:
        if commit is None:
            raise SystemExit(f"{out} has no export manifest; name the commit it was exported from to seal it")
        manifest["sealed_without_export_manifest"] = True
    elif commit is not None and commit != recorded:
        raise SystemExit(f"{out} was exported from {recorded}, not {commit}")
    commit = str(recorded or commit)
    expected = {p.removeprefix(PREFIX) for p, _ in list_blobs(repo, commit)}
    seen: list[str] = []
    with open(out, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.endswith("\n"):
                raise SystemExit(f"{out} ends with an unfinished line")
            try:
                seen.append(check_record(json.loads(line)))
            except ValueError as err:
                raise SystemExit(f"{out} line {n}: {err}") from None
    if len(set(seen)) != len(seen):
        raise SystemExit(f"{out} lists {len(seen) - len(set(seen))} files more than once")
    missing, extra = expected - set(seen), set(seen) - expected
    unlogged, stale = missing - set(unreadable), set(unreadable) - missing
    if extra or unlogged or stale:
        raise SystemExit(
            f"{out} doesn't match commit {commit}: "
            f"{len(unlogged)} files missing and not logged as unreadable, "
            f"{len(stale)} logged as unreadable but not missing, {len(extra)} extra"
        )
    manifest.update(
        {
            "commit": commit,
            "documents": len(seen),
            "unreadable": len(unreadable),
            "corpus_sha256": file_sha256(out),
        }
    )
    tmp = manifest_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    os.replace(tmp, manifest_path)
    return manifest


def main(argv: list[str]) -> None:
    if argv[:1] == ["--merge"]:
        n, bad = merge(argv[1], argv[2], int(argv[3]))
        sealed = seal(argv[1], argv[2], bad)
        digest = str(sealed["corpus_sha256"])[:12]
        print(f"merged {n} documents into {argv[2]}; {len(bad)} unreadable; sealed {digest}", file=sys.stderr)
        return
    if argv[:1] == ["--seal"]:
        bad = read_lines(argv[2] + ".unreadable")
        sealed = seal(argv[1], argv[2], bad, commit=argv[3] if len(argv) > 3 else None)
        print(
            f"sealed {argv[2]}: {sealed['documents']} documents, {str(sealed['corpus_sha256'])[:12]}",
            file=sys.stderr,
        )
        return
    repo, out, *rest = argv
    nums = [int(a) for a in rest[:2]]
    exported, bad = export(repo, out, *nums)
    print(f"exported {exported}; unreadable {bad}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
