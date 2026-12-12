"""Export the benchmark corpus from a git clone into one JSONL file.

Reads only blobs under generated_data/sources/. Writes one line per document:
{"doc_id", "source", "path", "title", "text", "date"}. Never reads question or gold files.
"""
import json
import subprocess
import sys

DATE_FIELDS = ("last_updated", "updated_at", "last_message_ts", "last_email_at",
               "merged_at", "closed_at", "created_at", "date", "first_message_ts")


def as_list(value):
    if isinstance(value, list):
        return value
    try:
        import ast
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else [value]
    except (ValueError, SyntaxError):
        return [value]


def to_record(path, raw):
    doc = json.loads(raw)
    title = str(doc.get(doc.get("title_field_name", ""), "") or "")
    parts = []
    for field in as_list(doc.get("content_field_names", "[]")):
        value = doc.get(field)
        if value is None:
            continue
        parts.extend(str(v) for v in as_list(value)) if field == "messages" else parts.append(str(value))
    date = next((str(doc[f]) for f in DATE_FIELDS if doc.get(f)), "")
    rel = path.removeprefix("generated_data/sources/")
    return {"doc_id": doc["dataset_doc_uuid"], "source": rel.split("/", 1)[0], "path": rel,
            "title": title, "text": "\n".join(parts), "date": date}


def main(repo, out, part=0, parts=1):
    import glob
    import os
    done = set()
    for existing in [out, *glob.glob(out + ".part*")]:
        if os.path.exists(existing):
            with open(existing, encoding="utf-8") as fh:
                done |= {json.loads(line)["path"] for line in fh if line.endswith("\n")}
    print(f"resuming after {len(done)} documents", file=sys.stderr)
    target = out if parts == 1 else f"{out}.part{part}"
    names = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", "HEAD", "generated_data/sources/"],
                           capture_output=True, text=True, check=True).stdout.split("\n")
    names = [n for n in names if n.endswith(".json") and n.removeprefix("generated_data/sources/") not in done]
    size = -(-len(names) // parts)
    names = names[part * size:(part + 1) * size]
    proc = subprocess.Popen(["git", "-C", repo, "-c", "core.deltaBaseCacheLimit=2g", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    bad = 0
    with open(target, "a", encoding="utf-8") as fh:
        for i, name in enumerate(names):
            proc.stdin.write(f"HEAD:{name}\n".encode()); proc.stdin.flush()
            header = proc.stdout.readline().split()
            body = proc.stdout.read(int(header[2])); proc.stdout.read(1)
            try:
                fh.write(json.dumps(to_record(name, body), ensure_ascii=False) + "\n")
            except (ValueError, KeyError):
                bad += 1
            if i % 50000 == 0:
                print(i, file=sys.stderr, flush=True)
    proc.stdin.close(); proc.wait()
    print(f"exported {len(names) - bad} of {len(names)} remaining; unreadable {bad}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:5]))
