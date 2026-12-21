"""Scorer side: make the tuning/held-out split and the system-visible question file.

Reads the answer key and a secret key (SPLIT_KEY, 64+ hex characters, kept as a repo secret
and never committed). Writes:
- <system_dir>/public_questions.jsonl: {"id", "question", "split"}. Each id is an HMAC of the
  benchmark's question id under the secret key, and rows are ordered by id. Without the key,
  neither the ids nor the order can be linked to question numbers, so the system side can't
  infer a question's type from them.
- <answer_key_dir>/split.json: opaque id -> original id, question type and split (scorer only).

Which questions are tuning or held-out comes from the fixed SEED (stratified per type). With
the same key, a rebuild (for example in CI) produces the same files byte for byte. The split
is made once: if split.json exists, a rebuild must reproduce it exactly, or it is refused.
Files are written to temporary names first, and split.json (the marker) last.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
import re
import sys
from collections import defaultdict

SEED = 20261212
TUNING_SHARE = 0.30
ID_SCHEME = "hmac-sha256/12"


def read_key(env: str = "SPLIT_KEY") -> bytes:
    """The secret key from the environment: at least 64 hex characters (32 bytes)."""
    value = os.environ.get(env, "").strip()
    if not re.fullmatch(r"(?:[0-9a-fA-F]{2}){32,}", value):
        raise SystemExit(f"set {env} to an even number of hex characters, at least 64 (openssl rand -hex 32)")
    return bytes.fromhex(value)


def opaque_id(key: bytes, question_id: str) -> str:
    return "q_" + hmac.new(key, question_id.encode(), hashlib.sha256).hexdigest()[:12]


def assign_split(rows: list[dict]) -> dict[str, str]:
    rng = random.Random(SEED)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row)
    split: dict[str, str] = {}
    for qtype in sorted(by_type):
        group = sorted(by_type[qtype], key=lambda r: r["question_id"])
        rng.shuffle(group)
        n_tune = round(len(group) * TUNING_SHARE)
        for i, row in enumerate(group):
            split[row["question_id"]] = "tuning" if i < n_tune else "held_out"
    return split


def _write_json_lines(path: str, items: list[dict]) -> None:
    # "\n" on every system, so the recorded hash matches the file
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")


def _separate(answer_key_dir: str, system_dir: str) -> None:
    key, system = os.path.realpath(answer_key_dir), os.path.realpath(system_dir)
    if key == system or key.startswith(system + os.sep) or system.startswith(key + os.sep):
        raise SystemExit("the answer-key and system folders must be separate, not the same or nested")


def build(rows: list[dict], key: bytes) -> tuple[dict, list[dict]]:
    """(split.json content, public rows), deterministic for a given key."""
    ids = [row["question_id"] for row in rows]
    repeated = sorted({q for q in ids if ids.count(q) > 1})
    if repeated:
        raise SystemExit(
            f"the answer key repeats question ids {repeated[:3]}; fix the answer key, not the key"
        )
    split = assign_split(rows)
    mapping: dict[str, dict] = {}
    for row in rows:
        qid = row["question_id"]
        opaque = opaque_id(key, qid)
        if opaque in mapping:
            raise SystemExit(f"two questions share the opaque id {opaque}; use another key")
        mapping[opaque] = {"question_id": qid, "question_type": row["question_type"], "split": split[qid]}
    by_id = {row["question_id"]: row for row in rows}
    public = [
        {"id": opaque, "question": by_id[m["question_id"]]["question"], "split": m["split"]}
        for opaque, m in sorted(mapping.items())
    ]
    public_text = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in public)
    content = {
        "seed": SEED,
        "tuning_share": TUNING_SHARE,
        "id_scheme": ID_SCHEME,
        # the public file's exact bytes: a rebuild can't publish different wording under the same ids
        "public_sha256": hashlib.sha256(public_text.encode()).hexdigest(),
        "questions": dict(sorted(mapping.items())),
    }
    return content, public


def make_split(answer_key_dir: str, system_dir: str, key: bytes) -> dict[str, dict]:
    """Make the split, or rebuild it identically. A lock file keeps two runs apart; the public
    file is published first and split.json (the marker) last."""
    _separate(answer_key_dir, system_dir)
    split_path = f"{answer_key_dir}/split.json"
    public_path = f"{system_dir}/public_questions.jsonl"
    lock = f"{answer_key_dir}/split.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(
            f"{lock} exists: another split is running, or one crashed (then delete the lock)"
        ) from None
    try:
        with open(f"{answer_key_dir}/questions.jsonl", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        content, public = build(rows, key)
        if os.path.exists(split_path):
            with open(split_path, encoding="utf-8") as fh:
                existing = json.load(fh)
            if existing.get("id_scheme") != ID_SCHEME:
                raise SystemExit(
                    "split.json was made with an older id scheme (random ids, no key); move it and the "
                    "public file aside, and any outputs keyed by its ids, then make the split with a key"
                )
            if existing != content:
                if {k for k in content | existing if existing.get(k) != content.get(k)} == {"public_sha256"}:
                    raise SystemExit(
                        "split.json exists with the same ids and splits but other question wording; the "
                        "key is right, so restore the answer key's original questions.jsonl"
                    )
                raise SystemExit(
                    "split.json exists and this key and answer key don't reproduce it; the split is made "
                    "once (use the key it was made with, and the original questions.jsonl)"
                )
        public_tmp, split_tmp = f"{public_path}.tmp", f"{split_path}.tmp"
        try:
            _write_json_lines(public_tmp, public)
            with open(split_tmp, "w", encoding="utf-8") as fh:
                json.dump(content, fh, indent=1)
            os.replace(public_tmp, public_path)
            os.replace(split_tmp, split_path)  # the marker, last
        finally:
            for tmp in (public_tmp, split_tmp):
                if os.path.exists(tmp):
                    os.unlink(tmp)
    finally:
        os.close(lock_fd)
        os.unlink(lock)
    return content["questions"]


def main(answer_key_dir: str, system_dir: str) -> None:
    mapping = make_split(answer_key_dir, system_dir, read_key())
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for m in mapping.values():
        counts[m["question_type"]][m["split"] == "held_out"] += 1
    for qtype, (tune, held) in sorted(counts.items()):
        print(f"{qtype:26} tuning {tune:3}  held-out {held:3}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
