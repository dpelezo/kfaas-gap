"""Scorer side: make the tuning/held-out split and the system-visible question file. Run once.

Reads the answer key. Writes:
- <system_dir>/public_questions.jsonl: {"id", "question", "split"} with new random ids, in an
  order drawn from system randomness. Neither the ids nor the order can be reproduced from
  anything in the repo, so the system side can't infer a question's type from them.
- <answer_key_dir>/split.json: opaque id -> original id, question type and split (scorer only).

Which questions are tuning or held-out comes from the fixed SEED (stratified per type), so the
split itself is reproducible. split.json is written last and marks a finished split; both files
are written to temporary names first, so a failed run leaves nothing that blocks a retry.
"""

from __future__ import annotations

import json
import os
import random
import secrets
import sys
from collections import defaultdict

SEED = 20261212
TUNING_SHARE = 0.30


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
    with open(path, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")


def _separate(answer_key_dir: str, system_dir: str) -> None:
    key, system = os.path.realpath(answer_key_dir), os.path.realpath(system_dir)
    if key == system or key.startswith(system + os.sep) or system.startswith(key + os.sep):
        raise SystemExit("the answer-key and system folders must be separate, not the same or nested")


def make_split(answer_key_dir: str, system_dir: str) -> dict[str, dict]:
    _separate(answer_key_dir, system_dir)
    split_path = f"{answer_key_dir}/split.json"
    public_path = f"{system_dir}/public_questions.jsonl"
    if os.path.exists(split_path):
        raise SystemExit("split.json already exists; the split is made once and never remade")
    with open(f"{answer_key_dir}/questions.jsonl", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    split = assign_split(rows)
    order = list(rows)
    secrets.SystemRandom().shuffle(order)
    mapping: dict[str, dict] = {}
    public: list[dict] = []
    for row in order:
        opaque = "q_" + secrets.token_hex(6)
        while opaque in mapping:
            opaque = "q_" + secrets.token_hex(6)
        qid = row["question_id"]
        mapping[opaque] = {"question_id": qid, "question_type": row["question_type"], "split": split[qid]}
        public.append({"id": opaque, "question": row["question"], "split": split[qid]})
    run = secrets.token_hex(4)  # unique temp names, so two runs never share a file
    public_tmp, split_tmp = f"{public_path}.{run}.tmp", f"{split_path}.{run}.tmp"
    try:
        _write_json_lines(public_tmp, public)
        with open(split_tmp, "w", encoding="utf-8") as fh:
            json.dump({"seed": SEED, "tuning_share": TUNING_SHARE, "questions": mapping}, fh, indent=1)
        try:
            os.link(split_tmp, split_path)  # atomic: only one run can create the marker
        except FileExistsError:
            raise SystemExit("another run made the split first; the split is made once") from None
        os.replace(public_tmp, public_path)
    finally:
        for tmp in (public_tmp, split_tmp):
            if os.path.exists(tmp):
                os.unlink(tmp)
    return mapping


def main(answer_key_dir: str, system_dir: str) -> None:
    mapping = make_split(answer_key_dir, system_dir)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for m in mapping.values():
        counts[m["question_type"]][m["split"] == "held_out"] += 1
    for qtype, (tune, held) in sorted(counts.items()):
        print(f"{qtype:26} tuning {tune:3}  held-out {held:3}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
