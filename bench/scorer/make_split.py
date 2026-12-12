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


def make_split(answer_key_dir: str, system_dir: str) -> dict[str, dict]:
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
    _write_json_lines(public_path + ".tmp", public)
    with open(split_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump({"seed": SEED, "tuning_share": TUNING_SHARE, "questions": mapping}, fh, indent=1)
    os.replace(public_path + ".tmp", public_path)
    os.replace(split_path + ".tmp", split_path)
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
