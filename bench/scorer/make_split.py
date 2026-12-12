"""Scorer side: make the tuning/held-out split and the system-visible question file.

Reads the answer key. Writes:
- <answer_key>/split.json: opaque id -> original id, question type, split (scorer only)
- <system_dir>/public_questions.jsonl: {"id", "question", "split"} in shuffled order, with new
  random ids, so the system side can't infer a question's type from its id or position.
"""

import json
import random
import secrets
import sys
from collections import defaultdict

SEED = 20261212
TUNING_SHARE = 0.30


def main(answer_key_dir, system_dir):
    import os

    if os.path.exists(f"{answer_key_dir}/split.json"):
        sys.exit("split.json already exists; the split is made once and never remade")
    with open(f"{answer_key_dir}/questions.jsonl", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    rng = random.Random(SEED)
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row)
    split = {}
    for qtype in sorted(by_type):
        group = sorted(by_type[qtype], key=lambda r: r["question_id"])
        rng.shuffle(group)
        n_tune = round(len(group) * TUNING_SHARE)
        for i, row in enumerate(group):
            split[row["question_id"]] = "tuning" if i < n_tune else "held_out"
    order = sorted(rows, key=lambda r: r["question_id"])
    rng.shuffle(order)
    mapping, public = {}, []
    for row in order:
        opaque = "q_" + secrets.token_hex(6)
        mapping[opaque] = {
            "question_id": row["question_id"],
            "question_type": row["question_type"],
            "split": split[row["question_id"]],
        }
        public.append({"id": opaque, "question": row["question"], "split": split[row["question_id"]]})
    with open(f"{answer_key_dir}/split.json", "w", encoding="utf-8") as fh:
        json.dump({"seed": SEED, "tuning_share": TUNING_SHARE, "questions": mapping}, fh, indent=1)
    with open(f"{system_dir}/public_questions.jsonl", "w", encoding="utf-8") as fh:
        for item in public:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    counts = defaultdict(lambda: [0, 0])
    for m in mapping.values():
        counts[m["question_type"]][m["split"] == "held_out"] += 1
    for qtype, (tune, held) in sorted(counts.items()):
        print(f"{qtype:26} tuning {tune:3}  held-out {held:3}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
