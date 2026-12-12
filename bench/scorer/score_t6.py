"""Scorer side, test T6: does the duplicate finder pair the Conflicting questions' documents?

Rule fixed before the run: a Conflicting question counts as found if at least two of its
gold documents fall in the same near-duplicate group. Pass: at least 16 of 20.
Reported for all 20 and for the held-out 14 separately.
"""

import json
import sys
from collections import defaultdict


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def main(answer_key_dir, pairs_path):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in read_jsonl(pairs_path):
        parent[find(p["a"])] = find(p["b"])
    with open(f"{answer_key_dir}/split.json", encoding="utf-8") as fh:
        split = json.load(fh)["questions"]
    split_by_original = {v["question_id"]: v["split"] for v in split.values()}
    results = defaultdict(list)
    for q in read_jsonl(f"{answer_key_dir}/questions.jsonl"):
        if q["question_type"] != "conflicting_info":
            continue
        docs = q["expected_doc_ids"]
        roots = defaultdict(int)
        for d in docs:
            if d in parent:
                roots[find(d)] += 1
        found = any(n >= 2 for n in roots.values())
        results["all"].append(found)
        results[split_by_original[q["question_id"]]].append(found)
        print(f"{q['question_id']} docs={len(docs)} found={found}")
    for name in ("all", "held_out", "tuning"):
        r = results[name]
        print(f"{name}: {sum(r)}/{len(r)}")
    print("PASS" if sum(results["all"]) >= 16 else "FAIL", "(bar: 16 of 20)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
