"""Scorer side, test T6: does the duplicate finder pair the Conflicting questions' documents?

Rule fixed before the run: a Conflicting question counts as found if at least two distinct
gold files fall in the same near-duplicate group. Pass: at least 16 of 20. Scored only on a
complete run: all 20 Conflicting questions must be present. Groups are keyed by file path,
because some document IDs belong to more than one file, and credit needs two distinct gold
IDs in one group. Only a finished duplicate run counts: its summary file must exist and match.

Run from the repo root: python -m bench.scorer.score_t6 ANSWER_KEY_DIR PAIRS_FILE
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

from bench.scorer.stats import fmt

EXPECTED_QUESTIONS = 20
BAR = 16


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def score(questions, splits, pairs):
    """Returns ({question_id: found}, {split: [found, ...]}). Raises on an incomplete run."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    paths_by_id: dict[str, set[str]] = defaultdict(set)
    for p in pairs:
        parent[find(p["a_path"])] = find(p["b_path"])
        paths_by_id[p["a"]].add(p["a_path"])
        paths_by_id[p["b"]].add(p["b_path"])
    conflicting = [q for q in questions if q["question_type"] == "conflicting_info"]
    distinct = {q["question_id"] for q in conflicting}
    if len(conflicting) != EXPECTED_QUESTIONS or len(distinct) != EXPECTED_QUESTIONS:
        raise SystemExit(
            f"expected {EXPECTED_QUESTIONS} distinct Conflicting questions, "
            f"found {len(conflicting)} rows with {len(distinct)} distinct ids"
        )
    found_by_q: dict[str, bool] = {}
    by_split: dict[str, list[bool]] = defaultdict(list)
    for q in conflicting:
        ids_per_group: dict[str, set[str]] = defaultdict(set)
        for doc_id in set(q["expected_doc_ids"]):
            for path in paths_by_id.get(doc_id, ()):
                ids_per_group[find(path)].add(doc_id)
        found = any(len(ids) >= 2 for ids in ids_per_group.values())
        found_by_q[q["question_id"]] = found
        by_split["all"].append(found)
        by_split[splits[q["question_id"]]].append(found)
    return found_by_q, by_split


def main(answer_key_dir, pairs_path):
    questions = read_jsonl(f"{answer_key_dir}/questions.jsonl")
    with open(f"{answer_key_dir}/split.json", encoding="utf-8") as fh:
        splits = {v["question_id"]: v["split"] for v in json.load(fh)["questions"].values()}
    pairs = read_jsonl(pairs_path)
    summary_path = pairs_path + ".summary.json"
    try:
        with open(summary_path, encoding="utf-8") as fh:
            summary = json.load(fh)
    except FileNotFoundError:
        raise SystemExit(f"{summary_path} is missing: the duplicate run didn't finish") from None
    if summary["pairs_kept"] != len(pairs):
        raise SystemExit(f"{pairs_path} has {len(pairs)} pairs but its summary says {summary['pairs_kept']}")
    found_by_q, by_split = score(questions, splits, pairs)
    for qid, found in sorted(found_by_q.items()):
        print(f"{qid} found={found}")
    for name in ("all", "held_out", "tuning"):
        r = by_split[name]
        print(f"{name}: {fmt(sum(r), len(r))}")
    total = sum(by_split["all"])
    print("PASS" if total >= BAR else "FAIL", f"(bar: {BAR} of {EXPECTED_QUESTIONS})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
