"""Scorer side: the agent's answers (opaque ids) as the benchmark evaluator's input file.

    python -m bench.scorer.to_evaluator ANSWER_KEY_DIR ANSWERS_JSONL OUT_JSONL

Each output row is {"question_id", "answer", "document_ids"}, the evaluator's answer format.
Unknown or repeated opaque ids are refused.
"""

from __future__ import annotations

import json
import os
import sys


def convert(split_path: str, answers_path: str, out_path: str) -> int:
    with open(split_path, encoding="utf-8") as fh:
        mapping = json.load(fh)["questions"]
    seen: set[str] = set()
    rows = []
    with open(answers_path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            row = json.loads(line)
            opaque = row["id"]
            if opaque not in mapping:
                raise SystemExit(
                    f"{answers_path} line {n}: unknown id {opaque} (made with another split key?)"
                )
            if opaque in seen:
                raise SystemExit(f"{answers_path} line {n}: id {opaque} appears twice")
            seen.add(opaque)
            rows.append(
                {
                    "question_id": mapping[opaque]["question_id"],
                    "answer": row["answer"],
                    "document_ids": row["document_ids"],
                }
            )
    with open(out_path + ".tmp", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(out_path + ".tmp", out_path)
    return len(rows)


def main(answer_key_dir: str, answers_path: str, out_path: str) -> None:
    n = convert(f"{answer_key_dir}/split.json", answers_path, out_path)
    print(f"wrote {n} answers for the evaluator to {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
