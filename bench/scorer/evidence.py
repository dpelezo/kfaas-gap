"""Scorer side: does the detector's evidence state the gold answer, when it isn't the gold documents?

    python -m bench.scorer.evidence QUESTIONS_JSONL CAUSES_JSONL DETECTOR_DETAILS_JSONL CORPUS_JSONL OUT_JSON

For each failed question the detector answered with evidence, the gold answer's facts are looked
for in the evidence documents and in the gold documents the same way: a fact is found in a text
when FACT_COVERAGE of its distinctive words fall within one WINDOW-word stretch. Words differ
between a fact and its source, so many facts aren't found even in their gold documents; what
counts is the comparison. An evidence document that shares NEAR_DUPLICATE of its distinct words
with a gold document is counted as a near-duplicate of it.

Counts only, by group (evidence citing a gold document, or citing none): no IDs or text.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

FACT_COVERAGE = 0.6
WINDOW = 60
STEP = 10
NEAR_DUPLICATE = 0.8
_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = (
    "a an and are as at be by for from has have how in is it its of on or that the this to was were "
    "what when which who why will with"
)
_STOP = frozenset(_STOP_WORDS.split())


def _words(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD.finditer(text)]


def fact_terms(fact: str) -> set[str]:
    return {w for w in _words(fact) if w not in _STOP and len(w) > 2}


def found_in(terms: set[str], text: str) -> bool:
    """Whether FACT_COVERAGE of the terms fall within one WINDOW-word stretch of the text."""
    if not terms:
        return False
    words = _words(text)
    need = FACT_COVERAGE * len(terms)
    for start in range(0, max(len(words) - WINDOW, 0) + 1, STEP):
        if len(terms & set(words[start : start + WINDOW])) >= need:
            return True
    return False


def overlap(a: str, b: str) -> float:
    """Shared distinct words over the smaller document's distinct words."""
    x, y = set(_words(a)), set(_words(b))
    return len(x & y) / min(len(x), len(y)) if x and y else 0.0


def load_texts(corpus_path: str, wanted: set[str]) -> dict[str, str]:
    """Title and text of the wanted document IDs (every file of an ID, joined)."""
    texts: dict[str, list[str]] = {}
    with open(corpus_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc["doc_id"] in wanted:
                texts.setdefault(doc["doc_id"], []).append(
                    f"{doc.get('title') or ''}\n{doc.get('text') or ''}"
                )
    return {d: "\n".join(parts) for d, parts in texts.items()}


def compare(questions: list[dict], causes: list[dict], details: list[dict], texts: dict[str, str]) -> dict:
    by_q = {q["question_id"]: q for q in questions}
    detail_of = {d["id"]: d for d in details}
    groups: dict[str, Counter] = {"cites gold": Counter(), "cites no gold": Counter()}
    for c in causes:
        if c["cause"] is None or c["id"] not in detail_of:
            continue
        evidence = set(detail_of[c["id"]].get("evidence") or [])
        q = by_q[c["question_id"]]
        gold = set(q.get("expected_doc_ids") or [])
        facts = [fact_terms(f) for f in q.get("answer_facts") or []]
        facts = [f for f in facts if len(f) >= 3]
        if not evidence or not gold or not facts:
            continue
        missing = (evidence | gold) - set(texts)
        if missing:
            raise SystemExit(f"{len(missing)} documents aren't in the corpus; is it the sealed one?")
        g = groups["cites gold" if evidence & gold else "cites no gold"]
        g["questions"] += 1
        ev_text = "\n".join(texts[d] for d in sorted(evidence))
        gold_text = "\n".join(texts[d] for d in sorted(gold))
        in_ev = sum(found_in(f, ev_text) for f in facts)
        in_gold = sum(found_in(f, gold_text) for f in facts)
        g["facts"] += len(facts)
        g["facts_found_in_evidence"] += in_ev
        g["facts_found_in_gold"] += in_gold
        g["evidence_finds_at_least_as_many"] += in_ev >= in_gold
        g["evidence_finds_none_where_gold_finds_some"] += in_ev == 0 < in_gold
        g["a_near_duplicate_of_a_gold_document"] += any(
            overlap(texts[e], texts[d]) >= NEAR_DUPLICATE for e in evidence - gold for d in gold
        )
    return {
        "method": {"fact_coverage": FACT_COVERAGE, "window_words": WINDOW, "near_duplicate": NEAR_DUPLICATE},
        "groups": {k: dict(v) for k, v in groups.items()},
    }


def _jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Does the detector's evidence state the gold answer?")
    parser.add_argument("questions")
    parser.add_argument("causes")
    parser.add_argument("details")
    parser.add_argument("corpus")
    parser.add_argument("out")
    args = parser.parse_args(argv)
    questions, causes, details = _jsonl(args.questions), _jsonl(args.causes), _jsonl(args.details)
    by_q = {q["question_id"]: q for q in questions}
    wanted = {e for d in details for e in d.get("evidence") or []}
    wanted |= {
        g
        for c in causes
        if c["cause"] is not None
        for g in by_q[c["question_id"]].get("expected_doc_ids") or []
    }
    result = compare(questions, causes, details, load_texts(args.corpus, wanted))
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
