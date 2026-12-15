"""Scorer side: does the detector's evidence state the gold answer, when it isn't the gold documents?

    python -m bench.scorer.evidence QUESTIONS_JSONL CAUSES_JSONL DETECTOR_DETAILS_JSONL CORPUS_JSONL OUT_JSON
        --corpus-sha256 HASH

For each failed question the detector answered with evidence, the gold answer's facts are looked
for in the evidence documents and in the gold documents the same way: a fact is found in a file
when FACT_COVERAGE of its distinctive words (at least MIN_TERMS of them) fall within some
WINDOW-word stretch of that one file. Words differ between a fact and its source, so many facts
aren't found even in their gold documents; what counts is the comparison. An evidence file counts
as a near-duplicate of a gold file when NEAR_DUPLICATE of the evidence file's distinct words are in
the gold file.

The detector's details name documents by ID, not the excerpt its checker read, so this reads every
file of each cited ID in full: it measures full-document coverage, not what the checker saw.
Cited IDs with more than one file are counted.

Counts only, by group (evidence citing a gold document, or citing none): no IDs or text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter

FACT_COVERAGE = 0.6
MIN_TERMS = 3
WINDOW = 60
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
    """Whether FACT_COVERAGE of the terms fall within some WINDOW-word stretch of the text,
    trying every start (a rolling count of the terms in the window)."""
    if not terms:
        return False
    words = _words(text)
    need = FACT_COVERAGE * len(terms)
    counts: Counter = Counter(w for w in words[:WINDOW] if w in terms)
    if len(counts) >= need:
        return True
    for start in range(1, len(words) - WINDOW + 1):
        out, into = words[start - 1], words[start + WINDOW - 1]
        if out in terms:
            counts[out] -= 1
            if not counts[out]:
                del counts[out]
        if into in terms:
            counts[into] += 1
        if len(counts) >= need:
            return True
    return False


def evidence_share(evidence: str, gold: str) -> float:
    """The share of the evidence file's distinct words that are in the gold file."""
    e, g = set(_words(evidence)), set(_words(gold))
    return len(e & g) / len(e) if e else 0.0


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_files(corpus_path: str, wanted: set[str]) -> dict[str, list[str]]:
    """Every file's title and text for the wanted document IDs, one string per file."""
    files: dict[str, list[str]] = {}
    with open(corpus_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc.get("doc_id") not in wanted:
                continue
            title = doc.get("title", "")
            if not isinstance(doc.get("text"), str) or not isinstance(title, str):
                raise SystemExit(f"document {doc['doc_id']} has no text or a title that isn't text")
            files.setdefault(doc["doc_id"], []).append(f"{title}\n{doc['text']}")
    return files


def _list(q: dict, key: str) -> list:
    value = q.get(key)
    if not isinstance(value, list):
        raise SystemExit(f"question {q.get('question_id')} has no {key} list")
    return value


def compare(
    questions: list[dict], causes: list[dict], details: list[dict], files: dict[str, list[str]]
) -> dict:
    by_q = {q["question_id"]: q for q in questions}
    detail_of: dict[str, dict] = {}
    for d in details:
        if d["id"] in detail_of:
            raise SystemExit("two detector details for one question")
        detail_of[d["id"]] = d
    failed = [c for c in causes if c["cause"] is not None]
    undiagnosed = sum(c["id"] not in detail_of for c in failed)
    if undiagnosed:
        raise SystemExit(f"{undiagnosed} failed questions have no detector details")
    groups: dict[str, Counter] = {"cites gold": Counter(), "cites no gold": Counter()}
    for c in failed:
        evidence = set(detail_of[c["id"]].get("evidence") or [])
        q = by_q[c["question_id"]]
        gold = set(_list(q, "expected_doc_ids"))
        all_facts = _list(q, "answer_facts")
        if not evidence or not gold:
            continue
        g = groups["cites gold" if evidence & gold else "cites no gold"]
        g["questions"] += 1
        facts = [t for t in (fact_terms(f) for f in all_facts) if len(t) >= MIN_TERMS]
        g["facts_too_short_to_score"] += len(all_facts) - len(facts)
        if not facts:
            g["questions_with_no_scorable_fact"] += 1
            continue
        missing = (evidence | gold) - set(files)
        if missing:
            raise SystemExit(f"{len(missing)} documents aren't in the corpus; is it the sealed one?")
        g["evidence_ids_with_more_than_one_file"] += sum(len(files[d]) > 1 for d in evidence)
        ev_files = [f for d in sorted(evidence) for f in files[d]]
        gold_files = [f for d in sorted(gold) for f in files[d]]
        in_ev = sum(any(found_in(t, f) for f in ev_files) for t in facts)
        in_gold = sum(any(found_in(t, f) for f in gold_files) for t in facts)
        g["facts"] += len(facts)
        g["facts_found_in_evidence"] += in_ev
        g["facts_found_in_gold"] += in_gold
        g["evidence_finds_at_least_as_many"] += in_ev >= in_gold
        g["evidence_finds_none_where_gold_finds_some"] += in_ev == 0 < in_gold
        g["a_near_duplicate_of_a_gold_document"] += any(
            evidence_share(e, gf) >= NEAR_DUPLICATE
            for d in evidence - gold
            for e in files[d]
            for gf in gold_files
        )
    return {
        "method": {
            "fact_coverage": FACT_COVERAGE,
            "min_terms": MIN_TERMS,
            "window_words": WINDOW,
            "near_duplicate_share_of_evidence_words": NEAR_DUPLICATE,
            "text": "every file of each cited ID, in full (not the excerpt the checker saw)",
        },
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
    parser.add_argument("--corpus-sha256", required=True, help="the sealed corpus's hash")
    args = parser.parse_args(argv)
    actual = file_sha256(args.corpus)
    if actual != args.corpus_sha256:
        raise SystemExit(f"the corpus is {actual[:12]}, not the sealed {args.corpus_sha256[:12]}")
    questions, causes, details = _jsonl(args.questions), _jsonl(args.causes), _jsonl(args.details)
    by_q = {q["question_id"]: q for q in questions}
    wanted = {e for d in details for e in d.get("evidence") or []}
    wanted |= {
        g
        for c in causes
        if c["cause"] is not None
        for g in by_q[c["question_id"]].get("expected_doc_ids") or []
    }
    result = compare(questions, causes, details, load_files(args.corpus, wanted))
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
