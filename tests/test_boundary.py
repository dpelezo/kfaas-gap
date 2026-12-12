"""The system side never reads the answer key.

System code (src/ and bench/system/) must not mention answer-key files or gold fields,
and must not import the scorer. The scorer lives in bench/scorer/ only.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
SYSTEM_DIRS = [ROOT / "src", ROOT / "bench" / "system"]
FORBIDDEN = re.compile(
    r"answer[-_]key|(?<!public_)questions\.jsonl|extra_questions|gold_answer|answer_facts|expected_doc_ids"
    r"|question_type|split\.json|bench\.scorer|from\s+scorer|import\s+scorer"
)


def system_files():
    for base in SYSTEM_DIRS:
        yield from (
            p for p in base.rglob("*") if p.is_file() and p.suffix in {".py", ".toml", ".json", ".sh", ".md"}
        )


def test_system_code_never_touches_the_answer_key():
    hits = []
    for path in system_files():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if FORBIDDEN.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not hits, "system code mentions the answer key:\n" + "\n".join(hits)


def test_the_rule_catches_a_violation(tmp_path):
    assert FORBIDDEN.search('open("answer-key/questions.jsonl")')
    assert FORBIDDEN.search("row['expected_doc_ids']")
    assert not FORBIDDEN.search('open("system/public_questions.jsonl")')
