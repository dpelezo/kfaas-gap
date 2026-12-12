"""The system side never reads the answer key.

Two checks over system code (src/ and bench/system/):
1. No file mentions answer-key files or gold fields (any text file, including C and YAML).
2. No Python file imports the scorer, however the import is written (checked on the parsed code).
The scorer lives in bench/scorer/ only.
"""

from __future__ import annotations

import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
SYSTEM_DIRS = [ROOT / "src", ROOT / "bench" / "system"]
TEXT_SUFFIXES = {
    ".py",
    ".pyi",
    ".toml",
    ".json",
    ".jsonl",
    ".sh",
    ".md",
    ".c",
    ".h",
    ".yml",
    ".yaml",
    ".cfg",
    ".txt",
}
FORBIDDEN = re.compile(
    r"answer[-_]key|(?<!public_)questions\.jsonl|extra_questions|gold_answer|answer_facts|expected_doc_ids"
    r"|question_type|split\.json|bench\.scorer|from\s+scorer|import\s+scorer"
)


def system_files(suffixes: set[str]):
    for base in SYSTEM_DIRS:
        yield from (p for p in base.rglob("*") if p.is_file() and p.suffix in suffixes)


def text_violations(text: str) -> list[str]:
    return [f"{n}: {line.strip()}" for n, line in enumerate(text.splitlines(), 1) if FORBIDDEN.search(line)]


def import_violations(source: str) -> list[str]:
    """Imports of the scorer: `bench.scorer...`, `from bench import scorer`, relative `scorer`."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names = [module] + [f"{module}.{a.name}" if module else a.name for a in node.names]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if "scorer" in parts:
                found.append(f"{node.lineno}: imports {name}")
    return found


def test_system_code_never_mentions_the_answer_key():
    hits = []
    for path in system_files(TEXT_SUFFIXES):
        hits += [f"{path.relative_to(ROOT)}:{h}" for h in text_violations(path.read_text(encoding="utf-8"))]
    assert not hits, "system code mentions the answer key:\n" + "\n".join(hits)


def test_system_code_never_imports_the_scorer():
    hits = []
    for path in system_files({".py", ".pyi"}):
        hits += [f"{path.relative_to(ROOT)}:{h}" for h in import_violations(path.read_text(encoding="utf-8"))]
    assert not hits, "system code imports the scorer:\n" + "\n".join(hits)


def test_the_text_rule_catches_violations():
    assert text_violations('open("answer-key/questions.jsonl")')
    assert text_violations("row['expected_doc_ids']")
    assert text_violations('const char *p = "gold_answer";')
    assert not text_violations('open("system/public_questions.jsonl")')


def test_the_import_rule_catches_every_spelling():
    for source in [
        "import bench.scorer.make_split",
        "from bench import scorer",
        "from bench.scorer import make_split",
        "from .scorer import x",
        "import scorer as s",
    ]:
        assert import_violations(source), source
    assert not import_violations("from kfaas_gaps import keyword_index\nimport json")
