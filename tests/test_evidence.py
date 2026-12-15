import json

import pytest
from bench.scorer.evidence import compare, fact_terms, found_in, load_texts, main, overlap

FACT = "The freeze starts on Friday 2026-04-06 for eu-central-1 rollout"
GOLD = (
    "notes " * 30 + "Heads up: the rollout freeze for eu-central-1 starts Friday 2026-04-06." + " more" * 30
)
COPY = "A copy. Heads up: the rollout freeze for eu-central-1 starts Friday 2026-04-06." + " more" * 30
OTHER = "Lunch menu for the offsite: tacos, salads and coffee." * 3


def test_a_fact_is_found_when_most_of_its_words_sit_together():
    terms = fact_terms(FACT)
    assert "the" not in terms
    assert found_in(terms, GOLD)
    assert not found_in(terms, OTHER)
    assert not found_in(set(), GOLD)


def test_overlap_of_distinct_words():
    assert overlap("a b c", "a b c d") == 1.0
    assert overlap("a b", "c d") == 0.0
    assert overlap("", "a") == 0.0


def _setup():
    questions = [
        {"question_id": "qst_1", "expected_doc_ids": ["g1"], "answer_facts": [FACT]},
        {"question_id": "qst_2", "expected_doc_ids": ["g1"], "answer_facts": [FACT]},
        {"question_id": "qst_3", "expected_doc_ids": ["g1"], "answer_facts": [FACT]},
        {"question_id": "qst_4", "expected_doc_ids": ["g1"], "answer_facts": [FACT]},
    ]
    causes = [{"question_id": f"qst_{i}", "id": f"q_{i}", "cause": "retrieval"} for i in (1, 2, 3)] + [
        {"question_id": "qst_4", "id": "q_4", "cause": None}
    ]
    details = [
        {"id": "q_1", "evidence": ["g1"]},  # cites the gold
        {"id": "q_2", "evidence": ["copy"]},  # a near-duplicate stating the fact
        {"id": "q_3", "evidence": ["other"]},  # states nothing
        {"id": "q_4", "evidence": ["other"]},  # passed: left out
    ]
    texts = {"g1": GOLD, "copy": COPY, "other": OTHER}
    return questions, causes, details, texts


def test_evidence_is_compared_with_the_gold_documents():
    groups = compare(*_setup())["groups"]
    assert groups["cites gold"]["questions"] == 1
    no_gold = groups["cites no gold"]
    assert no_gold["questions"] == 2
    assert no_gold["facts_found_in_gold"] == 2
    assert no_gold["facts_found_in_evidence"] == 1
    assert no_gold["evidence_finds_at_least_as_many"] == 1
    assert no_gold["evidence_finds_none_where_gold_finds_some"] == 1
    assert no_gold["a_near_duplicate_of_a_gold_document"] == 1


def test_a_document_missing_from_the_corpus_is_refused():
    questions, causes, details, texts = _setup()
    del texts["copy"]
    with pytest.raises(SystemExit, match="aren't in the corpus"):
        compare(questions, causes, details, texts)


def test_main_reads_only_the_needed_documents_and_writes_no_ids(tmp_path):
    questions, causes, details, texts = _setup()
    corpus = [{"doc_id": d, "path": f"p/{d}.json", "title": "", "text": t} for d, t in texts.items()]
    corpus.append({"doc_id": "unused", "path": "p/u.json", "title": "", "text": "x"})
    for name, data in (("q", questions), ("c", causes), ("d", details), ("corpus", corpus)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    assert set(load_texts(str(tmp_path / "corpus.jsonl"), {"g1", "other"})) == {"g1", "other"}
    out = tmp_path / "out.json"
    main([str(tmp_path / f"{n}.jsonl") for n in ("q", "c", "d", "corpus")] + [str(out)])
    text = out.read_text()
    assert json.loads(text)["groups"]["cites no gold"]["questions"] == 2
    assert "q_" not in text
    assert "g1" not in text
