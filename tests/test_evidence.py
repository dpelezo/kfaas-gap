import json

import pytest
from bench.scorer.evidence import (
    compare,
    evidence_share,
    fact_terms,
    file_sha256,
    found_in,
    load_files,
    main,
)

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


def test_every_window_start_is_tried():
    terms = {"alpha", "beta", "gamma"}
    # 61 words: only the window of words 2 to 61 holds two of the three terms (60% needs 1.8)
    text = " ".join(["alpha"] + ["x"] * 58 + ["beta", "gamma"])
    assert found_in(terms, text)
    assert not found_in(terms, " ".join(["alpha"] + ["x"] * 59 + ["gamma"]))


def test_the_share_is_of_the_evidence_file_s_words():
    assert evidence_share("a b c", "a b c d") == 1.0
    assert evidence_share("a b c d e f g h i j", "a b") == 0.2  # a short gold file inside a long one
    assert evidence_share("", "a") == 0.0


def _setup():
    questions = [
        {"question_id": f"qst_{i}", "expected_doc_ids": ["g1"], "answer_facts": [FACT, "Yes."]}
        for i in (1, 2, 3, 4)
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
    files = {"g1": [GOLD], "copy": [COPY], "other": [OTHER]}
    return questions, causes, details, files


def test_evidence_is_compared_with_the_gold_documents():
    result = compare(*_setup())
    groups = result["groups"]
    assert groups["cites gold"]["questions"] == 1
    no_gold = groups["cites no gold"]
    assert no_gold["questions"] == 2
    assert no_gold["facts"] == 2
    assert no_gold["facts_too_short_to_score"] == 2  # "Yes." has no distinctive words
    assert no_gold["facts_found_in_gold"] == 2
    assert no_gold["facts_found_in_evidence"] == 1
    assert no_gold["evidence_finds_at_least_as_many"] == 1
    assert no_gold["evidence_finds_none_where_gold_finds_some"] == 1
    assert no_gold["a_near_duplicate_of_a_gold_document"] == 1
    assert "not the excerpt" in result["method"]["text"]


def test_facts_split_across_two_files_are_not_found():
    questions, causes, details, files = _setup()
    # three of the fact's six terms in each file: enough together, not in either alone
    files["g1"] = ["Heads up: the rollout freeze starts", "for eu-central-1 on Friday 2026-04-06."]
    groups = compare(questions, causes, details, files)["groups"]
    assert groups["cites gold"]["facts_found_in_evidence"] == 0
    assert groups["cites gold"]["evidence_ids_with_more_than_one_file"] == 1


def test_questions_with_no_scorable_fact_are_counted():
    questions, causes, details, files = _setup()
    for q in questions:
        q["answer_facts"] = ["Yes."]
    groups = compare(questions, causes, details, files)["groups"]
    assert groups["cites no gold"]["questions_with_no_scorable_fact"] == 2
    assert "facts" not in groups["cites no gold"]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda q, c, d, f: f.pop("copy"), "aren't in the corpus"),
        (lambda q, c, d, f: d.append({"id": "q_1", "evidence": []}), "two detector details"),
        (lambda q, c, d, f: d.pop(2), "have no detector details"),
        (lambda q, c, d, f: q[0].pop("answer_facts"), "no answer_facts list"),
        (lambda q, c, d, f: q[0].update(expected_doc_ids=None), "no expected_doc_ids list"),
    ],
)
def test_bad_inputs_are_refused(change, error):
    questions, causes, details, files = _setup()
    change(questions, causes, details, files)
    with pytest.raises(SystemExit, match=error):
        compare(questions, causes, details, files)


def _write(tmp_path, corpus=None):
    questions, causes, details, files = _setup()
    corpus = corpus or [
        {"doc_id": d, "path": f"p/{d}.json", "title": "", "text": t} for d, ts in files.items() for t in ts
    ] + [{"doc_id": "unused", "path": "p/u.json", "title": "", "text": "x"}]
    for name, data in (("q", questions), ("c", causes), ("d", details), ("corpus", corpus)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    return [str(tmp_path / f"{n}.jsonl") for n in ("q", "c", "d", "corpus")]


def test_main_checks_the_seal_reads_only_needed_files_and_writes_no_ids(tmp_path):
    paths = _write(tmp_path)
    assert set(load_files(paths[3], {"g1", "other"})) == {"g1", "other"}
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit, match="not the sealed"):
        main([*paths, str(out), "--corpus-sha256", "0" * 64])
    main([*paths, str(out), "--corpus-sha256", file_sha256(paths[3])])
    text = out.read_text()
    assert json.loads(text)["groups"]["cites no gold"]["questions"] == 2
    assert "q_" not in text
    assert "g1" not in text


def test_a_document_without_text_is_refused(tmp_path):
    corpus = [{"doc_id": "g1", "path": "p/g1.json", "title": "", "text": None}]
    paths = _write(tmp_path, corpus)
    with pytest.raises(SystemExit, match="document g1 has no text"):
        load_files(paths[3], {"g1"})
