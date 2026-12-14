import json
from dataclasses import dataclass

import numpy as np
import pytest
from bench.scorer.reach import (
    best_docs,
    best_of,
    bucket,
    check_shards,
    keyword_ranks,
    main,
    summarise,
    vector_ranks,
    worst_rank,
)

CORPUS = "c" * 64
MODEL = "m" * 64


def _shard(folder, i, vectors, docs, *, shards=2, limit=0, corpus=CORPUS, model=MODEL):
    np.save(folder / f"shard-{i}.f16.npy", np.asarray(vectors, dtype=np.float16))
    (folder / f"shard-{i}.chunks.jsonl").write_text("".join(json.dumps({"doc_id": d}) + "\n" for d in docs))
    summary = {"shard": i, "shards": shards, "limit": limit, "corpus_sha256": corpus, "model_sha256": model}
    (folder / f"shard-{i}.summary.json").write_text(json.dumps(summary))
    return str(folder / f"shard-{i}")


def test_documents_rank_by_their_best_chunk_across_shards(tmp_path):
    a = _shard(tmp_path, 0, [[1, 0], [0.5, 0.5]], ["d1", "d2"])
    b = _shard(tmp_path, 1, [[0.9, 0.1], [0, 1]], ["d2", "d3"])
    (ranks,) = vector_ranks(np.array([[1.0, 0.0]]), [a, b])
    assert ranks == {"d1": 1, "d2": 2, "d3": 3}


def test_many_chunks_of_one_document_cant_crowd_out_another():
    scores = np.array([0.9] * 50 + [0.8])
    docs = np.array(["big"] * 50 + ["small"])
    assert best_docs(scores, docs, keep=2) == [(pytest.approx(0.9), "big"), (pytest.approx(0.8), "small")]


@dataclass
class _Hit:
    doc_id: str


def test_a_keyword_rank_is_the_first_hit_position_not_the_distinct_id_count():
    # two files share the id "a", so "b" is the third hit, not the second id
    assert keyword_ranks([_Hit("a"), _Hit("a"), _Hit("b")]) == {"a": 1, "b": 3}


def test_worst_rank_buckets_and_best_of():
    assert worst_rank({"a": 3, "b": 30}, {"a", "b"}) == 30
    assert worst_rank({"a": 3}, {"a", "b"}) is None
    assert [bucket(r) for r in (10, 11, 100, 200, 201, None)] == [
        "1-10",
        "11-40",
        "41-100",
        "101-200",
        "beyond 200 or not found",
        "beyond 200 or not found",
    ]
    assert summarise([1, 50, None])["41-100"] == 1
    assert best_of({"a": 5, "b": 1}, {"a": 2, "c": 4}) == {"a": 2, "b": 1, "c": 4}


def test_a_complete_matching_set_of_shards_passes(tmp_path):
    _shard(tmp_path, 0, [[1, 0]], ["d1"])
    _shard(tmp_path, 1, [[0, 1]], ["d2"])
    assert len(check_shards(str(tmp_path), CORPUS, MODEL)) == 2


@pytest.mark.parametrize(
    ("second", "error"),
    [
        (None, "1 of 2 shards present"),
        ({"limit": 100}, "document limit"),
        ({"corpus": "x" * 64}, "this corpus"),
        ({"model": "y" * 64}, "same model files"),
        ({"shards": 3}, "different sizes"),
    ],
)
def test_incomplete_or_mismatched_shards_are_refused(tmp_path, second, error):
    _shard(tmp_path, 0, [[1, 0]], ["d1"])
    if second is not None:
        _shard(tmp_path, 1, [[0, 1]], ["d2"], **second)
    with pytest.raises(SystemExit, match=error):
        check_shards(str(tmp_path), CORPUS, MODEL)


def test_a_query_model_other_than_the_shards_is_refused(tmp_path):
    _shard(tmp_path, 0, [[1, 0]], ["d1"], shards=1)
    with pytest.raises(SystemExit, match="same model files"):
        check_shards(str(tmp_path), CORPUS, "z" * 64)


def test_vectors_and_chunk_rows_must_match(tmp_path):
    base = _shard(tmp_path, 0, [[1, 0], [0, 1]], ["d1"], shards=1)
    with pytest.raises(SystemExit, match="2 vectors but 1 chunk rows"):
        vector_ranks(np.array([[1.0, 0.0]]), [base])


def test_no_shards_at_all_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="no shard summaries"):
        check_shards(str(tmp_path), CORPUS, MODEL)


def _key(tmp_path, rows):
    key = tmp_path / "key"
    key.mkdir()
    split = {
        f"o{i}": {"question_id": r["question_id"], "split": r.pop("_split", "tuning")}
        for i, r in enumerate(rows)
    }
    (key / "split.json").write_text(json.dumps({"questions": split}))
    (key / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(key)


def test_main_counts_only_the_splits_questions_and_writes_no_ids(tmp_path):
    key = _key(
        tmp_path,
        [
            {"question_id": "qst_1", "question": "x", "expected_doc_ids": ["d1"]},
            {"question_id": "qst_2", "question": "y", "expected_doc_ids": ["d2"], "_split": "held_out"},
            {"question_id": "qst_3", "question": "z", "expected_doc_ids": []},
        ],
    )
    vec = tmp_path / "vec"
    vec.mkdir()
    _shard(vec, 0, [[1, 0], [0, 1]], ["d1", "d2"], shards=1)
    embed = (lambda texts: np.array([[1.0, 0.0]] * len(texts)), MODEL)
    out = tmp_path / "out.json"
    result = main([key, str(vec), str(out), "--corpus-sha256", CORPUS], embedder=embed)
    assert (result["questions_with_gold"], result["questions_without_gold"]) == (1, 1)
    assert result["vector"]["1-10"] == 1
    assert "qst_" not in out.read_text()


def test_a_question_without_an_expected_doc_ids_list_is_refused(tmp_path):
    key = _key(tmp_path, [{"question_id": "qst_1", "question": "x"}])
    with pytest.raises(SystemExit, match="no expected_doc_ids list"):
        main(
            [key, str(tmp_path), str(tmp_path / "o.json"), "--corpus-sha256", CORPUS],
            embedder=(lambda t: np.zeros((1, 2)), MODEL),
        )
