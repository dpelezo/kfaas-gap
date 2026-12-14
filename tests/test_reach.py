import json

import numpy as np
from bench.scorer.reach import best_of, bucket, main, summarise, vector_ranks, worst_rank


def _shard(tmp_path, name, vectors, docs):
    np.save(tmp_path / f"{name}.f16.npy", np.asarray(vectors, dtype=np.float16))
    (tmp_path / f"{name}.chunks.jsonl").write_text("".join(json.dumps({"doc_id": d}) + "\n" for d in docs))
    return str(tmp_path / name)


def test_documents_rank_by_their_best_chunk_across_shards(tmp_path):
    a = _shard(tmp_path, "shard-0", [[1, 0], [0.5, 0.5]], ["d1", "d2"])
    b = _shard(tmp_path, "shard-1", [[0.9, 0.1], [0, 1]], ["d2", "d3"])
    (ranks,) = vector_ranks(np.array([[1.0, 0.0]]), [a, b])
    assert ranks == {"d1": 1, "d2": 2, "d3": 3}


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


def test_main_counts_only_the_splits_questions_with_gold_documents(tmp_path):
    key = tmp_path / "key"
    key.mkdir()
    split = {
        "o1": {"question_id": "qst_1", "split": "tuning"},
        "o2": {"question_id": "qst_2", "split": "held_out"},
        "o3": {"question_id": "qst_3", "split": "tuning"},
    }
    (key / "split.json").write_text(json.dumps({"questions": split}))
    qs = [
        {"question_id": "qst_1", "question": "x", "expected_doc_ids": ["d1"]},
        {"question_id": "qst_2", "question": "y", "expected_doc_ids": ["d2"]},
        {"question_id": "qst_3", "question": "z", "expected_doc_ids": []},
    ]
    (key / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    vec = tmp_path / "vec"
    vec.mkdir()
    _shard(vec, "shard-0", [[1, 0], [0, 1]], ["d1", "d2"])
    result = main(
        [str(key), str(vec), str(tmp_path / "out.json")],
        embed=lambda texts: np.array([[1.0, 0.0]] * len(texts)),
    )
    assert result["questions"] == 1
    assert result["vector"]["1-10"] == 1
    assert "qst_1" not in (tmp_path / "out.json").read_text()  # counts only, no IDs or text
