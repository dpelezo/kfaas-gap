import json

import numpy as np
import pytest

from kfaas_gaps.vector_index import VectorIndex, best_docs, check_shards

CORPUS = "c" * 64
MODEL = "m" * 64


def _shard(
    folder, i, vectors, docs, *, shards=2, limit=0, corpus=CORPUS, model=MODEL, paths=None, first=None
):
    np.save(folder / f"shard-{i}.f16.npy", np.asarray(vectors, dtype=np.float16))
    paths = paths or [f"p/{d}.json" for d in docs]
    first = first or [0] * len(docs)
    rows = "".join(
        json.dumps({"doc_id": d, "path": p, "first_word": w}) + "\n"
        for d, p, w in zip(docs, paths, first, strict=True)
    )
    (folder / f"shard-{i}.chunks.jsonl").write_text(rows)
    summary = {"shard": i, "shards": shards, "limit": limit, "corpus_sha256": corpus, "model_sha256": model}
    (folder / f"shard-{i}.summary.json").write_text(json.dumps(summary))


def test_documents_rank_by_their_best_chunk_across_shards(tmp_path):
    _shard(tmp_path, 0, [[1, 0], [0.5, 0.5]], ["d1", "d2"])
    _shard(tmp_path, 1, [[0.9, 0.1], [0, 1]], ["d2", "d3"])
    index = VectorIndex.load(str(tmp_path), CORPUS, MODEL)
    (ranked,) = index.search_many(np.array([[1.0, 0.0]]), k=3)
    assert [f.doc_id for f in ranked] == ["d1", "d2", "d3"]
    assert ranked[1].path == "p/d2.json"


def test_many_chunks_of_one_document_cant_crowd_out_another():
    scores = np.array([0.9] * 50 + [0.8])
    docs = np.array(["big"] * 50 + ["small"])
    assert [int(i) for _, i in best_docs(scores, docs, keep=2)] == [0, 50]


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
    _shard(tmp_path, 0, [[1, 0], [0, 1]], ["d1"], shards=1)
    with pytest.raises(SystemExit, match="2 vectors but 1 chunk rows"):
        VectorIndex.load(str(tmp_path), CORPUS, MODEL)


def test_no_shards_at_all_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="no shard summaries"):
        check_shards(str(tmp_path), CORPUS, MODEL)


def test_a_limit_below_one_is_refused(tmp_path):
    _shard(tmp_path, 0, [[1, 0]], ["d1"], shards=1)
    index = VectorIndex.load(str(tmp_path), CORPUS, MODEL)
    for k in (0, -1):
        with pytest.raises(ValueError, match="at least 1"):
            index.search_many(np.array([[1.0, 0.0]]), k)
    with pytest.raises(ValueError, match="at least 1"):
        best_docs(np.array([1.0]), np.array(["d"]), 0)


def test_files_sharing_an_id_both_come_back_by_file(tmp_path):
    _shard(
        tmp_path,
        0,
        [[1, 0], [0.9, 0.1]],
        ["same", "same"],
        shards=1,
        paths=["a/1.json", "b/1.json"],
        first=[0, 300],
    )
    index = VectorIndex.load(str(tmp_path), CORPUS, MODEL)
    (by_doc,) = index.search_many(np.array([[1.0, 0.0]]), 5)
    (by_file,) = index.search_many(np.array([[1.0, 0.0]]), 5, by="file")
    assert [f.path for f in by_doc] == ["a/1.json"]
    assert [(f.path, f.first_word) for f in by_file] == [("a/1.json", 0), ("b/1.json", 300)]
    assert index.documents() == 2
    with pytest.raises(ValueError, match="by must be"):
        index.search_many(np.array([[1.0, 0.0]]), 5, by="chunk")
