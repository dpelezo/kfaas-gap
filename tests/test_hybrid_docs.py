import json

import numpy as np
import pytest
from bench.scorer.reach import DEPTH

from kfaas_gaps.hybrid_docs import FUSION_DEPTH, KEYWORD_HITS, RRF_K, HybridDocs, document_ranks, fuse
from kfaas_gaps.keyword_index import KeywordIndex, build
from kfaas_gaps.vector_index import BGE_PREFIX, VectorIndex

CORPUS = "c" * 64
MODEL = "m" * 64
TEXTS = {
    "d1": "nebula limit nebula limit",
    "d2": "nebula limit with many other words that make this file longer",
    "d3": "a throttle on the service",
    "d4": "holiday calendar",
}
VECTORS = {"d1": [0.1, 0.99], "d2": [0.9, 0.44], "d3": [1.0, 0.0], "d4": [0.0, 1.0], "d5": [0.5, 0.5]}


def _indexes(tmp_path, vector_docs=("d1", "d2", "d3", "d4")):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "".join(
            json.dumps(
                {
                    "doc_id": d,
                    "source": "wiki",
                    "path": f"p/{d}.json",
                    "date": "",
                    "title": "",
                    "text": text,
                }
            )
            + "\n"
            for d, text in TEXTS.items()
        )
    )
    build(str(corpus), str(tmp_path / "k.sqlite"))
    folder = tmp_path / "vectors"
    folder.mkdir()
    np.save(folder / "shard-0.f16.npy", np.asarray([VECTORS[d] for d in vector_docs], dtype=np.float16))
    (folder / "shard-0.chunks.jsonl").write_text(
        "".join(json.dumps({"doc_id": d, "path": f"p/{d}.json", "first_word": 0}) + "\n" for d in vector_docs)
    )
    (folder / "shard-0.summary.json").write_text(
        json.dumps({"shard": 0, "shards": 1, "limit": 0, "corpus_sha256": CORPUS, "model_sha256": MODEL})
    )
    return KeywordIndex(str(tmp_path / "k.sqlite")), VectorIndex.load(str(folder), CORPUS, MODEL)


def _embedder():
    seen: list[list[str]] = []

    def embed(texts):
        seen.append(list(texts))
        return np.array([[1.0, 0.0]] * len(texts))

    return embed, seen


def test_the_fused_ranking_is_the_one_the_free_measurement_used(tmp_path):
    keyword, vectors = _indexes(tmp_path)
    embed, seen = _embedder()
    hits = HybridDocs(keyword, vectors, embed).search("nebula limit", 4)
    (found,) = vectors.search_many(np.array([[1.0, 0.0]]), FUSION_DEPTH)
    want = fuse(document_ranks(keyword.search("nebula limit", 200)), document_ranks(found))
    assert [h.doc_id for h in hits] == list(want)
    assert seen == [[BGE_PREFIX + "nebula limit"]]


def test_a_document_only_the_vectors_found_is_returned_with_its_file(tmp_path):
    keyword, vectors = _indexes(tmp_path)
    embed, _ = _embedder()
    hits = {h.doc_id: h for h in HybridDocs(keyword, vectors, embed).search("nebula limit", 4)}
    assert "d3" not in {h.doc_id for h in keyword.search("nebula limit", 200)}
    assert hits["d3"].path == "p/d3.json"
    assert TEXTS["d3"] in keyword.text("d3", hits["d3"].path)


def test_k_limits_the_documents_and_must_be_in_range(tmp_path):
    keyword, vectors = _indexes(tmp_path)
    docs = HybridDocs(keyword, vectors, _embedder()[0])
    assert len(docs.search("nebula limit", 2)) == 2
    for k in (0, FUSION_DEPTH + 1):
        with pytest.raises(ValueError, match="k must be from 1 to"):
            docs.search("nebula limit", k)


def test_prefetched_questions_are_embedded_once(tmp_path):
    keyword, vectors = _indexes(tmp_path)
    embed, seen = _embedder()
    docs = HybridDocs(keyword, vectors, embed)
    docs.prefetch(["one", "two", "one"])
    docs.search("one", 2)
    docs.search("two", 2)
    assert seen == [[BGE_PREFIX + "one", BGE_PREFIX + "two"]]


@pytest.mark.parametrize(
    ("vector_docs", "error"),
    [
        (("d1", "d2"), "0 files are only in the vectors and 2 only in the keyword index"),
        (("d1", "d2", "d3", "d5"), "1 files are only in the vectors and 1 only in the keyword index"),
    ],
)
def test_indexes_of_different_files_are_refused_even_at_the_same_size(tmp_path, vector_docs, error):
    keyword, vectors = _indexes(tmp_path, vector_docs=vector_docs)
    with pytest.raises(ValueError, match=error):
        HybridDocs(keyword, vectors, _embedder()[0])


def test_every_hit_carries_its_fused_score_in_order(tmp_path):
    keyword, vectors = _indexes(tmp_path)
    hits = HybridDocs(keyword, vectors, _embedder()[0]).search("nebula limit", 4)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert min(scores) > 0
    best = {"d1": 1 / (RRF_K + 1) + 1 / (RRF_K + 3), "d2": 1 / (RRF_K + 2) + 1 / (RRF_K + 2)}
    assert {h.doc_id: h.score for h in hits if h.doc_id in best} == pytest.approx(best)


def test_the_agent_reads_as_deep_as_the_measurement_did():
    assert KEYWORD_HITS == DEPTH >= FUSION_DEPTH
