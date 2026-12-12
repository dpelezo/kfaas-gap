import json

import numpy as np
import pytest

from kfaas_gaps.vectors import DIMENSIONS, chunk_document, embed_shard, shard_documents


def _doc(n_words, doc_id="d", path="slack/d.json"):
    return {
        "doc_id": doc_id,
        "path": path,
        "source": "slack",
        "title": "Nebula limits",
        "text": " ".join(f"w{i}" for i in range(n_words)),
    }


def fake_embedder(texts):
    """Deterministic, unnormalised vectors from a hash of each text (no model, no network)."""
    rows = []
    for t in texts:
        rng = np.random.default_rng(abs(hash(t)) % (2**32))
        rows.append(rng.normal(size=DIMENSIONS) * 3)
    return np.asarray(rows, dtype=np.float32)


def test_short_document_is_one_chunk_with_its_header():
    chunks = chunk_document(_doc(50))
    assert len(chunks) == 1
    assert chunks[0].text.startswith("[slack] Nebula limits\nw0 w1")


def test_long_document_windows_overlap_and_cover_every_word():
    chunks = chunk_document(_doc(500), window=200, overlap=40)
    assert [c.first_word for c in chunks] == [0, 160, 320]
    covered = set()
    for c in chunks:
        covered |= set(c.text.split("\n", 1)[1].split())
    assert covered == {f"w{i}" for i in range(500)}


def test_empty_document_keeps_its_header():
    chunks = chunk_document(_doc(0))
    assert [c.text for c in chunks] == ["[slack] Nebula limits"]


def test_bad_overlap_is_refused():
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(_doc(10), window=50, overlap=50)


def _corpus(tmp_path, n=10):
    p = tmp_path / "corpus.jsonl"
    p.write_text(
        "\n".join(json.dumps(_doc(30 + 100 * (i % 4), f"d{i}", f"s/{i}.json")) for i in range(n)) + "\n"
    )
    return p


def test_shards_split_the_corpus_without_overlap(tmp_path):
    corpus = _corpus(tmp_path)
    seen = [d["doc_id"] for s in range(3) for d in shard_documents(str(corpus), s, 3)]
    assert sorted(seen) == sorted(f"d{i}" for i in range(10))
    with pytest.raises(ValueError, match="shard must be"):
        list(shard_documents(str(corpus), 3, 3))


def test_embed_shard_writes_vectors_rows_and_summary(tmp_path):
    corpus = _corpus(tmp_path)
    out = tmp_path / "vectors"
    summary = embed_shard(str(corpus), str(out), 0, 2, fake_embedder, batch=3)
    vectors = np.load(out / "shard-0.f16.npy")
    rows = [json.loads(line) for line in (out / "shard-0.chunks.jsonl").read_text().splitlines()]
    assert vectors.dtype == np.float16
    assert vectors.shape == (len(rows), DIMENSIONS) == (summary["chunks"], DIMENSIONS)
    assert np.allclose(np.linalg.norm(vectors.astype(np.float32), axis=1), 1, atol=1e-2)
    assert {r["doc_id"] for r in rows} == {f"d{i}" for i in range(0, 10, 2)}
    assert summary["documents"] == 5
    assert json.loads((out / "shard-0.summary.json").read_text()) == summary
    assert not list(out.glob("*.tmp"))


def test_limit_takes_a_sample(tmp_path):
    summary = embed_shard(str(_corpus(tmp_path)), str(tmp_path / "v"), 0, 1, fake_embedder, limit=4)
    assert summary["documents"] == 4


def test_a_broken_embedder_leaves_no_summary(tmp_path):
    def wrong_shape(texts):
        return np.ones((len(texts), 10), dtype=np.float32)

    out = tmp_path / "v"
    with pytest.raises(RuntimeError, match="shape"):
        embed_shard(str(_corpus(tmp_path)), str(out), 0, 1, wrong_shape)
    assert not (out / "shard-0.summary.json").exists()


def test_a_zero_vector_is_refused(tmp_path):
    def zeros(texts):
        return np.zeros((len(texts), DIMENSIONS), dtype=np.float32)

    with pytest.raises(RuntimeError, match="zero vector"):
        embed_shard(str(_corpus(tmp_path)), str(tmp_path / "v"), 0, 1, zeros)
