import json

import numpy as np
import pytest

from kfaas_gaps.vectors import (
    DIMENSIONS,
    Embedder,
    chunk_document,
    embed_shard,
    fit_to_tokens,
    shard_documents,
    tree_sha256,
)


def _doc(n_words, doc_id="d", path="slack/d.json", source="slack"):
    return {
        "doc_id": doc_id,
        "path": path,
        "source": source,
        "title": "Nebula limits",
        "text": " ".join(f"w{i}" for i in range(n_words)),
    }


def _vectors(texts):
    """Deterministic, unnormalised vectors from a hash of each text (no model, no network)."""
    rows = []
    for t in texts:
        rng = np.random.default_rng(abs(hash(t)) % (2**32))
        rows.append(rng.normal(size=DIMENSIONS) * 3)
    return np.asarray(rows, dtype=np.float32)


def _one_token_per_word(texts):
    return [len(t.split()) + 2 for t in texts]


FAKE = Embedder(_vectors, _one_token_per_word, "fake-model")


def test_short_document_is_one_chunk_with_its_header():
    chunks = chunk_document(_doc(50))
    assert len(chunks) == 1
    assert chunks[0].text.startswith("[slack] Nebula limits\nw0 w1")


def test_long_document_windows_overlap_and_cover_every_word():
    chunks = chunk_document(_doc(500), window=200, overlap=40)
    assert [c.first_word for c in chunks] == [0, 160, 320]
    covered = set()
    for c in chunks:
        covered |= set(c.words)
    assert covered == {f"w{i}" for i in range(500)}


def test_a_long_title_already_in_the_body_is_only_cut_in_the_header():
    body = " ".join(f"t{i}" for i in range(677))
    doc = {**_doc(0), "title": body, "text": body}
    chunks = chunk_document(doc)
    header = chunks[0].header.split()
    assert header[:2] == ["[slack]", "t0"]
    assert header[-1] == "..."
    assert len(header) == 1 + 30 + 1
    assert sum(len(c.words) for c in chunks) - 40 * (len(chunks) - 1) == 677  # body once, not twice


def test_a_long_title_not_in_the_body_is_kept_in_the_body():
    title = " ".join(f"t{i}" for i in range(50))
    chunks = chunk_document({**_doc(20), "title": title})
    words = [w for c in chunks for w in c.words]
    assert words[:2] == ["t0", "t1"]
    assert "t49" in words
    assert "w19" in words
    assert chunks[0].first_word == -50  # starts 50 words before the body, in the title


def test_first_word_points_into_the_body_after_a_prepended_title():
    doc = {**_doc(400), "title": " ".join(f"t{i}" for i in range(50))}
    body = doc["text"].split()
    for c in chunk_document(doc):
        if c.first_word >= 0:
            assert body[c.first_word] == c.words[0]


def test_a_header_of_unbroken_strings_is_capped_in_characters():
    url = "https://example.invalid/" + "x" * 500
    chunk = chunk_document({**_doc(5), "title": url})[0]
    assert len(chunk.header) <= len("[slack] ") + 200 + len(" ...")
    assert "".join(chunk.words).startswith("https://example.invalid/")


def test_empty_document_keeps_its_header():
    assert [c.text for c in chunk_document(_doc(0))] == ["[slack] Nebula limits"]


def test_bad_overlap_is_refused():
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(_doc(10), window=50, overlap=50)


def test_chunks_over_the_token_limit_are_split_until_they_fit():
    chunks = chunk_document(_doc(200))  # one window of 200 words

    def four_tokens_per_word(texts):
        return [4 * len(t.split()) for t in texts]

    fitted, splits = fit_to_tokens(chunks, four_tokens_per_word, max_tokens=300)
    assert splits == 3  # 200 -> 2 x 100 -> 4 x 50 words, each 4 * 53 = 212 tokens
    assert all(4 * len(c.text.split()) <= 300 for c in fitted)
    assert [c.number for c in fitted] == [0, 1, 2, 3]
    assert [c.first_word for c in fitted] == [0, 50, 100, 150]
    assert sum(len(c.words) for c in fitted) == 200


def test_a_header_too_long_for_the_model_is_refused():
    chunks = chunk_document(_doc(0))
    with pytest.raises(ValueError, match="header"):
        fit_to_tokens(chunks, lambda texts: [1000 for _ in texts], max_tokens=510)


def test_one_long_unbroken_string_is_split_in_reading_order():
    blob = "".join(chr(97 + i % 26) for i in range(400))
    doc = {
        "doc_id": "b",
        "path": "github/b.json",
        "source": "github",
        "title": "T",
        "text": f"see {blob} end",
    }

    def one_token_per_char(texts):
        return [len(t) for t in texts]

    fitted, splits = fit_to_tokens(chunk_document(doc), one_token_per_char, max_tokens=120)
    assert splits > 0
    assert all(len(c.text) <= 120 for c in fitted)
    assert "".join("".join(c.words) for c in fitted) == f"see{blob}end"
    assert [c.number for c in fitted] == list(range(len(fitted)))


def _corpus(tmp_path, n=10):
    sources = ["confluence", "gmail", "slack"]
    rows = [
        _doc(30 + 100 * (i % 4), f"d{i}", f"{sources[i * 3 // n]}/{i}.json", sources[i * 3 // n])
        for i in range(n)
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_shards_split_the_corpus_without_overlap(tmp_path):
    corpus = _corpus(tmp_path)
    seen = [d["doc_id"] for s in range(3) for d in shard_documents(str(corpus), s, 3)]
    assert sorted(seen) == sorted(f"d{i}" for i in range(10))
    with pytest.raises(ValueError, match="shard must be"):
        list(shard_documents(str(corpus), 3, 3))


def test_a_sample_spans_the_whole_corpus(tmp_path):
    corpus = _corpus(tmp_path, n=30)  # sorted by source: 10 confluence, 10 gmail, 10 slack
    sample = list(shard_documents(str(corpus), 0, 1, limit=6))
    assert len(sample) == 6
    assert {d["source"] for d in sample} == {"confluence", "gmail", "slack"}


def test_a_large_sample_is_spread_over_the_whole_corpus(tmp_path):
    sources = ["confluence"] * 10 + ["slack"] * 80 + ["zendesk"] * 10
    rows = [_doc(5, f"d{i}", f"{s}/{i}.json", s) for i, s in enumerate(sources)]
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    sample = list(shard_documents(str(corpus), 0, 1, limit=60))
    counts = {s: sum(d["source"] == s for d in sample) for s in ("confluence", "slack", "zendesk")}
    assert len(sample) == 60
    assert counts == {"confluence": 6, "slack": 48, "zendesk": 6}


def test_a_negative_limit_is_refused(tmp_path):
    with pytest.raises(ValueError, match="limit must be"):
        list(shard_documents(str(_corpus(tmp_path)), 0, 1, limit=-1))


def test_embed_shard_writes_vectors_rows_and_summary(tmp_path):
    corpus = _corpus(tmp_path)
    out = tmp_path / "vectors"
    summary = embed_shard(str(corpus), str(out), 0, 2, FAKE, batch=3)
    vectors = np.load(out / "shard-0.f16.npy")
    rows = [json.loads(line) for line in (out / "shard-0.chunks.jsonl").read_text().splitlines()]
    assert vectors.dtype == np.float16
    assert vectors.shape == (len(rows), DIMENSIONS) == (summary["chunks"], DIMENSIONS)
    assert np.allclose(np.linalg.norm(vectors.astype(np.float32), axis=1), 1, atol=1e-2)
    assert {r["doc_id"] for r in rows} == {f"d{i}" for i in range(0, 10, 2)}
    assert summary["documents"] == 5
    assert summary["model_sha256"] == "fake-model"
    assert summary["chunks_sha256"]
    assert json.loads((out / "shard-0.summary.json").read_text()) == summary
    assert not list(out.glob("*.tmp"))


def test_a_broken_embedder_leaves_no_summary(tmp_path):
    wrong_shape = Embedder(
        lambda texts: np.ones((len(texts), 10), dtype=np.float32), _one_token_per_word, "x"
    )
    out = tmp_path / "v"
    with pytest.raises(RuntimeError, match="shape"):
        embed_shard(str(_corpus(tmp_path)), str(out), 0, 1, wrong_shape)
    assert not (out / "shard-0.summary.json").exists()


@pytest.mark.parametrize(
    ("value", "message"), [(0.0, "zero vector"), (np.nan, "NaN or infinite"), (np.inf, "NaN or infinite")]
)
def test_invalid_vectors_are_refused(tmp_path, value, message):
    bad = Embedder(
        lambda texts: np.full((len(texts), DIMENSIONS), value, dtype=np.float32), _one_token_per_word, "x"
    )
    with pytest.raises(RuntimeError, match=message):
        embed_shard(str(_corpus(tmp_path)), str(tmp_path / "v"), 0, 1, bad)


def test_tree_hash_changes_with_any_model_file(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    before = tree_sha256(str(tmp_path))
    (tmp_path / "model.onnx").write_bytes(b"other weights")
    assert tree_sha256(str(tmp_path)) != before
