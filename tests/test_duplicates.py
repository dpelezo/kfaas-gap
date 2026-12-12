import pathlib
import subprocess

import pytest

from kfaas_gaps.duplicates import groups, normalise, signatures

SRC = pathlib.Path(__file__).resolve().parents[1] / "src/kfaas_gaps/native/minhash.c"


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    out = tmp_path_factory.mktemp("bin") / "minhash"
    subprocess.run(["gcc", "-O2", "-o", str(out), str(SRC)], check=True)
    return str(out)


BASE = (
    "the enterprise tier rate limit for project nebula was raised after the march review "
    "and the change applies to every region starting next quarter with a phased rollout plan"
)


def test_near_duplicate_found_and_unrelated_not(binary):
    texts = [BASE, BASE.replace("march", "april"), "printer on floor two is jammed again " * 5, "too short"]
    sig = signatures(texts, binary)
    assert sig.shape == (4, 128)
    found, kept, _, _ = groups(sig, threshold=0.5)
    assert found == [[0, 1]]
    assert all(sig[3] == 0xFFFFFFFF)


def test_normalise():
    assert normalise("Rate-Limit: 5,000/min!") == "rate limit 5 000 min"
    assert normalise("Über_Größe 東京") == "über größe 東京"


def test_chain_of_versions_forms_one_group(binary):
    v2 = BASE.replace("march", "april")
    v3 = v2.replace("next quarter", "this quarter")
    sig = signatures([BASE, "unrelated words entirely " * 4, v2, v3], binary)
    found, _, _, _ = groups(sig, threshold=0.5)
    assert found == [[0, 2, 3]]


def test_non_latin_copies_are_found(binary):
    text = "東京 の 会議 は 来週 月曜日 に 延期 され ました 詳細 は 後ほど 共有 します よろしく"
    sig = signatures([text, text, "printer on floor two is jammed again " * 5], binary)
    assert sig[0, 0] != 0xFFFFFFFF
    found, _, _, _ = groups(sig, threshold=0.5)
    assert found == [[0, 1]]


def test_a_failing_corpus_reader_stops_the_helper(binary):
    def broken():
        yield BASE
        raise ValueError("bad record")

    with pytest.raises(ValueError, match="bad record"):
        signatures(broken(), binary)


def test_pairs_record_paths(binary, tmp_path):
    import json

    from kfaas_gaps.duplicates import run

    docs = [
        {"doc_id": "same", "path": "jira/a.json", "source": "jira", "title": "", "text": BASE},
        {"doc_id": "same", "path": "confluence/b.json", "source": "confluence", "title": "", "text": BASE},
    ]
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    out = tmp_path / "pairs.jsonl"
    summary = run(str(corpus), binary, str(out))
    pair = json.loads(out.read_text())
    assert {pair["a_path"], pair["b_path"]} == {"jira/a.json", "confluence/b.json"}
    assert summary["groups"] == 1
    assert json.loads((tmp_path / "pairs.jsonl.summary.json").read_text()) == summary
    assert not (tmp_path / "pairs.jsonl.tmp").exists()


def test_a_short_signature_stream_is_refused(tmp_path):
    import json

    from kfaas_gaps.duplicates import run

    fake = tmp_path / "fake-minhash"
    fake.write_text("#!/bin/sh\ncat > /dev/null\nhead -c 512 /dev/zero\n")  # one row for two documents
    fake.chmod(0o755)
    corpus = tmp_path / "c.jsonl"
    rows = [{"doc_id": str(i), "path": f"p/{i}", "source": "s", "title": "", "text": BASE} for i in range(2)]
    corpus.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(RuntimeError, match="1 signatures for 2 documents"):
        run(str(corpus), str(fake), str(tmp_path / "pairs.jsonl"))
    assert not (tmp_path / "pairs.jsonl.summary.json").exists()
