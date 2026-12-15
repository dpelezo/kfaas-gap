import json

import pytest

from kfaas_gaps.field_index import FieldIndex, build_field_index, path_words
from kfaas_gaps.keyword_index import KeywordIndex, build

# A Slack thread whose title is only the channel name: its topic is in the path alone.
DOCS = [
    {
        "doc_id": "d1",
        "source": "slack",
        "path": "slack/eng-ml/1919-retention-policy-tracker.json",
        "date": "2026-01-01",
        "title": "eng-ml",
        "text": "we discussed the rollout in standup",
    },
    {
        "doc_id": "d2",
        "source": "confluence",
        "path": "confluence/ops/runbook.json",
        "date": "2026-01-02",
        "title": "Ops runbook",
        "text": "retention policy retention policy steps",
    },
]


def _keyword(tmp_path, rows, name="keyword?#"):  # "?" and "#" in a file name stay literal
    corpus = tmp_path / f"{name}.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in rows))
    db = tmp_path / f"{name}.sqlite"
    build(str(corpus), str(db))
    return str(db)


def test_path_words_drop_separators_and_the_extension():
    assert path_words("slack/eng-ml/1919-retention_policy.json") == "slack eng ml 1919 retention policy"


def test_the_path_finds_a_topic_the_body_search_misses(tmp_path):
    db = _keyword(tmp_path, DOCS)
    fields = str(tmp_path / "fields#.sqlite")
    assert build_field_index(db, fields) == 2
    found = FieldIndex(db, fields).search("retention policy tracker", 10)
    assert [h.doc_id for h in found] == ["d1"]
    assert found[0] == KeywordIndex(db).hit("d1", DOCS[0]["path"], found[0].score)  # the keyword index's Hit
    assert [h.doc_id for h in KeywordIndex(db).search("retention policy tracker", 10)] == ["d2"]
    assert FieldIndex(db, fields).search("the of", 10) == []  # stop words only: no query
    with pytest.raises(ValueError, match="k must be"):
        FieldIndex(db, fields).search("x", 0)


def test_it_refuses_a_keyword_index_with_other_content_of_the_same_size(tmp_path):
    db = _keyword(tmp_path, DOCS)
    other = _keyword(
        tmp_path, [dict(d, path=d["path"].replace("retention", "billing")) for d in DOCS], "other"
    )
    fields = str(tmp_path / "fields.sqlite")
    build_field_index(other, fields)
    with pytest.raises(ValueError, match="rebuild"):
        FieldIndex(db, fields)


def test_it_refuses_a_file_that_is_not_a_field_index_and_never_overwrites(tmp_path):
    db = _keyword(tmp_path, DOCS)
    with pytest.raises(ValueError, match="rebuild"):
        FieldIndex(db, db)
    fields = tmp_path / "fields.sqlite"
    fields.write_text("keep me")
    with pytest.raises(FileExistsError):
        build_field_index(db, str(fields))
    assert fields.read_text() == "keep me"


def test_a_build_never_replaces_an_index_published_while_it_ran(tmp_path, monkeypatch):
    import kfaas_gaps.field_index as fi

    db = _keyword(tmp_path, DOCS)
    out = tmp_path / "fields.sqlite"
    real_fingerprint = fi.fingerprint

    def publish_first(con, schema="main"):
        out.write_text("another build's index")  # appears after the existence check
        return real_fingerprint(con, schema)

    monkeypatch.setattr(fi, "fingerprint", publish_first)
    with pytest.raises(FileExistsError):
        build_field_index(db, str(out))
    assert out.read_text() == "another build's index"
    assert not list(tmp_path.glob("*.building"))
