import json
import sqlite3

import pytest

from kfaas_gaps.keyword_index import KeywordIndex, build, to_match


def _corpus(tmp_path):
    docs = [
        {
            "doc_id": "d1",
            "source": "slack",
            "path": "slack/a.json",
            "date": "1700000000",
            "title": "eng",
            "text": "The rate limit for Nebula is 1000 requests per minute.",
        },
        {
            "doc_id": "d2",
            "source": "confluence",
            "path": "confluence/b.json",
            "date": "2026-03-04",
            "title": "Nebula limits",
            "text": "Nebula rate limit raised to 5000 requests per minute.",
        },
        {
            "doc_id": "d3",
            "source": "jira",
            "path": "jira/c.json",
            "date": "2026-01-01",
            "title": "Unrelated",
            "text": "Printer on floor two is jammed.",
        },
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    db = tmp_path / "idx.sqlite"
    assert build(str(p), str(db)) == 3
    return KeywordIndex(str(db))


def test_search_ranks_title_match_first(tmp_path):
    hits = _corpus(tmp_path).search("What is the Nebula rate limit?", k=3)
    assert [h.doc_id for h in hits][:2] == ["d2", "d1"]


def test_index_is_read_only(tmp_path):
    idx = _corpus(tmp_path)
    with pytest.raises(sqlite3.OperationalError):
        idx._con.execute("DELETE FROM docs")


def test_query_syntax_is_neutralised():
    match = to_match('limit" OR NOT x* NEAR(a b)')
    terms = match.split(" OR ")
    assert all(t.startswith('"') and t.endswith('"') and t.count('"') == 2 for t in terms)
    assert '"limit"' in terms
    assert '"x"' in terms
    assert to_match("the of and") == ""


def _shared_id_index(tmp_path):
    docs = [
        {"doc_id": "dup", "source": "jira", "path": "jira/x.json", "date": "", "title": "X", "text": "first"},
        {
            "doc_id": "dup",
            "source": "confluence",
            "path": "confluence/y.json",
            "date": "",
            "title": "Y",
            "text": "second",
        },
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    db = tmp_path / "idx.sqlite"
    build(str(p), str(db))
    return KeywordIndex(str(db))


def test_shared_id_needs_a_path(tmp_path):
    idx = _shared_id_index(tmp_path)
    with pytest.raises(LookupError, match="belongs to 2 files"):
        idx.text("dup")
    assert idx.text("dup", path="confluence/y.json") == "Y\nsecond"


def test_missing_document_raises(tmp_path):
    idx = _shared_id_index(tmp_path)
    with pytest.raises(LookupError, match="no document"):
        idx.text("nope")
    with pytest.raises(LookupError, match="at jira/z.json"):
        idx.text("dup", path="jira/z.json")


def test_non_ascii_query_words_are_kept():
    assert to_match("über 東京") == '"über" OR "東京"'


def test_non_ascii_documents_are_found(tmp_path):
    docs = [
        {
            "doc_id": "j",
            "source": "slack",
            "path": "slack/j.json",
            "date": "",
            "title": "",
            "text": "Größe des Clusters in München",
        }
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text(json.dumps(docs[0], ensure_ascii=False) + "\n", encoding="utf-8")
    build(str(p), str(tmp_path / "i.sqlite"))
    assert [h.doc_id for h in KeywordIndex(str(tmp_path / "i.sqlite")).search("München")] == ["j"]


def test_limit_below_one_is_refused(tmp_path):
    idx = _corpus(tmp_path)
    with pytest.raises(ValueError, match="at least 1"):
        idx.search("nebula", k=-1)


def test_odd_file_name_still_opens_read_only(tmp_path):
    p = tmp_path / "corpus.jsonl"
    p.write_text(
        json.dumps({"doc_id": "a", "source": "s", "path": "s/a.json", "date": "", "title": "t", "text": "x"})
        + "\n"
    )
    db = tmp_path / "odd?name#1.sqlite"
    build(str(p), str(db))
    idx = KeywordIndex(str(db))
    with pytest.raises(sqlite3.OperationalError):
        idx._con.execute("DELETE FROM docs")
    assert not (tmp_path / "odd").exists()


def test_missing_index_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no index"):
        KeywordIndex(str(tmp_path / "missing.sqlite"))


def test_text_lookup_uses_the_key_index(tmp_path):
    idx = _corpus(tmp_path)
    plan = idx._con.execute(
        "EXPLAIN QUERY PLAN SELECT rowid FROM doc_store WHERE doc_id = ?", ("d1",)
    ).fetchall()
    assert any("doc_store_by_id" in str(row) for row in plan)


def test_decomposed_accents_match_composed_text():
    assert to_match("cafe\u0301teria") == '"caféteria"'


def test_a_failed_build_leaves_nothing_behind(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    db = tmp_path / "idx.sqlite"
    with pytest.raises(json.JSONDecodeError):
        build(str(bad), str(db))
    assert list(tmp_path.iterdir()) == [bad]
    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps({"doc_id": "a", "source": "s", "path": "s/a", "date": "", "title": "", "text": "x"}) + "\n"
    )
    assert build(str(good), str(db)) == 1


def test_building_over_an_existing_index_is_refused(tmp_path):
    idx_dir = tmp_path / "a"
    idx_dir.mkdir()
    _corpus(idx_dir)
    with pytest.raises(FileExistsError, match="already exists"):
        build(str(idx_dir / "corpus.jsonl"), str(idx_dir / "idx.sqlite"))


def test_compatibility_characters_match_both_ways(tmp_path):
    doc = {"doc_id": "o", "source": "s", "path": "s/o", "date": "", "title": "", "text": "the o\ufb03ce move"}
    p = tmp_path / "corpus.jsonl"
    p.write_text(json.dumps(doc) + "\n")
    build(str(p), str(tmp_path / "i.sqlite"))
    idx = KeywordIndex(str(tmp_path / "i.sqlite"))
    assert [h.doc_id for h in idx.search("o\ufb03ce")] == ["o"]
    assert [h.doc_id for h in idx.search("office")] == ["o"]


def test_a_build_finishing_second_does_not_replace_the_first(tmp_path, monkeypatch):
    import kfaas_gaps.keyword_index as ki

    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps({"doc_id": "a", "source": "s", "path": "s/a", "date": "", "title": "", "text": "x"}) + "\n"
    )
    db = tmp_path / "idx.sqlite"
    real = ki._build_into

    def other_build_wins(corpus, tmp, batch):
        n = real(corpus, tmp, batch)
        db.write_bytes(b"first build's index")
        return n

    monkeypatch.setattr(ki, "_build_into", other_build_wins)
    with pytest.raises(FileExistsError, match="another build"):
        build(str(good), str(db))
    assert db.read_bytes() == b"first build's index"
    assert [p.name for p in tmp_path.iterdir() if "building" in p.name] == []


def test_lookups_return_the_original_text(tmp_path):
    doc = {
        "doc_id": "m",
        "source": "s",
        "path": "s/m",
        "date": "",
        "title": "Area",
        "text": "size is 2\u00b2 m in the o\ufb03ce",
    }
    p = tmp_path / "corpus.jsonl"
    p.write_text(json.dumps(doc) + "\n")
    build(str(p), str(tmp_path / "i.sqlite"))
    idx = KeywordIndex(str(tmp_path / "i.sqlite"))
    assert idx.text("m") == "Area\nsize is 2\u00b2 m in the o\ufb03ce"
    assert [h.doc_id for h in idx.search("office")] == ["m"]


def test_search_returns_what_joining_every_match_would(tmp_path):
    docs = [
        {
            "doc_id": f"d{i}",
            "source": "s",
            "path": f"s/{i}.json",
            "date": "",
            "title": f"t{i % 3}",
            "text": " ".join(["nebula"] * (1 + i % 4) + ["limit"] * (i % 3) + [f"w{i}"]),
        }
        for i in range(40)
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    build(str(p), str(tmp_path / "i.sqlite"))
    idx = KeywordIndex(str(tmp_path / "i.sqlite"))
    reference = idx._con.execute(
        "SELECT d.doc_id FROM docs JOIN doc_store AS d ON d.rowid = docs.rowid "
        "WHERE docs MATCH ? ORDER BY bm25(docs, 2.0, 1.0), docs.rowid LIMIT 10",
        (to_match("nebula limit"),),
    ).fetchall()
    assert [h.doc_id for h in idx.search("nebula limit", k=10)] == [r[0] for r in reference]


def test_equal_scores_come_back_in_a_fixed_order(tmp_path):
    docs = [
        {
            "doc_id": f"d{i}",
            "source": "s",
            "path": f"s/{i}.json",
            "date": "",
            "title": "",
            "text": "same words here",
        }
        for i in range(5)
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    build(str(p), str(tmp_path / "i.sqlite"))
    idx = KeywordIndex(str(tmp_path / "i.sqlite"))
    assert [h.doc_id for h in idx.search("same words", k=5)] == ["d0", "d1", "d2", "d3", "d4"]


def test_a_limit_inside_a_tie_keeps_the_lowest_rowids(tmp_path):
    docs = [
        {
            "doc_id": f"d{i}",
            "source": "s",
            "path": f"s/{i}.json",
            "date": "",
            "title": "",
            "text": "same words here",
        }
        for i in range(5)
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    build(str(p), str(tmp_path / "i.sqlite"))
    idx = KeywordIndex(str(tmp_path / "i.sqlite"))
    assert [h.doc_id for h in idx.search("same words", k=3)] == ["d0", "d1", "d2"]


def test_paths_lists_every_file_with_an_id(tmp_path):
    docs = [
        {"doc_id": "same", "source": "a", "path": "a/1.json", "date": "", "title": "", "text": "one"},
        {"doc_id": "same", "source": "b", "path": "b/1.json", "date": "", "title": "", "text": "two"},
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    build(str(p), str(tmp_path / "i.sqlite"))
    idx = KeywordIndex(str(tmp_path / "i.sqlite"))
    assert idx.paths("same") == ["a/1.json", "b/1.json"]
    assert idx.paths("none") == []


def test_hit_fields_and_count(tmp_path):
    docs = [
        {"doc_id": "a", "source": "s", "path": "p/a.json", "date": "2026-01-01", "title": "T", "text": "body"}
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    build(str(p), str(tmp_path / "i.sqlite"))
    idx = KeywordIndex(str(tmp_path / "i.sqlite"))
    assert idx.hit("a", "p/a.json", 0.5).title == "T"
    assert idx.fields("a", "p/a.json") == ("T", "body")
    assert idx.count() == 1
    with pytest.raises(LookupError):
        idx.hit("a", "nope")
    with pytest.raises(LookupError):
        idx.fields("a", "nope")
