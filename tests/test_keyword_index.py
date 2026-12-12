import json
import sqlite3

import pytest

from kfaas_gaps.keyword_index import KeywordIndex, build, to_match


def _corpus(tmp_path):
    docs = [
        {"doc_id": "d1", "source": "slack", "path": "slack/a.json", "date": "1700000000",
         "title": "eng", "text": "The rate limit for Nebula is 1000 requests per minute."},
        {"doc_id": "d2", "source": "confluence", "path": "confluence/b.json", "date": "2026-03-04",
         "title": "Nebula limits", "text": "Nebula rate limit raised to 5000 requests per minute."},
        {"doc_id": "d3", "source": "jira", "path": "jira/c.json", "date": "2026-01-01",
         "title": "Unrelated", "text": "Printer on floor two is jammed."},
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
    assert '"limit"' in terms and '"x"' in terms
    assert to_match("the of and") == ""
