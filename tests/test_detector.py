import json
from dataclasses import dataclass

from kfaas_gaps.detector import BATCH, CAUSES, DEEP_K, deeper_hits, diagnose
from kfaas_gaps.keyword_index import Hit


def _hit(i):
    return Hit(f"d{i}", "src", f"p/{i}.json", "2026-01-01", f"t{i}", 1.0)


@dataclass
class _Reply:
    content: str


class FakeChat:
    """Answers checks by whether a 'needle' document is in the batch; rewrites with fixed queries."""

    def __init__(self, needle=None, rewrites=("alt one", "alt two"), broken=False):
        self.needle, self.rewrites, self.broken, self.calls = needle, rewrites, broken, []

    def chat(self, messages, max_tokens=800):
        self.calls.append(messages)
        system = messages[0]["content"]
        if "keyword queries" in system:
            return _Reply(json.dumps({"queries": list(self.rewrites)}))
        if self.broken:
            return _Reply("I think so")
        found = self.needle is not None and f"id={self.needle} " in messages[1]["content"]
        return _Reply(
            json.dumps(
                {"contains_answer": found, "document_ids": [self.needle] if found else [], "reason": "r"}
            )
        )


RETRIEVED = [_hit(i) for i in range(10)]


def search(query, k):
    if query.startswith("alt"):
        return [_hit(i) for i in range(200, 200 + k)]
    return [_hit(i) for i in range(k)]


def fetch(doc_id, path):
    return f"text of {doc_id} " * 3


def test_the_answer_in_the_retrieved_documents_is_a_model_failure():
    chat = FakeChat(needle="d3")
    d = diagnose("q?", RETRIEVED, search, fetch, chat)
    assert (d.cause, d.evidence) == ("model", ["d3"])
    assert len(chat.calls) == 1  # no deeper search needed


def test_the_answer_further_down_is_a_retrieval_failure():
    chat = FakeChat(needle="d25")
    d = diagnose("q?", RETRIEVED, search, fetch, chat)
    assert (d.cause, d.evidence) == ("retrieval", ["d25"])
    assert [c.stage for c in d.checks] == ["retrieved", "deeper", "deeper"]  # d10-d19, then d20-d29


def test_a_rewritten_query_can_find_it():
    chat = FakeChat(needle="d205")
    d = diagnose("q?", RETRIEVED, search, fetch, chat)
    assert d.cause == "retrieval"
    assert d.queries == ["alt one", "alt two"]


def test_nothing_found_anywhere_is_missing_knowledge():
    chat = FakeChat(needle=None)
    d = diagnose("q?", RETRIEVED, search, fetch, chat)
    assert d.cause == "missing_knowledge"
    deeper = len(deeper_hits("q?", [h.doc_id for h in RETRIEVED], search, d.queries))
    assert (
        deeper == (DEEP_K - 10) + 10
    )  # the question's ranking past the top 10, plus one rewrite's new documents
    assert len(d.checks) == 1 + -(-deeper // BATCH)
    assert d.cause in CAUSES


def test_unparseable_check_replies_count_as_no_and_are_reported():
    d = diagnose("q?", RETRIEVED, search, fetch, FakeChat(needle="d3", broken=True))
    assert d.cause == "missing_knowledge"
    assert "retrieved check reply was not the requested JSON" in d.problems


def test_the_deeper_search_skips_what_the_agent_already_saw_and_repeats():
    hits = deeper_hits("q?", ["d10", "d11"], search, ["alt", "alt"])
    ids = [h.doc_id for h in hits]
    assert "d10" not in ids
    assert len(ids) == len(set(ids))


def test_cited_ids_that_werent_shown_are_dropped():
    class Liar(FakeChat):
        def chat(self, messages, max_tokens=800):
            self.calls.append(messages)
            return _Reply(
                json.dumps({"contains_answer": True, "document_ids": ["d3", "nope"], "reason": "r"})
            )

    d = diagnose("q?", RETRIEVED, search, fetch, Liar())
    assert d.evidence == ["d3"]
    assert "retrieved check cited ids it wasn't shown" in d.problems
