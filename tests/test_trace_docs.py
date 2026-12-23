import json

import pytest
from tests.test_detector import FakeChat
from tests.test_report import _langsmith

from kfaas_gaps import cli
from kfaas_gaps.docs_folder import PART_WORDS
from kfaas_gaps.report import diagnose_all, prepare_from_traces, render
from kfaas_gaps.trace_docs import Passages, documents_in


def _doc(source, text):
    return {"page_content": text, "metadata": {"source": source}}


def _trace(trace_id, *docs, question="what about the topic?"):
    step = {"type": "RETRIEVER", "name": "r", "output": list(docs)}
    return {"id": trace_id, "input": {"question": question}, "observations": [step]}


@pytest.mark.parametrize(
    "raw",
    [
        "the text",
        {"page_content": "the text"},
        {"pageContent": " the text "},
        {"page_content": "", "metadata": {"text": "the text"}},
        {"id": 7, "content": "the text"},
    ],
)
def test_a_passages_text_is_found_where_tools_put_it(raw):
    passages = Passages()
    places, listed, bare = passages.search([raw])
    assert (len(places), listed, bare) == (1, 1, 0)
    assert passages.pages()[0].parts == ("the text",)


def test_passages_are_kept_once_by_document_and_long_ones_are_split():
    passages = Passages()
    first, _, _ = passages.search([_doc("a.md", "one"), _doc("a.md", "two"), _doc("b.md", "one")])
    again, _, _ = passages.search([_doc("a.md", "two")])
    assert again == [first[1]]
    long, _, _ = passages.search([_doc("a.md", "word " * (PART_WORDS + 1))])
    assert len(long) == 2
    assert [(p.path, len(p.parts)) for p in passages.pages()] == [("a.md", 4), ("b.md", 1)]
    assert passages.searches == 3


def test_documents_without_a_name_are_told_apart():
    passages = Passages()
    passages.search(["one", "two", "one"])
    assert [p.path for p in passages.pages()] == ["unnamed 1", "unnamed 2"]


def test_a_passage_found_for_another_question_shows_search_missed_it():
    records = [
        _trace("wrong", _doc("a.md", "alpha topic")),
        _trace("fine", _doc("a.md", "the topic answer"), _doc("b.md", "other topic")),
    ]
    plan = prepare_from_traces(records, ["wrong"])
    assert [q.id for q in plan.questions] == ["wrong"]
    assert plan.questions[0].parts == ["a.md#1"]  # only the passage it was given, not the whole page
    report = diagnose_all(plan, FakeChat(needed=["a.md#2"]))
    assert report.rows[0]["cause"] == "retrieval"
    assert report.rows[0]["evidence"] == [{"path": "a.md", "title": "a.md"}]
    page = render(report)
    assert "Search missed it" in page
    assert "only knows what your agent has found" in page
    assert "2 searches" in page


def test_what_no_trace_holds_is_never_called_missing_from_the_docs():
    plan = prepare_from_traces([_trace("wrong", _doc("a.md", "alpha topic"))], None)
    page = render(diagnose_all(plan, FakeChat(needed=["nowhere"])))
    assert "Not in anything your agent found" in page
    assert "may still be in your docs" in page
    assert "Not found in the docs" not in page


def test_other_steps_add_passages_and_a_cut_is_said():
    more = [("s1", {"documents": [_doc("b.md", "beta topic")]}), ("s2", None), ("s3", [])]
    plan = prepare_from_traces([_trace("wrong", _doc("a.md", "alpha topic"))], None, more, cut=True)
    assert plan.searches == 2
    report = diagnose_all(plan, FakeChat(needed=["b.md"]))
    assert report.rows[0]["cause"] == "retrieval"
    assert "the newest 2 searches" in render(report)


def test_a_question_is_left_out_when_the_trace_doesnt_hold_enough():
    bare = _trace("bare", _doc("a.md", "x"), {"metadata": {"source": "b.md"}})
    no_step = {**_trace("no-step"), "observations": []}
    records = [bare, no_step, _trace("empty"), _trace("mute", _doc("a.md", "x"), question="")]
    plan = prepare_from_traces(records, None)
    assert plan.questions == []
    reasons = {r["id"]: r["reason"] for r in plan.left_out}
    assert reasons["bare"] == "1 of 2 documents the agent retrieved are in the trace without their text"
    assert "no retrieval step" in reasons["no-step"]
    assert "lists no document" in reasons["empty"]
    assert "no question" in reasons["mute"]


def test_langsmith_exports_work_too_and_a_wrong_list_is_refused():
    records = _langsmith("t1") + _langsmith("t2", docs=("b.md",))
    plan = prepare_from_traces(records, ["t2"])
    assert plan.questions[0].parts == ["b.md"]
    assert len(plan.pages) == 2
    with pytest.raises(SystemExit, match="aren't in the export"):
        prepare_from_traces(records, ["nope"])


def test_the_command_runs_on_an_export_alone(tmp_path, monkeypatch, capsys):
    (tmp_path / "t.json").write_text(json.dumps([_trace("t1", _doc("a.md", "alpha topic"))]))
    monkeypatch.setenv("LLM_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    chat = FakeChat(needed=["a.md"])
    monkeypatch.setattr(cli.ChatClient, "chat", lambda self, m, max_tokens=800: chat.chat(m))
    args = ["report", "--traces", str(tmp_path / "t.json"), "--all-failed", "--yes", "--out"]
    assert cli.main([*args, str(tmp_path / "out")]) == 0
    assert "sends the questions and the text your agent found" in capsys.readouterr().out
    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert (data["docs_from"], data["searches_read"], data["by_cause"]["model"]) == ("traces", 1, 1)
    assert "alpha topic" not in (tmp_path / "out" / "report.json").read_text()


def test_output_kept_as_json_text_is_read():
    trace = _trace("t")
    trace["observations"][0]["output"] = json.dumps({"documents": [_doc("a.md", "alpha topic")]})
    assert prepare_from_traces([trace], None).questions[0].parts == ["a.md"]


def test_a_step_in_both_places_counts_once():
    trace = _trace("t", _doc("a.md", "alpha topic"))
    trace["observations"][0]["id"] = "s1"
    more = [("s1", [_doc("a.md", "alpha topic")]), ("s2", [_doc("a.md", "alpha topic")])]
    assert prepare_from_traces([trace], None, more).searches == 2


def test_an_unreadable_trace_only_stops_the_run_when_its_a_wrong_answer():
    records = [_trace("wrong", _doc("a.md", "alpha topic")), {**_trace("other"), "observations": ["id-1"]}]
    plan = prepare_from_traces(records, ["wrong"])
    assert (len(plan.questions), plan.unread) == (1, 1)
    with pytest.raises(SystemExit, match="full objects"):
        prepare_from_traces(records, ["other"])


DOC = {"id": 1, "text": "the text"}


@pytest.mark.parametrize(
    ("output", "documents"),
    [
        ([DOC], [DOC]),
        ({"output": json.dumps({"results": [DOC]})}, [DOC]),
        ({"output": {"content": json.dumps([DOC]), "tool_call_id": "c", "id": "m"}}, [DOC]),
        (
            {"output": {"lc": 1, "type": "constructor", "kwargs": {"content": "plain", "type": "tool"}}},
            ["plain"],
        ),
        ({"output": "plain words"}, ["plain words"]),
        ({"articles": [DOC]}, [DOC]),
        ({"output": {"content": json.dumps([DOC])}}, [DOC]),
        ({"output": {"answer": "one two three four"}}, [{"answer": "one two three four"}]),
        ({"output": DOC}, [DOC]),
        ({"output": ""}, []),
        ({"documents": []}, []),
        (None, []),
        ({"error": 5}, []),
    ],
)
def test_a_search_steps_documents_are_found_however_theyre_wrapped(output, documents):
    assert documents_in(output) == documents


def test_a_document_with_its_own_fields_is_read_and_one_with_only_labels_isnt():
    passages = Passages()
    raws = [
        {"question": "Refund?", "answer": "Within 14 days of paying."},
        {"id": "x", "title": "A long page title here"},
    ]
    _, listed, bare = passages.search(raws)
    assert (listed, bare) == (2, 1)
    assert passages.pages()[0].parts == ("question: Refund?\nanswer: Within 14 days of paying.",)
