import json

import pytest
from tests.test_detector import FakeChat

from kfaas_gaps import cli
from kfaas_gaps.answers import (
    LONGEST_ANSWER,
    Given,
    answer_of,
    given_for_answer,
    reached,
    same_question,
    short,
    words,
)
from kfaas_gaps.report import diagnose_all, prepare, prepare_from_traces, render

FACT = "LangChain was created by Harrison Chase and first released in October 2022 as an open source project."


def _run(trace, name, kind, parent=None, **fields):
    return {"id": f"{trace}-{name}", "trace_id": trace, "name": name, "run_type": kind} | {
        "parent_run_id": parent and f"{trace}-{parent}",
        **fields,
    }


def _agent(
    trace, context, question="Who founded LangChain?", answer="Sam Altman created it.", fact: object = FACT
):
    """An agent that plans, searches through a tool, and responds, as LangSmith stores it."""
    prompt = {"messages": [[{"lc": 1, "id": ["m", "SystemMessage"], "kwargs": {"content": context}}]]}
    return [
        _run(trace, "agent", "chain", inputs={"question": question}, outputs={"answer": answer}),
        _run(trace, "plan", "llm", "agent", inputs={"messages": [[{"kwargs": {"content": question}}]]}),
        _run(trace, "search_kb", "tool", "agent", outputs={"output": fact}),
        _run(trace, "respond", "llm", "agent", inputs=prompt),
    ]


def _report(records, needed=("unnamed%201",)):
    plan = prepare_from_traces(records, None, retrieval_name="search_kb")
    chat = FakeChat(needed=needed)
    return diagnose_all(plan, chat), chat, plan


@pytest.mark.parametrize(
    ("context", "saw"),
    [
        (f"Answer from this:\n\n{FACT}", "yes"),
        ("Answer from this: " + json.dumps({"text": FACT.replace(" ", "\n")}), "yes"),
        ("Answer the question as well as you can.", "no"),
        ("Answer from this: " + FACT[:50], "partly"),
    ],
)
def test_it_tells_whether_the_model_saw_what_search_found(context, saw):
    report, _, _ = _report(_agent("t", context))
    assert report.rows[0]["cause"] == "model"
    assert report.rows[0]["model_saw_it"] == saw
    assert report.rows[0]["answer"] == "Sam Altman created it."


def test_it_doesnt_guess_when_the_trace_doesnt_hold_the_models_input():
    records = [r for r in _agent("t", "x") if r["run_type"] != "llm"]
    assert _report(records)[0].rows[0]["model_saw_it"] == "unknown"
    assert reached(["Yes."], Given(["yes it is"])) == "unknown"
    assert reached([], Given(["words"])) == "unknown"


def test_the_other_causes_say_nothing_about_the_model():
    assert _report(_agent("t", "x"), needed=("nowhere",))[0].rows[0]["model_saw_it"] is None


def test_with_a_docs_folder_only_the_page_with_the_answer_counts():
    from kfaas_gaps.docs_folder import Page

    other = "Another page about billing and plans that search returned as well this time."
    pages = [Page("a.md", "A", (FACT,)), Page("b.md", "B", (other,))]
    docs = [{"metadata": {"source": "a.md"}}, {"metadata": {"source": "b.md"}}]
    for context, saw in ((FACT, "yes"), (other, "no"), (FACT[:60], "partly")):
        records = _agent("t", context)
        records[2] |= {"run_type": "retriever", "outputs": {"documents": docs}}
        report = diagnose_all(prepare(records, pages, None), FakeChat(needed=["a.md"]))
        assert report.rows[0]["model_saw_it"] == saw


def test_only_the_step_that_wrote_the_answer_counts():
    # a step that summarises sees the text, and the one that answers doesn't
    records = _agent("t", "Summary: LangChain is popular.")
    summary = _run("t", "summarise", "llm", "agent", inputs={"m": FACT}, outputs={"text": "It is popular."})
    records[3]["outputs"] = {"generations": [[{"text": "Sam Altman created it."}]]}
    assert _report([*records, summary])[0].rows[0]["model_saw_it"] == "no"  # by its output
    records[3]["outputs"] = None
    for run, when in ((summary, "1"), (records[1], "0"), (records[3], "2")):
        run["start_time"] = when
    assert _report([*records, summary])[0].rows[0]["model_saw_it"] == "no"  # by its time


def test_words_from_two_inputs_never_read_as_one_passage():
    given = Given(["LangChain was created", "by Harrison Chase"])
    assert reached(["LangChain was created by Harrison Chase"], given) == "no"
    assert (
        reached(["one two three four five six seven eight nine"], Given(["one two three four five six"]))
        == "partly"
    )


def test_langfuse_model_steps_are_read_too():
    step = {"type": "RETRIEVER", "name": "r", "output": [FACT]}
    model = {"type": "GENERATION", "name": "g", "input": json.dumps([{"role": "system", "content": FACT}])}
    trace = {"id": "t", "input": "who?", "output": '{"answer": "Sam"}', "observations": [step, model]}
    report = diagnose_all(prepare_from_traces([trace], None), FakeChat(needed=["unnamed%201"]))
    assert (report.rows[0]["model_saw_it"], report.rows[0]["answer"]) == ("yes", "Sam")


def test_the_same_question_is_paid_for_and_shown_once():
    records = [
        *_agent("t1", FACT),
        *_agent("t2", FACT, "who founded langchain", "Elon Musk did."),
        *_agent("t3", FACT, "When was it founded?"),
    ]
    report, chat, plan = _report(records)
    alone, once, _ = _report(records[:4] + records[8:])
    assert len(chat.calls) == len(once.calls) <= plan.most_checks()
    assert (len(report.rows), report.questions(), alone.questions()) == (3, 2, 2)
    page = render(report)
    assert page.count("<article>") == 2
    assert "asked 2 times" in page
    assert "Sam Altman created it." in page
    assert "Elon Musk did." in page
    assert "3 wrong answers to 2 different questions" in page


def test_the_same_question_with_other_documents_is_diagnosed_again():
    records = [*_agent("t1", FACT), *_agent("t2", FACT, fact="Something else that search returned here.")]
    report, _, _ = _report(records)
    assert [r["cause"] for r in report.rows] == ["model", "retrieval"]


def test_the_same_documents_in_another_order_are_one_and_other_passages_arent():
    docs = [{"text": "alpha one two", "id": "a"}, {"text": "beta one two", "id": "b"}]
    page_again = [{"text": "alpha three four", "id": "a"}, docs[1]]
    records = []
    for trace, found in (("t1", docs), ("t2", docs[::-1]), ("t3", page_again)):
        records += _agent(trace, "x", fact=found)
    report, _, _ = _report(records, needed=["b"])
    assert [r["same_as"] for r in report.rows] == ["t1", "t1", "t3"]
    assert render(report).count("<article>") == 2


def test_the_cost_says_whats_missing():
    usage = {"calls": 5, "cost_usd": 0.0, "unpriced_calls": 0}
    assert cli.spent(usage) == "$0.0000 for 5 model replies"  # free isn't the same as no price
    usage |= {"cost_usd": 0.02, "unpriced_calls": 2, "unconfirmed_cost_usd": 0.01}
    assert cli.spent(usage) == (
        "$0.0200 for 3 of 5 model replies (the rest had no price), and up to about $0.0100 more for "
        "calls that timed out and may have been billed"
    )


def test_the_page_groups_what_the_model_saw_and_escapes_the_answer():
    records = [*_agent("t1", "nothing", "one?", "<script>x</script>"), *_agent("t2", FACT, "two?")]
    page = render(_report(records)[0])
    assert page.index("The model never saw it (1)") < page.index("The model saw it and didn't use it (1)")
    assert "<script>" not in page
    assert FACT not in page
    assert "search found but the model never saw" in render(_report(records[:4])[0])


def test_the_command_prints_the_cost_and_the_split(tmp_path, monkeypatch, capsys):
    (tmp_path / "t.json").write_text(json.dumps([*_agent("t1", FACT), *_agent("t2", FACT)]))
    monkeypatch.setenv("LLM_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    chat = FakeChat(needed=["unnamed%201"])
    monkeypatch.setattr(cli.ChatClient, "chat", lambda self, m, max_tokens=800: chat.chat(m))
    usage = {"calls": 2, "cost_usd": 0.01234, "prompt_tokens": 1000, "completion_tokens": 50}
    monkeypatch.setattr(cli.ChatClient, "usage_report", lambda self: usage)
    args = [
        "report",
        "--traces",
        str(tmp_path / "t.json"),
        "--all-failed",
        "--yes",
        "--retrieval-name",
        "search_kb",
    ]
    assert cli.main([*args, "--out", str(tmp_path / "o")]) == 0
    said = capsys.readouterr().out
    assert "the model saw it and didn't use it: 2" in said
    assert "Different questions: 1 (some" in said
    assert "Cost: $0.0123 for 2 model replies." in said
    usage["unpriced_calls"] = 2
    cli.main([*args, "--out", str(tmp_path / "o")])
    assert "Cost: 1,050 tokens for 2 model replies (the provider gave no price)." in capsys.readouterr().out


AI = {"lc": 1, "id": ["langchain", "schema", "AIMessage"], "kwargs": {"content": "hi"}}


@pytest.mark.parametrize(
    ("output", "answer"),
    [
        ("hi", "hi"),
        ('{"answer": "hi"}', "hi"),
        ({"output": {"content": "hi", "type": "ai"}}, "hi"),
        ({"messages": [{"type": "human", "content": "q"}, {"type": "ai", "content": "hi"}]}, "hi"),
        (
            {
                "messages": [
                    {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
                    {"role": "tool"},
                ]
            },
            "hi",
        ),
        ({"messages": [AI]}, "hi"),
        ([{"role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}], "hi"),
        ({"final": "hi", "steps": 3}, "hi"),
        ({"a": "x", "b": "y"}, ""),
        ({"messages": [{"role": "user", "content": "q"}]}, ""),
        (None, ""),
        ([], ""),
    ],
)
def test_the_answer_is_found_where_agents_put_it(output, answer):
    assert answer_of(output) == answer


def test_small_pieces():
    assert words('Caf\\u00e9\\nopen, "NOW"') == ["café", "open", "now"]
    assert same_question("Who is it?") == same_question("who  is it")
    assert same_question("?!") == "?!"
    steps = [{"type": "SPAN", "input": "x"}, {"type": "GENERATION", "input": {"a": ["B c"]}}]
    assert given_for_answer(steps, "").texts == [["b", "c"]]
    assert len(short("x" * 5000)) == LONGEST_ANSWER + 2
