import importlib.util
import json
import pathlib
import sys
import types

import pytest

PATH = pathlib.Path(__file__).resolve().parents[1] / "examples" / "broken-agent" / "agent.py"
spec = importlib.util.spec_from_file_location("broken_agent", PATH)
assert spec
assert spec.loader
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)


@pytest.fixture
def docs(tmp_path):
    """One page per planted fact, and nothing about the questions the docs shouldn't cover."""
    folder = tmp_path / "docs"
    folder.mkdir()
    for n, (question, healthy, fact) in enumerate(agent.MISSED):
        for i, way in enumerate(fact.split("|")):
            (folder / f"m{n}-{i}.md").write_text(f"# {question} {healthy}\n\nIt is {way}.")
    for n, (question, fact) in enumerate(agent.DROPPED):
        (folder / f"d{n}.md").write_text(f"# {question}\n\nIt is {fact}.")
    return folder


def test_there_are_five_questions_for_each_cause():
    assert [len(agent.MISSED), len(agent.DROPPED), len(agent.MISSING)] == [5, 5, 5]


def test_the_plan_passes_only_when_every_question_tests_what_its_for(docs):
    assert agent.problems(agent.Search(str(docs))) == []
    (docs / "m0-0.md").unlink()
    (docs / "d0.md").unlink()
    (docs / "x.md").write_text("Our heatmap page")
    found = agent.problems(agent.Search(str(docs)))
    assert [f.partition(":")[0] for f in found] == [
        "no healthy search finds the answer",
        "search doesn't find the answer",
        "the docs mention it",
    ]


def test_hiding_a_fact_keeps_its_passage_out_of_the_results(docs):
    search = agent.Search(str(docs))
    for question, _, fact in agent.MISSED:
        assert agent.holds(search(question), fact)
        assert not agent.holds(search(question, hide=fact), fact)


def test_nothing_runs_without_keys(docs, monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="LANGSMITH_API_KEY"):
        agent.main(["run", "--docs", str(docs)])


@pytest.mark.parametrize(("wrong", "never", "passed"), [(1, 5, True), (2, 5, False), (0, 3, False)])
def test_the_check_keeps_to_the_mark(tmp_path, capsys, wrong, never, passed):
    causes = ["retrieval"] * 5 + ["model"] * 5 + ["missing_knowledge"] * 5
    expected = [{"id": str(n), "question": f"q{n}", "cause": c} for n, c in enumerate(causes)]
    rows = []
    for n, c in enumerate(causes):
        saw = ("no" if n - 5 < never else "yes") if c == "model" else None
        rows.append({"id": str(n), "cause": "model" if n < wrong else c, "model_saw_it": saw})
    agent.save(tmp_path, expected, complete=True)
    # a question the report left out counts as wrong, not as skipped
    (tmp_path / "report.json").write_text(json.dumps({"questions": rows[:-1]}))
    args = ["check", "--report", str(tmp_path / "report.json"), "--out", str(tmp_path)]
    assert agent.main(args) == (0 if passed else 1)
    said = capsys.readouterr().out
    assert "reported not diagnosed" in said
    assert "missing_knowledge  4 of 5" in said
    assert ("PASS" if passed else "MISS") in said
    agent.save(tmp_path, expected, complete=False)
    assert agent.main(args) == 1
    assert "INCOMPLETE" in capsys.readouterr().out


@pytest.fixture
def langsmith(monkeypatch):
    """A stand-in for the LangSmith SDK that keeps each step's name and what it was given."""
    steps = []

    def traceable(run_type="chain", name="", client=None):
        def wrap(step):
            def plain(*args, **kwargs):
                if name == "support_agent":
                    steps.append({"id": f"t{sum('id' in s for s in steps)}"})
                row = {"name": name, "type": run_type, "in": [args, kwargs]}
                steps.append(row)
                row["out"] = step(*args, **kwargs)
                return row["out"]

            return plain

        return wrap

    fake = types.ModuleType("langsmith")
    fake.traceable = traceable  # type: ignore[attr-defined]
    fake.Client = lambda: types.SimpleNamespace(flush=lambda: None)  # type: ignore[attr-defined]
    fake.get_current_run_tree = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
        trace_id=[s["id"] for s in steps if "id" in s][-1]
    )
    monkeypatch.setitem(sys.modules, "langsmith", fake)
    for name in ("LANGSMITH_API_KEY", "OPENROUTER_API_KEY", "LANGSMITH_TRACING", "LANGSMITH_PROJECT"):
        monkeypatch.setenv(name, "test")
    return steps


def test_a_run_breaks_each_question_as_planned_and_keeps_that_out_of_the_traces(
    docs, tmp_path, monkeypatch, langsmith
):
    monkeypatch.setattr(agent, "ask_model", lambda messages: ("No idea.", 0.001))
    out = tmp_path / "out"
    assert agent.main(["run", "--docs", str(docs), "--out", str(out)]) == 0
    key = json.loads((out / "expected.json").read_text())
    assert key["complete"] is True
    assert [q["id"] for q in key["questions"]] == [f"t{n}" for n in range(5, 20)]
    assert (out / "wrong.txt").read_text().split() == [f"t{n}" for n in range(5, 20)]
    found = [json.dumps(s["out"]) for s in langsmith if s.get("name") == "search_docs"]
    given = [json.dumps(s["in"]) for s in langsmith if s.get("name") == "respond"]
    for n, (_, _, fact) in enumerate(agent.MISSED):
        assert agent.states(found[n], fact)  # the healthy question
        assert not agent.states(found[5 + n], fact)
    for n, (_, fact) in enumerate(agent.DROPPED):
        assert fact in found[10 + n]
        assert fact not in given[10 + n]
    assert not any("hide" in json.dumps(s, default=str) for s in langsmith)
    with pytest.raises(SystemExit, match="already holds a run"):
        agent.main(["run", "--docs", str(docs), "--out", str(out)])


def test_a_run_goes_on_when_the_model_sends_no_text(docs, tmp_path, monkeypatch, langsmith, capsys):
    monkeypatch.setattr(agent, "ask_model", lambda messages: ("", 0.0))
    assert agent.main(["run", "--docs", str(docs), "--out", str(tmp_path / "out")]) == 0
    assert json.loads((tmp_path / "out" / "expected.json").read_text())["complete"] is True
    assert capsys.readouterr().out.count("(the model sent no text)") == 15


def test_a_run_that_stops_keeps_every_question_and_cant_pass(docs, tmp_path, monkeypatch, langsmith):
    def fails(messages, calls=[]):  # noqa: B006
        calls.append(1)
        if len(calls) == 8:
            raise TimeoutError
        return "No idea.", 0.001

    monkeypatch.setattr(agent, "ask_model", fails)
    with pytest.raises(TimeoutError):
        agent.main(["run", "--docs", str(docs), "--out", str(tmp_path / "out")])
    key = json.loads((tmp_path / "out" / "expected.json").read_text())
    assert key["complete"] is False
    assert [bool(q["id"]) for q in key["questions"]] == [True, True] + [False] * 13


def test_the_model_is_asked_with_the_key_in_the_header_only(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-a-real-key")
    seen, texts = [], ["hi", None]

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self, *_):
            return json.dumps(
                {"choices": [{"message": {"content": texts.pop(0)}}], "usage": {"cost": 0.5}}
            ).encode()

    monkeypatch.setattr(agent.urllib.request, "urlopen", lambda r, timeout: seen.append(r) or Reply())
    assert agent.ask_model([{"role": "user", "content": "q"}]) == ("hi", 0.5)
    assert agent.ask_model([]) == ("", 0.5)  # a reply with no text
    assert seen[0].get_header("Authorization") == "Bearer sk-test-not-a-real-key"
    assert b"sk-test" not in seen[0].data
