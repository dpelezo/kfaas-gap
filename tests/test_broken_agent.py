import importlib.util
import json
import pathlib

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
        (folder / f"m{n}.md").write_text(f"# {question} {healthy}\n\nIt is {fact}.")
    for n, (question, fact) in enumerate(agent.DROPPED):
        (folder / f"d{n}.md").write_text(f"# {question}\n\nIt is {fact}.")
    return folder


def test_there_are_five_questions_for_each_cause():
    assert [len(agent.MISSED), len(agent.DROPPED), len(agent.MISSING)] == [5, 5, 5]


def test_the_plan_passes_only_when_every_question_tests_what_its_for(docs):
    assert agent.problems(agent.Search(str(docs))) == []
    (docs / "m0.md").unlink()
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
    question, _, fact = agent.MISSED[0]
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
    (tmp_path / "expected.json").write_text(json.dumps(expected))
    # a question the report left out counts as wrong, not as skipped
    (tmp_path / "report.json").write_text(json.dumps({"questions": rows[:-1]}))
    args = ["check", "--report", str(tmp_path / "report.json"), "--out", str(tmp_path)]
    assert agent.main(args) == (0 if passed else 1)
    said = capsys.readouterr().out
    assert "reported not diagnosed" in said
    assert "missing_knowledge  4 of 5" in said
    assert ("PASS" if passed else "MISS") in said
