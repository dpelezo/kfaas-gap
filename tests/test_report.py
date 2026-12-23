import json
import pathlib
import re
import subprocess
import sys

import pytest
from bench.scorer.stats import wilson
from tests.test_detector import FakeChat

from kfaas_gaps import cli
from kfaas_gaps.detector import DEEP_K
from kfaas_gaps.docs_folder import Page
from kfaas_gaps.llm import BudgetExceededError, LLMError
from kfaas_gaps.report import ACCURACY, CUT_SHORT, diagnose_all, prepare, render, source_of, write

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGES = [
    Page("a.md", "Page A", ("alpha topic",)),
    Page("b.md", "Page B", ("beta topic one", "beta topic two")),
    Page("c.md", "Page C", ("gamma topic",)),
]


def _langfuse(trace_id, question="what about the topic?", docs=("a.md",)):
    output = [{"page_content": "x", "metadata": {"source": d}} for d in docs]
    return {
        "id": trace_id,
        "input": {"question": question},
        "observations": [{"type": "RETRIEVER", "name": "r", "output": output}],
    }


def _langsmith(trace_id, docs=("a.md",)):
    output = {"documents": [{"page_content": "x", "metadata": {"source": d}} for d in docs]}
    return [
        {"id": trace_id, "trace_id": trace_id, "run_type": "chain", "inputs": {"question": "topic?"}},
        {
            "id": trace_id + "-r",
            "trace_id": trace_id,
            "parent_run_id": trace_id,
            "run_type": "retriever",
            "outputs": output,
        },
    ]


def test_both_tools_are_recognised_and_anything_else_is_refused():
    assert source_of([_langfuse("t")]) == "langfuse"
    assert source_of(_langsmith("t")) == "langsmith"
    for records in ([], [{"id": "x"}], [_langfuse("t"), *_langsmith("u")]):
        with pytest.raises(SystemExit, match="can't tell"):
            source_of(records)


@pytest.mark.parametrize("records", [[_langfuse("t1"), _langfuse("t2")], _langsmith("t1") + _langsmith("t2")])
def test_only_the_failed_questions_are_planned(records):
    plan = prepare(records, PAGES, ["t2"])
    assert [q.id for q in plan.questions] == ["t2"]
    assert plan.questions[0].retrieved == [PAGES[0]]
    assert [q.id for q in prepare(records, PAGES, None).questions] == ["t1", "t2"]


def test_wrong_lists_and_repeated_traces_are_refused():
    with pytest.raises(SystemExit, match="aren't in the export, for example nope"):
        prepare([_langfuse("t1")], PAGES, ["t1", "nope"])
    with pytest.raises(SystemExit, match="empty"):
        prepare([_langfuse("t1")], PAGES, [])
    with pytest.raises(SystemExit, match="twice"):
        prepare([_langfuse("t1"), _langfuse("t1")], PAGES, None)
    with pytest.raises(SystemExit, match="no page"):
        prepare([_langfuse("t1")], [], None)


def test_a_question_is_left_out_when_part_of_what_the_agent_saw_is_unknown():
    lost_id = _langfuse("no-id")
    lost_id["observations"][0]["output"].append({"page_content": "no metadata"})
    no_question = _langfuse("no-question", question="")
    no_step = {**_langfuse("no-step"), "observations": []}
    plan = prepare(
        [_langfuse("ok"), _langfuse("lost", docs=("a.md", "gone.md")), lost_id, no_question, no_step],
        PAGES,
        None,
    )
    assert [q.id for q in plan.questions] == ["ok"]
    reasons = {r["id"]: r["reason"] for r in plan.left_out}
    assert reasons["lost"] == (
        '1 of 2 documents the agent retrieved aren\'t in the docs folder, for example "gone.md"'
    )
    assert "no ID" in reasons["no-id"]
    assert "no question" in reasons["no-question"]
    assert "no retrieval step" in reasons["no-step"]


def test_passages_of_one_page_count_once():
    plan = prepare([_langfuse("t", docs=("b.md#1", "b.md#2", "a.md"))], PAGES, None)
    assert plan.questions[0].retrieved == [PAGES[1], PAGES[0]]


def test_causes_and_evidence_are_reported_by_page():
    plan = prepare([_langfuse("t1"), _langfuse("t2", docs=("b.md",))], PAGES, None)
    report = diagnose_all(plan, FakeChat(needed=["b.md#2"]))
    assert [(r["id"], r["cause"]) for r in report.rows] == [("t1", "retrieval"), ("t2", "model")]
    assert report.rows[0]["evidence"] == [{"path": "b.md", "title": "Page B"}]
    assert report.stopped is None
    assert report.counts() == {"retrieval": 1, "model": 1, "missing_knowledge": 0}


def test_the_most_checks_is_never_passed():
    plan = prepare([_langfuse("t1"), _langfuse("t2", docs=("b.md",))], PAGES, None)
    for chat in (FakeChat(), FakeChat(needed=["a.md"]), FakeChat(broken=True)):
        diagnose_all(plan, chat)
        assert 0 < len(chat.calls) <= plan.most_checks()


@pytest.mark.parametrize(
    ("error", "stopped"),
    [(BudgetExceededError("budget spent"), "budget spent"), (KeyboardInterrupt(), "stopped by you")],
)
def test_a_stopped_run_keeps_what_was_done(error, stopped):
    class Stops(FakeChat):
        def chat(self, messages, max_tokens=800):
            if "second" in messages[1]["content"].partition("\n")[0]:
                raise error
            return super().chat(messages, max_tokens)

    plan = prepare([_langfuse(t, f"{t} topic?") for t in ("first", "second", "third")], PAGES, None)
    report = diagnose_all(plan, Stops(needed=["a.md"]))
    assert [r["id"] for r in report.rows] == ["first"]
    assert report.stopped == stopped
    assert [r["id"] for r in report.left_out] == ["second", "third"]
    assert "This run is incomplete" in render(report)


def test_a_failed_call_leaves_out_one_question_without_the_providers_words():
    class Flaky(FakeChat):
        def chat(self, messages, max_tokens=800):
            if "first" in messages[1]["content"].partition("\n")[0]:
                raise LLMError("model call failed with HTTP 502: private words")
            return super().chat(messages, max_tokens)

    plan = prepare([_langfuse(t, f"{t} topic?") for t in ("first", "second")], PAGES, None)
    report = diagnose_all(plan, Flaky(needed=["a.md"]))
    assert [r["id"] for r in report.rows] == ["second"]
    assert report.left_out[0]["reason"] == "model call failed with HTTP 502"
    assert report.stopped is None


def test_every_question_is_kept_as_its_done_with_what_it_cost():
    class Flaky(FakeChat):
        def chat(self, messages, max_tokens=800):
            if "first" in messages[1]["content"].partition("\n")[0]:
                self.calls.append(messages)
                raise LLMError("model call failed with HTTP 502: x")
            return super().chat(messages, max_tokens)

        def usage_report(self):
            return {"calls": len(self.calls)}

    seen = []
    plan = prepare([_langfuse(t, f"{t} topic?") for t in ("first", "second")], PAGES, None)
    report = diagnose_all(
        plan,
        Flaky(needed=["a.md"]),
        keep=lambda r: seen.append((len(r.rows), len(r.left_out), r.stopped, r.usage["calls"])),
    )
    assert seen[0] == (0, 1, CUT_SHORT, 1)
    assert seen[1][:3] == (1, 1, CUT_SHORT)
    assert seen[1][3] == report.usage["calls"] > 1


def test_the_page_escapes_everything_and_loads_nothing(tmp_path):
    bad = '<script>alert(1)</script><img src=x onerror="y">'
    pages = [Page("a.md", bad, ("alpha topic",))]
    plan = prepare([_langfuse(bad, bad), _langfuse("lost", bad, docs=(bad,))], pages, None)
    page = pathlib.Path(
        write(diagnose_all(plan, FakeChat(needed=["a.md"])), str(tmp_path / "out"))
    ).read_text()
    assert "<script" not in page
    assert "<img" not in page
    assert "&lt;script&gt;" in page
    assert "default-src 'none'" in page
    assert not re.search(r'\b(src|srcset|action)="', page)


def test_the_accuracy_note_matches_the_recorded_result():
    record = (ROOT / "bench/results/t1-held-out.md").read_text()
    cells = {k: int(n) for k, n in re.findall(r"\| (\w+ → [a-z ]+?)(?: \(right\))? \| (\d+) \|", record)}
    said = lambda cause: sum(n for k, n in cells.items() if k.endswith(f"→ {cause}"))  # noqa: E731
    assert sum(cells.values()) == 140
    assert f"{cells['retrieval → retrieval']} of {said('retrieval')} times" in ACCURACY
    assert f"{cells['model → model']} of {said('model')} times" in ACCURACY
    for right, n in ((81, 140), (cells["retrieval → retrieval"], said("retrieval")), (8, said("model"))):
        low, high = wilson(right, n)
        assert f"({right / n:.0%}; " in ACCURACY
        assert f"{low:.0%} to {high:.0%})" in ACCURACY
    assert cells["retrieval → retrieval"] + cells["model → model"] == 81


def test_the_accuracy_note_says_the_setup_differs_and_how():
    assert "own setup hasn't been measured" in ACCURACY
    plan = (ROOT / "bench/plan.md").read_text()
    assert "keyword and vector deeper search" in plan
    assert "deep_k 100" in plan
    assert "100 documents deep" in ACCURACY
    assert f"keyword only, {DEEP_K} deep" in ACCURACY


def test_the_sample_runs_from_a_clone_with_no_key(tmp_path):
    # as a user would: plain Python, another folder, no environment
    done = subprocess.run(
        [sys.executable, "-S", str(ROOT / "kfaas-gap"), "sample"],
        cwd=tmp_path,
        env={"PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "retrieval: 4" in done.stdout
    data = json.loads((tmp_path / "kfaas-gap-report" / "report.json").read_text())
    assert data["by_cause"] == {"retrieval": 4, "model": 1, "missing_knowledge": 2}
    assert data["sample"] is True
    assert "This is a sample" in (tmp_path / "kfaas-gap-report" / "index.html").read_text()


@pytest.fixture
def files(tmp_path, monkeypatch):
    for name in ("LLM_API_KEY", "OPENROUTER_API_KEY", "LLM_MODEL", "LLM_TOKEN_BUDGET", "LLM_COST_CAP_USD"):
        monkeypatch.delenv(name, raising=False)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Page A\n\nalpha topic")
    (tmp_path / "traces.json").write_text(json.dumps([_langfuse("t1")]))
    (tmp_path / "failed.txt").write_text("t1\n")
    return [
        "report",
        *("--traces", str(tmp_path / "traces.json"), "--docs", str(docs)),
        *("--failed", str(tmp_path / "failed.txt"), "--out", str(tmp_path / "out")),
    ]


def test_a_dry_run_needs_no_key_and_writes_nothing(files, tmp_path, capsys):
    assert cli.main([*files, "--dry-run"]) == 0
    assert "1 question can be diagnosed" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_a_paid_run_asks_first_and_names_the_host(files, tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="LLM_API_KEY"):
        cli.main(files)
    monkeypatch.setenv("LLM_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    monkeypatch.setenv("LLM_BASE_URL", "https://user:pw@models.example.com/v1")
    monkeypatch.setattr(cli, "diagnose_all", lambda *a: pytest.fail("ran without a yes"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit, match="--yes"):
        cli.main(files)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert cli.main(files) == 1
    said = capsys.readouterr().out
    assert "to models.example.com (some/model)" in said
    assert "No spending limit" in said
    assert "pw" not in said
    assert "sk-test" not in said


def test_a_yes_runs_and_saves_the_report(files, tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    monkeypatch.setattr(
        cli.ChatClient, "chat", lambda self, m, max_tokens=800: FakeChat(needed=["a.md"]).chat(m)
    )
    assert cli.main([*files, "--yes"]) == 0
    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert data["by_cause"]["model"] == 1
    assert data["complete"] is True


def test_the_failed_list_can_be_json_or_lines(tmp_path):
    path = tmp_path / "f"
    path.write_text('["a", "b"]')
    assert cli.read_failed(str(path)) == ["a", "b"]
    path.write_text("a\n\n b \n")
    assert cli.read_failed(str(path)) == ["a", "b"]
    for bad in ("[1]", '["a"'):
        path.write_text(bad)
        with pytest.raises(SystemExit):
            cli.read_failed(str(path))


def test_a_missing_file_is_named(files):
    files[2] += ".gone"
    with pytest.raises(SystemExit, match=r"can't read or write .*\.gone"):
        cli.main(files)
