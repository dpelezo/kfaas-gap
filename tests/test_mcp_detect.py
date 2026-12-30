"""T1 through the MCP server (bench/system/mcp_detect.py): scripted assistants, no network."""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable

import pytest

pytest.importorskip("mcp")

from bench.system import mcp_detect  # noqa: E402
from bench.system.baseline_agent import Retrieved, make_trace  # noqa: E402
from bench.system.mcp_detect import ToolClient, file_sha256  # noqa: E402
from bench.system.mcp_detect import run as _run_harness  # noqa: E402

from kfaas_gaps.keyword_index import Hit  # noqa: E402

DOCS = {
    "wiki/vpn.md": ("VPN setup", "To connect to the VPN, open the client and choose the Austin gateway."),
    "wiki/badges.md": ("Badges", "Lost badges are replaced at the front desk in building 2 within a day."),
    "wiki/parking.md": ("Parking", "Visitors park in lot C. The parking office closes at 6 pm on Fridays."),
}
QUESTIONS = {
    "q1": ("Which gateway does the VPN use?", ["wiki/vpn.md"]),
    "q2": ("When does the parking office close on Fridays?", ["wiki/badges.md"]),
}


def _corpus(folder: str, extra: dict[str, tuple[str, str]] | None = None) -> str:
    path = os.path.join(folder, "corpus.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for n, (p, (title, text)) in enumerate({**DOCS, **(extra or {})}.items()):
            fh.write(
                json.dumps(
                    {"doc_id": f"d{n}", "source": "wiki", "path": p, "title": title, "text": text, "date": ""}
                )
                + "\n"
            )
    return path


def _traces(folder: str, questions: dict[str, tuple[str, list[str]]] = QUESTIONS) -> str:
    path = os.path.join(folder, "traces.jsonl")
    ids = {p: f"d{n}" for n, p in enumerate(DOCS)}
    with open(path, "w", encoding="utf-8") as fh:
        for qid, (question, paths) in questions.items():
            docs = [
                Retrieved(Hit(ids.get(p, "dx"), "wiki", p, "", p, 1.0), DOCS.get(p, ("", "gone"))[1], False)
                for p in paths
            ]
            given = "\n".join(d.text for d in docs)
            messages = [
                {"role": "system", "content": "Answer from the documents."},
                {"role": "user", "content": f"{given}\n\nQuestion: {question}"},
            ]
            trace = make_trace(
                {"id": qid, "question": question, "split": "tuning"},
                docs,
                messages,
                None,
                "I don't know.",
                [],
                [],
                None,
            )
            fh.write(json.dumps(trace) + "\n")
    return path


def _setup(tmp_path, questions=QUESTIONS, extra=None) -> tuple[str, str, list[str]]:
    return _corpus(str(tmp_path), extra), _traces(str(tmp_path), questions), list(questions)


Turn = Callable[[list[dict], str], tuple[str, dict] | str]


def _fake(turn: Turn, cost: float = 0.0001) -> Callable:
    """A model whose next move `turn` picks from the conversation so far: a (tool, arguments) call,
    or text to end with."""

    def transport(url, headers, payload, timeout):
        messages = json.loads(payload)["messages"]
        trace_id = messages[1]["content"].rsplit("trace_id: ", 1)[1]
        move = turn(messages, trace_id)
        if isinstance(move, str):
            message = {"role": "assistant", "content": move}
        else:
            name, args = move
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{len(messages)}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "cost": cost}
        return 200, json.dumps({"choices": [{"message": message}], "usage": usage}).encode()

    return transport


def _client(transport, **kw) -> ToolClient:
    return ToolClient(
        model="test/model", api_key="sk-test-fake", transport=transport, sleep=lambda s: None, **kw
    )


def run(traces, failed, corpus, out, client, max_calls, dry_run=False):
    return _run_harness(traces, failed, corpus, out, client, max_calls, file_sha256(corpus), dry_run)


def _results(messages: list[dict]) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "tool"]


def _searched(messages: list[dict]) -> bool:
    """Whether the assistant has made the extra search (its own calls, not the guidance text)."""
    calls = [tc for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []]
    return any("also_search" in json.loads(tc["function"]["arguments"]) for tc in calls)


def _naming(*passages: str) -> Turn:
    def turn(messages, trace_id):
        if not _results(messages):
            return ("diagnose_wrong_answer", {"trace_id": trace_id})
        if not _searched(messages):  # the extra search comes before any finding
            return ("diagnose_wrong_answer", {"trace_id": trace_id, "also_search": ["parking office Friday"]})
        return ("make_gap_report", {"findings": [{"trace_id": trace_id, "passages": list(passages)}]})

    return turn


def _read(out: str, name: str) -> list[dict]:
    with open(os.path.join(out, name), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def test_dry_run_takes_the_longest_path_and_labels_every_failure(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    out = str(tmp_path / "out")
    client = ToolClient(model="dry-run/scripted", api_key="", transport=mcp_detect.scripted)
    summary = run(traces, failed, corpus, out, client, 100, dry_run=True)
    labels = _read(out, "labels.jsonl")
    assert sorted(r["id"] for r in labels) == failed
    assert {r["cause"] for r in labels} == {"missing_knowledge"}  # it names nothing
    assert summary["outcomes"]["labelled"] == 2
    assert summary["complete"]
    assert summary["per_failure"]["calls"]["most"] == 3  # diagnose, one extra search, report
    assert summary["per_failure"]["prompt_tokens"]["most"] > 0
    assert summary["dry_run"]
    assert "estimated" in summary["token_note"]


def test_the_session_decides_the_cause_from_the_passages_named(tmp_path):
    corpus, traces, failed = _setup(tmp_path)

    def turn(messages, trace_id):
        if not _results(messages):
            return ("diagnose_wrong_answer", {"trace_id": trace_id})
        if len(_results(messages)) == 1:
            return ("diagnose_wrong_answer", {"trace_id": trace_id, "also_search": ["gateway parking"]})
        first = _results(messages)[0]
        # q1's answer is in what search returned (A1); q2's only in a page search missed
        names = ["A1"] if "VPN" in first.split("FROM THE DOCS")[0] else ["B1"]
        assert "B1" in first or names == ["A1"]
        return ("make_gap_report", {"findings": [{"trace_id": trace_id, "passages": names}]})

    out = str(tmp_path / "out")
    summary = run(traces, failed, corpus, out, _client(_fake(turn)), 8)
    causes = {r["id"]: r["cause"] for r in _read(out, "labels.jsonl")}
    assert causes == {"q1": "model", "q2": "retrieval"}
    details = {r["id"]: r for r in _read(out, "details.jsonl")}
    assert details["q1"]["named"] == ["A1"]
    assert details["q1"]["calls"] == 3  # diagnose, the extra search, report
    # the corpus document IDs of what each was shown and what it named (vpn.md is d0, parking.md d2)
    assert details["q1"]["named_docs"] == ["d0"]
    assert "d0" in details["q1"]["shown_docs"]
    assert details["q2"]["named_docs"] == ["d2"]
    assert set(details["q2"]["shown_docs"]) >= {"d1", "d2"}
    assert "text" not in json.dumps(details)  # no document text in the details
    assert summary["settings"]["max_calls"] == 8
    assert summary["settings"]["prompt_caching"] == "none"


def test_the_tool_call_limit_is_a_wrong_label_not_unfinished(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    out = str(tmp_path / "out")
    summary = run(traces, failed, corpus, out, _client(_fake(_naming("A1"))), 1)
    assert {r["cause"] for r in _read(out, "labels.jsonl")} == {"none"}
    assert summary["outcomes"]["limit"] == 2
    assert summary["unfinished"] == 0
    assert summary["complete"]


def test_ending_without_a_report_and_a_refused_report_are_wrong_labels(tmp_path):
    corpus, traces, failed = _setup(tmp_path)

    def turn(messages, trace_id):
        if not _results(messages):
            return ("diagnose_wrong_answer", {"trace_id": trace_id})
        if trace_id == traces_of["q1"]:
            return "I think it's the prompt."
        if len(_results(messages)) == 1:
            return ("make_gap_report", {"findings": [{"trace_id": trace_id, "passages": ["Z9"]}]})
        assert "has no passage" in _results(messages)[-1]  # the server's own refusal
        return "Done."

    with open(traces, encoding="utf-8") as fh:
        traces_of = {json.loads(line)["input"]["question_id"]: json.loads(line)["id"] for line in fh}
    out = str(tmp_path / "out")
    summary = run(traces, failed, corpus, out, _client(_fake(turn)), 8)
    outcomes = {r["id"]: r["outcome"] for r in _read(out, "details.jsonl")}
    assert outcomes == {"q1": "no_report", "q2": "refused_report"}
    assert {r["cause"] for r in _read(out, "labels.jsonl")} == {"none"}
    assert summary["complete"]


def test_a_call_about_another_failure_is_refused_and_counted(tmp_path):
    corpus, traces, failed = _setup(tmp_path)

    def turn(messages, trace_id):
        results = _results(messages)
        if not results:
            return ("diagnose_wrong_answer", {"trace_id": "someone-else"})
        assert results[-1] == f"Error: this conversation is about trace_id {trace_id} only"
        return "Stopping."

    out = str(tmp_path / "out")
    run(traces, failed, corpus, out, _client(_fake(turn)), 8)
    assert {(r["outcome"], r["calls"]) for r in _read(out, "details.jsonl")} == {("no_report", 1)}


def test_a_provider_error_after_one_retry_is_unfinished(tmp_path, monkeypatch):
    corpus, traces, failed = _setup(tmp_path)
    tries = []

    def broken(url, headers, payload, timeout):
        tries.append(1)
        return 503, b'{"error": "down"}'

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-fake")
    monkeypatch.setenv("LLM_MODEL", "test/model")
    client = ToolClient.from_env(transport=broken, sleep=lambda s: None)  # as the CLI makes it
    out = str(tmp_path / "out")
    summary = run(traces, failed, corpus, out, client, 8)
    assert len(tries) == 4  # each failure: one call and one retry, not the client's own retries too
    assert summary["outcomes"]["provider_error"] == 2
    assert summary["unfinished"] == 2
    assert not summary["complete"]  # 2 of 2 is more than 5%
    assert {r["cause"] for r in _read(out, "labels.jsonl")} == {"none"}


def test_a_failure_after_a_tool_call_keeps_its_count(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    fine = _fake(_naming("A1"))

    def flaky(url, headers, payload, timeout):
        if "tool_call_id" in payload.decode():  # the step after diagnose_wrong_answer
            return 500, b'{"error": "down"}'
        return fine(url, headers, payload, timeout)

    out = str(tmp_path / "out")
    run(traces, failed, corpus, out, _client(flaky), 8)
    assert {(r["outcome"], r["calls"]) for r in _read(out, "details.jsonl")} == {("provider_error", 1)}


def test_a_budget_stop_leaves_the_rest_unfinished_and_stops_calling(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    calls = []

    def transport(*args):
        calls.append(1)
        return _fake(_naming("A1"))(*args)

    out = str(tmp_path / "out")
    summary = run(traces, failed, corpus, out, _client(transport, budget=1_000), 8)
    assert calls == []  # the first estimate doesn't fit
    assert summary["outcomes"]["budget_stop"] == 2
    assert summary["stopped_reason"]
    assert not summary["complete"]


def test_a_failure_whose_documents_arent_in_the_corpus_is_left_out(tmp_path):
    questions = {**QUESTIONS, "q3": ("What is the wifi password?", ["wiki/gone.md"])}
    corpus, traces, failed = _setup(tmp_path, questions)
    out = str(tmp_path / "out")
    summary = run(traces, failed, corpus, out, _client(_fake(_naming("A1"))), 8)
    assert summary["outcomes"]["left_out"] == 1
    assert summary["outcomes"]["labelled"] == 2
    assert {r["id"]: r["cause"] for r in _read(out, "labels.jsonl")}["q3"] == "none"


def test_the_tools_and_instructions_come_from_the_server(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    seen: dict = {}

    def transport(url, headers, payload, timeout):
        body = json.loads(payload)
        seen.update(
            tools=[t["function"]["name"] for t in body["tools"]],
            system=body["messages"][0]["content"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
        )
        return _fake(_naming("A1"))(url, headers, payload, timeout)

    run(traces, failed, corpus, str(tmp_path / "out"), _client(transport), 8)
    from kfaas_gaps.mcp_server import INSTRUCTIONS

    assert seen == {
        "tools": ["diagnose_wrong_answer", "make_gap_report"],
        "system": INSTRUCTIONS,
        "temperature": 0.0,
        "max_tokens": mcp_detect.MAX_TOKENS,
    }


def test_the_client_refuses_settings_the_harness_owns():
    with pytest.raises(Exception, match="tools"):
        ToolClient(model="m", api_key="k", extra_body={"tools": []})
    with pytest.raises(Exception, match="recorded"):
        ToolClient(model="m", api_key="k", recording="record", recording_path="x")


def test_inputs_are_checked(tmp_path, monkeypatch):
    corpus, traces, failed = _setup(tmp_path)
    monkeypatch.setattr(mcp_detect, "SEALED_CORPUS_SHA256", file_sha256(corpus))
    with pytest.raises(SystemExit, match="no trace"):
        run(traces, ["q9"], corpus, str(tmp_path / "o"), _client(_fake(_naming("A1"))), 8)
    ids = tmp_path / "failed.json"
    ids.write_text(json.dumps(["q1", "q1"]))
    with pytest.raises(SystemExit, match="twice"):
        mcp_detect.main(
            [traces, str(ids), corpus, str(tmp_path / "o"), "--corpus-sha256", file_sha256(corpus)]
        )
    ids.write_text(json.dumps(failed))
    with pytest.raises(SystemExit, match="--max-calls"):
        mcp_detect.main(
            [traces, str(ids), corpus, str(tmp_path / "o"), "--corpus-sha256", file_sha256(corpus)]
        )
    cut = tmp_path / "cut.jsonl"
    cut.write_text(pathlib.Path(corpus).read_text().rstrip("\n"))
    with pytest.raises(SystemExit, match="cut short"):
        run(traces, failed, str(cut), str(tmp_path / "o"), _client(_fake(_naming("A1"))), 8)
    with pytest.raises(SystemExit, match="not the sealed"):
        _run_harness(traces, failed, corpus, str(tmp_path / "o2"), _client(_fake(_naming("A1"))), 8, "0" * 64)


def test_a_folder_that_holds_a_run_is_refused(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    out = str(tmp_path / "out")
    run(traces, failed, corpus, out, _client(_fake(_naming("A1"))), 8)
    with pytest.raises(SystemExit, match="already holds"):
        run(traces, failed, corpus, out, _client(_fake(_naming("A1"))), 8)


def test_the_report_folder_is_removed_and_a_setup_failure_cleans_up(tmp_path, monkeypatch):
    corpus, traces, failed = _setup(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(mcp_detect.tempfile, "tempdir", str(scratch))
    here = os.getcwd()
    run(traces, failed, corpus, str(tmp_path / "out"), _client(_fake(_naming("A1"))), 8)
    monkeypatch.setattr(mcp_detect, "OFFERED", ("diagnose_wrong_answer", "no_such_tool"))
    with pytest.raises(SystemExit, match="no tool no_such_tool"):
        run(traces, failed, corpus, str(tmp_path / "out2"), _client(_fake(_naming("A1"))), 8)
    assert list(scratch.iterdir()) == []
    assert os.getcwd() == here


def test_a_dry_run_that_doesnt_reach_the_report_fails(tmp_path, monkeypatch):
    corpus, traces, failed = _setup(tmp_path)
    monkeypatch.setattr(mcp_detect, "SEALED_CORPUS_SHA256", file_sha256(corpus))
    ids = tmp_path / "failed.json"
    ids.write_text(json.dumps(failed))
    args = [traces, str(ids), corpus, str(tmp_path / "o"), "--dry-run", "--max-calls", "1"]
    with pytest.raises(SystemExit, match="didn't finish 2 of 2"):
        mcp_detect.main([*args, "--corpus-sha256", file_sha256(corpus)])


def test_the_dry_run_command_needs_no_key(tmp_path, monkeypatch, capsys):
    corpus, traces, failed = _setup(tmp_path)
    monkeypatch.setattr(mcp_detect, "SEALED_CORPUS_SHA256", file_sha256(corpus))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    ids = tmp_path / "failed.json"
    ids.write_text(json.dumps(failed))
    mcp_detect.main(
        [traces, str(ids), corpus, str(tmp_path / "o"), "--dry-run", "--corpus-sha256", file_sha256(corpus)]
    )
    assert json.loads(capsys.readouterr().out)["outcomes"]["labelled"] == 2


def test_the_command_takes_only_the_sealed_corpus_and_binds_the_summary_to_its_labels(tmp_path):
    import hashlib

    corpus, traces, failed = _setup(tmp_path)
    ids = tmp_path / "failed.json"
    ids.write_text(json.dumps(failed))
    args = [traces, str(ids), corpus, str(tmp_path / "o"), "--dry-run"]
    with pytest.raises(SystemExit, match="must be the sealed corpus"):
        mcp_detect.main([*args, "--corpus-sha256", file_sha256(corpus)])
    out = str(tmp_path / "out")
    summary = run(traces, failed, corpus, out, _client(_fake(_naming("A1"))), 8)
    with open(os.path.join(out, "labels.jsonl"), "rb") as fh:
        assert summary["labels_sha256"] == hashlib.sha256(fh.read()).hexdigest()
    assert summary["settings"]["traces_sha256"] == file_sha256(traces)


def test_relative_paths_work_as_the_workflow_passes_them(tmp_path, monkeypatch):
    corpus, traces, failed = _setup(tmp_path)
    monkeypatch.chdir(tmp_path)
    summary = run(
        os.path.basename(traces), failed, os.path.basename(corpus), "out", _client(_fake(_naming("A1"))), 8
    )
    assert summary["outcomes"]["labelled"] == 2
    assert summary["settings"]["traces_sha256"] == file_sha256(traces)
    assert (tmp_path / "out" / "summary.json").exists()


def test_cache_equivalent_prices_reads_and_writes():
    # 1,000 written; then 1,000 read and 500 written; then 1,500 read and 100 written
    assert mcp_detect.cache_equivalent([1_000, 1_500, 1_600]) == round(1_250 + 100 + 625 + 150 + 125)
    assert mcp_detect.cache_equivalent([]) == 0


def test_caching_is_recorded_and_the_cached_cost_measured(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    cached = ToolClient(
        model="test/model",
        api_key="sk-test-fake",
        transport=_fake(_naming("A1")),
        extra_body={"cache_control": {"type": "ephemeral"}},
    )
    summary = run(traces, failed, corpus, str(tmp_path / "out"), cached, 8)
    assert summary["settings"]["prompt_caching"] == "automatic"
    spread = summary["per_failure"]
    assert 0 < spread["cache_equivalent_tokens"]["most"] <= 1.25 * spread["prompt_tokens"]["most"]
    plain = run(traces, failed, corpus, str(tmp_path / "out2"), _client(_fake(_naming("A1"))), 8)
    assert plain["settings"]["prompt_caching"] == "none"


def test_a_billed_failed_attempt_counts_in_the_cached_cost(tmp_path):
    corpus, traces, failed = _setup(tmp_path, {"q1": QUESTIONS["q1"]})

    def billed_error(url, headers, payload, timeout):
        reply = {
            "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "error"}],
            "usage": {"prompt_tokens": 1_000, "completion_tokens": 0, "cost": 0.0001},
        }
        return 200, json.dumps(reply).encode()

    out = str(tmp_path / "out")
    run(traces, failed, corpus, out, _client(billed_error), 8)
    (row,) = _read(out, "details.jsonl")
    assert row["outcome"] == "provider_error"
    assert row["prompt_tokens"] == 2_000
    assert row["cache_equivalent_tokens"] == round(1.25 * 1_000 + 0.1 * 1_000)  # the retry reads the first


def test_failures_skipped_after_a_budget_stop_get_no_cached_cost(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    client = _client(_fake(_naming("A1")))
    calls = []
    real = client.step

    def step(messages, tools):
        calls.append(1)
        if len(calls) == 2:
            raise mcp_detect.BudgetExceededError("spent")
        return real(messages, tools)

    client.step = step  # type: ignore[method-assign]
    out = str(tmp_path / "out")
    run(traces, failed, corpus, out, client, 8)
    rows = _read(out, "details.jsonl")
    assert [r["outcome"] for r in rows] == ["budget_stop", "budget_stop"]
    assert rows[0]["cache_equivalent_tokens"] > 0  # the conversation that spent keeps its estimate
    assert rows[1]["cache_equivalent_tokens"] == 0
    assert rows[1]["prompt_tokens"] == 0


def test_a_failure_that_names_nothing_still_records_what_it_was_shown(tmp_path):
    corpus, traces, failed = _setup(tmp_path, {"q1": QUESTIONS["q1"]})
    out = str(tmp_path / "out")
    run(traces, failed, corpus, out, _client(_fake(_naming())), 8)
    (row,) = _read(out, "details.jsonl")
    assert row["cause"] == "missing_knowledge"
    assert row["named_docs"] == []
    assert "d0" in row["shown_docs"]  # what the agent retrieved was shown


class _Embedder:
    """Stands in for the real model: every query points at the second axis."""

    model_sha256 = "m" * 64

    def embed(self, texts):
        import numpy as np

        return np.array([[0.0, 1.0]] * len(texts))


def _vector_shards(tmp_path, corpus, paths):
    from tests.test_vector_index import _shard

    folder = tmp_path / "vectors"
    folder.mkdir()
    near = {"wiki/dusk.md": [0.0, 1.0]}  # vector search finds the page keyword search can't
    _shard(
        folder,
        0,
        [near.get(p, [1.0, 0.0]) for p in paths],
        [f"d{n}" for n in range(len(paths))],
        shards=1,
        corpus=file_sha256(corpus),
        model=_Embedder.model_sha256,
        paths=paths,
    )
    _seal(folder)
    return str(folder)


def _seal(folder):
    """Record the shard files' SHA-256 in their summary, as kfaas_gaps.vectors does."""
    summary = json.loads((folder / "shard-0.summary.json").read_text())
    summary["vectors_sha256"] = file_sha256(str(folder / "shard-0.f16.npy"))
    summary["chunks_sha256"] = file_sha256(str(folder / "shard-0.chunks.jsonl"))
    (folder / "shard-0.summary.json").write_text(json.dumps(summary))


# shares no word with any question: only vector search can bring it
DUSK = {"wiki/dusk.md": ("Attendants", "Attendants leave at dusk.")}


def _vector_run(tmp_path, folder, condition=mcp_detect.VECTOR_CONDITION, vectors_run="123", extra=None):
    corpus, traces, failed = _setup(tmp_path, extra=extra)
    client = ToolClient(model="dry-run/scripted", api_key="", transport=mcp_detect.scripted)
    return _run_harness(
        traces,
        failed,
        corpus,
        str(tmp_path / "out"),
        client,
        100,
        file_sha256(corpus),
        True,
        condition,
        folder,
        vectors_run,
        _Embedder(),
    )


def test_the_vector_condition_pools_the_shards_vectors_resolved_to_parts(tmp_path):
    corpus, _, _ = _setup(tmp_path, extra=DUSK)
    summary = _vector_run(tmp_path, _vector_shards(tmp_path, corpus, [*DOCS, *DUSK]), extra=DUSK)
    assert summary["complete"]
    assert summary["outcomes"]["labelled"] == 2
    search = summary["settings"]["extra_search"]
    assert search["kind"] == "keyword+vector"
    assert search["question"] == {"keyword": 50, "vector": 50, "read": 100}
    assert search["also_search"] == {"keyword": 10, "vector": 10}
    assert (search["vectors_run"], search["chunks"], search["chunks_left_out"]) == ("123", 4, 0)
    assert search["embedding_model_sha256"] == "m" * 64
    shown = {r["id"]: r["shown_docs"] for r in _read(str(tmp_path / "out"), "details.jsonl")}
    assert "d3" in shown["q2"]  # the dusk page, by its corpus ID: from vector search only


def test_keyword_search_alone_never_shows_the_vector_only_page(tmp_path):
    corpus, traces, failed = _setup(tmp_path, extra=DUSK)
    client = ToolClient(model="dry-run/scripted", api_key="", transport=mcp_detect.scripted)
    run(traces, failed, corpus, str(tmp_path / "out"), client, 100, dry_run=True)
    shown = {r["id"]: r["shown_docs"] for r in _read(str(tmp_path / "out"), "details.jsonl")}
    assert all("d3" not in docs for docs in shown.values())  # the control for the test above


def test_a_page_without_vectors_is_refused(tmp_path):
    corpus, _, _ = _setup(tmp_path)
    folder = _vector_shards(tmp_path, corpus, ["wiki/vpn.md", "wiki/badges.md"])
    with pytest.raises(SystemExit, match="1 pages have no vectors, for example wiki/parking.md"):
        _vector_run(tmp_path, folder)


def test_vectors_go_with_the_vector_condition_only(tmp_path):
    needs = "--vectors and --vectors-run are for mcp-vector-search, and that condition needs both"
    with pytest.raises(SystemExit, match=needs):
        _vector_run(tmp_path, str(tmp_path), condition="mcp-search-first")
    with pytest.raises(SystemExit, match=needs):
        _vector_run(tmp_path, "", vectors_run="")
    with pytest.raises(SystemExit, match=needs):
        _vector_run(tmp_path, str(tmp_path), vectors_run="")  # the run it came from is recorded


def test_shards_that_differ_from_their_summary_are_refused(tmp_path):
    corpus, _, _ = _setup(tmp_path)
    folder = _vector_shards(tmp_path, corpus, list(DOCS))
    with open(os.path.join(folder, "shard-0.chunks.jsonl"), "a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(SystemExit, match="isn't the file its summary recorded"):
        _vector_run(tmp_path, folder)


def test_a_page_whose_chunks_all_fall_off_it_is_refused(tmp_path):
    from tests.test_vector_index import _shard

    corpus, _, _ = _setup(tmp_path)
    folder = tmp_path / "vectors"
    folder.mkdir()
    _shard(
        folder,
        0,
        [[1.0, 0.0]] * 3,
        ["d0", "d1", "d2"],
        shards=1,
        corpus=file_sha256(corpus),
        model=_Embedder.model_sha256,
        paths=list(DOCS),
        first=[0, 0, 999],  # the parking page's only chunk starts past its end
    )
    _seal(folder)
    with pytest.raises(SystemExit, match="1 pages have no vector left after resolving to parts"):
        _vector_run(tmp_path, str(folder))


def test_keyword_conditions_record_a_keyword_extra_search(tmp_path):
    corpus, traces, failed = _setup(tmp_path)
    client = ToolClient(model="dry-run/scripted", api_key="", transport=mcp_detect.scripted)
    summary = run(traces, failed, corpus, str(tmp_path / "out"), client, 100, dry_run=True)
    assert summary["settings"]["extra_search"] == {"kind": "keyword"}
