import json

import pytest
from bench.system.detect import _short_error, run
from tests.test_detector import FakeChat, fetch, search

from kfaas_gaps.llm import BudgetExceededError, ChatClient, LLMError


def _trace(qid, n=10):
    docs = [
        {"doc_id": f"d{i}", "path": f"p/{i}.json", "source": "src", "date": "", "title": "", "score": 1.0}
        for i in range(n)
    ]
    return {
        "id": f"t-{qid}",
        "input": {"question_id": qid, "question": f"question {qid}?"},
        "observations": [{"type": "SPAN", "name": "retrieve", "output": {"documents": docs}}],
    }


class Usage(FakeChat):
    def usage_report(self):
        return {"calls": len(self.calls)}


def _traces(tmp_path, ids):
    p = tmp_path / "traces.jsonl"
    p.write_text("".join(json.dumps(_trace(q)) + "\n" for q in ids))
    return str(p)


def test_labels_details_and_summary_are_written(tmp_path):
    out = tmp_path / "out"
    summary = run(
        _traces(tmp_path, ["q_a", "q_b", "q_c"]),
        ["q_a", "q_b"],
        search,
        fetch,
        Usage(needed=["d3"]),
        str(out),
    )
    assert summary["complete"] is True
    assert summary["by_cause"] == {"model": 2}
    labels = [json.loads(line) for line in (out / "labels.jsonl").read_text().splitlines()]
    assert labels == [{"id": "q_a", "cause": "model"}, {"id": "q_b", "cause": "model"}]
    details = [json.loads(line) for line in (out / "details.jsonl").read_text().splitlines()]
    assert details[0]["evidence"] == ["d3"]
    assert "text of" not in (out / "details.jsonl").read_text()  # no document text


def test_failed_ids_without_a_trace_or_repeated_are_refused(tmp_path):
    traces = _traces(tmp_path, ["q_a"])
    with pytest.raises(SystemExit, match="no trace"):
        run(traces, ["q_x"], search, fetch, Usage(), str(tmp_path / "o"))
    with pytest.raises(SystemExit, match="repeat"):
        run(traces, ["q_a", "q_a"], search, fetch, Usage(), str(tmp_path / "o"))


def test_a_spent_budget_stops_the_run_incomplete(tmp_path):
    class Broke(Usage):
        def chat(self, messages, max_tokens=800):
            raise BudgetExceededError("token budget of 10 spent")

    summary = run(_traces(tmp_path, ["q_a"]), ["q_a"], search, fetch, Broke(), str(tmp_path / "o"))
    assert summary["complete"] is False
    assert "budget" in summary["stopped_reason"]


def test_a_failed_model_call_skips_that_question_and_the_rest_go_on(tmp_path):
    class Flaky(Usage):
        def chat(self, messages, max_tokens=800):
            if "question q_a?" in messages[-1]["content"]:
                raise LLMError("model call failed with HTTP 502: the provider's own words")
            return super().chat(messages, max_tokens)

    out = tmp_path / "o"
    summary = run(
        _traces(tmp_path, ["q_a", "q_b"]), ["q_a", "q_b"], search, fetch, Flaky(needed=["d3"]), str(out)
    )
    assert summary["complete"] is False
    assert summary["stopped_reason"] is None
    assert summary["errors"] == [{"id": "q_a", "error": "model call failed with HTTP 502"}]
    assert [json.loads(line)["id"] for line in (out / "labels.jsonl").read_text().splitlines()] == ["q_b"]


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--deep-k", "0"], "at least 1"),
        (["--pool", "0"], "at least 1"),
        (["--reranker", "x/y"], "--reranker needs --vectors"),
        (["--vectors", "v"], "--vectors needs --corpus-sha256"),
        (
            ["--vectors", "v", "--corpus-sha256", "c" * 64, "--pool", "10", "--deep-k", "21"],
            "reads past the pool",
        ),
    ],
)
def test_the_options_are_checked_before_any_work(tmp_path, args, error):
    from bench.system.detect import main

    failed = tmp_path / "failed.json"
    failed.write_text("[]")
    with pytest.raises(SystemExit, match=error):
        main([str(tmp_path / "t.jsonl"), str(failed), str(tmp_path / "i.sqlite"), str(tmp_path / "o"), *args])


def test_with_quotes_the_summary_records_the_setting_and_unverified_citations(tmp_path):
    from tests.test_detector import QuoteChat, fetch_facts

    class QuoteUsage(QuoteChat):
        def usage_report(self):
            return {"calls": len(self.calls)}

    out = tmp_path / "out"
    chat = QuoteUsage(needed=["d3"], quote={"d3": "a sentence that no document holds anywhere"})
    summary = run(_traces(tmp_path, ["q_a"]), ["q_a"], search, fetch_facts, chat, str(out), quotes=True)
    assert summary["settings"]["quotes"] == {"min_words": 4, "check_tokens": 600}
    assert summary["unverified_citations"] >= 1
    details = (out / "details.jsonl").read_text()
    assert '"unverified": ["d3"]' in details
    assert "no document holds" not in details  # never the quote


def test_without_quotes_the_summary_is_as_before(tmp_path):
    summary = run(
        _traces(tmp_path, ["q_a"]), ["q_a"], search, fetch, Usage(needed=["d3"]), str(tmp_path / "o")
    )
    assert "quotes" not in summary["settings"]
    assert "unverified_citations" not in summary


@pytest.mark.parametrize(
    ("status", "raw", "stored"),
    [
        (502, b'{"error": {"message": "secret words"}}', "model call failed with HTTP 502"),
        (200, b'{"error": {"message": "secret words"}}', "the endpoint returned an error"),
        (200, b"<html>", "the endpoint returned a reply that isn't JSON"),
        (200, b"{}", "the reply has no choices[0].message"),
        (0, b"", "model call failed with HTTP 0: TimeoutError"),
    ],
)
def test_a_stored_error_says_what_failed_without_the_providers_words(status, raw, stored):
    def transport(url, headers, body, timeout):
        if status == 0:
            raise TimeoutError("secret words")
        return status, raw

    client = ChatClient(model="m", api_key="sk-test-not-a-real-key", transport=transport, retries=0)
    with pytest.raises(LLMError) as caught:
        client.chat([{"role": "user", "content": "q"}])
    assert _short_error(caught.value) == stored
