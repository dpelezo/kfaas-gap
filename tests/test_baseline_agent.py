import hashlib
import json

import pytest
from bench.system.baseline_agent import NOT_FOUND, parse_reply, run, select

from kfaas_gaps.keyword_index import Hit
from kfaas_gaps.llm import ChatClient

FAKE_KEY = "sk-test-not-a-real-key"
DOCS = {
    ("d1", "slack/a.json"): "The Nebula rate limit is 5000 requests per minute.",
    ("d2", "jira/b.json"): " ".join(["word"] * 2000),
}


def search(question, k):
    hits = [
        Hit("d1", "slack", "slack/a.json", "2026-03-04", "eng", 3.2),
        Hit("d2", "jira", "jira/b.json", "", "t", 1.1),
    ]
    return hits[:k]


def fetch(doc_id, path):
    return DOCS[(doc_id, path)]


def _questions(tmp_path, n=3):
    p = tmp_path / "public_questions.jsonl"
    rows = [
        {
            "id": f"q_{i}",
            "question": f"What is the Nebula limit {i}?",
            "split": "tuning" if i % 2 else "held_out",
        }
        for i in range(n)
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(p)


def _transport(contents, usage=(100, 20)):
    replies = list(contents)
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(json.loads(body))
        content = replies.pop(0)
        if isinstance(content, int):
            return content, b"{}"
        if content is NO_USAGE:
            return 200, json.dumps(
                {"choices": [{"message": {"content": GOOD}, "finish_reason": "stop"}]}
            ).encode()
        return 200, json.dumps(
            {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
            }
        ).encode()

    return transport, seen


def _client(transport, **kw):
    return ChatClient(
        model="test/model", api_key=FAKE_KEY, transport=transport, sleep=lambda s: None, retries=0, **kw
    )


NO_USAGE = object()
GOOD = json.dumps({"answer": "5000 requests per minute.", "document_ids": ["d1"]})


def test_answers_and_traces_are_written(tmp_path):
    transport, seen = _transport([GOOD] * 3)
    out = tmp_path / "run"
    summary = run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    answers = [json.loads(line) for line in (out / "answers.jsonl").read_text().splitlines()]
    traces = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]
    assert answers[0] == {"id": "q_0", "answer": "5000 requests per minute.", "document_ids": ["d1"]}
    assert summary["complete"] is True
    assert summary["usage"]["calls"] == 3
    span, gen = traces[0]["observations"]
    assert span["type"] == "SPAN"
    assert [d["doc_id"] for d in span["output"]["documents"]] == ["d1", "d2"]
    assert span["output"]["documents"][1]["truncated"] is True
    assert gen["type"] == "GENERATION"
    assert gen["model"] == "test/model"
    assert "cut to its first 1,500 words" in seen[0]["messages"][1]["content"]
    assert NOT_FOUND in seen[0]["messages"][0]["content"]


def test_split_and_limit_select_questions(tmp_path):
    transport, _ = _transport([GOOD] * 3)
    summary = run(
        _questions(tmp_path, 5),
        search,
        fetch,
        _client(transport),
        str(tmp_path / "r"),
        split="held_out",
        limit=2,
    )
    assert (summary["selected"], summary["answered_total"]) == (2, 2)


def test_a_rerun_resumes_where_it_stopped(tmp_path):
    out = str(tmp_path / "run")
    transport, _ = _transport([GOOD, GOOD])
    with pytest.raises(IndexError):  # the fake runs out of replies on the third question
        run(_questions(tmp_path), search, fetch, _client(transport), out)
    transport, seen = _transport([GOOD])
    summary = run(_questions(tmp_path), search, fetch, _client(transport), out)
    assert len(seen) == 1
    assert summary["answered_total"] == 3
    assert summary["complete"] is True


def test_a_spent_budget_stops_cleanly(tmp_path):
    transport, seen = _transport([GOOD] * 3, usage=(500_000, 0))
    summary = run(
        _questions(tmp_path), search, fetch, _client(transport, budget=1_000_000), str(tmp_path / "r")
    )
    assert len(seen) == 2  # 500,000 tokens after one call, 1,000,000 after two; the third is refused
    assert summary["stopped_by_budget"] is True
    assert summary["stopped_reason"].startswith("token budget of 1000000 spent")
    assert summary["complete"] is False


def test_a_failed_call_is_logged_and_the_run_is_incomplete(tmp_path):
    transport, _ = _transport([GOOD, 500, GOOD])
    out = tmp_path / "r"
    summary = run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    traces = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]
    errors = [json.loads(line) for line in (out / "errors.jsonl").read_text().splitlines()]
    assert summary["errors_this_run"] == 1
    assert summary["complete"] is False
    assert len(traces) == 2
    assert errors[0]["observations"][1]["level"] == "ERROR"
    for name in ("traces.jsonl", "errors.jsonl"):
        assert FAKE_KEY not in (out / name).read_text()


def test_a_retried_question_ends_with_exactly_one_trace(tmp_path):
    out = tmp_path / "r"
    transport, _ = _transport([GOOD, 500, GOOD])
    run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    with open(out / "traces.jsonl", "a") as fh:  # an interruption between the trace and the answer
        fh.write(json.dumps({"id": "t", "input": {"question_id": "q_1"}, "observations": []}) + "\n")
    transport, seen = _transport([GOOD])
    summary = run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    traces = [
        json.loads(line)["input"]["question_id"] for line in (out / "traces.jsonl").read_text().splitlines()
    ]
    assert len(seen) == 1
    assert sorted(traces) == ["q_0", "q_1", "q_2"]
    assert summary["complete"] is True


def test_complete_means_every_selected_question_was_answered(tmp_path):
    out = str(tmp_path / "r")
    transport, _ = _transport([GOOD] * 3)
    run(_questions(tmp_path, 5), search, fetch, _client(transport), out, split="held_out")
    transport, seen = _transport([GOOD] * 2)
    summary = run(_questions(tmp_path, 5), search, fetch, _client(transport), out, split="tuning")
    assert len(seen) == 2
    assert (summary["selected"], summary["answered_total"], summary["complete"]) == (2, 2, True)


def test_resuming_with_other_settings_is_refused(tmp_path):
    out = str(tmp_path / "r")
    transport, _ = _transport([GOOD] * 3)
    run(
        _questions(tmp_path),
        search,
        fetch,
        _client(transport),
        out,
        index_id="keyword.sqlite:100",
        index_sha256="a" * 64,
    )
    other = ChatClient(model="other/model", api_key=FAKE_KEY, transport=transport, retries=0)
    with pytest.raises(SystemExit, match="model"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            other,
            out,
            index_id="keyword.sqlite:100",
            index_sha256="a" * 64,
        )
    with pytest.raises(SystemExit, match="index"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            out,
            index_id="keyword.sqlite:999",
            index_sha256="a" * 64,
        )


def test_the_documented_command_starts_from_the_repo_root():
    import os
    import pathlib
    import subprocess
    import sys

    root = pathlib.Path(__file__).resolve().parents[1]
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": "src"}
    done = subprocess.run(
        [sys.executable, "-m", "bench.system.baseline_agent", "--help"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "public questions" in done.stdout


def test_bad_arguments_are_refused(tmp_path):
    transport, _ = _transport([])
    with pytest.raises(ValueError, match="split"):
        run(_questions(tmp_path), search, fetch, _client(transport), str(tmp_path / "r"), split="test")
    with pytest.raises(ValueError, match="limit"):
        run(_questions(tmp_path), search, fetch, _client(transport), str(tmp_path / "r"), limit=-1)


def test_parse_reply_keeps_only_retrieved_citations():
    answer, cited, problems = parse_reply(
        '```json\n{"answer": "x", "document_ids": ["d1", "d9", "d1"]}\n```', {"d1"}
    )
    assert (answer, cited) == ("x", ["d1"])
    assert any("d9" in p for p in problems)


def test_parse_reply_survives_a_reply_that_is_not_json():
    answer, cited, problems = parse_reply("I think it is 5000.", {"d1"})
    assert (answer, cited) == ("I think it is 5000.", [])
    assert problems == ["reply was not the requested JSON"]


def test_a_missing_or_null_citation_list_is_flagged():
    for reply in (
        '{"answer": "x"}',
        '{"answer": "x", "document_ids": null}',
        '{"answer": "x", "document_ids": false}',
    ):
        answer, cited, problems = parse_reply(reply, {"d1"})
        assert (answer, cited) == ("x", [])
        assert problems == ["document_ids was missing or not a list"]


def test_missing_token_counts_stop_a_budgeted_run(tmp_path):
    transport, seen = _transport([GOOD, NO_USAGE, GOOD])
    out = tmp_path / "r"
    summary = run(_questions(tmp_path), search, fetch, _client(transport, budget=10_000), str(out))
    assert len(seen) == 2  # the third question is never sent
    assert summary["stopped_by_budget"] is False
    assert "no token counts" in summary["stopped_reason"]
    assert summary["complete"] is False
    assert summary["answered_total"] == 1
    errors = [json.loads(line) for line in (out / "errors.jsonl").read_text().splitlines()]
    assert len(errors) == 1
    assert "budget can't be enforced" in errors[0]["observations"][1]["statusMessage"]


def test_the_summary_counts_why_replies_went_wrong(tmp_path):
    replies = [
        (
            "length",
            "",
            {
                "prompt_tokens": 100,
                "completion_tokens": 800,
                "completion_tokens_details": {"reasoning_tokens": 800},
            },
        ),
        (
            "stop",
            GOOD,
            {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "completion_tokens_details": {"reasoning_tokens": 5},
            },
        ),
        (
            "stop",
            json.dumps({"answer": "x", "document_ids": ["not-retrieved"]}),
            {"prompt_tokens": 100, "completion_tokens": 20},
        ),
    ]

    def transport(url, headers, body, timeout):
        finish, content, usage = replies.pop(0)
        reply = {"choices": [{"message": {"content": content}, "finish_reason": finish}], "usage": usage}
        return 200, json.dumps(reply).encode()

    summary = run(_questions(tmp_path), search, fetch, _client(transport), str(tmp_path / "r"))
    assert summary["replies_this_run"] == {
        "finish_reasons": {"length": 1, "stop": 2},
        "problems": {
            "dropped a cited id that wasn't retrieved": 1,
            "reply stopped at the token limit": 1,
            "reply was not the requested JSON": 1,
        },
        "empty_answers": 1,
        "empty_answers_by_finish_reason": {"length": 1},
        "reasoning_tokens": 805,
        "reasoning_tokens_in_empty_answers": 800,
    }


def test_odd_finish_reasons_are_logged_as_plain_labels(tmp_path):
    finishes = ["::warning::forged", None, "stop"]

    def transport(url, headers, body, timeout):
        reply = {
            "choices": [{"message": {"content": GOOD}, "finish_reason": finishes.pop(0)}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
        return 200, json.dumps(reply).encode()

    summary = run(_questions(tmp_path), search, fetch, _client(transport), str(tmp_path / "r"))
    assert summary["replies_this_run"]["finish_reasons"] == {"none": 1, "other": 1, "stop": 1}


def title_path_search(question, k):
    hits = [
        Hit("d1", "slack", "slack/a.json", "2026-03-04", "eng", 2.0),  # already shown: skipped
        Hit("d3", "slack", "slack/c.json", "2026-03-05", "eng", 1.5),
        Hit("d3", "slack", "slack/c2.json", "2026-03-05", "eng", 1.4),  # d3's second file: skipped
        Hit("d4", "jira", "jira/d.json", "", "t", 1.0),
    ]
    return hits[:k]


MORE = {
    ("d3", "slack/c.json"): "Nebula tracker.",
    ("d3", "slack/c2.json"): "Again.",
    ("d4", "jira/d.json"): "Other.",
}


def fetch_more(doc_id, path):
    return {**DOCS, **MORE}[(doc_id, path)]


def test_each_new_document_takes_one_extra_slot():
    from bench.system.baseline_agent import retrieve

    docs = retrieve("q", search, fetch_more, extra_search=title_path_search, extra=2)
    assert [(d.hit.doc_id, d.hit.path, d.via) for d in docs][2:] == [
        ("d3", "slack/c.json", "title_path"),
        ("d4", "jira/d.json", "title_path"),
    ]


def test_extra_title_path_files_are_added_after_the_keyword_files_and_labelled(tmp_path):
    transport, seen = _transport([GOOD] * 3)
    out = tmp_path / "run"
    summary = run(
        _questions(tmp_path),
        search,
        fetch_more,
        _client(transport),
        str(out),
        split="tuning",
        extra_search=title_path_search,
        extra_fields=1,
        field_index_id="fields.sqlite:10",
    )
    span = json.loads((out / "traces.jsonl").read_text().splitlines()[0])["observations"][0]
    docs = span["output"]["documents"]
    assert [(d["doc_id"], d["via"]) for d in docs] == [
        ("d1", "keyword"),
        ("d2", "keyword"),
        ("d3", "title_path"),
    ]
    assert span["input"]["extra"] == {"k": 1, "index": "title-path-bm25"}
    assert "[document 3] id=d3" in seen[0]["messages"][1]["content"]
    assert summary["extra_fields"] == 1
    settings = json.loads((out / "run.json").read_text())
    assert (settings["extra_fields"], settings["field_index"]) == (1, "fields.sqlite:10")


def test_a_default_run_records_the_same_settings_and_trace_as_before(tmp_path):
    transport, _ = _transport([GOOD] * 3)
    out = tmp_path / "run"
    summary = run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    settings = json.loads((out / "run.json").read_text())
    span = json.loads((out / "traces.jsonl").read_text().splitlines()[0])["observations"][0]
    assert "extra_fields" not in settings
    assert "extra_fields" not in summary
    assert "extra" not in span["input"]
    assert "via" not in span["output"]["documents"][0]


def test_resuming_with_another_extra_setting_is_refused(tmp_path):
    out = str(tmp_path / "r")
    transport, _ = _transport([GOOD] * 6)
    kw = {"split": "tuning", "extra_search": title_path_search, "field_index_id": "fields.sqlite:10"}
    run(_questions(tmp_path), search, fetch_more, _client(transport), out, extra_fields=1, **kw)
    with pytest.raises(SystemExit, match="extra_fields"):
        run(_questions(tmp_path), search, fetch_more, _client(transport), out, extra_fields=2, **kw)
    with pytest.raises(SystemExit, match="field_index"):
        run(
            _questions(tmp_path),
            search,
            fetch_more,
            _client(transport),
            out,
            split="tuning",
            extra_search=title_path_search,
            extra_fields=1,
            field_index_id="fields.sqlite:99",
        )
    with pytest.raises(SystemExit, match="extra_fields"):
        run(_questions(tmp_path), search, fetch_more, _client(transport), out, split="tuning")


def test_bad_extra_settings_are_refused(tmp_path):
    transport, _ = _transport([])
    out = str(tmp_path / "r")
    with pytest.raises(ValueError, match="extra_fields must be"):
        run(_questions(tmp_path), search, fetch, _client(transport), out, extra_fields=11)
    with pytest.raises(ValueError, match="needs a title-and-path search"):
        run(_questions(tmp_path), search, fetch, _client(transport), out, split="tuning", extra_fields=2)
    kw = {"extra_fields": 2, "extra_search": title_path_search}
    with pytest.raises(ValueError, match="its index id"):
        run(_questions(tmp_path), search, fetch, _client(transport), out, split="tuning", **kw)
    for split in ("held_out", "all"):
        with pytest.raises(ValueError, match="tuning experiment"):
            run(
                _questions(tmp_path),
                search,
                fetch,
                _client(transport),
                out,
                split=split,
                field_index_id="f:1",
                **kw,
            )


def test_the_command_line_needs_a_field_index_for_extra_files(tmp_path, capsys):
    from bench.system.baseline_agent import main

    with pytest.raises(SystemExit):
        main([_questions(tmp_path), "keyword.sqlite", str(tmp_path / "r"), "--extra-fields", "5"])
    assert "--extra-fields needs --field-index" in capsys.readouterr().err


# --reflect (issue #60): draft, reflection, and one more search when the reflection names a gap


def reflect_search(question, k):
    if question.startswith("Nebula tracker"):
        hits = [
            Hit("d1", "slack", "slack/a.json", "2026-03-04", "eng", 2.0),  # already shown: skipped
            Hit("d3", "slack", "slack/c.json", "2026-03-05", "eng", 1.5),
            Hit("d3", "slack", "slack/c2.json", "2026-03-05", "eng", 1.4),  # d3's second file: skipped
            Hit("d4", "jira", "jira/d.json", "", "t", 1.0),
        ]
        return hits[:k]
    if question == "only shown documents":
        return [Hit("d2", "jira", "jira/b.json", "", "t", 1.0)]
    return search(question, k)


DRAFT = json.dumps({"answer": NOT_FOUND, "document_ids": []})
FINAL = json.dumps({"answer": "The tracker says 6000.", "document_ids": ["d3"]})


def _reflection(query, missing="the tracker's limit"):
    return json.dumps({"missing": missing, "query": query})


def _reflect_run(tmp_path, replies, out="run"):
    transport, seen = _transport(replies)
    summary = run(
        _questions(tmp_path),
        reflect_search,
        fetch_more,
        _client(transport),
        str(tmp_path / out),
        split="tuning",
        reflect=True,
    )
    return summary, seen, tmp_path / out


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_reflection_query_adds_new_documents_and_the_question_is_answered_again(tmp_path):
    summary, seen, out = _reflect_run(tmp_path, [DRAFT, _reflection("Nebula tracker limit"), FINAL])
    assert len(seen) == 3
    from bench.system.baseline_agent import REFLECT_PROMPT, SYSTEM_PROMPT

    draft_call, reflect_call, final_call = (s["messages"] for s in seen)
    assert draft_call[0]["content"] == SYSTEM_PROMPT
    assert "[document 3]" not in draft_call[1]["content"]
    assert reflect_call[0]["content"] == REFLECT_PROMPT
    assert reflect_call[1]["content"].endswith(f"Draft answer: {NOT_FOUND}")
    assert seen[1]["max_tokens"] == 200
    assert final_call[0]["content"] == SYSTEM_PROMPT
    assert "[document 3] id=d3" in final_call[1]["content"]
    assert "[document 4] id=d4" in final_call[1]["content"]
    (answer,) = _rows(out / "answers.jsonl")
    assert answer["answer"] == "The tracker says 6000."
    assert answer["document_ids"] == ["d3"]
    (trace,) = _rows(out / "traces.jsonl")
    span, *generations = trace["observations"]
    assert [(g["name"], g["model"]) for g in generations] == [
        ("draft", "test/model"),
        ("reflect", "test/model"),
        ("answer", "test/model"),
    ]
    assert [(d["doc_id"], d["via"]) for d in span["output"]["documents"]] == [
        ("d1", "keyword"),
        ("d2", "keyword"),
        ("d3", "reflect"),
        ("d4", "reflect"),
    ]
    assert span["input"]["reflect"] == {"query": "Nebula tracker limit", "k": 5, "index": "keyword-bm25"}
    assert summary["reflect_this_run"] == {
        "queries": 1,
        "empty_queries": 0,
        "not_json": 0,
        "documents_added": 2,
        "queries_adding_nothing": 0,
    }
    assert summary["usage"]["calls"] == 3
    settings = json.loads((out / "run.json").read_text())
    assert settings["reflect"]["extra"] == 5
    assert len(settings["reflect"]["prompt_sha256"]) == 64


@pytest.mark.parametrize(
    ("reflection", "counter"),
    [
        (_reflection("", missing=""), "empty_queries"),
        ("I think it is fine.", "not_json"),
        (_reflection("only shown documents"), "queries_adding_nothing"),
    ],
)
def test_without_new_documents_the_draft_is_the_answer(tmp_path, reflection, counter):
    summary, seen, out = _reflect_run(tmp_path, [GOOD, reflection])
    assert len(seen) == 2
    (answer,) = _rows(out / "answers.jsonl")
    assert answer["answer"] == "5000 requests per minute."
    (trace,) = _rows(out / "traces.jsonl")
    span, *generations = trace["observations"]
    assert [g["name"] for g in generations] == ["reflect", "answer"]
    assert [d["via"] for d in span["output"]["documents"]] == ["keyword", "keyword"]
    assert summary["reflect_this_run"][counter] == 1
    assert summary["reflect_this_run"]["documents_added"] == 0


def test_a_failed_final_answer_is_logged_with_its_steps_and_retried(tmp_path):
    summary, _, out = _reflect_run(tmp_path, [DRAFT, _reflection("Nebula tracker limit"), 500])
    assert summary["complete"] is False
    assert summary["errors_this_run"] == 1
    assert not (out / "answers.jsonl").read_text()
    (error,) = _rows(out / "errors.jsonl")
    assert [(g["name"], g["level"]) for g in error["observations"][1:]] == [
        ("draft", "DEFAULT"),
        ("reflect", "DEFAULT"),
        ("answer", "ERROR"),
    ]
    # the retry starts the question again from its draft
    summary, seen, _ = _reflect_run(tmp_path, [GOOD, _reflection("")], out="run")
    assert summary["complete"] is True
    assert len(seen) == 2


def test_a_budget_spent_during_the_reflection_steps_stops_cleanly(tmp_path):
    # 600,000 tokens a call against 1,000,000: the draft and the reflection run, the final answer is refused
    transport, seen = _transport([DRAFT, _reflection("Nebula tracker limit")], usage=(600_000, 0))
    summary = run(
        _questions(tmp_path),
        reflect_search,
        fetch_more,
        _client(transport, budget=1_000_000),
        str(tmp_path / "r"),
        split="tuning",
        reflect=True,
    )
    assert len(seen) == 2
    assert summary["stopped_by_budget"] is True
    assert summary["complete"] is False
    assert not (tmp_path / "r" / "answers.jsonl").read_text()


def test_reflection_traces_are_read_by_the_scorer_like_any_other(tmp_path):
    from bench.scorer.causes import retrieved_ids
    from bench.scorer.compare_runs import _cut_replies

    _, _, out = _reflect_run(tmp_path, [DRAFT, _reflection("Nebula tracker limit"), FINAL])
    (trace,) = _rows(out / "traces.jsonl")
    assert retrieved_ids(trace) == {"d1", "d2", "d3", "d4"}  # the final answer saw all four
    agent = tmp_path / "eval" / "agent"
    agent.mkdir(parents=True)
    trace["input"]["question_id"] = "q_0000000000aa"
    (agent / "traces.jsonl").write_text(json.dumps(trace) + "\n")
    assert _cut_replies(str(tmp_path / "eval")) == {"q_0000000000aa": False}


def test_parse_reflection_cleans_the_query_and_never_raises():
    from bench.system.baseline_agent import parse_reflection

    assert parse_reflection('Sure: {"missing": "x", "query": "  Nebula    tracker  "}') == (
        "Nebula tracker",
        [],
    )
    assert parse_reflection(json.dumps({"query": "w " * 300}))[0] == ("w " * 100).strip()
    for bad in ("", "{not json}", '{"query": 3}', "[]"):
        assert parse_reflection(bad) == ("", ["reflection was not the requested JSON"])


def test_bad_reflect_settings_are_refused(tmp_path):
    transport, _ = _transport([])
    out = str(tmp_path / "r")
    with pytest.raises(ValueError, match="separate conditions"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            out,
            split="tuning",
            reflect=True,
            extra_fields=1,
            extra_search=title_path_search,
            field_index_id="f:1",
        )
    for split in ("held_out", "all"):
        with pytest.raises(ValueError, match="reflect is a tuning experiment"):
            run(_questions(tmp_path), search, fetch, _client(transport), out, split=split, reflect=True)


def test_resuming_with_reflection_switched_is_refused(tmp_path):
    _reflect_run(tmp_path, [GOOD, _reflection("")])
    transport, _ = _transport([GOOD])
    with pytest.raises(SystemExit, match="reflect"):
        run(_questions(tmp_path), search, fetch, _client(transport), str(tmp_path / "run"), split="tuning")


def test_a_default_run_records_no_reflection(tmp_path):
    transport, seen = _transport([GOOD] * 3)
    out = tmp_path / "run"
    summary = run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    assert len(seen) == 3
    assert "reflect" not in json.loads((out / "run.json").read_text())
    assert "reflect_this_run" not in summary
    trace = _rows(out / "traces.jsonl")[0]
    assert "reflect" not in trace["observations"][0]["input"]
    assert [o["name"] for o in trace["observations"]] == ["retrieve", "answer"]


def test_a_failed_reflection_is_logged_against_the_reflection_and_its_prompt(tmp_path):
    from bench.system.baseline_agent import REFLECT_PROMPT

    summary, seen, out = _reflect_run(tmp_path, [DRAFT, 500])
    assert len(seen) == 2
    assert summary["errors_this_run"] == 1
    assert summary["complete"] is False
    (error,) = _rows(out / "errors.jsonl")
    generations = error["observations"][1:]
    assert [(g["name"], g["level"]) for g in generations] == [("draft", "DEFAULT"), ("reflect", "ERROR")]
    assert generations[1]["input"][0]["content"] == REFLECT_PROMPT
    assert all(g["model"] == "test/model" for g in generations)
    assert summary["reflect_this_run"]["queries"] == 0  # counters describe answered questions


def test_reflection_counters_add_up_to_the_questions_answered(tmp_path):
    transport, _ = _transport(
        [DRAFT, _reflection("Nebula tracker limit"), FINAL, GOOD, _reflection(""), GOOD, "?"]
    )
    rows = [
        {"id": f"q_{i}", "question": f"What is the Nebula limit {i}?", "split": "tuning"} for i in range(3)
    ]
    (tmp_path / "q.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = run(
        str(tmp_path / "q.jsonl"),
        reflect_search,
        fetch_more,
        _client(transport),
        str(tmp_path / "r"),
        split="tuning",
        reflect=True,
    )
    counts = summary["reflect_this_run"]
    assert summary["answered_this_run"] == 3
    assert counts["queries"] + counts["empty_queries"] == 3
    assert (counts["queries"], counts["not_json"], counts["documents_added"]) == (1, 1, 2)


def test_a_cost_cap_stop_says_so_and_not_that_the_tokens_ran_out(tmp_path):
    def transport(url, headers, body, timeout):
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.06}
        choice = {"message": {"content": GOOD}, "finish_reason": "stop"}
        return 200, json.dumps({"choices": [choice], "usage": usage}).encode()

    client = _client(transport, budget=1_000_000, cost_cap=0.05)
    summary = run(_questions(tmp_path), search, fetch, client, str(tmp_path / "r"))
    assert summary["stopped_by_budget"] is True
    assert "cost cap of $0.05" in summary["stopped_reason"]
    assert "token budget" not in summary["stopped_reason"]


def test_a_half_written_error_row_is_cut_on_resume(tmp_path):
    out = tmp_path / "run"
    transport, _ = _transport([500, GOOD, GOOD])
    run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    whole = (out / "errors.jsonl").read_text()
    assert len(whole.splitlines()) == 1
    (out / "errors.jsonl").write_text(whole + '{"id": "q_1", "err')  # a crash mid-write
    transport, _ = _transport([500])
    run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    rows = [json.loads(line) for line in (out / "errors.jsonl").read_text().splitlines()]
    assert len(rows) == 2  # the first run's row and the resumed run's, both readable


@pytest.mark.parametrize("name", ["answers.jsonl", "traces.jsonl"])
def test_a_half_written_answer_or_trace_is_asked_again_on_resume(tmp_path, name):
    out = tmp_path / "run"
    transport, _ = _transport([GOOD] * 3)
    run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    data = (out / name).read_text()
    (out / name).write_text(data[: len(data) - 10])  # the last row loses its end
    transport, seen = _transport([GOOD])
    summary = run(_questions(tmp_path), search, fetch, _client(transport), str(out))
    assert len(seen) == 1
    assert (summary["answered_total"], summary["complete"]) == (3, True)


HYBRID = {"kind": "hybrid-rrf", "vectors_run": "123", "corpus_sha256": "c" * 64}


def test_the_document_search_is_recorded_only_when_it_is_on(tmp_path):
    for doc_search, name in ((None, "keyword-bm25"), (HYBRID, "hybrid-rrf")):
        transport, _ = _transport([GOOD])
        out = tmp_path / name
        summary = run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(out),
            split="tuning",
            doc_search=doc_search,
        )
        assert summary["doc_search"] == name
        assert json.loads((out / "run.json").read_text()).get("doc_search") == doc_search
        trace = json.loads((out / "traces.jsonl").read_text().splitlines()[0])
        assert trace["observations"][0]["input"]["index"] == name


def test_a_run_cant_resume_with_another_document_search(tmp_path):
    out = str(tmp_path / "run")
    transport, _ = _transport([GOOD])
    run(_questions(tmp_path), search, fetch, _client(transport), out, split="tuning", doc_search=HYBRID)
    other = {**HYBRID, "vectors_run": "456"}
    for doc_search in (None, other):
        with pytest.raises(SystemExit, match="doc_search"):
            run(
                _questions(tmp_path),
                search,
                fetch,
                _client(transport),
                out,
                split="tuning",
                doc_search=doc_search,
            )


@pytest.mark.parametrize("split", ["held_out", "all"])
def test_hybrid_document_search_is_tuning_only(tmp_path, split):
    transport, seen = _transport([])
    with pytest.raises(ValueError, match="doc_search is a tuning experiment"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "r"),
            split=split,
            doc_search=HYBRID,
        )
    assert seen == []


def test_hybrid_document_search_is_a_condition_of_its_own(tmp_path):
    transport, _ = _transport([])
    with pytest.raises(ValueError, match="separate conditions"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "r"),
            split="tuning",
            doc_search=HYBRID,
            reflect=True,
        )


def test_a_run_cant_resume_on_an_index_with_other_content(tmp_path):
    out = tmp_path / "run"
    client = _client(_transport([GOOD] * 3)[0])

    def once(content):  # the same name and size each time
        questions, name = _questions(tmp_path), "keyword.sqlite:10"
        run(questions, search, fetch, client, str(out), index_id=name, index_sha256=content)

    once("a" * 64)
    assert json.loads((out / "run.json").read_text())["index_sha256"] == "a" * 64
    with pytest.raises(SystemExit, match="index_sha256"):
        once("b" * 64)


def test_a_replay_is_recorded_with_the_recording_it_used(tmp_path):
    recording = tmp_path / "replies.jsonl"
    transport, _ = _transport([GOOD] * 3)
    live = _client(transport, recording="record", recording_path=str(recording))
    run(_questions(tmp_path), search, fetch, live, str(tmp_path / "live"))
    out = tmp_path / "replayed"
    replay = _client(_transport([])[0], recording="replay", recording_path=str(recording))
    summary = run(_questions(tmp_path), search, fetch, replay, str(out))
    assert summary["complete"] is True
    made = json.loads((out / "run.json").read_text())["recording"]
    assert made == {"mode": "replay", "sha256": hashlib.sha256(recording.read_bytes()).hexdigest()}
    with pytest.raises(SystemExit, match="recording"):  # a replay can't go on as a live run
        run(_questions(tmp_path), search, fetch, _client(_transport([])[0]), str(out))


def test_an_index_needs_its_content_hash(tmp_path):
    client = _client(_transport([])[0])
    with pytest.raises(ValueError, match="go together"):
        run(_questions(tmp_path), search, fetch, client, str(tmp_path / "run"), index_id="keyword.sqlite:10")


def test_a_live_run_says_so(tmp_path):
    out = tmp_path / "run"
    run(_questions(tmp_path), search, fetch, _client(_transport([GOOD] * 3)[0]), str(out))
    assert json.loads((out / "run.json").read_text())["recording"] == {"mode": "live"}


@pytest.mark.parametrize(
    ("said", "kept"), [("test/model-20261201", "test/model-20261201"), (None, None), (7, None)]
)
def test_the_model_the_endpoint_reports_is_kept_beside_the_requested_one(tmp_path, said, kept):
    def transport(url, headers, body, timeout):
        reply = {
            "choices": [{"message": {"content": GOOD}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "model": said,
        }
        return 200, json.dumps(reply).encode()

    out = tmp_path / "run"
    run(_questions(tmp_path, 1), search, fetch, _client(transport), str(out))
    generation = json.loads((out / "traces.jsonl").read_text())["observations"][1]
    assert generation["model"] == "test/model"
    assert generation["metadata"]["reported_model"] == kept


def test_a_limit_takes_the_first_questions_of_the_split():
    items = [{"id": i, "split": "tuning" if i % 2 else "held_out"} for i in range(6)]
    assert [q["id"] for q in select(items, "tuning", 2)] == [1, 3]
    assert [q["id"] for q in select(items, "held_out", 0)] == [0, 2, 4]
    assert len(select(items, "all", 0)) == 6
