"""Knowledge Units served beside the documents (fix condition 1, kfaas #10)."""

import json

import pytest
from bench.system.baseline_agent import SYSTEM_PROMPT, UNITS_K, UNITS_PROMPT, build_messages, main, run
from bench.system.units import Unit, UnitIndex, file_id, load
from tests.test_baseline_agent import _client, _questions, _transport, fetch, search

U1 = Unit("u1", "d9", "wiki/limits.json", "The Nebula limit is 6000 requests per minute.", "Nebula: 6000 rpm")
U2 = Unit(
    "u2", "d8", "wiki/other.json", "Billing runs on the first day of the month.", "billing runs on day 1"
)


def _serve(tmp_path, units=(U1, U2)):
    p = tmp_path / "serve.jsonl"
    p.write_text("".join(json.dumps(u.__dict__) + "\n" for u in units))
    return str(p)


def test_units_are_found_by_keyword_over_statement_and_quote():
    index = UnitIndex([U1, U2])
    assert index.search("What is the Nebula limit?", 5) == [U1]
    assert index.search("billing day", 5) == [U2]
    assert index.search("the of and", 5) == []  # stop words only: no query
    with pytest.raises(ValueError, match="at least 1"):
        index.search("Nebula", 0)


def test_a_serve_file_must_hold_exactly_the_serving_fields(tmp_path):
    assert load(_serve(tmp_path)) == [U1, U2]
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({**U1.__dict__, "evidence": "x"}) + "\n")
    with pytest.raises(ValueError, match="exactly the fields"):
        load(str(bad))
    bad.write_text(json.dumps({**U1.__dict__, "quote": " "}) + "\n")
    with pytest.raises(ValueError, match="non-empty text"):
        load(str(bad))
    bad.write_text(json.dumps(U1.__dict__) + "\n" + json.dumps(U1.__dict__) + "\n")
    with pytest.raises(ValueError, match="repeats"):
        load(str(bad))


def test_without_units_the_messages_are_exactly_as_before():
    messages = build_messages("q?", [])
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["content"].startswith("Documents:")


def test_served_units_come_before_the_documents_with_their_source_and_quote():
    messages = build_messages("q?", [], [U1])
    assert messages[0]["content"] == SYSTEM_PROMPT + "\n" + UNITS_PROMPT
    user = messages[1]["content"]
    assert user.startswith("Facts:\n\n[fact 1] from document id=d9\n")
    assert 'Quote: "Nebula: 6000 rpm"' in user
    assert user.index("Facts:") < user.index("Documents:")
    # no unit found: the prompt still says facts may come, and no Facts block is shown
    none = build_messages("q?", [], [])
    assert none[0]["content"].endswith(UNITS_PROMPT)
    assert "Facts:" not in none[1]["content"]


def _units_run(tmp_path, reply):
    transport, seen = _transport([reply])
    serve = _serve(tmp_path)
    out = tmp_path / "run"
    summary = run(
        _questions(tmp_path),
        search,
        fetch,
        _client(transport),
        str(out),
        split="tuning",
        units=UnitIndex(load(serve)),
        units_id=file_id(serve),
    )
    return summary, seen, out, serve


def test_a_run_with_units_records_them_and_accepts_a_units_document_as_a_citation(tmp_path):
    reply = json.dumps({"answer": "6000 requests per minute.", "document_ids": ["d9"]})
    summary, seen, out, serve = _units_run(tmp_path, reply)
    assert "[fact 1] from document id=d9" in seen[0]["messages"][1]["content"]
    (answer,) = [json.loads(line) for line in (out / "answers.jsonl").read_text().splitlines()]
    assert answer["document_ids"] == ["d9"]  # d9 came only through its unit, and is kept
    span = json.loads((out / "traces.jsonl").read_text().splitlines()[0])["observations"][0]
    assert span["output"]["units"] == ["u1", "u2"]  # u2 matches the question's "1", ranked second
    settings = json.loads((out / "run.json").read_text())
    assert settings["units"]["k"] == UNITS_K
    assert settings["units"]["file"] == file_id(serve)
    assert summary["units_this_run"] == {
        "with_units": 1,
        "without_units": 0,
        "units_served": 2,
        "answers_citing_a_unit_only_document": 1,
    }


def test_units_are_a_tuning_experiment_and_a_condition_of_their_own(tmp_path):
    transport, _ = _transport([])
    index = UnitIndex([U1])
    with pytest.raises(ValueError, match="tuning experiment only"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "a"),
            split="held_out",
            units=index,
            units_id="x",
        )
    with pytest.raises(ValueError, match="separate conditions"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "b"),
            split="tuning",
            units=index,
            units_id="x",
            reflect=True,
        )
    with pytest.raises(ValueError, match="serve file's id"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "c"),
            split="tuning",
            units=index,
        )


def test_resuming_with_other_units_is_refused(tmp_path):
    reply = json.dumps({"answer": "6000.", "document_ids": ["d9"]})
    _units_run(tmp_path, reply)
    transport, _ = _transport([])
    with pytest.raises(SystemExit):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "run"),
            split="tuning",
            units=UnitIndex([U2]),
            units_id="sha256:other",
        )


def test_a_default_run_records_no_units(tmp_path):
    transport, _ = _transport([json.dumps({"answer": "5000.", "document_ids": ["d1"]})] * 3)
    summary = run(_questions(tmp_path), search, fetch, _client(transport), str(tmp_path / "run"))
    assert "units" not in json.loads((tmp_path / "run" / "run.json").read_text())
    assert "units_this_run" not in summary


def test_redacted_traces_keep_what_the_comparison_reads_and_no_unit_text(tmp_path):
    from bench.system.redact_traces import WITHHELD
    from bench.system.redact_traces import main as redact_main

    reply = json.dumps({"answer": "6000 requests per minute.", "document_ids": ["d9"]})
    _, _, out, _ = _units_run(tmp_path, reply)
    agent = tmp_path / "compare" / "agent"
    agent.mkdir(parents=True)
    redact_main([str(out / "traces.jsonl"), str(agent / "traces.jsonl")])
    text = (agent / "traces.jsonl").read_text()
    assert "6000 rpm" not in text  # the unit's quote
    assert "Nebula limit is 6000" not in text  # the unit's statement
    assert WITHHELD in text
    (trace,) = [json.loads(line) for line in text.splitlines()]
    assert trace["observations"][0]["output"]["units"] == ["u1", "u2"]
    assert trace["output"]["answer"] == "6000 requests per minute."
    (answer,) = [o for o in trace["observations"] if o.get("name") == "answer"]
    assert answer["metadata"]["finish_reason"] == "stop"  # what compare_runs --traces reads
    assert [m["role"] for m in answer["input"]] == ["system", "user"]


# ---- a score floor (fix condition 2, kfaas #10) ----

# made-up units on other topics, so bm25 weighs the question's terms as it would in a real file
FILLER = [
    Unit(f"f{n}", f"d{n}", "wiki/f.json", f"Topic {w} is handled by the {w} team.", f"{w} team")
    for n, w in enumerate(
        ["payroll", "hiring", "laptops", "travel", "parking", "security", "printing", "lunch"]
    )
]


def test_a_score_floor_keeps_only_units_that_match_well():
    index = UnitIndex([U1, U2, *FILLER])
    question = "What is the Nebula limit on day 1?"
    assert index.search(question, 5) == [U1, U2]  # u1 about -5.4, u2 about -4.3
    assert index.search(question, 5, max_bm25=-1) == [U1, U2]
    assert index.search(question, 5, max_bm25=-5) == [U1]
    assert index.search(question, 5, max_bm25=-100) == []
    assert index.search(question, 1, max_bm25=-1) == [U1]  # still at most k


@pytest.mark.parametrize("bad", [0, 1.5, float("nan"), float("-inf")])
def test_a_score_floor_must_be_a_negative_number(bad):
    with pytest.raises(ValueError, match="negative number"):
        UnitIndex([U1]).search("Nebula", 5, max_bm25=bad)


def _floor_run(tmp_path, max_bm25, replies):
    transport, seen = _transport(replies)
    serve = tmp_path / "serve.jsonl"
    serve.write_text("".join(json.dumps(u.__dict__) + "\n" for u in (U1, U2, *FILLER)))
    out = tmp_path / "run"
    summary = run(
        _questions(tmp_path),
        search,
        fetch,
        _client(transport),
        str(out),
        split="tuning",
        units=UnitIndex(load(str(serve))),
        units_id=file_id(str(serve)),
        units_max_bm25=max_bm25,
    )
    return summary, seen, out


def test_a_run_with_a_floor_records_it_and_keeps_the_units_prompt_when_none_pass(tmp_path):
    reply = json.dumps({"answer": "5000.", "document_ids": ["d1"]})
    summary, seen, out = _floor_run(tmp_path, -100.0, [reply])
    system, user = seen[0]["messages"][0]["content"], seen[0]["messages"][1]["content"]
    assert system == SYSTEM_PROMPT + "\n" + UNITS_PROMPT  # as in condition 1, served or not
    assert "[fact 1]" not in user
    assert json.loads((out / "run.json").read_text())["units"]["max_bm25"] == -100.0
    assert summary["units_max_bm25"] == -100.0
    assert summary["units_this_run"]["with_units"] == 0
    assert summary["units_this_run"]["without_units"] == 1


def test_a_floor_without_units_is_refused(tmp_path):
    transport, _ = _transport([])
    with pytest.raises(ValueError, match="needs units"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "run"),
            split="tuning",
            units_max_bm25=-28.0,
        )


def test_resuming_with_another_floor_is_refused(tmp_path):
    reply = json.dumps({"answer": "5000.", "document_ids": ["d1"]})
    _floor_run(tmp_path, -100.0, [reply])
    with pytest.raises(SystemExit):
        _floor_run(tmp_path, -28.0, [])


def test_the_cli_refuses_a_floor_without_units(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main([_questions(tmp_path), "index.sqlite", str(tmp_path / "run"), "--units-max-bm25", "-28"])
    assert "--units-max-bm25 needs --units" in capsys.readouterr().err


def test_a_run_without_a_floor_records_what_condition_1_recorded(tmp_path):
    reply = json.dumps({"answer": "6000.", "document_ids": ["d9"]})
    _, _, out, _ = _units_run(tmp_path, reply)
    assert set(json.loads((out / "run.json").read_text())["units"]) == {"k", "file", "prompt_sha256"}


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_an_invalid_floor_is_refused_before_anything_is_recorded(tmp_path, bad):
    transport, _ = _transport([])
    with pytest.raises(ValueError, match="negative number"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "run"),
            split="tuning",
            units=UnitIndex([U1]),
            units_id="x",
            units_max_bm25=bad,
        )
    assert not (tmp_path / "run" / "run.json").exists()
    reply = json.dumps({"answer": "5000.", "document_ids": ["d1"]})
    _floor_run(tmp_path, -100.0, [reply])  # a corrected retry in the same folder runs
