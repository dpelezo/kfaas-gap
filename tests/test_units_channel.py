"""Knowledge Units served beside the documents (fix condition 1, kfaas #10)."""

import hashlib
import json

import numpy as np
import pytest
from bench.system.baseline_agent import (
    FACTS_FIRST_PROMPT,
    SYSTEM_PROMPT,
    UNITS_K,
    UNITS_PROMPT,
    build_messages,
    main,
    run,
)
from bench.system.units import RRF_K, HybridUnits, Unit, UnitIndex, file_id, load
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


# ---- hybrid ranking (selection condition, kfaas #10) ----


PREFIX = "Q: "
HYB = [U1, U2, *FILLER]


def _vec_embed(mapping):
    def embed(texts):
        return np.asarray([mapping.get(t, [0.0, 0.0, 1.0]) for t in texts], dtype=np.float32)

    return embed


def test_hybrid_fuses_keyword_and_meaning_by_reciprocal_rank():
    # meaning prefers filler unit f2 ("laptops") for this question; keyword prefers U1, then U2
    mapping = {u.statement: [0.0, 1.0, 0.0] for u in HYB}
    mapping[FILLER[2].statement] = [1.0, 0.0, 0.0]
    mapping[U1.statement] = [0.6, 0.8, 0.0]
    mapping[PREFIX + "What is the Nebula limit on day 1?"] = [1.0, 0.0, 0.0]
    hybrid = HybridUnits(UnitIndex(HYB), _vec_embed(mapping), PREFIX)
    got = hybrid.search("What is the Nebula limit on day 1?", 3)
    # U1: keyword 1st + meaning 2nd; f2: meaning 1st only; U2: keyword 2nd + meaning (tied rest, after U1)
    u1 = 1 / (RRF_K + 1) + 1 / (RRF_K + 2)
    f2 = 1 / (RRF_K + 1)
    assert u1 > f2
    assert got[0] == U1
    assert set(got) >= {U1, FILLER[2]}


def test_hybrid_refuses_a_floor_bad_k_and_bad_vectors():
    hybrid = HybridUnits(UnitIndex(HYB), _vec_embed({}), PREFIX)
    with pytest.raises(ValueError, match="separate conditions"):
        hybrid.search("Nebula", 5, max_bm25=-28)
    with pytest.raises(ValueError, match="k must be at least 1"):
        hybrid.search("Nebula", 0)
    with pytest.raises(ValueError, match="different number of vectors"):
        HybridUnits(UnitIndex(HYB), lambda texts: np.zeros((1, 3), dtype=np.float32) + 1, PREFIX)
    with pytest.raises(ValueError, match="finite"):
        HybridUnits(UnitIndex(HYB), lambda texts: np.full((len(texts), 3), np.nan, dtype=np.float32), PREFIX)


def _hybrid_run(tmp_path, k, rank_id, replies, floor=None):
    transport, seen = _transport(replies)
    serve = tmp_path / "serve.jsonl"
    serve.write_text("".join(json.dumps(u.__dict__) + "\n" for u in HYB))
    out = tmp_path / "run"
    summary = run(
        _questions(tmp_path),
        search,
        fetch,
        _client(transport),
        str(out),
        split="tuning",
        units=HybridUnits(UnitIndex(load(str(serve))), _vec_embed({}), PREFIX),
        units_id=file_id(str(serve)),
        units_max_bm25=floor,
        units_k=k,
        units_rank_id=rank_id,
    )
    return summary, seen, out


def test_a_hybrid_run_serves_k_units_and_records_the_ranking(tmp_path):
    reply = json.dumps({"answer": "5000.", "document_ids": ["d1"]})
    summary, seen, out = _hybrid_run(tmp_path, 10, "BAAI/bge-small-en-v1.5:" + "a" * 64, [reply])
    user = seen[0]["messages"][1]["content"]
    assert user.count("[fact ") == 10
    recorded = json.loads((out / "run.json").read_text())["units"]
    assert recorded["k"] == 10
    assert recorded["rank"] == "hybrid-rrf"
    assert recorded["model"].endswith("a" * 64)
    assert summary["units_rank"] == "hybrid-rrf"


@pytest.mark.parametrize(
    ("k", "rank_id", "floor", "error"),
    [
        (10, "", None, "need units_rank_id"),
        (10, "m:" + "a" * 64, -28.0, "separate conditions"),
        (0, "m:" + "a" * 64, None, "units_k must be 1 to 20"),
        (21, "m:" + "a" * 64, None, "units_k must be 1 to 20"),
    ],
)
def test_a_hybrid_run_refuses_bad_settings(tmp_path, k, rank_id, floor, error):
    with pytest.raises(ValueError, match=error):
        _hybrid_run(tmp_path, k, rank_id, [], floor)


def test_a_keyword_run_with_an_id_is_refused(tmp_path):
    transport, _ = _transport([])
    with pytest.raises(ValueError, match="need units_rank_id"):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "run"),
            split="tuning",
            units=UnitIndex(HYB),
            units_id="x",
            units_rank_id="m:" + "a" * 64,
        )


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--units-k", "10"], "need --units"),
        (["--units-rank", "hybrid"], "need --units"),
    ],
)
def test_the_cli_refuses_ranking_options_without_units(tmp_path, capsys, args, error):
    with pytest.raises(SystemExit):
        main([_questions(tmp_path), "index.sqlite", str(tmp_path / "run"), *args])
    assert error in capsys.readouterr().err


def test_hybrid_refuses_texts_over_the_token_limit():
    from bench.system.units import MAX_TOKENS

    long_unit = lambda texts: [MAX_TOKENS + 1 if t == U1.statement else 10 for t in texts]  # noqa: E731
    with pytest.raises(ValueError, match="a unit statement has"):
        HybridUnits(UnitIndex(HYB), _vec_embed({}), PREFIX, long_unit)
    long_question = lambda texts: [MAX_TOKENS + 1 if t.startswith(PREFIX) else 10 for t in texts]  # noqa: E731
    hybrid = HybridUnits(UnitIndex(HYB), _vec_embed({}), PREFIX, long_question)
    with pytest.raises(ValueError, match="the question has"):
        hybrid.search("Nebula", 5)
    ok = HybridUnits(UnitIndex(HYB), _vec_embed({}), PREFIX, lambda texts: [10] * len(texts))
    assert ok.search("Nebula", 2)


# ---- the facts-first prompt (prompt condition, kfaas #10) ----


def test_facts_first_replaces_the_system_prompt_and_still_lists_facts_first():
    msgs = build_messages("What is the Nebula limit?", [], [U1], facts_first=True)
    assert msgs[0]["content"] == FACTS_FIRST_PROMPT
    assert SYSTEM_PROMPT not in msgs[0]["content"]
    assert "When a fact states the answer, answer with it directly" in FACTS_FIRST_PROMPT
    assert msgs[1]["content"].index("[fact 1]") < msgs[1]["content"].index("Documents:")
    with pytest.raises(ValueError, match="facts_first needs units"):
        build_messages("q", [], None, facts_first=True)


def test_a_facts_first_run_records_its_prompt(tmp_path):
    reply = json.dumps({"answer": "5000.", "document_ids": ["d1"]})
    transport, seen = _transport([reply])
    serve = tmp_path / "serve.jsonl"
    serve.write_text("".join(json.dumps(u.__dict__) + "\n" for u in (U1, U2)))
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
        units_prompt="facts-first",
    )
    assert seen[0]["messages"][0]["content"] == FACTS_FIRST_PROMPT
    recorded = json.loads((out / "run.json").read_text())["units"]
    assert recorded["prompt"] == "facts-first"
    assert recorded["prompt_sha256"] == hashlib.sha256(FACTS_FIRST_PROMPT.encode()).hexdigest()
    assert summary["units_prompt"] == "facts-first"


def test_a_default_run_records_what_earlier_runs_recorded(tmp_path):
    reply = json.dumps({"answer": "6000.", "document_ids": ["d9"]})
    _, _, out, _ = _units_run(tmp_path, reply)
    assert "prompt" not in json.loads((out / "run.json").read_text())["units"]


@pytest.mark.parametrize(
    ("units", "prompt", "error"),
    [(None, "facts-first", "units_prompt needs units"), ("yes", "shouty", "units_prompt must be one of")],
)
def test_bad_units_prompts_are_refused(tmp_path, units, prompt, error):
    transport, _ = _transport([])
    with pytest.raises(ValueError, match=error):
        run(
            _questions(tmp_path),
            search,
            fetch,
            _client(transport),
            str(tmp_path / "run"),
            split="tuning",
            units=UnitIndex([U1]) if units else None,
            units_id="x" if units else "",
            units_prompt=prompt,
        )


def test_the_cli_refuses_a_units_prompt_without_units(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main([_questions(tmp_path), "index.sqlite", str(tmp_path / "run"), "--units-prompt", "facts-first"])
    assert "--units-prompt needs --units" in capsys.readouterr().err
