"""bench/scorer/t1_mcp_rows.py and its workflow."""

import json
import pathlib

import pytest
from bench.scorer.t1_mcp_rows import breakdown, main

ROOT = pathlib.Path(__file__).resolve().parents[1]

CAUSES = [
    {"id": "q_a", "question_id": "secret-1", "question_type": "simple", "cause": "retrieval"},
    {"id": "q_b", "question_id": "secret-2", "question_type": "simple", "cause": "retrieval"},
    {"id": "q_c", "question_id": "secret-3", "question_type": "multi", "cause": "model"},
    {"id": "q_d", "question_id": "secret-4", "question_type": "multi", "cause": None},  # judged right
]
DETAILS = [
    {"id": "q_a", "outcome": "labelled", "cause": "retrieval", "named": ["B1"], "calls": 3},
    {"id": "q_b", "outcome": "labelled", "cause": "model", "named": ["A1", "A2"], "calls": 2},
    {"id": "q_c", "outcome": "refused_report", "cause": "none", "named": [], "calls": 4},
]
T1 = [
    {"id": "q_a", "cause": "missing_knowledge"},
    {"id": "q_b", "cause": "retrieval"},
    {"id": "q_c", "cause": "model"},
]


def test_each_failure_beside_the_t1_detector():
    out = breakdown(CAUSES, DETAILS, T1)
    assert out["failed"] == 3
    assert out["mcp"]["agreement"] == 1
    assert out["t1"]["agreement"] == 2
    assert out["compare"] == {"right in both": 0, "gained": 1, "lost": 2, "wrong in both": 0}
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["q_b"]["named_only_retrieved"]
    assert not rows["q_a"]["named_only_retrieved"]
    assert out["mcp_by_truth"]["model -> none (refused_report)"] == 1
    assert out["by_type"] == {"multi": "0/1 (0%; 95% CI 0% to 79%)", "simple": "1/2 (50%; 95% CI 9% to 91%)"}


def _dirs(tmp_path, details=DETAILS, t1=T1, **summary_changes):
    import hashlib

    mcp, t1_dir = tmp_path / "mcp", tmp_path / "t1"
    mcp.mkdir()
    t1_dir.mkdir()
    texts = {}
    for name, rows in (
        ("labels.jsonl", [{"id": d["id"], "cause": d["cause"]} for d in details]),
        ("details.jsonl", details),
    ):
        texts[name] = "".join(json.dumps(r) + "\n" for r in rows)
        (mcp / name).write_text(texts[name])
    traces = tmp_path / "traces.jsonl"
    traces.write_text('{"id": "t"}\n')
    from bench.scorer.causes import SEALED_CORPUS_SHA256

    summary = {
        "complete": True,
        "dry_run": False,
        "settings": {
            "corpus_sha256": SEALED_CORPUS_SHA256,
            "traces_sha256": hashlib.sha256(traces.read_bytes()).hexdigest(),
        },
        "failures": len(details),
        "labels_sha256": hashlib.sha256(texts["labels.jsonl"].encode()).hexdigest(),
        "details_sha256": hashlib.sha256(texts["details.jsonl"].encode()).hexdigest(),
        **summary_changes,
    }
    (mcp / "summary.json").write_text(json.dumps(summary))
    (t1_dir / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in t1))
    (t1_dir / "summary.json").write_text(json.dumps({"complete": True, "labelled": len(t1)}))
    causes = tmp_path / "causes.jsonl"
    causes.write_text("".join(json.dumps(r) + "\n" for r in CAUSES))
    scored = sum(r["cause"] is not None for r in CAUSES)
    (tmp_path / "causes.summary.json").write_text(json.dumps({"t1": {"failed": scored}}))
    return str(causes), str(mcp), str(t1_dir), str(traces)


def test_the_output_names_no_benchmark_question_and_no_type_beside_an_id(tmp_path):
    out = tmp_path / "rows.json"
    main([*_dirs(tmp_path), str(out)])
    text = out.read_text()
    assert "secret-" not in text
    assert all("question_type" not in r and "simple" not in json.dumps(r) for r in json.loads(text)["rows"])


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"complete": False}, "isn't a complete paid run"),
        ({"dry_run": True}, "isn't a complete paid run"),
        ({"details_sha256": "0" * 64}, "doesn't name this details.jsonl"),
        ({"failures": 9}, "counts 9 failures"),
    ],
)
def test_only_a_complete_mcp_run_whose_summary_names_its_files_is_broken_down(tmp_path, changes, error):
    with pytest.raises(SystemExit, match=error):
        main([*_dirs(tmp_path, **changes), str(tmp_path / "rows.json")])


def test_an_incomplete_t1_run_is_refused(tmp_path):
    causes, mcp, t1, traces = _dirs(tmp_path)
    pathlib.Path(t1, "summary.json").write_text(json.dumps({"complete": True, "labelled": 2}))
    with pytest.raises(SystemExit, match="T1 detector run isn't complete"):
        main([causes, mcp, t1, traces, str(tmp_path / "rows.json")])


def test_the_true_causes_need_their_summary_and_every_scored_failure(tmp_path):
    causes, mcp, t1, traces = _dirs(tmp_path)
    rows = pathlib.Path(causes).read_text().splitlines()
    pathlib.Path(causes).write_text("\n".join(rows[1:]) + "\n")  # one scored failure dropped
    with pytest.raises(SystemExit, match="scores 2 failures, its summary 3"):
        main([causes, mcp, t1, traces, str(tmp_path / "rows.json")])
    pathlib.Path(tmp_path, "causes.summary.json").unlink()
    with pytest.raises(SystemExit, match="causes.summary.json"):
        main([causes, mcp, t1, traces, str(tmp_path / "rows.json")])


def test_the_mcp_run_must_have_read_these_traces_on_the_sealed_corpus(tmp_path):
    causes, mcp, t1, traces = _dirs(tmp_path)
    pathlib.Path(traces).write_text('{"id": "other"}\n')
    with pytest.raises(SystemExit, match="other traces"):
        main([causes, mcp, t1, traces, str(tmp_path / "rows.json")])
    summary = json.loads(pathlib.Path(mcp, "summary.json").read_text())
    summary["settings"]["corpus_sha256"] = "1" * 64
    pathlib.Path(mcp, "summary.json").write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match="sealed corpus"):
        main([causes, mcp, t1, traces, str(tmp_path / "rows.json")])


def test_a_question_listed_twice_is_refused():
    for causes, details, t1, what in (
        ([*CAUSES, CAUSES[0]], DETAILS, T1, "true causes"),
        (CAUSES, [*DETAILS, DETAILS[1]], T1, "MCP details"),
        (CAUSES, DETAILS, [*T1, T1[0]], "T1 labels"),
    ):
        with pytest.raises(SystemExit, match=f"the {what} lists"):
            breakdown(causes, details, t1)


def test_a_shared_conversations_passages_count_for_every_member():
    causes = [
        *CAUSES,
        {"id": "q_e", "question_id": "secret-5", "question_type": "simple", "cause": "retrieval"},
    ]
    details = [*DETAILS, {"id": "q_e", "outcome": "labelled", "cause": "model", "same_as": "q_b"}]
    rows = {r["id"]: r for r in breakdown(causes, details, [*T1, {"id": "q_e", "cause": "model"}])["rows"]}
    assert rows["q_e"]["named"] == 2
    assert rows["q_e"]["named_only_retrieved"]
    assert rows["q_e"]["shares_conversation_with"] == "q_b"
    assert rows["q_b"]["shares_conversation_with"] is None


def test_a_failure_missing_from_either_run_is_refused():
    with pytest.raises(SystemExit, match="no MCP detail or T1 label"):
        breakdown(CAUSES, DETAILS[:2], T1)


def test_the_workflow_is_free_on_demand_and_pinned():
    import re

    text = (ROOT / ".github" / "workflows" / "t1-mcp-rows.yml").read_text()
    assert re.search(r"(?m)^on:\n  workflow_dispatch:", text)
    assert "secrets." not in text  # no model key, no split key
    uses = re.findall(r"uses: (\S+)", text)
    assert uses
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)
    assert "bench.scorer.t1_mcp_rows t1-mcp/causes.jsonl detector-mcp detector" in text
    assert "agent_run_id" in text
    assert "traces_sha256" in text


def test_logs_are_fetched_with_gh_which_doesnt_send_the_token_to_storage():
    text = (ROOT / ".github" / "workflows" / "t1-mcp-rows.yml").read_text()
    step = text[text.index("- name: Check both runs diagnosed") : text.index("- uses: actions/checkout")]
    assert 'gh api --allow-escape-sequences "repos/$REPO/actions/jobs/$job/logs"' in step
    assert "urllib.request" not in step


def test_gold_shown_and_named_are_counted_never_listed():
    details = [
        {**DETAILS[0], "shown_docs": ["g1", "x"], "named_docs": ["g1"]},  # retrieval -> retrieval: gold named
        {**DETAILS[1], "shown_docs": ["x"], "named_docs": ["x"]},  # retrieval -> model: gold never shown
        {**DETAILS[2], "shown_docs": ["g3"], "named_docs": []},  # model: gold shown, nothing named
    ]
    gold = {"secret-1": {"g1"}, "secret-2": {"g2"}, "secret-3": {"g3"}}
    out = breakdown(CAUSES, details, T1, gold)
    assert out["gold_shown_named"] == {
        "model -> none: gold shown yes, named no": 1,
        "retrieval -> model: gold shown no, named no": 1,
        "retrieval -> retrieval: gold shown yes, named yes": 1,
    }
    text = json.dumps(out)
    assert "g1" not in text
    assert "g3" not in text
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["q_b"]["gold_shown"] is False
    assert rows["q_a"]["gold_named"] is True


def test_without_shown_documents_the_gold_counts_are_left_out():
    out = breakdown(CAUSES, DETAILS, T1, {"secret-1": {"g1"}, "secret-2": set(), "secret-3": set()})
    assert out["gold_shown_named"] == {}
    assert "gold_shown" not in out["rows"][0]


def test_the_questions_file_is_checked_before_gold_is_counted(tmp_path):
    from bench.scorer.t1_mcp_rows import gold_of

    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps({"question_id": "a", "expected_doc_ids": ["g"]})
        + "\n"
        + json.dumps({"question_id": "a", "expected_doc_ids": []})
        + "\n"
    )
    with pytest.raises(SystemExit, match="lists a more than once"):
        gold_of(str(path))
    path.write_text(json.dumps({"question_id": "a", "expected_doc_ids": "g"}) + "\n")
    with pytest.raises(SystemExit, match="isn't a list"):
        gold_of(str(path))
    path.write_text(
        json.dumps({"question_id": "a", "expected_doc_ids": []})
        + "\n"
        + json.dumps({"question_id": "b"})
        + "\n"
    )
    assert gold_of(str(path)) == {"a": set(), "b": None}  # an empty list is valid; a missing one is None


def test_a_scored_question_without_gold_documents_is_refused():
    details = [{**d, "shown_docs": [], "named_docs": []} for d in DETAILS]
    with pytest.raises(SystemExit, match="no expected_doc_ids"):
        breakdown(CAUSES, details, T1, {"secret-1": None, "secret-2": set(), "secret-3": set()})
