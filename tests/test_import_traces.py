"""Langfuse and LangSmith exports into the detector's trace format (synthetic exports only)."""

import json

import pytest

from kfaas_gaps.import_traces import document_of, load_records, main, question_of


def _doc(doc_id, title="", **meta):
    if "url" not in meta:
        meta.setdefault("path", f"kb/{doc_id}.md")
    return {
        "page_content": f"text of {doc_id}",
        "type": "Document",
        "metadata": {"id": doc_id, "title": title, **meta},
    }


LANGFUSE = [
    {
        "id": "lf-trace-1",
        "input": [
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": "How do I reset SSO?"},
        ],
        "observations": [
            {
                "id": "o3",
                "type": "GENERATION",
                "name": "answer",
                "startTime": "2026-12-01T10:00:03Z",
                "output": "Try again.",
            },
            {
                "id": "o2",
                "type": "RETRIEVER",
                "name": "kb-search",
                "startTime": "2026-12-01T10:00:02Z",
                "output": {
                    "documents": [
                        _doc("d3", "SSO guide", score=0.9),
                        _doc("d1", url="https://kb/d1"),
                        {"page_content": "no id"},
                    ]
                },
            },
            {
                "id": "o1",
                "type": "SPAN",
                "name": "vector-retrieval",
                "startTime": "2026-12-01T10:00:01Z",
                "output": [_doc("d1", "Old SSO page", url="https://kb/d1")],
            },
        ],
    },
    {"id": "lf-trace-2", "input": {"query": "What is the refund window?"}, "observations": []},
    {
        "id": "lf-trace-3",
        "input": {"other": 1},
        "observations": [{"type": "RETRIEVER", "output": [_doc("d9")]}],
    },
]

LANGSMITH = [
    {
        "id": "r1",
        "trace_id": "ls-1",
        "parent_run_id": None,
        "run_type": "chain",
        "start_time": "1",
        "inputs": {"question": "Which plan includes audit logs?"},
        "outputs": {"answer": "Enterprise"},
    },
    {
        "id": "r2",
        "trace_id": "ls-1",
        "parent_run_id": "r1",
        "run_type": "retriever",
        "start_time": "2",
        "inputs": {"query": "audit logs plan"},
        "outputs": {"documents": [_doc("d5", "Plans"), _doc("d5", "Plans")]},
    },
    {
        "id": "r3",
        "trace_id": "ls-1",
        "parent_run_id": "r1",
        "run_type": "llm",
        "start_time": "3",
        "inputs": {},
        "outputs": {"generations": []},
    },
    {
        "id": "r4",
        "trace_id": "ls-2",
        "parent_run_id": None,
        "run_type": "chain",
        "start_time": "1",
        "inputs": {"question": "No retrieval here?"},
        "outputs": {},
    },
]


def _write(tmp_path, name, records, jsonl=False):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in records) if jsonl else json.dumps(records))
    return str(p)


def _run(tmp_path, source, records, *extra, jsonl=False):
    export = _write(tmp_path, f"{source}.json", records, jsonl)
    out = tmp_path / f"{source}.traces.jsonl"
    main([source, export, str(out), *extra])
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_langfuse_traces_become_detector_traces(tmp_path, capsys):
    (trace,) = _run(tmp_path, "langfuse", LANGFUSE)
    assert trace["id"] == "lf-trace-1"
    assert trace["input"] == {"question_id": "lf-trace-1", "question": "How do I reset SSO?"}
    (span,) = trace["observations"]
    assert (span["type"], span["name"]) == ("SPAN", "retrieve")
    docs = span["output"]["documents"]
    # retrieval steps in time order (the named span first), without repeats; the doc without an ID is dropped
    assert [(d["doc_id"], d["title"]) for d in docs] == [("d1", "Old SSO page"), ("d3", "SSO guide")]
    assert docs[0]["path"] == "https://kb/d1"
    assert docs[1]["score"] == 0.9
    assert json.loads(capsys.readouterr().out) == {
        "source": "langfuse",
        "documents_repeated": 1,
        "documents_without_an_id": 1,
        "documents_written": 2,
        "skipped_without_a_question": 1,
        "skipped_without_a_retrieval_step": 1,
        "traces_read": 3,
        "traces_written": 1,
    }


def test_langsmith_runs_are_grouped_by_trace(tmp_path, capsys):
    (trace,) = _run(tmp_path, "langsmith", LANGSMITH, jsonl=True)
    assert trace["input"] == {"question_id": "ls-1", "question": "Which plan includes audit logs?"}
    assert [d["doc_id"] for d in trace["observations"][0]["output"]["documents"]] == ["d5"]
    counts = json.loads(capsys.readouterr().out)
    assert counts["skipped_without_a_retrieval_step"] == 1
    assert counts["documents_repeated"] == 1


def test_a_langsmith_trace_without_one_root_run_is_skipped():
    from kfaas_gaps.import_traces import Importer, from_langsmith

    runs = [dict(LANGSMITH[1], parent_run_id="r1")]  # its root is missing from the export
    importer = Importer(document_keys(), ("question",))
    assert from_langsmith(runs, importer) == []
    assert importer.counts["skipped_without_one_root_run"] == 1


def document_keys():
    from kfaas_gaps.import_traces import DOC_KEYS

    return dict(DOC_KEYS)


def test_keys_can_be_named_when_an_app_uses_its_own(tmp_path):
    records = [
        {
            "id": "t1",
            "input": {"ask": "Where is the VPN guide?"},
            "observations": [
                {
                    "type": "SPAN",
                    "name": "lookup",
                    "output": [{"metadata": {"kb_id": "K-7", "heading": "VPN"}}],
                }
            ],
        }
    ]
    (trace,) = _run(
        tmp_path,
        "langfuse",
        records,
        "--question-key",
        "ask",
        "--retrieval-name",
        "lookup",
        "--doc-id-key",
        "kb_id",
        "--doc-title-key",
        "heading",
        "--id-is-path",
    )
    (doc,) = trace["observations"][0]["output"]["documents"]
    assert (doc["doc_id"], doc["path"], doc["title"]) == ("K-7", "K-7", "VPN")


def test_observation_ids_instead_of_objects_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="must be full objects"):
        _run(tmp_path, "langfuse", [{"id": "t", "input": "q?", "observations": ["o1", "o2"]}])


def test_nothing_importable_exits_with_the_counts(tmp_path, capsys):
    with pytest.raises(SystemExit, match="no trace could be imported"):
        _run(tmp_path, "langfuse", [LANGFUSE[1]])
    assert json.loads(capsys.readouterr().out)["skipped_without_a_retrieval_step"] == 1


@pytest.mark.parametrize(
    ("text", "count"),
    [
        (json.dumps({"data": [{"id": "a"}, {"id": "b"}]}), 2),
        (json.dumps({"runs": [{"id": "a"}]}), 1),
        (json.dumps({"id": "solo"}), 1),
        ('{"id": "a"}\n\n{"id": "b"}\n', 2),
    ],
)
def test_exports_are_read_in_their_usual_shapes(tmp_path, text, count):
    p = tmp_path / "e.json"
    p.write_text(text)
    assert len(load_records(str(p))) == count


@pytest.mark.parametrize(
    ("text", "error"), [("", "is empty"), ("{bad\n", "line 1 is not JSON"), ("[1, 2]", "not a JSON object")]
)
def test_malformed_exports_are_refused(tmp_path, text, error):
    p = tmp_path / "e.json"
    p.write_text(text)
    with pytest.raises(SystemExit, match=error):
        load_records(str(p))


@pytest.mark.parametrize(
    ("value", "question"),
    [
        ("  What is X? ", "What is X?"),
        ({"query": "Q1"}, "Q1"),
        ({"input": {"question": "nested"}}, "nested"),
        (
            {
                "messages": [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "a"},
                    {"role": "user", "content": "last"},
                ]
            },
            "last",
        ),
        ([{"type": "human", "content": "lc style"}], "lc style"),
        ({"other": "x"}, ""),
        (None, ""),
        (3, ""),
    ],
)
def test_the_question_is_found_in_common_input_shapes(value, question):
    assert question_of(value) == question


def test_a_document_needs_an_id_and_takes_flat_or_langchain_fields():
    assert document_of({"page_content": "x"}) is None
    assert document_of("just text") is None
    assert document_of({"id": {"nested": 1}}) is None
    assert document_of({"doc_id": "D", "title": "T"}) is None  # no path: none is made up
    flat = document_of({"doc_id": "D", "title": "T", "score": True}, id_is_path=True)
    assert flat == {"doc_id": "D", "path": "D", "title": "T", "date": "", "source": "", "score": 0.0}
    assert document_of({"doc_id": "D", "path": "kb/d.md"}) == {
        "doc_id": "D",
        "path": "kb/d.md",
        "title": "",
        "date": "",
        "source": "",
        "score": 0.0,
    }


def test_imported_traces_run_through_the_detector(tmp_path):
    from bench.system.detect import run
    from tests.test_detect_runner import Usage
    from tests.test_detector import fetch, search

    records = [
        {
            "id": "lf-9",
            "input": "Why did the export fail?",
            "observations": [
                {"type": "RETRIEVER", "output": [_doc(f"d{i}", url=f"p/{i}.json") for i in range(10)]}
            ],
        }
    ]
    traces = tmp_path / "t.jsonl"
    main(["langfuse", _write(tmp_path, "lf.json", records), str(traces)])
    summary = run(str(traces), ["lf-9"], search, fetch, Usage(needed=["d3"]), str(tmp_path / "out"))
    assert summary["complete"] is True
    assert summary["by_cause"] == {"model": 1}


# ---- the review round on #67 ----


def test_skipped_traces_and_documents_are_counted(tmp_path, capsys):
    records = [
        {"input": "No ID?", "observations": [{"type": "RETRIEVER", "output": [_doc("d1")]}]},
        {
            "id": "t-ids",
            "input": "Only bad documents?",
            "observations": [{"type": "RETRIEVER", "output": [{"x": 1}]}],
        },
        {
            "id": "t-paths",
            "input": "No paths?",
            "observations": [{"type": "RETRIEVER", "output": [{"id": "d7"}]}],
        },
        {"id": "t-ok", "input": "Fine?", "observations": [{"type": "RETRIEVER", "output": [_doc("d1")]}]},
    ]
    assert [t["id"] for t in _run(tmp_path, "langfuse", records)] == ["t-ok"]
    counts = json.loads(capsys.readouterr().out)
    assert counts["skipped_without_an_id"] == 1
    assert counts["skipped_without_a_document"] == 2
    assert counts["documents_without_an_id"] == 1
    assert counts["documents_without_a_path"] == 1


def test_files_sharing_a_document_id_are_both_kept():
    from kfaas_gaps.import_traces import Importer

    importer = Importer(document_keys(), ("question",))
    step = [_doc("d1", path="kb/a.md"), _doc("d1", path="kb/b.md"), _doc("d1", path="kb/a.md")]
    made = importer.trace("t", "q?", [step])
    assert made is not None
    assert [d["path"] for d in made["observations"][0]["output"]["documents"]] == ["kb/a.md", "kb/b.md"]
    assert importer.counts["documents_repeated"] == 1


def test_a_langsmith_run_without_a_trace_id_is_counted_and_the_rest_imported(tmp_path, capsys):
    stray = {
        "id": "r9",
        "parent_run_id": "r1",
        "run_type": "retriever",
        "outputs": {"documents": [_doc("d8")]},
    }
    (trace,) = _run(tmp_path, "langsmith", [*LANGSMITH, stray])
    assert trace["id"] == "ls-1"
    assert json.loads(capsys.readouterr().out)["runs_without_a_trace_id"] == 1


@pytest.mark.parametrize(
    "content",
    [
        [
            {"type": "text", "text": "What is the SLA"},
            {"type": "image_url", "image_url": "x"},
            {"type": "text", "text": "for P1?"},
        ],
        ["What is the SLA", "for P1?"],
    ],
)
def test_a_question_in_content_blocks_is_read(content):
    assert question_of({"messages": [{"role": "user", "content": content}]}) == "What is the SLA for P1?"


def test_documents_nested_in_an_output_wrapper_are_found():
    from kfaas_gaps.import_traces import _documents_in

    assert _documents_in({"output": {"documents": [1, 2]}}) == [1, 2]
    assert _documents_in({"output": {"result": {"documents": [1]}}}) == []  # an unknown key isn't searched
    deep = {"output": {"output": {"output": {"output": {"documents": [1]}}}}}
    assert _documents_in(deep) == []  # past the depth limit


def test_an_import_that_finds_nothing_leaves_an_existing_output_alone(tmp_path):
    out = tmp_path / "traces.jsonl"
    out.write_text('{"kept": true}\n')
    export = _write(tmp_path, "lf.json", [LANGFUSE[1]])
    with pytest.raises(SystemExit, match="no trace could be imported"):
        main(["langfuse", export, str(out)])
    assert out.read_text() == '{"kept": true}\n'
    assert not (tmp_path / "traces.jsonl.tmp").exists()
