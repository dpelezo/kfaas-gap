"""The MCP server, called the way an assistant calls it."""

import json
import os
import re
import subprocess
import sys

import pytest
from tests.test_connect import NAMES, SECRET

from kfaas_gaps import cli

pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp import Client  # noqa: E402

from kfaas_gaps import mcp_server  # noqa: E402
from kfaas_gaps.assistant import Session  # noqa: E402
from kfaas_gaps.docs_folder import Page  # noqa: E402


@pytest.fixture(autouse=True)
def keys(monkeypatch, tmp_path):
    for name in NAMES.split():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def _ask(*calls, session=None):
    """The replies to some tool calls in one session: (failed, text)."""
    held = session or Session()

    async def run():
        async with Client(mcp_server.make_server(session=held)) as client:
            got = [await client.call_tool(name, args) for name, args in calls]
            return [(r.is_error, "".join(c.text for c in r.content if c.type == "text")) for r in got]

    try:
        return anyio.run(run)
    finally:
        held.close()


def test_three_tools_say_what_they_do_and_what_they_change():
    async def run():
        async with Client(mcp_server.make_server()) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in anyio.run(run)}
    assert set(tools) == {"find_wrong_answers", "diagnose_wrong_answer", "make_gap_report"}
    assert {n: t.annotations and t.annotations.read_only_hint for n, t in tools.items()} == {
        "find_wrong_answers": True,
        "diagnose_wrong_answer": True,
        "make_gap_report": False,  # it saves the report
    }
    assert tools["diagnose_wrong_answer"].input_schema["required"] == ["trace_id"]
    # an assistant steered by a trace mustn't choose where files go, or which folder is read
    taken = {p for t in tools.values() for p in t.input_schema["properties"]}
    assert not taken & {"out", "folder", "docs", "path", "endpoint"}


def test_from_the_sample_to_a_saved_report(tmp_path):
    replies = _ask(
        ("find_wrong_answers", {"source": "sample"}),
        ("diagnose_wrong_answer", {"trace_id": "sample-1"}),
        ("make_gap_report", {"findings": [{"trace_id": "sample-1", "passages": ["B1"]}]}),
    )
    assert [failed for failed, _ in replies] == [False, False, False]
    made = json.loads((tmp_path / "kfaas-gap-report" / "report.json").read_text(encoding="utf-8"))
    assert made["by_cause"]["retrieval"] == 1
    assert str(tmp_path / "kfaas-gap-report" / "index.html") in replies[2][1]


def test_an_error_tells_the_assistant_what_to_do_and_the_server_goes_on(monkeypatch):
    replies = _ask(
        ("find_wrong_answers", {}),
        ("diagnose_wrong_answer", {"trace_id": "x"}),
        ("find_wrong_answers", {"source": "sample"}),
    )
    assert replies[0][0]
    assert "no key is set" in replies[0][1]
    assert "call find_wrong_answers first" in replies[1][1]
    assert not replies[2][0]


def test_a_stop_meant_for_the_command_line_doesnt_stop_the_server(monkeypatch):
    held = Session()

    def stop(*_args, **_kwargs):
        raise SystemExit("none could be read: try more --days.\nUse --failed with a list of trace IDs")

    monkeypatch.setattr(held, "find", stop)
    [(failed, said)] = _ask(("find_wrong_answers", {}), session=held)
    assert failed
    assert said.endswith("none could be read: try more days. Use trace_ids")


def test_a_bug_doesnt_send_its_details(monkeypatch):
    held = Session()

    def broken(*_args, **_kwargs):
        raise RuntimeError(f"something with {SECRET}")

    monkeypatch.setattr(held, "find", broken)
    [(failed, said)] = _ask(("find_wrong_answers", {}), session=held)
    assert failed
    assert SECRET not in said


def test_the_report_goes_home_when_the_client_starts_at_the_root(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert mcp_server.report_folder() == os.path.join(os.getcwd(), "kfaas-gap-report")
    monkeypatch.setattr(os, "getcwd", lambda: os.path.abspath(os.sep))
    assert mcp_server.report_folder() == str(tmp_path / "home" / "kfaas-gap-report")


def test_docs_must_be_a_folder():
    with pytest.raises(SystemExit, match="nowhere is not a folder"):
        cli.main(["mcp", "--docs", "nowhere"])


def test_without_the_library_the_command_says_how_to_get_it(monkeypatch):
    monkeypatch.delitem(sys.modules, "kfaas_gaps.mcp_server", raising=False)
    monkeypatch.setitem(sys.modules, "mcp", None)
    monkeypatch.setitem(sys.modules, "mcp.server", None)
    with pytest.raises(SystemExit, match=re.escape("kfaas-gap#mcp")):
        cli.main(["mcp"])


def test_the_command_speaks_only_the_protocol_on_standard_output():
    """Started as a client starts it, with input that ends at once."""
    hello = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    done = subprocess.run(
        [sys.executable, "-m", "kfaas_gaps.cli", "mcp"],
        input=json.dumps(hello) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    lines = done.stdout.splitlines()
    assert [json.loads(line)["id"] for line in lines] == [1]
    assert json.loads(lines[0])["result"]["serverInfo"]["name"] == "kfaas-gap"


def test_vectors_without_the_extra_say_how_to_get_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(SystemExit, match=r"--vectors needs fastembed\. .*kfaas-gap\[mcp,vectors\]"):
        mcp_server.local_vectors()


def test_the_vectors_flag_reaches_the_server(monkeypatch):
    got = {}
    monkeypatch.setattr(mcp_server, "serve", lambda docs, vectors: got.update(docs=docs, vectors=vectors))
    assert cli.main(["mcp", "--vectors"]) == 0
    assert got == {"docs": None, "vectors": True}


def test_local_vectors_load_the_model_once(monkeypatch):
    from kfaas_gaps import part_vectors, vectors

    loads, embedded = [], []
    monkeypatch.setattr(vectors, "fastembed_embedder", lambda: loads.append(1) or "model")
    monkeypatch.setattr(
        part_vectors, "embed_parts", lambda pages, model: embedded.append((pages, model)) or "v"
    )
    make = mcp_server.local_vectors()
    first, second = [Page("a.md", "A", ("x",))], [Page("b.md", "B", ("y",))]
    assert make(first) == "v"
    assert make(second) == "v"
    assert loads == [1]
    assert embedded == [(first, "model"), (second, "model")]
