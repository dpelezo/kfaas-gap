import base64
import json
import pathlib
import re
import subprocess
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from kfaas_gaps import cli, project
from kfaas_gaps.connect import (
    MOST_PAGES,
    RETRIES,
    ConnectError,
    Wrong,
    fetch_langfuse,
    fetch_langsmith,
    langfuse_api,
    langfuse_steps,
    langsmith_api,
    langsmith_steps,
)
from kfaas_gaps.trace_docs import parsed

ROOT = pathlib.Path(__file__).resolve().parents[1]
SINCE = datetime(2026, 12, 1, tzinfo=UTC)
SECRET = "sk-lf-test-not-a-real-key"
DOCS = [{"page_content": "x", "metadata": {"source": "a.md"}}]
NAMES = "LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_BASE_URL LANGFUSE_HOST LANGSMITH_API_KEY"
NAMES += (
    " LANGSMITH_ENDPOINT LANGSMITH_PROJECT LANGSMITH_WORKSPACE_ID LLM_API_KEY OPENROUTER_API_KEY LLM_MODEL"
)


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    for name in NAMES.split():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    monkeypatch.setenv("LANGSMITH_API_KEY", SECRET)


class Fake:
    """Answers each request with `reply(path, params or body)`: an object, or a status number."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, method, url, headers, body, timeout):
        path = urlsplit(url).path
        asked = json.loads(body) if body else {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        self.calls.append((method, path, asked, headers))
        got = self.reply(path, asked)
        return (got, "", b"their own words") if isinstance(got, int) else (200, "", json.dumps(got).encode())


def _score(trace_id, value, when="2026-12-02", kind="trace", name="user_feedback"):
    subject = (
        {"kind": kind, "id": trace_id} if kind == "trace" else {"kind": kind, "id": "o", "traceId": trace_id}
    )
    return {"name": name, "value": value, "timestamp": when, "subject": subject}


def _observations(trace_id):
    root = {"id": "r", "traceId": trace_id, "type": "SPAN", "name": "agent", "isRootObservation": True}
    step = {"id": "s", "traceId": trace_id, "type": "RETRIEVER", "name": "find", "parentObservationId": "r"}
    return [{**step, "output": json.dumps(DOCS)}, {**root, "input": json.dumps({"question": f"{trace_id}?"})}]


@pytest.mark.parametrize(
    ("rule", "value", "holds"),
    [
        ("f<1", 0, True),
        ("f<1", 1, False),
        ("f<1", False, True),
        ("f<1", None, False),
        ("f<1", "bad", False),
        ("f >= 0.5", 0.5, True),
        ("f=false", False, True),
        ("f=false", 0.0, True),
        ("f=False", True, False),
        ("f=0", None, False),
        ("my score = not right", "not right", True),
        ("f=wrong", 0, False),
    ],
)
def test_a_rule_says_which_scores_mean_wrong(rule, value, holds):
    assert Wrong.parse(rule).holds(value) is holds


@pytest.mark.parametrize("rule", ["feedback", "<1", "f<", "f<low", "f<true", "f<nan"])
def test_an_unclear_rule_is_refused(rule):
    with pytest.raises(ConnectError):
        Wrong.parse(rule)


def test_langfuse_reads_the_answers_scored_wrong_newest_first():
    def reply(path, asked):
        if path == "/api/public/v3/scores":
            if "cursor" not in asked:
                rows = [_score("t1", 0), _score("ok", 1), _score("t2", 0, "2026-12-05", "observation")]
                return {"data": rows, "meta": {"cursor": "next"}}
            # an empty name match, a session, and a second score on one trace
            return {"data": [_score("x", 0, name="other"), _score("y", 0, kind="session"), _score("t1", 0)]}
        if asked.get("cursor"):
            return {"data": _observations(asked["traceId"]), "meta": {}}
        return {"data": [], "meta": {"cursor": "more"}}  # an empty page isn't the end

    fake = Fake(reply)
    got = fetch_langfuse(langfuse_api(transport=fake), Wrong.parse("user_feedback<1"), None, SINCE, 50)
    assert [r["id"] for r in got.records] == ["t2", "t1"]
    assert got.records[0]["input"] == {"question": "t2?"}
    assert got.records[0]["observations"][0]["output"] == DOCS
    assert (got.matched, got.missing) == (2, [])
    assert all(c[2]["fromStartTime"] < "2026-12-01" for c in fake.calls if "observations" in c[1])
    sent = base64.b64decode(fake.calls[0][3]["Authorization"].removeprefix("Basic ")).decode()
    assert sent == f"pk-lf-test:{SECRET}"


def test_a_limit_is_kept_and_a_missing_trace_is_listed():
    fake = Fake(
        lambda path, asked: {"data": [] if asked["traceId"] == "gone" else _observations(asked["traceId"])}
    )
    got = fetch_langfuse(langfuse_api(transport=fake), None, ["gone", "t1", "t2"], SINCE, 2)
    assert [r["id"] for r in got.records] == ["t1"]
    assert got.missing == [{"id": "gone", "question": "", "reason": "its trace wasn't found in Langfuse"}]
    assert got.matched == 3


def test_a_trace_with_two_roots_has_no_question():
    rows = [{**r, "isRootObservation": True, "parentObservationId": None} for r in _observations("t1")]
    got = fetch_langfuse(langfuse_api(transport=Fake(lambda *_: {"data": rows})), None, ["t1"], SINCE, 5)
    assert got.records[0]["input"] is None


def test_self_hosted_langfuse_v3_is_read_through_its_own_endpoint():
    def reply(path, asked):
        if path.startswith("/api/public/traces/"):
            return 404 if path.endswith("gone") else {"id": "a/b", "input": "q?", "observations": []}
        return 404

    fake = Fake(reply)
    got = fetch_langfuse(langfuse_api(transport=fake), None, ["a/b", "gone"], SINCE, 5)
    assert got.records == [{"id": "a/b", "input": "q?", "observations": []}]
    assert [m["id"] for m in got.missing] == ["gone"]
    assert fake.calls[1][1] == "/api/public/traces/a%2Fb"
    with pytest.raises(ConnectError, match="v3.179"):
        fetch_langfuse(langfuse_api(transport=fake), Wrong.parse("f<1"), None, SINCE, 5)


@pytest.mark.parametrize(
    ("text", "value"), [('{"a": 1}', {"a": 1}), ('"hi"', "hi"), ("hi", "hi"), ("42", "42"), (None, None)]
)
def test_text_from_langfuse_is_read_as_json_only_when_it_is(text, value):
    assert parsed(text) == value


def _langsmith(path, asked):
    if path == "/api/v2/sessions":
        return {"items": [{"id": "p1", "name": "my agent"}] if asked["name"] == "my agent" else []}
    if asked.get("run_type") == "RETRIEVER":
        return {"items": [{"id": "s", "outputs": {"documents": DOCS}}]}
    if asked.get("is_root"):
        if "cursor" in asked:
            return {"items": [{"id": "t3", "trace_id": "t3"}], "next_cursor": None}
        stats = [
            {"n": 1, "avg": 0.0},
            {"n": 2, "avg": 1.0},
            {"n": 1, "avg": None, "values": {"incorrect": 1}},
        ]
        items = [
            {"id": f"t{i}", "trace_id": f"t{i}", "feedback_stats": {"good": s}} for i, s in enumerate(stats)
        ]
        return {"items": items, "next_cursor": "c"}
    t = asked["trace_id"]
    if t == "gone":
        return {"items": []}
    step = {"id": "s", "trace_id": t, "parent_run_ids": [t, "mid"], "run_type": "RETRIEVER"}
    root = {"id": t, "trace_id": t, "parent_run_ids": [], "run_type": "chain", "inputs": {"question": "q?"}}
    return {"items": [{**step, "outputs": {"documents": DOCS}}, root]}


@pytest.mark.parametrize(
    ("rule", "trace"), [("good<1", "t0"), ("good=incorrect", "t2"), ("good=false", "t0")]
)
def test_langsmith_reads_the_answers_scored_wrong(rule, trace):
    fake = Fake(_langsmith)
    got = fetch_langsmith(langsmith_api(transport=fake), "my agent", Wrong.parse(rule), None, SINCE, 50)
    assert {r["trace_id"] for r in got.records} == {trace}
    assert [(r["run_type"], r["parent_run_id"]) for r in got.records] == [
        ("retriever", "mid"),
        ("chain", None),
    ]
    assert all(c[2]["min_start_time"] == "2026-12-01T00:00:00Z" for c in fake.calls[1:])
    assert all(c[3]["X-API-Key"] == SECRET for c in fake.calls)


def test_langsmith_lists_missing_traces_and_refuses_an_unknown_project():
    got = fetch_langsmith(
        langsmith_api(transport=Fake(_langsmith)), "my agent", None, ["gone", "t1"], SINCE, 5
    )
    assert [m["id"] for m in got.missing] == ["gone"]
    with pytest.raises(ConnectError, match='named "nope"'):
        fetch_langsmith(langsmith_api(transport=Fake(_langsmith)), "nope", None, ["t1"], SINCE, 5)
    with pytest.raises(ConnectError, match="v0.16"):
        fetch_langsmith(langsmith_api(transport=Fake(lambda *_: 404)), "x", None, ["t1"], SINCE, 5)


@pytest.mark.parametrize(
    ("status", "said"),
    [(401, "refused the key"), (403, "refused the key"), (400, "HTTP 400"), (302, "HTTP 302")],
)
def test_errors_never_hold_the_key_or_the_tools_words(status, said):
    fake = Fake(lambda *_: status)
    with pytest.raises(ConnectError, match=said) as err:
        langfuse_api(transport=fake).get("/x")
    assert len(fake.calls) == 1
    assert SECRET not in str(err.value)
    assert "their own words" not in str(err.value)
    assert SECRET not in repr(langfuse_api())


def test_a_busy_tool_is_tried_again_and_told_when():
    waits, replies = [], [(429, "7", b""), (503, "", b""), (429, "9999", b""), (200, "", b'{"ok": 1}')]
    api = langfuse_api(transport=lambda *_: replies.pop(0), sleep=waits.append)
    assert api.get("/x") == {"ok": 1}
    assert waits == [7.0, 4.0, 60.0]

    def down(*_):
        waits.append(0)
        raise TimeoutError

    waits.clear()
    with pytest.raises(ConnectError, match=r"cloud\.langfuse\.com couldn't be reached"):
        langfuse_api(transport=down, sleep=lambda _: None).get("/x")
    assert len(waits) == RETRIES + 1


def test_odd_replies_are_refused():
    for raw in (b"<html>", b"[]"):
        with pytest.raises(ConnectError, match="expected JSON"):
            langfuse_api(transport=lambda *_, raw=raw: (200, "", raw)).get("/x")
    loop = Fake(lambda *_: {"data": [], "meta": {"cursor": "same"}})
    with pytest.raises(ConnectError, match="repeat"):
        fetch_langfuse(langfuse_api(transport=loop), Wrong.parse("f<1"), None, SINCE, 5)


@pytest.mark.parametrize(
    ("base", "ok"),
    [
        ("https://us.cloud.langfuse.com/", "https://us.cloud.langfuse.com"),
        ("https://lf.example.com/api/public", "https://lf.example.com"),
        ("http://localhost:3000", "http://localhost:3000"),
        ("http://lf.example.com", None),
        ("https://user:pw@lf.example.com", None),
        ("lf.example.com", None),
    ],
)
def test_the_key_only_goes_to_a_safe_address(base, ok, monkeypatch):
    monkeypatch.setenv("LANGFUSE_BASE_URL", base)
    if ok:
        assert langfuse_api().base == ok
    else:
        with pytest.raises(ConnectError) as err:
            langfuse_api()
        assert "pw" not in str(err.value)


def test_a_missing_or_broken_key_is_named_and_not_shown(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "sk-one\nsk-two")
    with pytest.raises(ConnectError, match="LANGSMITH_API_KEY has a space") as err:
        langsmith_api()
    assert "sk-one" not in str(err.value)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY")
    with pytest.raises(ConnectError, match="set LANGFUSE_SECRET_KEY"):
        langfuse_api()


@pytest.fixture
def server():
    """A stand-in tool on this computer, so the real HTTP code runs."""

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, body=None):
            url = urlsplit(self.path)
            if url.path == "/moved/api/v2/sessions":
                self.send_response(302)
                self.send_header("Location", "/api/v2/sessions?name=my+agent")
                self.end_headers()
                return
            asked = body if body is not None else {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/api/public/v3/scores":
                data = {"data": [_score("t1", 0), _score("t2", 1)]}
            elif url.path == "/api/public/v2/observations" and "traceId" not in asked:
                data = {"data": [{"id": "s", "output": json.dumps(DOCS)}]}
            elif url.path == "/api/public/v2/observations":
                data = {"data": _observations(asked["traceId"])}
            else:
                data = _langsmith(url.path, asked)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def do_GET(self):
            self._answer()

        def do_POST(self):
            self._answer(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

        def log_message(self, format, *args):
            pass

    made = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=made.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{made.server_port}"
    made.shutdown()
    made.server_close()


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# Page A\n\nalpha")
    return ["report", "--docs", str(tmp_path / "docs"), "--dry-run"]


def test_the_command_reads_both_tools(server, docs, monkeypatch, capsys):
    monkeypatch.setenv("LANGFUSE_BASE_URL", server)
    monkeypatch.setenv("LANGSMITH_ENDPOINT", server)
    assert cli.main([*docs, "--from", "langfuse", "--wrong", "user_feedback<1"]) == 0
    assert "1 question can be diagnosed, 0 can't" in capsys.readouterr().out
    more = ["--from", "langsmith", "--project", "my agent", "--wrong", "good<=1", "--limit", "1"]
    assert cli.main([*docs, *more]) == 0
    said = capsys.readouterr().out
    assert "More than 1 wrong answers found. Using the newest 1" in said
    assert "1 question can be diagnosed" in said
    assert SECRET not in said
    with pytest.raises(SystemExit, match="no answer in the last 7 days"):
        cli.main([*docs, "--from", "langfuse", "--wrong", "user_feedback>5"])


def test_a_redirect_is_refused_so_the_key_goes_nowhere_else(server, docs, monkeypatch):
    monkeypatch.setenv("LANGSMITH_ENDPOINT", server + "/moved")
    with pytest.raises(SystemExit, match="HTTP 302"):
        cli.main([*docs, "--from", "langsmith", "--project", "my agent", "--wrong", "good<1"])


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (["--traces", "x", "--wrong", "f<1"], "--wrong needs --from"),
        (["--from", "langfuse", "--all-failed"], "--all-failed needs --traces"),
        (["--from", "langfuse", "--wrong", "f<1", "--days", "0"], "--days"),
        (["--from", "langfuse", "--wrong", "f<1", "--limit", "0"], "--limit"),
        (["--from", "langfuse", "--wrong", "feedback"], "isn't a rule"),
    ],
)
def test_options_that_dont_go_together_are_refused(docs, args, said):
    with pytest.raises(SystemExit, match=said):
        cli.main([*docs, *args])


def test_langsmith_stops_reading_once_it_has_enough():
    def reply(path, asked):
        if path == "/api/v2/sessions" or not asked.get("is_root"):
            return _langsmith(path, asked)
        n = int(asked.get("cursor") or 0)
        rows = [{"id": f"t{n}-{i}", "feedback_stats": {"good": {"n": 1, "avg": 0}}} for i in range(3)]
        return {"items": rows, "next_cursor": str(n + 1)}

    fake = Fake(reply)
    got = fetch_langsmith(langsmith_api(transport=fake), "my agent", Wrong.parse("good<1"), None, SINCE, 4)
    assert sum(1 for c in fake.calls if c[2].get("is_root")) == 2
    assert list(dict.fromkeys(r["trace_id"] for r in got.records)) == ["t0-0", "t0-1", "t0-2", "t1-0"]
    assert got.more is True


def test_a_list_without_an_end_is_refused_and_not_cut():
    fake = Fake(lambda _, asked: {"data": [], "meta": {"cursor": str(int(asked.get("cursor", 0)) + 1)}})
    with pytest.raises(ConnectError, match="fewer --days"):
        fetch_langfuse(langfuse_api(transport=fake), Wrong.parse("f<1"), None, SINCE, 5)
    assert len(fake.calls) == MOST_PAGES


@pytest.mark.parametrize(
    ("stats", "said"),
    [
        ([], "no answers in that time"),
        ([None, {}], "It has 2 answers, and none has feedback"),
        (
            [{"thumbs\x1b[2J": {"n": 1, "avg": 0}}, {}],
            r'none has "good"\. Feedback found: "thumbs\\u001b\[2J" \(1; average 0\)',
        ),
        (
            [{"good": {"n": 1, "avg": 1}}, {}],
            r'1 of 2 answers have "good", and none is wrong by that rule. What it holds: 1; average 1',
        ),
    ],
)
def test_when_nothing_matches_langsmith_says_what_was_there(stats, said):
    def reply(path, asked):
        if path == "/api/v2/sessions":
            return _langsmith(path, asked)
        return {"items": [{"id": f"t{i}", "feedback_stats": s} for i, s in enumerate(stats)]}

    api = langsmith_api(transport=Fake(reply))
    got = fetch_langsmith(api, "my agent", Wrong.parse("good<1"), None, SINCE, 5)
    assert got.matched == 0
    assert re.search(said, got.note)
    assert "\x1b" not in got.note


@pytest.mark.parametrize(
    ("rows", "said"), [([], 'No score is named "f"'), ([_score("t", 1, name="f")], "1 score named")]
)
def test_when_nothing_matches_langfuse_says_what_was_there(rows, said):
    got = fetch_langfuse(
        langfuse_api(transport=Fake(lambda *_: {"data": rows})), Wrong.parse("f<1"), None, SINCE, 5
    )
    assert got.matched == 0
    assert said in got.note


def test_an_old_python_is_told_what_to_run():
    code = (ROOT / "kfaas-gap").read_text().split("sys.path.insert")[0]
    old = code.replace("import sys", "import sys\nsys.version_info = (3, 9, 6)", 1)
    done = subprocess.run([sys.executable, "-c", old], capture_output=True, text=True)
    assert done.returncode == 1
    assert "this is 3.9" in done.stderr
    assert "uv run --no-project --python 3.12 python kfaas-gap sample" in done.stderr


def test_the_command_needs_no_docs_folder(server, monkeypatch, capsys):
    monkeypatch.setenv("LANGFUSE_BASE_URL", server)
    monkeypatch.setenv("LANGSMITH_ENDPOINT", server)
    for args in (
        ["--from", "langfuse", "--wrong", "user_feedback<1"],
        ["--from", "langsmith", "--project", "my agent", "--wrong", "good<1"],
    ):
        assert cli.main(["report", "--dry-run", *args]) == 0
        said = capsys.readouterr().out
        assert "uses the text in your traces: 1 document in 1 search." in said
        assert "1 question can be diagnosed, 0 can't" in said


def test_steps_are_read_newest_first_up_to_a_limit():
    def reply(path, asked):
        if path == "/api/v2/sessions":
            return _langsmith(path, asked)
        n = int(asked.get("cursor") or 0)
        rows = [
            {"id": f"{n}-{i}", "output": "x", "outputs": "x", "startTime": str(9 - 2 * n - i)} for i in (0, 1)
        ]
        return {"data": rows, "meta": {"cursor": str(n + 1)}, "items": rows, "next_cursor": str(n + 1)}

    fake = Fake(reply)
    want = ([("0-0", "x"), ("0-1", "x"), ("1-0", "x")], True)
    assert langsmith_steps(langsmith_api(transport=fake), "my agent", SINCE, most=3) == want
    assert langfuse_steps(langfuse_api(transport=fake), SINCE, "retriev", 3) == want
    assert len(fake.calls) == 7


def test_langfuse_steps_are_found_by_type_and_by_name():
    typed = [{"id": "b", "startTime": "2", "output": '["b"]'}]
    named = [{"id": "c", "startTime": "3", "output": '["c"]'}, *typed, {"id": "a", "startTime": "1"}]
    fake = Fake(lambda _, asked: {"data": typed if "type" in asked else named})
    steps, more = langfuse_steps(langfuse_api(transport=fake), SINCE, "find")
    assert (steps, more) == ([("c", ["c"]), ("b", ["b"]), ("a", None)], False)
    assert json.loads(fake.calls[1][2]["filter"])[0]["value"] == "find"
    # the name search failing doesn't lose the steps found by type
    half = Fake(lambda _, asked: {"data": typed} if "type" in asked else 400)
    assert langfuse_steps(langfuse_api(transport=half), SINCE, "find")[0] == [("b", ["b"])]
    with pytest.raises(ConnectError, match="--docs"):
        langfuse_steps(langfuse_api(transport=Fake(lambda *_: 404)), SINCE, "find")


def test_feedback_values_are_shown_so_the_rule_can_be_fixed():
    stats = [{"n": 1, "avg": 1}, {"n": 3, "avg": 0}, {"n": 1, "avg": None, "values": {"yes": 1}}, None]

    def reply(path, asked):
        if path == "/api/v2/sessions":
            return _langsmith(path, asked)
        return {"items": [{"id": f"t{i}", "feedback_stats": {"made_up": s}} for i, s in enumerate(stats)]}

    api = langsmith_api(transport=Fake(reply))
    got = fetch_langsmith(api, "my agent", Wrong.parse("good<1"), None, SINCE, 5)
    assert 'Feedback found: "made_up" (4; average 0.25; labels "yes" 1).' in got.note


def test_traces_with_no_search_say_which_steps_they_have(tmp_path, capsys):
    def run(i, kind, name, parent=None):
        return {"id": f"{i}{name}", "trace_id": i, "run_type": kind, "name": name, "parent_run_id": parent}

    runs = [run(i, "chain", "agent") | {"inputs": {"question": "q?"}} for i in ("a", "b")]
    runs += [run("a", "tool", "find\x1b", "aagent"), run("a", "tool", "find\x1b", "aagent")]
    (tmp_path / "t.json").write_text(json.dumps(runs))
    with pytest.raises(SystemExit, match="nothing to diagnose"):
        cli.main(["report", "--traces", str(tmp_path / "t.json"), "--all-failed"])
    said = capsys.readouterr().out
    assert "Steps in the 2 traces with no retrieval step:" in said
    assert 'chain "agent" (2), tool "find\\u001b" (1)' in said


def test_a_search_logged_as_a_tool_is_read_by_its_name(monkeypatch, capsys):
    def reply(path, asked):
        if path == "/api/v2/sessions" or asked.get("is_root"):
            return _langsmith(path, asked)
        found = json.dumps([{"title": "Refunds", "answer": "You get a refund within 14 days."}])
        tool = {"id": "k", "run_type": "tool", "name": "search_kb", "outputs": {"output": {"content": found}}}
        tool["outputs"]["output"]["tool_call_id"] = "c1"
        if asked.get("run_type"):
            assert asked["run_type"] == "TOOL"
            other = {
                "id": "o",
                "run_type": "tool",
                "name": "refund",
                "outputs": {"output": "Refunded the order."},
            }
            plain = {
                "id": "p",
                "run_type": "tool",
                "name": "search_kb",
                "outputs": {"output": "Some plain text."},
            }
            return {"items": [plain, other, tool]}
        t = asked["trace_id"]
        root = {"id": t, "trace_id": t, "run_type": "chain", "name": "agent", "inputs": {"question": "q?"}}
        inner = {
            "id": "i",
            "trace_id": t,
            "run_type": "retriever",
            "name": "store",
            "parent_run_ids": [t, "k"],
        }
        return {"items": [root, {**tool, "trace_id": t, "parent_run_ids": [t]}, inner]}

    monkeypatch.setattr(project, "langsmith_api", lambda: langsmith_api(transport=Fake(reply)))
    args = ["report", "--from", "langsmith", "--project", "my agent", "--wrong", "good<1", "--dry-run"]
    assert cli.main([*args, "--retrieval-name", "search_kb"]) == 0
    said = capsys.readouterr().out
    assert "2 documents in 2 searches" in said
    assert "1 question can be diagnosed, 0 can't" in said
