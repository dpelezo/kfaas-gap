import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from bench.scorer.budget_proxy import OUTPUT_RESERVE, Budget, Proxy, http_transport, main, read_usage, report

FAKE_KEY = "sk-or-test-not-a-real-key"


def _sse(text="ok", usage=None, model="m/x"):
    events: list[dict] = [{"type": "response.output_text.delta", "delta": text}]
    response = {"model": model}
    if usage is not None:
        response["usage"] = usage
    events.append({"type": "response.completed", "response": response})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


USAGE = {
    "input_tokens": 100,
    "output_tokens": 20,
    "output_tokens_details": {"reasoning_tokens": 5},
    "cost": 0.01,
}


class Fake:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, url, headers, body):
        self.seen.append((url, headers, body))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _proxy(tmp_path, *replies, budget=1_000_000):
    fake = Fake(*replies)
    log = tmp_path / "calls.jsonl"
    return Proxy(Budget(budget), FAKE_KEY, str(log), "https://up.example", fake), fake, log


def _call(proxy, model="m/x", text="hello"):
    return proxy.handle("/api/v1/responses", json.dumps({"model": model, "input": text}).encode())


def test_a_call_is_forwarded_with_the_held_key_and_counted(tmp_path):
    proxy, fake, log = _proxy(tmp_path, (200, "text/event-stream", _sse(usage=USAGE)))
    status, _, body = _call(proxy)
    assert status == 200
    assert b"response.completed" in body
    url, headers, _ = fake.seen[0]
    assert url == "https://up.example/api/v1/responses"
    assert headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert proxy.budget.used == 120
    totals = report(str(log))
    assert (totals["ok"], totals["input_tokens"], totals["reasoning_tokens"], totals["cost_usd"]) == (
        1,
        100,
        5,
        0.01,
    )
    assert FAKE_KEY not in log.read_text()


def test_a_call_that_may_not_fit_is_refused_before_it_is_sent(tmp_path):
    proxy, fake, log = _proxy(tmp_path, budget=OUTPUT_RESERVE)
    status, _, body = _call(proxy)
    assert status == 402
    assert b"doesn't fit" in body
    assert fake.seen == []
    assert report(str(log))["refused"] == 1


def test_a_reply_without_usage_stops_the_proxy_for_good(tmp_path):
    proxy, fake, log = _proxy(tmp_path, (200, "text/event-stream", _sse(usage=None)))
    assert _call(proxy)[0] == 200
    status, _, body = _call(proxy)
    assert status == 402
    assert b"no usable token counts" in body
    assert len(fake.seen) == 1
    assert report(str(log))["no_usage"] == 1


def test_a_timeout_keeps_its_estimate_as_spent(tmp_path):
    proxy, _, log = _proxy(tmp_path, TimeoutError())
    status, _, _ = _call(proxy)
    assert status == 504
    assert proxy.budget.used >= OUTPUT_RESERVE
    assert proxy.budget.in_flight == 0
    assert report(str(log))["failed"] == 1


def test_an_error_reply_is_passed_on_and_logged_as_failed(tmp_path):
    proxy, _, log = _proxy(tmp_path, (500, "application/json", b'{"error": {"message": "boom"}}'))
    assert _call(proxy)[0] == 500
    assert proxy.budget.used == 0
    assert report(str(log))["failed"] == 1


def test_only_api_paths_are_forwarded(tmp_path):
    proxy, fake, _ = _proxy(tmp_path)
    assert proxy.handle("/elsewhere", b"{}")[0] == 404
    assert fake.seen == []


def test_the_report_lists_requested_models(tmp_path):
    proxy, _, log = _proxy(
        tmp_path, (200, "text/event-stream", _sse(usage=USAGE)), (200, "text/event-stream", _sse(usage=USAGE))
    )
    _call(proxy, model="a/one")
    _call(proxy, model="b/two")
    assert report(str(log))["requested_models"] == ["a/one", "b/two"]


def test_usage_is_read_from_json_replies_too():
    usage, model = read_usage(
        "application/json", json.dumps({"model": "m", "usage": {"prompt_tokens": 3}}).encode()
    )
    assert (usage, model) == ({"prompt_tokens": 3}, "m")


def test_a_truncated_reply_counts_as_failed_and_keeps_its_estimate(tmp_path):
    proxy, _, log = _proxy(tmp_path, http.client.IncompleteRead(b"partial"))
    assert _call(proxy)[0] == 504
    assert proxy.budget.in_flight == 0
    assert proxy.budget.used >= OUTPUT_RESERVE
    assert report(str(log))["failed"] == 1


def test_a_reply_without_cost_is_counted_as_unknown(tmp_path):
    usage = {"input_tokens": 10, "output_tokens": 2}
    proxy, _, log = _proxy(tmp_path, (200, "text/event-stream", _sse(usage=usage)))
    _call(proxy)
    totals = report(str(log))
    assert (totals["ok"], totals["calls_without_cost"], totals["cost_usd"]) == (1, 1, 0.0)


def test_redirects_are_never_followed():
    hits = []

    class Target(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), Target)

    class Redirector(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{target.server_port}/stolen")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format, *args):
            pass

    redirector = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
    for server in (target, redirector):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{redirector.server_port}/api/v1/responses"
        status, _, _ = http_transport(url, {"Authorization": f"Bearer {FAKE_KEY}"}, b"{}")
    finally:
        target.shutdown()
        redirector.shutdown()
    assert status == 307
    assert hits == []


def test_the_upstream_must_be_https(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    with pytest.raises(SystemExit, match="https"):
        main(["--budget", "1000", "--log", str(tmp_path / "c.jsonl"), "--upstream", "http://example.com"])
