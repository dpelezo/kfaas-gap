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
        self.replies, self.seen, self.timeouts = list(replies), [], []

    def __call__(self, url, headers, body, timeout: float = 300):
        self.seen.append((url, headers, body))
        self.timeouts.append(timeout)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return (*reply, None) if len(reply) == 3 else reply


def _proxy(tmp_path, *replies, budget=1_000_000):
    fake = Fake(*replies)
    log = tmp_path / "calls.jsonl"
    proxy = Proxy(Budget(budget), FAKE_KEY, str(log), "https://up.example", fake, sleep=SLEEPS.append)
    return proxy, fake, log


SLEEPS: list[float] = []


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
    proxy, _, log = _proxy(tmp_path, *[TimeoutError()] * 4)
    status, _, _ = _call(proxy)
    assert status == 504
    assert proxy.budget.used >= OUTPUT_RESERVE
    assert proxy.budget.in_flight == 0
    assert report(str(log))["failed"] == 1


def test_an_error_reply_is_passed_on_and_logged_as_failed(tmp_path):
    proxy, _, log = _proxy(tmp_path, *[(500, "application/json", b'{"error": {"message": "boom"}}')] * 4)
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
    proxy, _, log = _proxy(tmp_path, *[http.client.IncompleteRead(b"partial")] * 4)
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
        status, _, _, _ = http_transport(url, {"Authorization": f"Bearer {FAKE_KEY}"}, b"{}")
    finally:
        target.shutdown()
        redirector.shutdown()
    assert status == 307
    assert hits == []


def test_the_upstream_must_be_https(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    with pytest.raises(SystemExit, match="https"):
        main(["--budget", "1000", "--log", str(tmp_path / "c.jsonl"), "--upstream", "http://example.com"])


def test_a_rate_limit_is_retried_and_only_the_last_attempt_counts(tmp_path):
    limited = (429, "application/json", b'{"error": {"message": "Rate limit exceeded"}}')
    proxy, fake, log = _proxy(tmp_path, limited, (200, "text/event-stream", _sse(usage=USAGE)))
    SLEEPS.clear()
    assert _call(proxy)[0] == 200
    assert len(fake.seen) == 2
    assert SLEEPS == [5]
    totals = report(str(log))
    assert (totals["calls"], totals["ok"], totals["failed"], totals["retried_attempts"]) == (1, 1, 0, 1)
    assert totals["statuses_all_attempts"] == {"200": 1, "429": 1}
    assert totals["error_samples"] == {"429": "Rate limit exceeded"}


def test_a_lasting_rate_limit_fails_after_four_attempts(tmp_path):
    limited = (429, "application/json", b'{"error": {"message": "slow down"}}')
    proxy, fake, log = _proxy(tmp_path, *[limited] * 4)
    SLEEPS.clear()
    assert _call(proxy)[0] == 429
    assert len(fake.seen) == 4
    assert SLEEPS == [5, 15, 45]
    assert report(str(log))["failed"] == 1


def test_a_bad_request_is_not_retried_and_its_message_is_logged_without_the_key(tmp_path):
    bad = (
        400,
        "application/json",
        json.dumps({"error": {"message": f"bad key {FAKE_KEY} or param"}}).encode(),
    )
    proxy, fake, log = _proxy(tmp_path, bad)
    assert _call(proxy)[0] == 400
    assert len(fake.seen) == 1
    assert report(str(log))["error_samples"] == {"400": "bad key [key] or param"}
    assert FAKE_KEY not in log.read_text()


def test_at_most_max_concurrent_calls_are_forwarded_at_once(tmp_path):
    active, peak, lock = [0], [0], threading.Lock()

    def slow(url, headers, body, timeout: float = 300):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        threading.Event().wait(0.05)
        with lock:
            active[0] -= 1
        return 200, "text/event-stream", _sse(usage=USAGE), None

    proxy = Proxy(
        Budget(10_000_000), FAKE_KEY, str(tmp_path / "c.jsonl"), "https://up.example", slow, max_concurrent=2
    )
    threads = [threading.Thread(target=_call, args=(proxy,)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 2
    assert report(str(tmp_path / "c.jsonl"))["ok"] == 6


def test_a_provider_timeout_408_is_retried(tmp_path):
    proxy, fake, log = _proxy(
        tmp_path, (408, "application/json", b"{}"), (200, "text/event-stream", _sse(usage=USAGE))
    )
    assert _call(proxy)[0] == 200
    assert report(str(log))["failed"] == 0


def test_a_provider_cooldown_is_waited_out_up_to_a_limit(tmp_path):
    proxy, _, _ = _proxy(
        tmp_path,
        (429, "application/json", b"{}", 30.0),
        (429, "application/json", b"{}", 999.0),
        (200, "text/event-stream", _sse(usage=USAGE)),
    )
    SLEEPS.clear()
    assert _call(proxy)[0] == 200
    assert SLEEPS == [30.0, 120.0]


def test_a_failed_stream_is_retried_without_stopping_the_budget(tmp_path):
    failed = (
        b'event: response.failed\ndata: {"type": "response.failed", "response": '
        b'{"error": {"message": "provider disconnected"}}}\n\n'
    )
    proxy, _, log = _proxy(
        tmp_path, (200, "text/event-stream", failed), (200, "text/event-stream", _sse(usage=USAGE))
    )
    assert _call(proxy)[0] == 200
    assert proxy.budget.stopped is None
    totals = report(str(log))
    assert (totals["ok"], totals["failed"], totals["no_usage"]) == (1, 0, 0)
    assert totals["error_samples"] == {"stream_failed": "response.failed: provider disconnected"}


def test_a_failed_stream_that_never_recovers_is_a_failed_call(tmp_path):
    failed = b'data: {"type": "response.failed", "response": {}}\n\n'
    proxy, _, log = _proxy(tmp_path, *[(200, "text/event-stream", failed)] * 4)
    assert _call(proxy)[0] == 502
    assert report(str(log))["failed"] == 1


def test_no_retry_starts_past_the_deadline(tmp_path):
    limited = (429, "application/json", b"{}")
    fake = Fake(limited, limited)
    now = [0.0]
    times = iter([0.0, 446.0, 446.0])
    proxy = Proxy(
        Budget(1_000_000),
        FAKE_KEY,
        str(tmp_path / "c.jsonl"),
        "https://up.example",
        fake,
        sleep=lambda s: now.__setitem__(0, now[0] + s),
        clock=lambda: next(times),
    )
    assert _call(proxy)[0] == 429
    assert len(fake.seen) == 1  # 446 s spent + a 5 s wait would pass the 450 s deadline


def test_a_call_cut_off_mid_retry_counts_as_failed(tmp_path):
    log = tmp_path / "c.jsonl"
    log.write_text(
        json.dumps({"call_id": "a1", "status": 429, "retried": True, "requested_model": "m"}) + "\n"
    )
    totals = report(str(log))
    assert (totals["calls"], totals["interrupted"], totals["failed"]) == (1, 1, 1)


def test_a_connection_failure_shows_its_type_and_a_body_without_json_is_not_logged(tmp_path):
    proxy, _, log = _proxy(tmp_path, *[ConnectionResetError()] * 4)
    _call(proxy)
    assert report(str(log))["error_samples"] == {"0": "ConnectionResetError"}
    proxy, _, log2 = _proxy(
        tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path,
        (400, "text/html", b"<p>echo of the prompt</p>"),
    )
    _call(proxy)
    assert "echo of the prompt" not in log2.read_text()
    assert report(str(log2))["error_samples"] == {"400": "(no JSON error message)"}


def test_a_402_for_credit_held_in_flight_is_retried_but_other_402s_are_not(tmp_path):
    held = (
        402,
        "application/json",
        b'{"error": {"message": "would exceed your credits given your current in-flight requests"}}',
    )
    proxy, fake, log = _proxy(tmp_path, held, (200, "text/event-stream", _sse(usage=USAGE)))
    assert _call(proxy)[0] == 200
    assert report(str(log))["failed"] == 0
    broke = (402, "application/json", b'{"error": {"message": "Insufficient credits"}}')
    proxy, fake, log = _proxy(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, broke)
    assert _call(proxy)[0] == 402
    assert len(fake.seen) == 1


def test_max_concurrent_must_be_positive(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    with pytest.raises(SystemExit, match="max-concurrent"):
        main(["--budget", "1000", "--log", str(tmp_path / "c.jsonl"), "--max-concurrent", "0"])


def test_each_attempt_ends_before_the_client_gives_up(tmp_path):
    limited = (429, "application/json", b"{}")
    fake = Fake(limited, (200, "text/event-stream", _sse(usage=USAGE)))
    times = iter([0.0, 0.0, 440.0, 440.0])
    proxy = Proxy(
        Budget(1_000_000),
        FAKE_KEY,
        str(tmp_path / "c.jsonl"),
        "https://up.example",
        fake,
        sleep=lambda s: None,
        clock=lambda: next(times),
    )
    assert _call(proxy)[0] == 200
    assert fake.timeouts == [300, 150.0]  # the retry may run only until 590 s after the call began


# ---- the dollar cap ----


def _capped(tmp_path, *replies, max_usd):
    fake = Fake(*replies)
    log = tmp_path / "calls.jsonl"
    proxy = Proxy(
        Budget(1_000_000, max_usd=max_usd),
        FAKE_KEY,
        str(log),
        "https://up.example",
        fake,
        sleep=SLEEPS.append,
    )
    return proxy, fake, log


def test_no_call_is_forwarded_once_the_reported_cost_reaches_the_cap(tmp_path):
    reply = (200, "text/event-stream", _sse(usage=USAGE))  # $0.01 a call
    proxy, fake, _ = _capped(tmp_path, reply, reply, max_usd=0.01)
    assert _call(proxy)[0] == 200
    status, _, body = _call(proxy)
    assert status == 402
    assert b"cost cap of $0.01 is reached" in body
    assert len(fake.seen) == 1


def test_a_reply_without_cost_stops_a_capped_proxy_for_good(tmp_path):
    usage = {"input_tokens": 10, "output_tokens": 2}
    reply = (200, "text/event-stream", _sse(usage=usage))
    proxy, fake, _ = _capped(tmp_path, reply, reply, max_usd=1.0)
    assert _call(proxy)[0] == 200
    status, _, body = _call(proxy)
    assert status == 402
    assert b"no cost" in body
    assert len(fake.seen) == 1


def test_without_a_cap_a_reply_without_cost_doesnt_stop_the_proxy(tmp_path):
    usage = {"input_tokens": 10, "output_tokens": 2}
    reply = (200, "text/event-stream", _sse(usage=usage))
    proxy, fake, _ = _proxy(tmp_path, reply, reply)
    assert _call(proxy)[0] == 200
    assert _call(proxy)[0] == 200


def test_the_cap_must_be_positive(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    with pytest.raises(SystemExit, match="positive, finite number of dollars"):
        main(["--budget", "1000", "--log", str(tmp_path / "c.jsonl"), "--max-usd", "0"])


# ---- after Qodo's review of #70 ----


def test_calls_in_flight_hold_their_price_against_the_cap(tmp_path):
    budget = Budget(1_000_000, max_usd=0.02)
    budget.reserve(1000)
    budget.settle(1000, 1000, cost=0.01)  # $0.01 for 1,000 tokens
    assert budget.reserve(500) is None  # about $0.005 held
    refusal = budget.reserve(800)  # about $0.008 more: 0.01 + 0.005 + 0.008 > 0.02
    assert refusal is not None
    assert "doesn't fit what is left of the cost cap" in refusal
    budget.settle(500, 500, cost=0.005)
    assert budget.in_flight_cost == pytest.approx(0.0, abs=1e-12)


def test_a_failed_stream_with_no_cost_stops_a_capped_proxy(tmp_path):
    failed = (
        200,
        "text/event-stream",
        _sse(usage={"input_tokens": 10, "output_tokens": 0}).replace(
            b"response.completed", b"response.failed"
        ),
    )
    proxy, fake, _ = _capped(tmp_path, failed, (200, "text/event-stream", _sse(usage=USAGE)), max_usd=1.0)
    status, _, _ = _call(proxy)
    assert status != 200
    assert len(fake.seen) == 1  # no retry once the cap can't be kept


def test_an_error_reply_with_tokens_but_no_cost_stops_a_capped_proxy(tmp_path):
    body = json.dumps(
        {"error": {"message": "bad"}, "usage": {"input_tokens": 10, "output_tokens": 0}}
    ).encode()
    proxy, fake, _ = _capped(
        tmp_path, (400, "application/json", body), (200, "text/event-stream", _sse(usage=USAGE)), max_usd=1.0
    )
    assert _call(proxy)[0] == 400
    status, _, body = _call(proxy)
    assert status == 402
    assert b"no cost" in body


@pytest.mark.parametrize("value", ["inf", "nan"])
def test_the_cap_must_be_finite(tmp_path, monkeypatch, value):
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    with pytest.raises(SystemExit, match="finite"):
        main(["--budget", "1000", "--log", str(tmp_path / "c.jsonl"), "--max-usd", value])
