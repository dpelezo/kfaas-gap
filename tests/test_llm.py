import json

import pytest

from kfaas_gaps.llm import (
    BudgetExceededError,
    BudgetUnenforceableError,
    ChatClient,
    LLMError,
    NotRecordedError,
)

FAKE_KEY = "sk-test-not-a-real-key"


def _reply(
    content="hi", prompt=10, completion=5, cost=0.001, provider: str | None = "FakeHost", finish="stop"
):
    return json.dumps(
        {
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "cost": cost},
            "provider": provider,
        }
    ).encode()


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append((url, headers, json.loads(body)))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _client(transport, **kw):
    return ChatClient(model="test/model", api_key=FAKE_KEY, transport=transport, sleep=lambda s: None, **kw)


def test_a_call_counts_tokens_cost_and_host():
    t = FakeTransport((200, _reply()))
    c = _client(t)
    reply = c.chat([{"role": "user", "content": "q"}])
    assert reply.content == "hi"
    assert c.usage_report() == {
        "model": "test/model",
        "calls": 1,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "budget": None,
        "budget_unenforceable": None,
        "unconfirmed_tokens": 0,
        "cost_usd": 0.001,
        "unpriced_calls": 0,
        "cost_cap_usd": None,
        "unconfirmed_cost_usd": 0.0,
        "providers": {"FakeHost": 1},
        "by_provider": {
            "FakeHost": {
                "calls": 1,
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "cost_usd": 0.001,
                "usd_per_million_tokens": 66.6667,
            }
        },
    }
    url, headers, body = t.requests[0]
    assert url.endswith("/chat/completions")
    assert headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert body["model"] == "test/model"


def test_the_budget_stops_further_calls():
    t = FakeTransport((200, _reply(prompt=900, completion=150)))
    c = _client(t, budget=1000)
    c.chat([{"role": "user", "content": "q"}])  # estimated 801, fits; reports 1,050
    with pytest.raises(BudgetExceededError, match="budget of 1000 spent"):
        c.chat([{"role": "user", "content": "again"}])
    assert len(t.requests) == 1


def test_a_call_that_may_not_fit_is_refused_before_it_is_sent():
    t = FakeTransport((200, _reply(prompt=150, completion=50)))
    c = _client(t, budget=1000)
    c.chat([{"role": "user", "content": "q"}])  # 200 used; 800 left
    assert ChatClient.estimate([{"role": "user", "content": "x" * 2}], 800) == 801
    with pytest.raises(BudgetExceededError, match="doesn't fit"):
        c.chat([{"role": "user", "content": "x" * 2}])
    with pytest.raises(BudgetExceededError, match="doesn't fit"):  # an oversized first prompt, too
        _client(FakeTransport(), budget=1000).chat([{"role": "user", "content": "x" * 1000}])
    assert len(t.requests) == 1


def test_a_timed_out_attempt_keeps_its_estimate_as_spent():
    t = FakeTransport(TimeoutError(), (200, _reply(prompt=10, completion=5)))
    c = _client(t, budget=10_000)
    c.chat([{"role": "user", "content": "qq"}])  # estimated 801; times out, then succeeds on retry
    assert c.unconfirmed_tokens == 801
    assert c.used == 801 + 15
    assert c.usage_report()["unconfirmed_tokens"] == 801


def test_a_retry_must_fit_what_is_left():
    t = FakeTransport(TimeoutError(), (200, _reply()))
    c = _client(t, budget=1500)  # 801 fits; after the timeout keeps 801, a retry needs 1,602
    with pytest.raises(BudgetExceededError, match="doesn't fit"):
        c.chat([{"role": "user", "content": "qq"}])
    assert len(t.requests) == 1


def test_a_rejected_reply_still_counts_its_reported_usage():
    rejected = json.dumps(
        {
            "choices": [{"message": {"content": "x"}, "finish_reason": "error"}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 5},
        }
    ).encode()
    c = _client(FakeTransport((200, rejected)), budget=10_000)
    with pytest.raises(LLMError, match="reported an error"):
        c.chat([{"role": "user", "content": "q"}])
    assert (c.calls, c.prompt_tokens, c.completion_tokens) == (1, 30, 5)


def test_server_errors_are_retried_then_succeed():
    c = _client(FakeTransport((429, b"{}"), (503, b"{}"), (200, _reply("ok"))))
    assert c.chat([{"role": "user", "content": "q"}]).content == "ok"


def test_a_failure_never_includes_the_key():
    body = json.dumps({"error": {"message": f"bad key {FAKE_KEY}"}}).encode()
    c = _client(FakeTransport((401, body)))
    with pytest.raises(LLMError, match="HTTP 401") as err:
        c.chat([{"role": "user", "content": "q"}])
    assert FAKE_KEY not in str(err.value)
    assert "[redacted]" in str(err.value)
    assert repr(c).count(FAKE_KEY) == 0


def test_a_reply_without_choices_is_an_error():
    c = _client(FakeTransport((200, b'{"choices": []}')))
    with pytest.raises(LLMError, match="no choices"):
        c.chat([{"role": "user", "content": "q"}])


def test_record_then_replay_without_network(tmp_path):
    path = str(tmp_path / "rec.jsonl")
    _client(FakeTransport((200, _reply("saved"))), recording="record", recording_path=path).chat(
        [{"role": "user", "content": "q"}]
    )
    replay = _client(FakeTransport(), recording="replay", recording_path=path)
    assert replay.chat([{"role": "user", "content": "q"}]).content == "saved"
    with pytest.raises(NotRecordedError):
        replay.chat([{"role": "user", "content": "a question never recorded"}])


def test_from_env(monkeypatch):
    for name in (
        "LLM_API_KEY",
        "OPENROUTER_API_KEY",
        "LLM_MODEL",
        "LLM_TOKEN_BUDGET",
        "LLM_EXTRA_BODY",
        "LLM_RECORDING",
        "LLM_RECORDING_PATH",
        "LLM_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LLMError, match="API_KEY"):
        ChatClient.from_env()
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    with pytest.raises(LLMError, match="LLM_MODEL"):
        ChatClient.from_env()
    monkeypatch.setenv("LLM_MODEL", "deepseek/deepseek-v4.1-flash")
    monkeypatch.setenv("LLM_TOKEN_BUDGET", "5000")
    monkeypatch.setenv("LLM_EXTRA_BODY", '{"provider": {"allow_fallbacks": false}}')
    c = ChatClient.from_env()
    assert (c.model, c.budget, c.extra_body) == (
        "deepseek/deepseek-v4.1-flash",
        5000,
        {"provider": {"allow_fallbacks": False}},
    )
    monkeypatch.setenv("LLM_EXTRA_BODY", "{not json")
    with pytest.raises(LLMError, match="LLM_EXTRA_BODY"):
        ChatClient.from_env()


def test_redirects_are_refused():
    import http.client
    import io
    import urllib.request

    from kfaas_gaps.llm import _NoRedirect

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "x"}
    )
    headers = http.client.HTTPMessage()
    refused = _NoRedirect().redirect_request(
        req, io.BytesIO(), 307, "Temporary Redirect", headers, "https://elsewhere.invalid/"
    )
    assert refused is None


def test_a_budget_needs_token_counts():
    reply = json.dumps({"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}).encode()
    with pytest.raises(LLMError, match="no token counts"):
        _client(FakeTransport((200, reply)), budget=1000).chat([{"role": "user", "content": "q"}])
    assert _client(FakeTransport((200, reply))).chat([{"role": "user", "content": "q"}]).content == "x"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            {"error": {"message": "upstream failed"}, "choices": [{"message": {"content": "partial"}}]},
            "returned an error",
        ),
        ({"choices": [{"message": {"content": "partial"}, "finish_reason": "error"}]}, "first choice"),
        ({"choices": [{"message": {"content": ["not", "text"]}}]}, "not text"),
        ({"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": "many"}}, "aren't numbers"),
        ({"choices": ["not an object"]}, "malformed"),
    ],
)
def test_bad_replies_are_errors_not_crashes(data, message):
    with pytest.raises(LLMError, match=message):
        _client(FakeTransport((200, json.dumps(data).encode()))).chat([{"role": "user", "content": "q"}])


def test_extra_body_cannot_override_the_request():
    with pytest.raises(LLMError, match="can't set model"):
        _client(FakeTransport(), extra_body={"model": "other", "provider": {}})


def test_missing_token_counts_stop_a_budgeted_client_for_good():
    no_usage = json.dumps({"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}).encode()
    t = FakeTransport((200, no_usage), (200, _reply(prompt=1, completion=1)))
    c = _client(t, budget=1000)
    with pytest.raises(BudgetUnenforceableError, match="no token counts"):
        c.chat([{"role": "user", "content": "q"}])
    with pytest.raises(BudgetUnenforceableError, match="no further calls"):
        c.chat([{"role": "user", "content": "q"}])
    assert len(t.requests) == 1  # the second call never reached the endpoint
    assert c.usage_report()["budget_unenforceable"].startswith("the endpoint returned no token counts")


@pytest.mark.parametrize(
    "usage",
    [
        "lots",
        {"prompt_tokens": "many", "completion_tokens": 1},
        {"prompt_tokens": -5, "completion_tokens": 1},
        {"prompt_tokens": 5},
    ],
)
def test_any_unusable_token_counts_stop_a_budgeted_client(usage):
    reply = json.dumps(
        {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": usage}
    ).encode()
    c = _client(FakeTransport((200, reply)), budget=1000)
    with pytest.raises(BudgetUnenforceableError, match="can't be enforced"):
        c.chat([{"role": "user", "content": "q"}])
    assert c.unenforceable is not None


@pytest.mark.parametrize("value", ["null", "[]", '"text"', "3"])
def test_extra_body_must_be_an_object(monkeypatch, value):
    monkeypatch.setenv("LLM_MODEL", "test/model")
    monkeypatch.setenv("LLM_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_EXTRA_BODY", value)
    with pytest.raises(LLMError, match="must be a JSON object"):
        ChatClient.from_env()


@pytest.mark.parametrize("key", ["stream", "n", "max_completion_tokens"])
def test_extra_body_cant_change_how_replies_are_counted(key):
    with pytest.raises(LLMError, match=key):
        _client(FakeTransport(), extra_body={key: True})


def test_cost_and_tokens_are_split_by_provider_with_a_blended_price():
    t = FakeTransport(
        (200, _reply(prompt=900_000, completion=100_000, cost=0.03, provider="Cheap")),
        (200, _reply(prompt=450_000, completion=50_000, cost=0.045, provider="Dear")),
        (200, _reply(prompt=100_000, completion=0, cost=0.003, provider="Cheap")),
        (200, _reply(prompt=0, completion=0, cost=0.0, provider=None)),
    )
    c = _client(t)
    for _ in range(4):
        c.chat([{"role": "user", "content": "q"}])
    report = c.usage_report()
    assert report["by_provider"] == {
        "(none)": {
            "calls": 1,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "usd_per_million_tokens": None,
        },
        "Cheap": {
            "calls": 2,
            "prompt_tokens": 1_000_000,
            "completion_tokens": 100_000,
            "cost_usd": 0.033,
            "usd_per_million_tokens": 0.03,
        },
        "Dear": {
            "calls": 1,
            "prompt_tokens": 450_000,
            "completion_tokens": 50_000,
            "cost_usd": 0.045,
            "usd_per_million_tokens": 0.09,
        },
    }
    # the split adds up to the totals
    rows = report["by_provider"].values()
    assert sum(r["calls"] for r in rows) == report["calls"]
    assert sum(r["prompt_tokens"] for r in rows) == report["prompt_tokens"]
    assert round(sum(r["cost_usd"] for r in rows), 6) == report["cost_usd"]
    assert report["providers"] == {"Cheap": 2, "Dear": 1}  # unchanged: named providers only


def _reconciles(report):
    rows = report["by_provider"].values()
    assert sum(r["calls"] for r in rows) == report["calls"]
    assert sum(r["prompt_tokens"] for r in rows) == report["prompt_tokens"]
    assert sum(r["completion_tokens"] for r in rows) == report["completion_tokens"]
    assert round(sum(r["cost_usd"] for r in rows), 6) == report["cost_usd"]


def test_a_rejected_reply_with_usage_is_counted_for_its_provider_like_the_totals():
    bad = json.dumps(
        {
            "choices": [{"message": {"content": "x"}, "finish_reason": "error"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 2},
            "provider": "Flaky",
        }
    ).encode()
    c = _client(FakeTransport((200, bad), (200, _reply(provider="Flaky"))), retries=0)
    with pytest.raises(LLMError):
        c.chat([{"role": "user", "content": "q"}])
    c.chat([{"role": "user", "content": "q"}])
    report = c.usage_report()
    assert report["by_provider"]["Flaky"]["calls"] == 2
    assert report["by_provider"]["Flaky"]["prompt_tokens"] == 50
    _reconciles(report)


def test_a_call_whose_tokens_cant_be_counted_is_still_a_call_for_its_provider():
    no_counts = json.dumps(
        {"choices": [{"message": {"content": "x"}}], "usage": {}, "provider": "Quiet"}
    ).encode()
    c = _client(FakeTransport((200, no_counts)), budget=10_000)
    with pytest.raises(BudgetUnenforceableError):
        c.chat([{"role": "user", "content": "q"}])
    report = c.usage_report()
    assert report["by_provider"] == {
        "Quiet": {
            "calls": 1,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "usd_per_million_tokens": None,
        }
    }
    _reconciles(report)


def test_a_refused_reply_is_not_counted_for_its_provider():
    t = FakeTransport(
        (
            200,
            json.dumps(
                {
                    "choices": [{"message": {"content": "x"}}],
                    "usage": {"prompt_tokens": "lots"},
                    "provider": "Odd",
                }
            ).encode(),
        )
    )
    c = _client(t)
    with pytest.raises(LLMError):
        c.chat([{"role": "user", "content": "q"}])
    assert c.usage_report()["by_provider"] == {}


# ---- the dollar cap ----

MSG = [{"role": "user", "content": "q"}]


def test_no_call_once_the_reported_cost_reaches_the_cap():
    t = FakeTransport((200, _reply(cost=0.006)), (200, _reply(cost=0.006)))
    c = _client(t, cost_cap=0.01)
    c.chat(MSG, max_tokens=1)
    c.chat(MSG, max_tokens=1)  # $0.006 spent; this call, about 2 tokens at the run's rate, fits
    with pytest.raises(BudgetExceededError, match=r"cost cap of \$0.01 reached"):
        c.chat(MSG, max_tokens=1)
    assert len(t.requests) == 2
    assert c.usage_report()["cost_cap_usd"] == 0.01


def test_a_call_that_would_not_fit_at_the_runs_rate_is_refused_before_it_is_sent():
    # 15 tokens cost $0.009 (0.0006 a token); the next call's estimate is 801 tokens: about $0.48
    t = FakeTransport((200, _reply(cost=0.009)))
    c = _client(t, cost_cap=0.05)
    c.chat(MSG, max_tokens=800)
    with pytest.raises(BudgetExceededError, match="doesn't fit the .* left of the cost cap"):
        c.chat(MSG, max_tokens=800)
    assert len(t.requests) == 1


def test_a_reply_with_no_cost_stops_a_capped_run_for_good():
    no_cost = json.dumps(
        {
            "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }
    ).encode()
    t = FakeTransport((200, no_cost), (200, _reply()))
    c = _client(t, cost_cap=1.0)
    with pytest.raises(BudgetUnenforceableError, match="no usable cost"):
        c.chat(MSG)
    with pytest.raises(BudgetUnenforceableError, match="no further calls"):
        c.chat(MSG)
    report = c.usage_report()
    assert (report["calls"], report["prompt_tokens"], report["completion_tokens"]) == (1, 3, 2)
    assert len(t.requests) == 1


def test_without_a_cap_a_reply_with_no_cost_is_fine():
    no_cost = json.dumps(
        {
            "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }
    ).encode()
    c = _client(FakeTransport((200, no_cost)))
    assert c.chat(MSG).content == "x"


def test_a_timed_out_attempt_counts_its_estimated_cost_against_the_cap():
    t = FakeTransport(
        (200, _reply(prompt=1000, completion=0, cost=0.001)), TimeoutError(), (200, _reply(cost=0.0))
    )
    c = _client(t, cost_cap=1.0)
    c.chat(MSG)
    c.chat(MSG, max_tokens=800)  # the first attempt times out, the retry answers
    # the timed-out attempt's 801 estimated tokens are priced at the run's rate as it stands
    rate = 0.001 / (1000 + 15)
    assert c.usage_report()["unconfirmed_cost_usd"] == pytest.approx(round(801 * rate, 6))
    assert c.spent == pytest.approx(0.001 + 801 * rate)


@pytest.mark.parametrize(
    ("value", "error"), [("abc", "must be a number"), ("0", "positive"), ("-1", "positive")]
)
def test_the_cap_from_the_environment_must_be_a_positive_number(monkeypatch, value, error):
    monkeypatch.setenv("LLM_MODEL", "test/model")
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_COST_CAP_USD", value)
    with pytest.raises(LLMError, match=error):
        ChatClient.from_env()


def test_the_cap_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test/model")
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_COST_CAP_USD", "0.75")
    assert ChatClient.from_env().cost_cap == 0.75


# ---- after Qodo's review of #70 ----


def _with_usage(usage, content="x", finish="stop", **extra):
    return json.dumps(
        {"choices": [{"message": {"content": content}, "finish_reason": finish, **extra}], "usage": usage}
    ).encode()


@pytest.mark.parametrize("cost", [-0.5, float("nan"), float("inf"), True, "0.01", None])
def test_a_cost_a_cap_cant_be_kept_on_stops_a_capped_run(cost):
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "cost": cost}
    t = FakeTransport((200, _with_usage(usage)), (200, _reply()))
    c = _client(t, cost_cap=1.0)
    with pytest.raises(BudgetUnenforceableError, match="no usable cost"):
        c.chat(MSG)
    with pytest.raises(BudgetUnenforceableError):
        c.chat(MSG)
    assert len(t.requests) == 1
    assert c.spent == 0.0  # nothing negative or NaN reached the total


def test_a_rejected_reply_counts_its_reported_cost():
    usage = {"prompt_tokens": 30, "completion_tokens": 5, "cost": 0.02}
    t = FakeTransport((200, _with_usage(usage, finish="error")))
    c = _client(t, cost_cap=1.0)
    with pytest.raises(LLMError):
        c.chat(MSG)
    report = c.usage_report()
    assert (report["calls"], report["prompt_tokens"], report["cost_usd"]) == (1, 30, 0.02)
    assert report["by_provider"]["(none)"]["cost_usd"] == 0.02
    assert c.unenforceable is None  # it reported a usable cost, so the cap still holds


def test_a_rejected_reply_without_a_usable_cost_stops_a_capped_run():
    usage = {"prompt_tokens": 30, "completion_tokens": 5}
    t = FakeTransport((200, _with_usage(usage, finish="error")), (200, _reply()))
    c = _client(t, cost_cap=1.0)
    with pytest.raises(BudgetUnenforceableError, match="rejected reply reported no usable cost"):
        c.chat(MSG)
    with pytest.raises(BudgetUnenforceableError):
        c.chat(MSG)
    assert len(t.requests) == 1


def test_malformed_token_counts_without_a_cost_stop_a_capped_run_with_no_token_budget():
    usage = {"prompt_tokens": "many", "completion_tokens": 2}
    c = _client(FakeTransport((200, _with_usage(usage)), (200, _reply())), cost_cap=1.0)
    with pytest.raises(BudgetUnenforceableError, match="no usable cost"):
        c.chat(MSG)
    with pytest.raises(BudgetUnenforceableError):
        c.chat(MSG)


def test_a_timeout_before_any_priced_reply_is_priced_once_a_rate_is_known():
    t = FakeTransport(TimeoutError(), (200, _reply(prompt=100, completion=0, cost=0.01)))
    c = _client(t, cost_cap=1.0)
    c.chat(MSG, max_tokens=50)  # the first attempt times out with no rate yet, the retry answers
    assert c.unconfirmed_cap_tokens == 51
    assert c.unconfirmed_cost == pytest.approx(51 * 0.01 / 100)
    assert c.spent == pytest.approx(0.01 + 51 * 0.01 / 100)


def test_without_a_cap_costs_are_read_as_before():
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0.004}
    c = _client(FakeTransport((200, _with_usage(usage))))
    c.chat(MSG)
    assert c.usage_report()["cost_usd"] == 0.004
