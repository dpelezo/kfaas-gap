import json

import pytest

from kfaas_gaps.llm import BudgetExceededError, ChatClient, LLMError, NotRecordedError

FAKE_KEY = "sk-test-not-a-real-key"


def _reply(content="hi", prompt=10, completion=5, cost=0.001, provider="FakeHost", finish="stop"):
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
        return self.responses.pop(0)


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
        "cost_usd": 0.001,
        "providers": {"FakeHost": 1},
    }
    url, headers, body = t.requests[0]
    assert url.endswith("/chat/completions")
    assert headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert body["model"] == "test/model"


def test_the_budget_stops_further_calls():
    c = _client(FakeTransport((200, _reply(prompt=60, completion=50))), budget=100)
    c.chat([{"role": "user", "content": "q"}])
    with pytest.raises(BudgetExceededError, match="budget of 100"):
        c.chat([{"role": "user", "content": "again"}])


def test_server_errors_are_retried_then_succeed():
    c = _client(FakeTransport((429, b"{}"), (503, b"{}"), (200, _reply("ok"))))
    assert c.chat([{"role": "user", "content": "q"}]).content == "ok"


def test_a_failure_never_includes_the_key():
    body = json.dumps({"error": {"message": f"bad key {FAKE_KEY}"}}).encode()
    c = _client(FakeTransport((401, body)))
    with pytest.raises(LLMError, match="HTTP 401") as err:
        c.chat([{"role": "user", "content": "q"}])
    assert "Bearer" not in str(err.value)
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
