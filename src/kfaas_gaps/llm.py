"""One model client: OpenAI-compatible chat completions, standard library only.

Mirrors agent-launchpad's client (same environment variables), without httpx:

    LLM_BASE_URL      default https://openrouter.ai/api/v1
    LLM_MODEL         required, e.g. deepseek/deepseek-v4.1-flash
    LLM_API_KEY       or OPENROUTER_API_KEY; LLM_API_KEY wins when both are set
    LLM_EXTRA_BODY    optional JSON merged into each request (never secrets)
    LLM_TOKEN_BUDGET  optional limit on prompt + completion tokens for this client
    LLM_COST_CAP_USD  optional dollar cap on the cost the replies report
    LLM_RECORDING     off (default), record or replay
    LLM_RECORDING_PATH where recordings are read and written, one JSON object per line

The key is sent only in the Authorization header; it is never logged, printed or put in
an error message. With a budget, a call is refused unless its estimate fits what is left:
prompt characters / 2 plus max_tokens, a deliberately high estimate (English text runs about
4 characters per token), so spending stays under the budget unless the provider counts a
prompt at under 2 characters per token. Reported usage is counted even when a reply is
rejected, and a timed-out attempt (which may have been billed with no usage reported) keeps
its estimate as unconfirmed spending. With a cost cap, a call is refused once the cost the
replies report reaches it, or when the call, priced at the run's rate so far, wouldn't fit what
is left; a reply that reports no cost stops the run, since the cap can't then be kept.
Recording saves each reply under a hash of
its request; replay answers from those replies with no network call.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})

# (url, headers, body bytes, timeout) -> (status, response bytes). Swapped out in tests.
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


class LLMError(Exception):
    """A model call failed. The message never contains the API key."""


class BudgetExceededError(LLMError):
    """The token budget is spent; no further calls are made."""


class BudgetUnenforceableError(LLMError):
    """With a budget, a reply came back without usable token counts. The budget can't be kept, so
    this client makes no further calls."""


class NotRecordedError(LLMError):
    """Replay mode met a request that was never recorded."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect, so the Authorization header never reaches another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: PLR0913 - urllib's signature
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def urllib_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as err:  # includes a refused redirect (3xx)
        return err.code, err.read()


def request_key(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class Reply:
    content: str
    usage: dict[str, Any]
    finish_reason: str | None
    provider: str | None
    seconds: float
    model: str | None = None  # the model the endpoint says answered, which can be a dated version

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


@dataclass
class ChatClient:
    model: str
    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    timeout: float = 120.0
    retries: int = 4
    extra_body: dict[str, Any] = field(default_factory=dict)
    budget: int | None = None
    # dollars: no call once the reported cost (with timeouts' estimated cost) reaches it
    cost_cap: float | None = None
    recording: str = "off"
    recording_path: str | None = None
    transport: Transport = field(default=urllib_transport, repr=False)
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False)
    prompt_tokens: int = field(default=0, init=False)
    completion_tokens: int = field(default=0, init=False)
    unenforceable: str | None = field(default=None, init=False)
    # tokens reserved for attempts that may have been billed but reported no usage (timeouts)
    unconfirmed_tokens: int = field(default=0, init=False)
    calls: int = field(default=0, init=False)
    cost: float = field(default=0.0, init=False)
    unpriced: int = field(default=0, init=False)  # replies counted in calls that reported no cost
    # tokens of attempts that may have been billed but reported nothing (timeouts), priced at the
    # run's rate when the cap is checked: a timeout before the first priced reply is priced later
    unconfirmed_cap_tokens: int = field(default=0, init=False)
    providers: dict[str, int] = field(default_factory=dict, init=False)
    # per provider: calls, prompt and completion tokens, cost ("(none)" when the reply names none)
    by_provider: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _recorded: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.extra_body, dict):
            raise LLMError(f"LLM_EXTRA_BODY must be a JSON object, not {type(self.extra_body).__name__}")
        # the client sets these, and the budget relies on them: one whole reply per call, with
        # max_tokens as its answer allowance
        reserved = sorted(
            {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "stream", "n"}
            & set(self.extra_body)
        )
        if reserved:
            raise LLMError(f"LLM_EXTRA_BODY can't set {', '.join(reserved)}; those come from the client")
        if self.cost_cap is not None and not (math.isfinite(self.cost_cap) and self.cost_cap > 0):
            raise LLMError(
                f"the cost cap must be a positive, finite number of dollars, not {self.cost_cap!r}"
            )
        if self.recording not in ("off", "record", "replay"):
            raise LLMError(f"LLM_RECORDING must be off, record or replay, not {self.recording!r}")
        if self.recording != "off" and not self.recording_path:
            raise LLMError("set LLM_RECORDING_PATH to record or replay")
        if self.recording == "replay":
            assert self.recording_path is not None
            with open(self.recording_path, encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    self._recorded[row["key"]] = row["response"]

    @classmethod
    def from_env(cls, **overrides: Any) -> ChatClient:
        recording = os.environ.get("LLM_RECORDING") or "off"
        key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
        model = os.environ.get("LLM_MODEL") or ""
        if not key and recording != "replay":
            raise LLMError("set LLM_API_KEY or OPENROUTER_API_KEY")
        if not model:
            raise LLMError("set LLM_MODEL")
        budget = os.environ.get("LLM_TOKEN_BUDGET")
        cap = os.environ.get("LLM_COST_CAP_USD")
        try:
            cost_cap = float(cap) if cap else None
        except ValueError:
            raise LLMError(f"LLM_COST_CAP_USD must be a number of dollars, not {cap!r}") from None
        extra = os.environ.get("LLM_EXTRA_BODY")
        try:
            extra_body = json.loads(extra) if extra else {}
        except json.JSONDecodeError as err:
            raise LLMError(f"LLM_EXTRA_BODY is not valid JSON: {err.msg}") from None
        return cls(
            model=model,
            api_key=key,
            base_url=(os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/"),
            extra_body=extra_body,
            budget=int(budget) if budget else None,
            cost_cap=cost_cap,
            recording=recording,
            recording_path=os.environ.get("LLM_RECORDING_PATH") or None,
            **overrides,
        )

    @property
    def used(self) -> int:
        return self.prompt_tokens + self.completion_tokens + self.unconfirmed_tokens

    @staticmethod
    def estimate(messages: list[dict[str, str]], max_tokens: int) -> int:
        """A high estimate of a call's tokens: prompt characters / 2, plus the answer allowance."""
        return -(-sum(len(m.get("content") or "") for m in messages) // 2) + max_tokens

    @property
    def unconfirmed_cost(self) -> float:
        """The estimated cost of attempts that reported nothing, at the run's rate so far."""
        return self.unconfirmed_cap_tokens * self._rate()

    @property
    def spent(self) -> float:
        """Dollars reported, plus the estimated cost of attempts that reported nothing."""
        return self.cost + self.unconfirmed_cost

    def _rate(self) -> float:
        """Dollars per token so far, from the replies that reported both."""
        tokens = self.prompt_tokens + self.completion_tokens
        return self.cost / tokens if tokens else 0.0

    def _check_cost(self, estimate: int) -> None:
        if self.cost_cap is None:
            return
        if self.spent >= self.cost_cap:
            raise BudgetExceededError(f"cost cap of ${self.cost_cap:.2f} reached (${self.spent:.4f} spent)")
        projected = estimate * self._rate()
        if self.spent + projected > self.cost_cap:
            raise BudgetExceededError(
                f"the next call (about ${projected:.4f} at this run's rate) doesn't fit the "
                f"${self.cost_cap - self.spent:.4f} left of the cost cap of ${self.cost_cap:.2f}"
            )

    def _check_fits(self, estimate: int) -> None:
        self._check_cost(estimate)
        if self.budget is None:
            return
        if self.used >= self.budget:
            raise BudgetExceededError(f"token budget of {self.budget} spent ({self.used} used)")
        if self.used + estimate > self.budget:
            raise BudgetExceededError(
                f"the next call (estimated {estimate} tokens) doesn't fit the {self.budget - self.used} "
                f"tokens left of the budget of {self.budget}"
            )

    def usage_report(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "budget": self.budget,
            "budget_unenforceable": self.unenforceable,
            "unconfirmed_tokens": self.unconfirmed_tokens,
            "cost_usd": round(self.cost, 6),
            "unpriced_calls": self.unpriced,
            "cost_cap_usd": self.cost_cap,
            "unconfirmed_cost_usd": round(self.unconfirmed_cost, 6),
            "providers": dict(self.providers),
            "by_provider": {name: _provider_report(row) for name, row in sorted(self.by_provider.items())},
        }

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 800, temperature: float = 0.0) -> Reply:
        if self.unenforceable is not None:
            raise BudgetUnenforceableError(f"no further calls: {self.unenforceable}")
        estimate = self.estimate(messages, max_tokens)
        self._check_fits(estimate)
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        body.update(self.extra_body)
        key = request_key(body)
        started = time.monotonic()
        if self.recording == "replay":
            if key not in self._recorded:
                raise NotRecordedError(f"no recorded reply for request {key[:12]}")
            data = self._recorded[key]
        else:
            data = self._post(body, estimate)
            if self.recording == "record":
                assert self.recording_path is not None
                with open(self.recording_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": key, "response": data}, ensure_ascii=False) + "\n")
        return self._read(data, time.monotonic() - started)

    def _post(self, body: dict[str, Any], estimate: int = 0) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = json.dumps(body).encode()
        delay = 2.0
        for attempt in range(self.retries + 1):
            if attempt:
                self._check_fits(estimate)  # a retry must fit what is left, too
            try:
                status, raw = self.transport(
                    f"{self.base_url}/chat/completions", headers, payload, self.timeout
                )
            except (TimeoutError, OSError) as err:
                status, raw = 0, str(type(err).__name__).encode()
                if self.budget is not None:
                    # the provider may have processed and billed it: keep the estimate as spent
                    self.unconfirmed_tokens += estimate
                if self.cost_cap is not None:
                    self.unconfirmed_cap_tokens += estimate
            if status == 200:
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    raise LLMError("the endpoint returned a reply that isn't JSON") from None
            if (status in RETRY_STATUS or status == 0) and attempt < self.retries:
                self.sleep(delay)
                delay *= 2
                continue
            raise LLMError(f"model call failed with HTTP {status}: {_error_text(raw, self.api_key)}")
        raise AssertionError("unreachable")

    def _count_provider(self, data: Any, prompt: int, completion: int, cost: float = 0.0) -> None:
        """Add a counted call to its provider's row, wherever the totals count it, so the rows
        always add up to the totals."""
        provider = data.get("provider") if isinstance(data, dict) else None
        row = self.by_provider.setdefault(
            provider if isinstance(provider, str) and provider else "(none)",
            {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0},
        )
        row["calls"] += 1
        row["prompt_tokens"] += prompt
        row["completion_tokens"] += completion
        row["cost"] += cost

    def _read(self, data: dict[str, Any], seconds: float) -> Reply:
        try:
            return self._read_checked(data, seconds)
        except BudgetUnenforceableError:
            raise
        except LLMError as err:
            # a rejected reply may still have been billed: count its usage and cost when it reports any
            usage = data.get("usage") if isinstance(data, dict) else None
            counts = _usable_counts(usage)
            cost = _usable_cost(usage)
            if counts is not None or cost is not None:
                prompt, completion = counts or (0, 0)
                self.calls += 1
                self.prompt_tokens += prompt
                self.completion_tokens += completion
                self.cost += cost or 0.0
                self.unpriced += cost is None
                self._count_provider(data, prompt, completion, cost or 0.0)
            if self.cost_cap is not None and cost is None:
                self.unenforceable = (
                    "a rejected reply reported no usable cost, so the cost cap can't be enforced"
                )
                raise BudgetUnenforceableError(self.unenforceable) from err
            raise

    def _read_checked(self, data: dict[str, Any], seconds: float) -> Reply:
        if not isinstance(data, dict):
            raise LLMError("the reply is not a JSON object")
        if data.get("error"):
            detail = _error_text(json.dumps(data["error"]).encode(), self.api_key)
            raise LLMError(f"the endpoint returned an error: {detail}")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("the reply has no choices[0].message")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise LLMError("the reply's first choice is malformed")
        message = choice.get("message")
        if not isinstance(message, dict):
            raise LLMError("the reply has no choices[0].message")
        if choice.get("error") or choice.get("finish_reason") == "error":
            raise LLMError("the endpoint reported an error in the reply's first choice")
        content = message.get("content") or ""
        if not isinstance(content, str):
            raise LLMError(f"the reply's content is {type(content).__name__}, not text")
        usage = data.get("usage") or {}
        problem = None
        prompt = completion = 0
        cost = 0.0
        if not isinstance(usage, dict):
            problem = "the reply's usage is not an object"
            usage = {}
        else:
            try:
                prompt = int(usage.get("prompt_tokens") or 0)
                completion = int(usage.get("completion_tokens") or 0)
                cost = float(usage.get("cost") or 0.0)
            except (TypeError, ValueError):
                problem = "the reply's token counts or cost aren't numbers"
            else:
                if prompt < 0 or completion < 0:
                    problem = "the reply's token counts are negative"
                elif "prompt_tokens" not in usage or "completion_tokens" not in usage:
                    problem = "the endpoint returned no token counts"
        if self.cost_cap is not None:
            usable_cost = _usable_cost(usage)
            if usable_cost is None:
                # tokens may be counted, but dollars can't be: stop for good rather than keep spending
                tokens = (prompt, completion) if problem is None else (_usable_counts(usage) or (0, 0))
                self.calls += 1
                self.prompt_tokens += tokens[0]
                self.completion_tokens += tokens[1]
                self._count_provider(data, *tokens)
                self.unenforceable = "the reply reported no usable cost, so the cost cap can't be enforced"
                raise BudgetUnenforceableError(self.unenforceable)
            cost = usable_cost
        if problem is not None:
            if self.budget is not None:
                # tokens were spent and can't be counted: stop for good rather than keep spending
                self.calls += 1
                self._count_provider(data, 0, 0)  # a call, with no tokens it could count
                self.unenforceable = f"{problem}, so the token budget can't be enforced"
                raise BudgetUnenforceableError(self.unenforceable)
            if problem != "the endpoint returned no token counts":
                raise LLMError(problem)
        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.cost += cost
        self.unpriced += _usable_cost(usage) is None
        provider = data.get("provider")
        if isinstance(provider, str) and provider:
            self.providers[provider] = self.providers.get(provider, 0) + 1
        self._count_provider(data, prompt, completion, cost)
        return Reply(
            content,
            usage,
            choice.get("finish_reason"),
            provider if isinstance(provider, str) else None,
            round(seconds, 3),
            data["model"] if isinstance(data.get("model"), str) else None,
        )


def _provider_report(row: dict[str, float]) -> dict[str, Any]:
    """One provider's totals, with its blended price: cost per million tokens, prompt and completion."""
    tokens = int(row["prompt_tokens"] + row["completion_tokens"])
    return {
        "calls": int(row["calls"]),
        "prompt_tokens": int(row["prompt_tokens"]),
        "completion_tokens": int(row["completion_tokens"]),
        "cost_usd": round(row["cost"], 6),
        "usd_per_million_tokens": round(row["cost"] / tokens * 1_000_000, 4) if tokens else None,
    }


def _usable_cost(usage: Any) -> float | None:
    """The reply's reported cost in dollars, or None when it's missing, not a number, negative or
    not finite: a cap can't be kept on such a value."""
    if not isinstance(usage, dict):
        return None
    cost = usage.get("cost")
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    cost = float(cost)
    return cost if math.isfinite(cost) and cost >= 0 else None


def _usable_counts(usage: Any) -> tuple[int, int] | None:
    """(prompt, completion) when a reply's usage carries both counts as non-negative whole numbers."""
    if not isinstance(usage, dict) or "prompt_tokens" not in usage or "completion_tokens" not in usage:
        return None
    try:
        prompt, completion = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
    except (TypeError, ValueError):
        return None
    return (prompt, completion) if prompt >= 0 and completion >= 0 else None


def _error_text(raw: bytes, secret: str = "") -> str:
    """A short description of an error body, with the key removed if the provider echoed it."""
    try:
        data = json.loads(raw)
        message = data.get("error", {}).get("message") if isinstance(data, dict) else None
    except (json.JSONDecodeError, AttributeError):
        message = None
    text = str(message or raw[:400].decode("utf-8", "replace"))
    if secret:
        text = text.replace(secret, "[redacted]")
    return text.replace("\n", " ")[:200]
