"""Scorer side: a local proxy that holds the model key and a token budget for the evaluator.

The benchmark's evaluator calls the model with no token budget, and hides failed calls (a
judge call that fails three times becomes "not correct"). So for paid evaluator runs it talks
to this proxy instead of the provider:

    python -m bench.scorer.budget_proxy --port 8787 --budget 1000000 --log calls.jsonl
    OPENAI_BASE_URL=http://127.0.0.1:8787/api/v1 LLM_API_KEY=held-by-proxy python -m ...

- The real key (OPENROUTER_API_KEY) stays in the proxy; the evaluator gets a placeholder.
- Before forwarding, a call must fit what is left of the budget by an estimate (body
  characters / 2 plus OUTPUT_RESERVE), counting calls still in flight. Otherwise it gets
  HTTP 402 and is logged as refused. The estimate is not a hard cap: the evaluator sets no
  output limit, so a call can spend more than its reservation, and spending can pass the
  budget by what the calls in flight spend over their estimates.
- Usage is read from each reply (Responses API streams: the response.completed event; JSON
  replies: usage). A successful reply with no usable usage stops the proxy for good: every
  later call is refused, since the budget can no longer be kept.
- Every call is logged, one JSON object per line, with no prompt or reply text: status, the
  requested model, the reply's model, tokens, reported cost and any refusal. The scorer reads
  this log to refuse a run with failed or refused calls, or calls to another model.
- Redirects are never followed, so the key reaches only the upstream host.
- At most MAX_CONCURRENT calls (or --max-concurrent) are forwarded at once. A rate limit, a
  provider error, a timeout, or OpenRouter's 402 for credit held by calls in flight is retried
  (MAX_ATTEMPTS in all, with backoff); each attempt is logged, and the
  ones followed by another attempt are marked retried. Only the last attempt's outcome
  counts as the call's: the evaluator sees it, and the scorer counts it.
- An error reply's message is logged (200 characters, key removed), so a run's failures can
  be diagnosed from the log alone.

    python -m bench.scorer.budget_proxy --report calls.jsonl   # totals, as JSON
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DEFAULT_UPSTREAM = "https://openrouter.ai"
OUTPUT_RESERVE = 8_000  # answer plus reasoning tokens reserved per call before it is sent
TIMEOUT_SECONDS = 300
MAX_CONCURRENT = 4  # calls forwarded at once; the evaluator fires one per answer fact in parallel
MAX_ATTEMPTS = 4  # per call, for rate limits and provider errors (429, 5xx, timeouts)
RETRYABLE = frozenset({0, 408, 429, 500, 502, 503, 504})
# OpenRouter's 402 when credit held for calls in flight runs out; it asks for a retry once they settle
IN_FLIGHT_CREDIT = "in-flight requests"
BACKOFF_SECONDS = (5, 15, 45)
MAX_RETRY_AFTER = 120  # longest provider cooldown waited out
DEADLINE_SECONDS = 450  # no retry starts past this, inside the OpenAI client's 600 s timeout
CLIENT_TIMEOUT = 590  # every attempt ends by then, so the evaluator never resends a call still running

# (url, headers, body, timeout seconds) -> (status, content type, body, Retry-After seconds or None)
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, str, bytes, float | None]]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _retry_after(headers: Any) -> float | None:
    value = headers.get("Retry-After") if headers else None
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None  # an HTTP date: fall back to the fixed backoff


def http_transport(
    url: str, headers: dict[str, str], body: bytes, timeout: float = TIMEOUT_SECONDS
) -> tuple[int, str, bytes, float | None]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read(), None
    except urllib.error.HTTPError as err:
        content_type = err.headers.get("Content-Type", "") if err.headers else ""
        return err.code, content_type, err.read(), _retry_after(err.headers)


def stream_failure(content_type: str, body: bytes) -> str | None:
    """The message of a stream that ended in failure (response.failed, response.incomplete or an
    error event), else None."""
    text = body.decode("utf-8", "replace")
    if not ("text/event-stream" in content_type or text.lstrip().startswith(("event:", "data:"))):
        return None
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:].strip())
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") not in {
            "response.failed",
            "response.incomplete",
            "error",
        }:
            continue
        response = event.get("response")
        response = response if isinstance(response, dict) else {}
        error = response.get("error") or response.get("incomplete_details") or event
        message = (error.get("message") or error.get("reason")) if isinstance(error, dict) else None
        return f"{event['type']}: {message}" if isinstance(message, str) else str(event["type"])
    return None


def read_usage(content_type: str, body: bytes) -> tuple[dict[str, Any] | None, str | None]:
    """(usage, model) from a reply: the last response.completed event of a stream, else JSON."""
    text = body.decode("utf-8", "replace")
    usage: dict[str, Any] | None = None
    model: str | None = None
    if "text/event-stream" in content_type or text.lstrip().startswith(("event:", "data:")):
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("type") in {"response.completed", "response.failed"}:
                response = event.get("response") or {}
                usage = response.get("usage") if isinstance(response, dict) else None
                model = response.get("model") if isinstance(response, dict) else None
        return (usage if isinstance(usage, dict) else None), (model if isinstance(model, str) else None)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(data, dict):
        return None, None
    usage = data.get("usage")
    model = data.get("model")
    return (usage if isinstance(usage, dict) else None), (model if isinstance(model, str) else None)


def token_counts(usage: dict[str, Any] | None) -> tuple[int, int, int, float | None] | None:
    """(input, output, reasoning, cost) from Responses or Chat Completions usage, or None.
    cost is None when the reply reports none: unknown, not free."""
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("input_tokens", usage.get("prompt_tokens"))
    output = usage.get("output_tokens", usage.get("completion_tokens"))
    if not (isinstance(prompt, int) and isinstance(output, int)) or prompt < 0 or output < 0:
        return None
    details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    cost = usage.get("cost")
    return (
        prompt,
        output,
        reasoning if isinstance(reasoning, int) and reasoning >= 0 else 0,
        float(cost) if isinstance(cost, (int, float)) and cost >= 0 else None,
    )


@dataclass
class Budget:
    """The ledger. Thread-safe; one per proxy."""

    limit: int
    used: int = 0
    in_flight: int = 0
    stopped: str | None = None
    max_usd: float | None = None  # no call once the reported cost reaches it
    cost: float = 0.0
    # dollars held for calls in flight, priced at the rate so far (zero until a reply is priced,
    # so before then up to --max-concurrent calls can go out unpriced)
    in_flight_cost: float = 0.0
    priced_tokens: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def _price(self, estimate: int) -> float:
        return estimate * self.cost / self.priced_tokens if self.priced_tokens else 0.0

    def reserve(self, estimate: int) -> str | None:
        """Reserve an estimate for a call; return a refusal reason instead if it can't go."""
        with self.lock:
            if self.stopped:
                return self.stopped
            if self.max_usd is not None:
                if self.cost >= self.max_usd:
                    return f"the cost cap of ${self.max_usd:.2f} is reached (${self.cost:.4f} reported)"
                if self.cost + self.in_flight_cost + self._price(estimate) > self.max_usd:
                    return (
                        f"the call (about ${self._price(estimate):.4f}) doesn't fit what is left of the cost "
                        f"cap of ${self.max_usd:.2f} (${self.cost:.4f} reported, "
                        f"${self.in_flight_cost:.4f} in flight)"
                    )
            if self.used + self.in_flight + estimate > self.limit:
                return (
                    f"the call (estimated {estimate} tokens) doesn't fit what is left of the budget "
                    f"of {self.limit} ({self.used} used, {self.in_flight} reserved in flight)"
                )
            if self.max_usd is not None:
                self.in_flight_cost += self._price(estimate)
            self.in_flight += estimate
            return None

    def settle(
        self, estimate: int, spent: int | None, stop_reason: str | None = None, cost: float | None = None
    ) -> None:
        """Replace a reservation with what was spent (None: keep the estimate as spent), and add
        the cost the reply reported, if any."""
        with self.lock:
            if self.max_usd is not None:
                self.in_flight_cost = max(0.0, self.in_flight_cost - self._price(estimate))
            self.in_flight -= estimate
            self.used += estimate if spent is None else spent
            if cost is not None:
                self.cost += cost
                self.priced_tokens += spent or 0
            if stop_reason and not self.stopped:
                self.stopped = stop_reason


class Proxy:
    def __init__(
        self,
        budget: Budget,
        key: str,
        log_path: str,
        upstream: str = DEFAULT_UPSTREAM,
        transport: Transport = http_transport,
        sleep: Callable[[float], None] = time.sleep,
        max_concurrent: int = MAX_CONCURRENT,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.clock = clock
        self.budget, self.key, self.log_path = budget, key, log_path
        self.upstream, self.transport, self.sleep = upstream.rstrip("/"), transport, sleep
        self.log_lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(max_concurrent)

    def _log(self, row: dict[str, Any]) -> None:
        with self.log_lock, open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def _short(self, message: str) -> str:
        return message.replace(self.key, "[key]")[:200]

    def _error_message(self, reply: bytes) -> str:
        """An error reply's JSON error.message, short and with the key removed. Anything else in
        the body is never logged, since it could echo the request."""
        try:
            data = json.loads(reply.decode("utf-8", "replace"))
        except json.JSONDecodeError:
            return "(no JSON error message)"
        error = data.get("error") if isinstance(data, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        return self._short(message) if isinstance(message, str) else "(no JSON error message)"

    def handle(self, path: str, body: bytes) -> tuple[int, str, bytes]:
        """Forward one call under the budget, retrying rate limits and provider errors."""
        started = self.clock()
        try:
            requested = json.loads(body).get("model")
        except (json.JSONDecodeError, AttributeError):
            requested = None
        base: dict[str, Any] = {
            "call_id": uuid.uuid4().hex[:12],
            "path": path,
            "requested_model": requested if isinstance(requested, str) else None,
        }
        if not path.startswith("/api/v1/"):
            row = {**base, "status": 404, "refused": "only /api/v1/ paths are forwarded"}
            self._log(row)
            return 404, "application/json", json.dumps({"error": {"message": row["refused"]}}).encode()
        with self.slots:
            for attempt in range(1, MAX_ATTEMPTS + 1):
                timeout = min(TIMEOUT_SECONDS, CLIENT_TIMEOUT - (self.clock() - started))
                status, content_type, reply, row, retry_after = self._attempt(
                    path, body, {**base, "attempt": attempt}, timeout
                )
                wait = float(BACKOFF_SECONDS[min(attempt - 1, len(BACKOFF_SECONDS) - 1)])
                if retry_after is not None:
                    wait = max(wait, min(retry_after, MAX_RETRY_AFTER))
                retryable = status in RETRYABLE or (
                    status == 402 and IN_FLIGHT_CREDIT in row.get("error_message", "")
                )
                last = (
                    not retryable
                    or "refused" in row
                    or attempt == MAX_ATTEMPTS
                    or self.clock() - started + wait > DEADLINE_SECONDS
                )
                if not last:
                    row["retried"] = True
                self._log(row)
                if last:
                    return status, content_type, reply
                self.sleep(wait)
        raise AssertionError("unreachable")  # pragma: no cover

    def _attempt(
        self, path: str, body: bytes, row: dict[str, Any], timeout: float = TIMEOUT_SECONDS
    ) -> tuple[int, str, bytes, dict[str, Any], float | None]:
        started = time.monotonic()
        estimate = -(-len(body) // 2) + OUTPUT_RESERVE
        refusal = self.budget.reserve(estimate)
        if refusal:
            row.update(status=402, refused=refusal, estimate=estimate)
            return 402, "application/json", json.dumps({"error": {"message": refusal}}).encode(), row, None
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        try:
            status, content_type, reply, retry_after = self.transport(
                self.upstream + path, headers, body, timeout
            )
        except (TimeoutError, OSError, http.client.HTTPException) as err:
            # a timeout, a dropped connection or a truncated reply (IncompleteRead)
            # it may have been processed and billed: keep the estimate as spent
            self.budget.settle(estimate, None)
            row.update(status=0, error=type(err).__name__, estimate=estimate, unconfirmed=True)
            message = json.dumps({"error": {"message": f"upstream failed: {type(err).__name__}"}}).encode()
            return 504, "application/json", message, row, None
        usage, model = read_usage(content_type, reply)
        counts = token_counts(usage)
        row.update(status=status, model=model, seconds=round(time.monotonic() - started, 2))
        failure = stream_failure(content_type, reply) if status == 200 else None
        if failure is not None:
            # the provider accepted the call, then failed it: count what it reports, else keep the
            # estimate as spent, and let the call be retried; the budget still holds
            cost = None if counts is None else counts[3]
            unpriced = None
            if self.budget.max_usd is not None and cost is None:
                unpriced = "a failed reply reported no cost, so the cost cap can't be enforced"
            self.budget.settle(estimate, None if counts is None else counts[0] + counts[1], unpriced, cost)
            row.update(stream_failed=True, error_message=self._short(failure), estimate=estimate)
            message = json.dumps({"error": {"message": "the provider failed the response"}}).encode()
            return 502, "application/json", message, row, None
        if counts is not None:
            row.update(input_tokens=counts[0], output_tokens=counts[1], reasoning_tokens=counts[2])
            if counts[3] is not None:
                row["cost"] = counts[3]
            unpriced = None
            if self.budget.max_usd is not None and counts[3] is None:
                # a reply with token usage was billed, an error reply too: dollars can't be counted
                unpriced = "a reply reported no cost, so the cost cap can't be enforced"
            self.budget.settle(estimate, counts[0] + counts[1], stop_reason=unpriced, cost=counts[3])
        elif status == 200:
            stop = "a reply came back with no usable token counts, so the budget can't be enforced"
            self.budget.settle(estimate, None, stop_reason=stop)
            row.update(no_usage=True, estimate=estimate)
        else:
            self.budget.settle(estimate, 0)  # an error reply with no usage: assumed not billed
        if status != 200:
            row["error_message"] = self._error_message(reply)
        return status, content_type or "application/json", reply, row, retry_after


def report(log_path: str) -> dict[str, Any]:
    with open(log_path, encoding="utf-8") as fh:
        attempts = [json.loads(line) for line in fh if line.strip()]
    by_call: dict[str, list[dict[str, Any]]] = {}
    for i, r in enumerate(attempts):
        by_call.setdefault(str(r.get("call_id", f"row-{i}")), []).append(r)
    # each call's outcome is its last attempt; a call whose attempts were all followed by another
    # (the proxy stopped mid-retry) has no outcome and counts as interrupted
    last = [rows[-1] for rows in by_call.values() if not rows[-1].get("retried")]
    interrupted = sum(1 for rows in by_call.values() if rows[-1].get("retried"))
    ok = [r for r in last if r.get("status") == 200 and "input_tokens" in r and not r.get("stream_failed")]
    refused = sum("refused" in r for r in last)
    no_usage = sum(bool(r.get("no_usage")) for r in last)
    statuses: dict[str, int] = {}
    samples: dict[str, str] = {}
    for r in attempts:
        key = "stream_failed" if r.get("stream_failed") else str(r.get("status"))
        statuses[key] = statuses.get(key, 0) + 1
        sample = r.get("error_message") or r.get("error")
        if sample and key not in samples:
            samples[key] = sample
    return {
        "calls": len(by_call),
        "ok": len(ok),
        "refused": refused,
        "failed": len(last) - len(ok) - refused - no_usage + interrupted,
        "interrupted": interrupted,
        "retried_attempts": sum(bool(r.get("retried")) for r in attempts),
        "statuses_all_attempts": dict(sorted(statuses.items())),
        "error_samples": dict(sorted(samples.items())),
        "no_usage": no_usage,
        "requested_models": sorted({str(r.get("requested_model")) for r in attempts}),
        "reply_models": sorted({str(r.get("model")) for r in ok}),
        "input_tokens": sum(r["input_tokens"] for r in ok),
        "output_tokens": sum(r["output_tokens"] for r in ok),
        "reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in ok),
        "cost_usd": round(sum(r.get("cost", 0.0) for r in ok), 6),
        "calls_without_cost": sum("cost" not in r for r in ok),
    }


def serve(proxy: Proxy, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, content_type, reply = proxy.handle(self.path, body)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002  # the call log is the record
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Token-budget proxy for the benchmark evaluator.")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--log")
    parser.add_argument("--upstream", default=DEFAULT_UPSTREAM)
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT, help="calls forwarded at once")
    parser.add_argument("--report", metavar="LOG", help="print totals of a call log and exit")
    parser.add_argument("--max-usd", type=float, help="a dollar cap on the cost the replies report")
    args = parser.parse_args(argv)
    if args.report:
        print(json.dumps(report(args.report), indent=1))
        return
    if not args.budget or args.budget < 1 or not args.log:
        raise SystemExit("--budget (a positive number of tokens) and --log are required")
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("set OPENROUTER_API_KEY")
    if not args.upstream.startswith(("https://", "http://127.0.0.1:")):
        raise SystemExit(
            "the upstream must be https:// (or a local test server), so the key never travels in the clear"
        )
    if args.max_concurrent < 1:
        raise SystemExit("--max-concurrent must be at least 1")
    if args.max_usd is not None and not (math.isfinite(args.max_usd) and args.max_usd > 0):
        raise SystemExit("--max-usd must be a positive, finite number of dollars")
    proxy = Proxy(
        Budget(args.budget, max_usd=args.max_usd),
        key,
        args.log,
        args.upstream,
        max_concurrent=args.max_concurrent,
    )
    server = serve(proxy, args.port)
    cap = f", cost cap ${args.max_usd:.2f}" if args.max_usd is not None else ""
    print(
        f"budget proxy on 127.0.0.1:{args.port}, budget {args.budget} tokens{cap}",
        file=sys.stderr,
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
