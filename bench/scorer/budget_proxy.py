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
- At most MAX_CONCURRENT calls are forwarded at once. A rate limit, a provider error or a
  timeout is retried (MAX_ATTEMPTS in all, with backoff); each attempt is logged, and the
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
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DEFAULT_UPSTREAM = "https://openrouter.ai"
OUTPUT_RESERVE = 8_000  # answer plus reasoning tokens reserved per call before it is sent
TIMEOUT_SECONDS = 300
MAX_CONCURRENT = 4  # calls forwarded at once; the evaluator fires one per answer fact in parallel
MAX_ATTEMPTS = 4  # per call, for rate limits and provider errors (429, 5xx, timeouts)
RETRYABLE = frozenset({0, 429, 500, 502, 503, 504})
BACKOFF_SECONDS = (5, 15, 45)

# (url, headers, body) -> (status, content type, body)
Transport = Callable[[str, dict[str, str], bytes], tuple[int, str, bytes]]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def http_transport(url: str, headers: dict[str, str], body: bytes) -> tuple[int, str, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _OPENER.open(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", "") if err.headers else "", err.read()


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
            if isinstance(event, dict) and event.get("type") == "response.completed":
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
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reserve(self, estimate: int) -> str | None:
        """Reserve an estimate for a call; return a refusal reason instead if it can't go."""
        with self.lock:
            if self.stopped:
                return self.stopped
            if self.used + self.in_flight + estimate > self.limit:
                return (
                    f"the call (estimated {estimate} tokens) doesn't fit what is left of the budget "
                    f"of {self.limit} ({self.used} used, {self.in_flight} reserved in flight)"
                )
            self.in_flight += estimate
            return None

    def settle(self, estimate: int, spent: int | None, stop_reason: str | None = None) -> None:
        """Replace a reservation with what was spent (None: keep the estimate as spent)."""
        with self.lock:
            self.in_flight -= estimate
            self.used += estimate if spent is None else spent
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
    ) -> None:
        self.budget, self.key, self.log_path = budget, key, log_path
        self.upstream, self.transport, self.sleep = upstream.rstrip("/"), transport, sleep
        self.log_lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(max_concurrent)

    def _log(self, row: dict[str, Any]) -> None:
        with self.log_lock, open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def _error_message(self, reply: bytes) -> str:
        """An error reply's message, short, with the key removed (never logged otherwise)."""
        text = reply.decode("utf-8", "replace")
        try:
            data = json.loads(text)
            error = data.get("error") if isinstance(data, dict) else None
            message = error.get("message") if isinstance(error, dict) else None
            text = message if isinstance(message, str) else text
        except json.JSONDecodeError:
            pass
        return text.replace(self.key, "[key]")[:200]

    def handle(self, path: str, body: bytes) -> tuple[int, str, bytes]:
        """Forward one call under the budget, retrying rate limits and provider errors."""
        try:
            requested = json.loads(body).get("model")
        except (json.JSONDecodeError, AttributeError):
            requested = None
        base: dict[str, Any] = {
            "path": path,
            "requested_model": requested if isinstance(requested, str) else None,
        }
        if not path.startswith("/api/v1/"):
            row = {**base, "status": 404, "refused": "only /api/v1/ paths are forwarded"}
            self._log(row)
            return 404, "application/json", json.dumps({"error": {"message": row["refused"]}}).encode()
        with self.slots:
            for attempt in range(1, MAX_ATTEMPTS + 1):
                status, content_type, reply, row = self._attempt(path, body, {**base, "attempt": attempt})
                last = status not in RETRYABLE or "refused" in row or attempt == MAX_ATTEMPTS
                if not last:
                    row["retried"] = True
                self._log(row)
                if last:
                    return status, content_type, reply
                self.sleep(BACKOFF_SECONDS[min(attempt - 1, len(BACKOFF_SECONDS) - 1)])
        raise AssertionError("unreachable")  # pragma: no cover

    def _attempt(self, path: str, body: bytes, row: dict[str, Any]) -> tuple[int, str, bytes, dict[str, Any]]:
        started = time.monotonic()
        estimate = -(-len(body) // 2) + OUTPUT_RESERVE
        refusal = self.budget.reserve(estimate)
        if refusal:
            row.update(status=402, refused=refusal, estimate=estimate)
            return 402, "application/json", json.dumps({"error": {"message": refusal}}).encode(), row
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        try:
            status, content_type, reply = self.transport(self.upstream + path, headers, body)
        except (TimeoutError, OSError, http.client.HTTPException) as err:
            # a timeout, a dropped connection or a truncated reply (IncompleteRead)
            # it may have been processed and billed: keep the estimate as spent
            self.budget.settle(estimate, None)
            row.update(status=0, error=type(err).__name__, estimate=estimate, unconfirmed=True)
            return (
                504,
                "application/json",
                json.dumps({"error": {"message": "upstream timed out"}}).encode(),
                row,
            )
        usage, model = read_usage(content_type, reply)
        counts = token_counts(usage)
        row.update(status=status, model=model, seconds=round(time.monotonic() - started, 2))
        if counts is not None:
            row.update(input_tokens=counts[0], output_tokens=counts[1], reasoning_tokens=counts[2])
            if counts[3] is not None:
                row["cost"] = counts[3]
            self.budget.settle(estimate, counts[0] + counts[1])
        elif status == 200:
            stop = "a reply came back with no usable token counts, so the budget can't be enforced"
            self.budget.settle(estimate, None, stop_reason=stop)
            row.update(no_usage=True, estimate=estimate)
        else:
            self.budget.settle(estimate, 0)  # an error reply with no usage: assumed not billed
        if status != 200:
            row["error_message"] = self._error_message(reply)
        return status, content_type or "application/json", reply, row


def report(log_path: str) -> dict[str, Any]:
    with open(log_path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    retried = [r for r in rows if r.get("retried")]
    rows = [r for r in rows if not r.get("retried")]  # each call's last attempt is its outcome
    ok = [r for r in rows if r.get("status") == 200 and "input_tokens" in r]
    statuses: dict[str, int] = {}
    samples: dict[str, str] = {}
    for r in rows + retried:
        key = str(r.get("status"))
        statuses[key] = statuses.get(key, 0) + 1
        if r.get("error_message") and key not in samples:
            samples[key] = r["error_message"]
    return {
        "calls": len(rows),
        "ok": len(ok),
        "refused": sum("refused" in r for r in rows),
        "failed": sum(r.get("status") != 200 and "refused" not in r for r in rows),
        "retried_attempts": len(retried),
        "statuses_all_attempts": dict(sorted(statuses.items())),
        "error_samples": dict(sorted(samples.items())),
        "no_usage": sum(bool(r.get("no_usage")) for r in rows),
        "requested_models": sorted({str(r.get("requested_model")) for r in rows}),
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
    parser.add_argument("--report", metavar="LOG", help="print totals of a call log and exit")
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
    server = serve(Proxy(Budget(args.budget), key, args.log, args.upstream), args.port)
    print(f"budget proxy on 127.0.0.1:{args.port}, budget {args.budget} tokens", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
