"""Print a model's current prices before a paid run, and what its token budget could cost.

    python3 -I tools/price_check.py MODEL TOKENS MAX_USD [COMPLETION_SHARE]

Reads OpenRouter's public list of the model's endpoints (no key needed): each provider's price per
prompt and completion token. Prints them per million tokens, and the cost of spending all TOKENS
at the cheapest, median and dearest endpoint, with COMPLETION_SHARE of the tokens (default 0.1)
priced as completion. Then compares that with MAX_USD, the run's dollar cap.

It never stops a run: the cap does (LLM_COST_CAP_USD, the budget proxy's --max-usd), as the
replies report their cost. If the list can't be read, it says so and exits 0. Prices change
without notice and routing picks among endpoints, so this is a guide, not a bound.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import urllib.request
from collections.abc import Callable

ENDPOINTS = "https://openrouter.ai/api/v1/models/{model}/endpoints"
STILL = "the run's cost cap still applies"


def _fetch(url: str) -> dict:
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=30
    ) as r:
        return json.load(r)


def prices(data: dict) -> tuple[list[tuple[str, float, float]], list[str]]:
    """(provider, prompt, completion) in dollars per token, cheapest prompt first, and the
    providers whose listed prices couldn't be read."""
    out, unreadable = [], []
    for e in (data.get("data") or {}).get("endpoints") or []:
        name = str(e.get("provider_name") or e.get("name") or "?")
        pricing = e.get("pricing") or {}
        try:
            prompt, completion = float(pricing["prompt"]), float(pricing["completion"])
        except (KeyError, TypeError, ValueError):
            unreadable.append(name)
            continue
        if math.isfinite(prompt) and math.isfinite(completion) and prompt >= 0 and completion >= 0:
            out.append((name, prompt, completion))
        else:
            unreadable.append(name)
    return sorted(out, key=lambda row: (row[1], row[2])), unreadable


def report(
    model: str, tokens: int, max_usd: float, share: float, fetch: Callable[[str], dict] = _fetch
) -> str:
    try:
        rows, unreadable = prices(fetch(ENDPOINTS.format(model=model)))
    except Exception as err:  # noqa: BLE001 - a guide only: any failure is reported, never fatal
        return f"price check unavailable for {model}: {type(err).__name__}; {STILL}"
    if not rows:
        return f"price check unavailable for {model}: no endpoint prices listed; {STILL}"
    lines = [f"{model}: {len(rows)} endpoints, dollars per million tokens (prompt / completion)"]
    if unreadable:
        # a dropped endpoint may be the cheapest or the dearest: the range below leaves it out
        lines.append(
            f"  {len(unreadable)} more listed without readable prices, left out of the range below: "
            + ", ".join(sorted(unreadable))
        )
    lines += [f"  {name:<20} {p * 1e6:8.4f} / {c * 1e6:8.4f}" for name, p, c in rows]
    blended = sorted(p * (1 - share) + c * share for _, p, c in rows)
    cheap, mid, dear = (tokens * x for x in (blended[0], statistics.median(blended), blended[-1]))
    lines.append(
        f"all {tokens:,} tokens of the budget, {share:.0%} as completion: ${cheap:.4f} cheapest, "
        f"${mid:.4f} median, ${dear:.4f} dearest; the cost cap is ${max_usd:.2f}"
    )
    if mid > max_usd:
        lines.append("at the median endpoint the budget costs more than the cap: the run may stop at the cap")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (3, 4):
        raise SystemExit("usage: price_check.py MODEL TOKENS MAX_USD [COMPLETION_SHARE]")
    share = float(args[3]) if len(args) == 4 else 0.1
    if not 0 <= share <= 1:
        raise SystemExit("COMPLETION_SHARE must be from 0 to 1")
    print(report(args[0], int(args[1]), float(args[2]), share))


if __name__ == "__main__":
    main()
