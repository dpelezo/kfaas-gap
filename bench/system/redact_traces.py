"""System side: traces with the prompts withheld, for a run whose prompts show Knowledge Units.

    python -I -m bench.system.redact_traces IN_TRACES OUT_TRACES

Every GENERATION observation's input messages keep their roles but lose their content, so unit
text never reaches a public artifact. Everything else stays: the question, the answer, the
retrieved document and unit IDs, finish reasons and usage, which the scorer's comparison reads.
The full traces go only into the run's encrypted detail.
"""

from __future__ import annotations

import json
import sys

WITHHELD = "[withheld: this run's prompts show Knowledge Units]"


def redact(trace: dict) -> dict:
    out = dict(trace)
    observations = []
    for o in trace.get("observations") or []:
        if o.get("type") == "GENERATION" and isinstance(o.get("input"), list):
            o = {**o, "input": [{**m, "content": WITHHELD} for m in o["input"]]}
        observations.append(o)
    out["observations"] = observations
    return out


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit("usage: redact_traces IN_TRACES OUT_TRACES")
    with open(args[0], encoding="utf-8") as src, open(args[1], "w", encoding="utf-8") as dst:
        for line in src:
            if line.strip():
                dst.write(json.dumps(redact(json.loads(line)), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
