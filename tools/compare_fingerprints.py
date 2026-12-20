"""Count identical answers between agent runs, from the fingerprints their logs print (#77).

    python3 -I tools/compare_fingerprints.py RUN_A.log RUN_B.log [--within RUN_C.log RUN_D.log]

Each log holds a block between "=== BEGIN answer fingerprints" and "=== END": one line per
question, its id and the first 16 hex of sha256([answer, sorted document_ids]). Prints how many
questions both runs answered and how many of those have identical fingerprints. With --within,
counts only questions that all four runs answered (to compare two pairs on the same questions).
"""

import argparse
import json
import re
import sys

LINE = re.compile(r"(q_[0-9a-f]+) ([0-9a-f]{16})")


def fingerprints(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    inside = found = False
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line == "=== BEGIN answer fingerprints":
                inside = found = True
            elif inside and line == "=== END":
                return out
            elif inside and (m := LINE.fullmatch(line)):
                if m.group(1) in out:
                    raise ValueError(f"{path}: question {m.group(1)} printed twice")
                out[m.group(1)] = m.group(2)
    raise ValueError(f"{path}: {'no end marker after' if found else 'no'} answer fingerprints block")


def identical(a: dict[str, str], b: dict[str, str], within: set[str] | None = None) -> dict[str, int]:
    shared = set(a) & set(b) if within is None else set(a) & set(b) & within
    return {"questions": len(shared), "identical": sum(a[q] == b[q] for q in shared)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Count identical answers between agent runs.")
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument(
        "--within", nargs=2, metavar="LOG", help="count only questions these two runs also answered"
    )
    args = parser.parse_args(argv)
    within = None
    if args.within:
        c, d = (fingerprints(p) for p in args.within)
        within = set(c) & set(d)
    json.dump(identical(fingerprints(args.a), fingerprints(args.b), within), sys.stdout)
    print()


if __name__ == "__main__":
    main()
