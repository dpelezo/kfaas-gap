"""Check an installed kfaas-gap the way its users meet it: from its own environment, outside the repo.

    python tools/package_smoke.py ENV/bin 0.1.0 [dist/kfaas_gap-0.1.0-py3-none-any.whl]

ENV needs the `mcp` extra. It runs the sample report, then starts the MCP server and goes from the
sample's wrong answers to a saved report. No key and no network. With a wheel, it also checks that
the wheel holds exactly the package files git tracks.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import zipfile
from typing import Any

SESSION = """
import sys
import anyio
from mcp import Client, StdioServerParameters

async def main():
    server = StdioServerParameters(command=sys.argv[1], args=["mcp"], cwd=sys.argv[2])
    async with Client(server) as client:
        for tool, args in (
            ("find_wrong_answers", {"source": "sample"}),
            ("diagnose_wrong_answer", {"trace_id": "sample-1"}),
            ("make_gap_report", {"findings": [{"trace_id": "sample-1", "passages": ["B1"]}]}),
        ):
            reply = await client.call_tool(tool, args)
            assert not reply.is_error, reply.content

anyio.run(main)
"""


def files_match(wheel: str) -> None:
    with zipfile.ZipFile(wheel) as z:
        held = {n for n in z.namelist() if n.startswith("kfaas_gaps/") and not n.endswith("/")}
    listed = subprocess.run(["git", "ls-files", "src/kfaas_gaps"], capture_output=True, text=True, check=True)
    tracked = {n.removeprefix("src/") for n in listed.stdout.split()}
    if held != tracked:
        sys.exit(f"the wheel and git differ: {sorted(held ^ tracked)}")


def report_in(folder: str) -> dict[str, Any]:
    """What a saved report holds, once its page is there too."""
    with open(os.path.join(folder, "index.html"), encoding="utf-8") as fh:
        if "<title>Gap report</title>" not in fh.read():
            sys.exit(f"the page in {folder} isn't a report")
    with open(os.path.join(folder, "report.json"), encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: list[str]) -> None:
    folder, version = os.path.abspath(argv[0]), argv[1]
    if len(argv) > 2:
        files_match(argv[2])
    command = os.path.join(folder, "kfaas-gap")
    with tempfile.TemporaryDirectory() as tmp:
        said = subprocess.run([command, "--version"], cwd=tmp, capture_output=True, text=True, check=True)
        if said.stdout.strip() != f"kfaas-gap {version}":
            sys.exit(f"expected version {version}, got {said.stdout.strip()!r}")
        subprocess.run([command, "sample", "--out", "sample"], cwd=tmp, check=True)
        made = report_in(os.path.join(tmp, "sample"))
        if made["by_cause"] != {"retrieval": 4, "model": 1, "missing_knowledge": 2} or not made["sample"]:
            sys.exit(f"the sample report is wrong: {made['by_cause']}")
        script = os.path.join(tmp, "session.py")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(SESSION)
        subprocess.run([os.path.join(folder, "python"), script, command, tmp], cwd=tmp, check=True)
        made = report_in(os.path.join(tmp, "kfaas-gap-report"))
        if made["by_cause"]["retrieval"] != 1 or made["judged_by"] != "assistant":
            sys.exit(f"the MCP server's report is wrong: {made['by_cause']}")
    print(f"kfaas-gap {version} works installed: the sample report, and the MCP server from end to end.")


if __name__ == "__main__":
    main(sys.argv[1:])
