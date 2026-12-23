# An agent that's broken on purpose

Does the gap report name the right cause on real traces? This small support agent answers from [Plausible's docs](https://github.com/plausible/docs), and 15 of its questions fail for a reason we chose:

| What's broken | Questions | The report should say |
| --- | --- | --- |
| Search holds back the passage with the answer | 5 | Search missed it |
| Search works, but its results never reach the model | 5 | The agent had the answer, and the model never saw it |
| The docs don't cover the question | 5 | Not in anything your agent found |

Five healthy questions run first, so the held-back answers show up somewhere in the traces. **The pass mark, set before any run: at least 4 of 5 on every line.** The questions and causes are at the top of [`agent.py`](agent.py).

## Run it

From the root of this repo, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/plausible/docs plausible-docs
git -C plausible-docs checkout 635a6f61e5fa906f7f28db60bacc395258e12f2d

# free, no key: checks that every question tests what it's for
uv run --no-project --python 3.12 python examples/broken-agent/agent.py plan

# 20 short model calls, traced to a new LangSmith project named kfaas-gap-test
export LANGSMITH_API_KEY=... OPENROUTER_API_KEY=...
uv run --no-project --python 3.12 --with langsmith python examples/broken-agent/agent.py run

# the report, then the comparison
export LLM_MODEL=anthropic/claude-haiku-5.5 LLM_COST_CAP_USD=0.25
uv run --no-project --python 3.12 python kfaas-gap report --from langsmith --project kfaas-gap-test \
  --failed broken-agent-run/wrong.txt --days 1
uv run --no-project --python 3.12 python examples/broken-agent/agent.py check
```

## Result

**Pass: 14 of 15 (93%; 95% CI 70% to 99%),** run once by the owner on 2026-12-22 at 28eb07c, with Claude Haiku 5.5 as both the agent and the checker.

| Planted | Right |
| --- | --- |
| Search held back the answer | 4 of 5 |
| Results never reached the model | 5 of 5, all as "the model never saw it" |
| The docs don't cover it | 5 of 5 |

The miss was a fault in the test. The answer to the Looker Studio question is in the docs twice, once as "6 hours" and once as "six hours", and only the first was held back. The report said the agent had the answer and the model saw it, which was true. The score stays as it was, and the question now holds back both.

An earlier run stopped on an empty reply, before any report was made, and isn't counted.

## The same test through the MCP server

**Pass: 15 of 15 (100%; 95% CI 80% to 100%),** run once by the owner on 2026-12-23 at 455061f, in Claude Code started with `--model haiku`. The mark, set before the run, was at least 4 of 5 on every line.

| Planted | Right |
| --- | --- |
| Search held back the answer | 5 of 5 |
| Results never reached the model | 5 of 5, all as "the model never saw it" |
| The docs don't cover it | 5 of 5 |

- **Not a like-for-like gain on the 14 of 15 above:** the Looker Studio question, which that run missed, has been fixed since.
- **Two earlier tries aren't counted.** They used the previous day's traces, and the assistant was working in this repo, which holds the answers. Both reported the same causes as the 14 of 15 run, Looker Studio included.

It uses a fresh `run` of the agent. The assistant works in an empty folder, because this one holds the answers:

```bash
# from the root of this repo, with the keys set as above
uv run --no-project --python 3.12 --with langsmith python examples/broken-agent/agent.py run --out broken-agent-mcp
mkdir ~/gap-mcp-check && cp broken-agent-mcp/wrong.txt ~/gap-mcp-check/ && cd ~/gap-mcp-check
claude mcp add kfaas-gap -- uvx --from "kfaas-gap[mcp] @ git+https://github.com/dpelezo/kfaas-gap" kfaas-gap mcp
claude --model haiku
```

Ask it: *"Use kfaas-gap on the LangSmith project kfaas-gap-test. The wrong answers are the trace IDs in wrong.txt, from the last day. Diagnose every one, then make the report."* Then, from the root of this repo:

```bash
uv run --no-project --python 3.12 python examples/broken-agent/agent.py check \
  --out broken-agent-mcp --report ~/gap-mcp-check/kfaas-gap-report/report.json
```

## What it can't show

- **It isn't an accuracy score.** 15 planted failures are far easier to tell apart than real ones. The measured results are in [`bench/results`](../../bench/results/README.md).
- **The agent's search is plain keyword search,** like the report's. It's separate code, but both match words.
- **One run counts.** `run` won't write over an earlier one, and a run that stops early can't pass.
- Whether the agent's answers are wrong isn't checked. A good model often says it doesn't know, which is still a question your docs should have answered.

The docs are Plausible's, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They aren't copied here. Plausible isn't involved in this project.
