# kfaas-gap

**Find out why your AI agent gets questions wrong, from the traces and search index you already have.**

[![CI](https://github.com/dpelezo/kfaas-gap/actions/workflows/ci.yml/badge.svg)](https://github.com/dpelezo/kfaas-gap/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)

When a retrieval-augmented agent answers wrong, the fix depends on the cause, and the usual guess (add more documents) is often wrong. kfaas-gap sorts each failed question into one of three causes:

| Cause | What it means | What fixes it |
| --- | --- | --- |
| **Retrieval** | The answer is in your index, but the agent's search didn't bring it back. | Better search, not more content. |
| **Model** | The agent was shown the answer and didn't use it. | The prompt or the model. |
| **Missing knowledge** | The answer isn't in your index at all. | New content: the only case that needs it. |

It needs no gold answers: it sees only what an operator of a deployed agent has, the trace and the index. Every verdict cites the documents it rests on.

kfaas-gap is the open-source core of KFaaS, a knowledge layer for agents that is private for now.

## How it works

1. **Read the trace:** the question, and the documents the agent retrieved.
2. **Check what the agent saw:** a model reads those documents in batches and says whether they hold the facts the question needs, citing the ones that do. A "yes" counts only with a cited document it was shown.
3. **Search deeper:** the same index, further down the ranking (optionally keyword plus vectors, and reworded queries for a vocabulary mismatch).
4. **Decide the cause:** in the retrieved documents and complete means *model*; found only deeper means *retrieval*; found nowhere means *missing knowledge*.

Document text is treated as untrusted data, and the detector keeps document IDs, never document text, in its outputs. The full method is in [`src/kfaas_gaps/detector.py`](src/kfaas_gaps/detector.py).

## Results so far

The method is being proved on [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) (MIT, by Onyx), under rules set before any run:
- the system never reads the answer key, and a CI test enforces that;
- every pass mark is written down before the run it judges;
- tuning comes first, and the held-out split is run once per condition;
- every score is reported with its 95% interval;
- a miss is recorded as a miss and never rerun.

| Test | Result | Verdict |
| --- | --- | --- |
| Judge agrees with the owner's labels ([T0](bench/results/t0.md)) | Claude Haiku 5.5: 46 of 50 (92%; 95% CI 81% to 97%) | Pass: all four candidates cleared the floor; the cheapest was picked |
| Detector names the true cause, tuning ([T1](bench/results/t1-tuning.md)) | 52 of 67 (78%; 66% to 86%) | Measured; the mark applies to held-out |
| Detector names the true cause, held-out ([T1](bench/results/t1-held-out.md)) | 81 of 140 (58%; 50% to 66%), against a mark of 70% | **Fail** |
| Most failures are retrieval, held-out ([T2](bench/results/t1-held-out.md)) | 113 of 140 (81%; 73% to 86%) | Holds |
| Facts drafted for the found failures, served to the agent ([fix condition 1](bench/results/fix-units-tuning.md), [repeats](bench/results/fix-units-repeats-tuning.md)) | 90, 86 and 83 of 147 in 3 runs, against the baseline's 80 | Pass on its first run |

**What the results say:**
- **The detector holds on tuning but not yet on held-out.** That miss is the main open problem.
- **Facts drafted for the failures it finds beat the baseline in every run so far**, by 3 to 10 questions of 147. One run can't resolve differences of a few questions: answers changed between runs even at temperature 0 on one provider.
- **Choosing better facts isn't enough on its own.** Hybrid ranking served the right fact for 23 of 27 hand-labelled failures, against 16, but the total didn't move ([hybrid selection](bench/results/hybrid-selection-tuning.md)). When the right fact was served, the agent still answered wrong about half the time, so how the model uses the facts is the open problem now.

Every test, including the misses, is in the [results history](bench/results/README.md).

## Quick start

Requires Python 3.11+. There's nothing to install. See a sample report first, with no key and no network:

```bash
git clone https://github.com/dpelezo/kfaas-gap && cd kfaas-gap
python3 kfaas-gap sample          # saves kfaas-gap-report/index.html
```

Or, with [uv](https://docs.astral.sh/uv/) and no clone: `uvx kfaas-gap sample`. Every command here works that way too.

If your Python is older, [uv](https://docs.astral.sh/uv/) can fetch a newer one just for this. Put `uv run --no-project --python 3.12 python` in place of `python3` in every command here.

## MCP

Let your coding assistant do it. It runs on your computer, needs no model key, and your assistant does the reading. With [uv](https://docs.astral.sh/uv/) installed, in the terminal where `LANGSMITH_API_KEY` (or `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`) is set:

```bash
claude mcp add kfaas-gap -- uvx "kfaas-gap[mcp]" mcp
```

Then start `claude` in that terminal and ask: *"Why is my agent getting answers wrong? Use kfaas-gap on the LangSmith project my-agent."* To try it with no key, ask it to use the sample.

### Any other assistant

Paste this into your assistant, and it can set itself up:

```text
Add an MCP server called kfaas-gap to this app, the way this app does it.
Command: uvx
Arguments: kfaas-gap[mcp] and mcp
It needs my LANGSMITH_API_KEY environment variable. Pass it on by name: never print its value or write it to a file.
Then tell me how to restart you, so I can use it.
```

Or do it yourself:

**Gemini CLI**

```bash
gemini mcp add -s user -e 'LANGSMITH_API_KEY=$LANGSMITH_API_KEY' kfaas-gap uvx "kfaas-gap[mcp]" mcp
```

**Codex,** in `~/.codex/config.toml`:

```toml
[mcp_servers.kfaas-gap]
command = "uvx"
args = ["kfaas-gap[mcp]", "mcp"]
env_vars = ["LANGSMITH_API_KEY"]
startup_timeout_sec = 60
```

**Cursor,** in `~/.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "kfaas-gap": {
      "command": "uvx",
      "args": ["kfaas-gap[mcp]", "mcp"],
      "env": { "LANGSMITH_API_KEY": "${env:LANGSMITH_API_KEY}" }
    }
  }
}
```

For Langfuse, name `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` instead, and `LANGFUSE_BASE_URL` if you're outside the EU cloud.

### What it does

| Tool | What it does |
| --- | --- |
| `find_wrong_answers` | Lists the answers a score marks as wrong. With no score given, it lists the scores you have, for you to choose. |
| `diagnose_wrong_answer` | Shows your assistant what search returned, whether the model was given it, and what search missed. |
| `make_gap_report` | Works out each cause from the passages your assistant names, and saves the page in `kfaas-gap-report`. |

- **What it can change:** nothing in LangSmith or Langfuse, which it only reads. It writes one thing, the report.
- **Where your data goes:** questions, answers and document text from your traces go to your assistant, and so to its model provider.
- **Your docs, if you have them in a folder:** add `--docs FOLDER` after `mcp`. [Without them](#with-no-docs-folder), it compares against what your agent has found before.
- **Search by meaning too (optional):** add `--vectors` after `mcp`, and install with `kfaas-gap[mcp,vectors]` in place of `kfaas-gap[mcp]`. The extra search then pools keyword and vector search, the way the benchmark's best detector did. It embeds the pages on your machine with a small local model, downloaded once; no page text is sent for it. Whether it names causes more often is being measured ([bench/plan.md](bench/plan.md), "vector search in the extra search").
- **How often it's right:** it named the cause of [15 of 15 failures we planted](examples/broken-agent/README.md#the-same-test-through-the-mcp-server) (95% CI 80% to 100%), with Claude Haiku as the assistant. On real failures it did much worse: on the benchmark's tuning split, [20 of 67](bench/results/t1-mcp-tuning.md) (30%; 95% CI 20% to 42%), most often by taking a page the agent already had as the answer. Requiring a second search first raised it to [26 of 67](bench/results/t1-mcp-search-first-tuning.md) (39%; 95% CI 28% to 51%); the second search rarely finds what the agent missed. It also depends on your assistant's model, so treat each cause as a lead to check, not a verdict.
- **Tested with:** Claude Code, on LangSmith. Langfuse is in early testing. Gemini CLI connects to it, but hasn't made a report yet. The Codex and Cursor setups follow their docs and haven't been tried.

## Use it on your own agent

This is for agents that answer from documents. An agent that only calls tools or looks up orders has no search to check.

What it reads:
- **Traces:** your Langfuse or LangSmith project, or an export from it. Either has to include the retrieval steps.
- **Docs (optional):** the folder your agent searches (Markdown, text, reStructuredText or HTML). [Without it](#with-no-docs-folder), the report uses the document text in your traces.
- **Wrong answers:** the score that marks one, or a file with the trace IDs the agent got wrong (one per line, or a JSON list).

### Connect to Langfuse or LangSmith

Set your key the way each tool's own SDK does, and say which score means "wrong":

```bash
export LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=...   # and LANGFUSE_BASE_URL outside the EU cloud
python3 kfaas-gap report --from langfuse --wrong "user_feedback<1" --dry-run

export LANGSMITH_API_KEY=...                             # and LANGSMITH_ENDPOINT outside the US cloud
python3 kfaas-gap report --from langsmith --project my-agent --wrong "correctness=false" --dry-run
```

- **The rule** compares one score with `<`, `<=`, `>`, `>=` or `=`. True counts as 1 and false as 0. Keep the quotes, or your shell reads `<` as a file. For LangSmith, it reads feedback on the whole trace, not on a step inside it.
- **It only reads,** and it keeps the traces in memory. Your keys go to that tool's address and nowhere else.
- **It looks back 7 days and reads up to 50 questions.** `--days` and `--limit` change that.
- **If your agent's search is logged as an ordinary tool,** name it: `--retrieval-name search_kb`. When no search is found, the report lists the steps your traces have.
- **If nothing is scored,** use `--failed` with a file of trace IDs instead of `--wrong`.
- **Self-hosted:** Langfuse v3.179 or later for `--wrong`, Langfuse v4 to go without `--docs`, and LangSmith v0.16 or later.

### With no docs folder

Most teams' docs live in a help center or a cloud database, not in a folder. Leave out `--docs`, and the report collects the text your agent's searches returned, for every question in the time you set, and looks for each answer there.

- **What it can show:** search missed an answer it found for another question, or the agent was given the answer and didn't use it.
- **What it can't:** a page your agent has never found looks the same as a page that doesn't exist. Those show as "Not in anything your agent found", for you to check. Add `--docs` for the full picture.
- **What it needs:** traces that hold each document's text, and more questions than the wrong ones. It reads up to 2,000 searches, newest first.
- **What goes to the model:** text from your traces, which can include whatever your agent's search returns.

### Or use an export

Use `--all-failed` in place of `--failed` if every trace in the export was wrong.

`--dry-run` checks everything first. It's free, and nothing goes to a model:

```bash
python3 kfaas-gap report --traces export.json --docs ./docs --failed wrong.txt --dry-run
```

### Make the report

Set a model and a spending limit, then run the same command without `--dry-run`:

```bash
export LLM_MODEL=anthropic/claude-haiku-5.5   # the model our results above used
export OPENROUTER_API_KEY=...                 # or LLM_API_KEY, with LLM_BASE_URL for another provider
export LLM_COST_CAP_USD=1                     # needs a provider that reports cost; or LLM_TOKEN_BUDGET
```

The report is one web page, plus `report.json`. It shows each question's likely cause, what the agent said and the pages behind it. The same question asked twice is diagnosed once and shown once. The command also prints what the run cost.

When the agent had the answer, the report checks whether its model was ever given that text. It looks for the text, word for word, in the input of the step that wrote the answer, with no extra model call:
- **The model never saw it:** look at the code that passes search results on.
- **The model saw it and didn't use it:** look at the prompt or the model.

**Before you rely on it:**
- **Where your data goes:** it runs on your computer. The questions and text from your docs go to the model provider you choose. The report holds your users' questions and your agent's answers, so share it with care.
- **How often it's right:** this command's own setup isn't measured yet, so treat each cause as likely, not certain. On our held-out test the detector was right for 81 of 140 failures (58%; 95% CI 50% to 66%): 73 of 90 when it blamed search (81%; 72% to 88%) and 8 of 32 when it blamed the agent (25%; 13% to 42%).
- **What's different here:** that test searched by keyword and vectors, 100 documents deep. This command searches by keyword only, 40 deep, and splits long pages into parts. On tuning, an early version scored 14 of 67 with keyword search (21%; 13% to 32%) and 23 of 67 with both (34%; 24% to 46%), so expect it to miss more.
- **With `--docs`, it works by page.** If the agent got the right page but the wrong passage, that counts as the agent having the page.
- **Nothing is guessed.** If a document the agent retrieved isn't in the folder, that question is listed as not diagnosed, with the reason.

## Run the steps yourself

For your own index or a different setup, the report's steps are also separate commands. They need [uv](https://docs.astral.sh/uv/):

```bash
uv sync                 # add --all-extras for local vector search (fastembed)
uv run pytest -q        # no network, no paid calls
```

`kfaas_gaps.import_traces` turns a Langfuse or LangSmith export into the trace format the gap detector reads: the question, and one retrieval span listing the documents the agent saw.

```bash
PYTHONPATH=src uv run python -m kfaas_gaps.import_traces langfuse traces.json traces.jsonl
PYTHONPATH=src uv run python -m kfaas_gaps.import_traces langsmith runs.jsonl traces.jsonl
```

- **Langfuse:** traces with their observations as full objects. A retrieval step is an observation of type `retriever`, or one whose name contains `retriev` (`--retrieval-name` changes it).
- **LangSmith:** runs grouped by `trace_id`. The root run holds the question; runs of type `retriever` hold the documents.
- **Documents:** LangChain style (`page_content`, `metadata`) or flat. Their ID, path, title and date come from the usual keys, and `--doc-id-key`, `--question-key` and the others name your own.
- **Paths:** the detector reads each document from the index by ID and path, so a document needs a path; `--id-is-path` uses the ID when the index stores documents under their IDs.
- **Nothing is guessed:** a trace without a question or a usable document is skipped, and a summary counts every skip. If nothing can be imported, an existing output is left as it was.

The detector also needs the search index the agent used, to search deeper and read documents by ID; `kfaas_gaps.keyword_index` is the one this repo builds.

Then build the keyword index from your corpus (JSONL, one document per line with `doc_id`, `source`, `path`, `date`, `title` and `text`) and diagnose the failed questions:

```bash
PYTHONPATH=src uv run python -c "import sys; from kfaas_gaps.keyword_index import build; print(build(sys.argv[1], sys.argv[2]))" corpus.jsonl index.sqlite
PYTHONPATH=src:. uv run python -m bench.system.detect traces.jsonl failed_ids.json index.sqlite out/
```

`failed_ids.json` is a JSON list of the question IDs the agent got wrong. The detector writes one verdict per question to `out/labels.jsonl`, and the evidence behind each to `out/details.jsonl`, with document IDs only, plus `out/summary.json`.

## Repository layout

- `kfaas-gap`: the command, run from a clone. The MCP server is in `src/kfaas_gaps/mcp_server.py` and `assistant.py`. The report is in `src/kfaas_gaps/report.py`, and its sample's made-up docs in `src/kfaas_gaps/sample/`.
- `src/kfaas_gaps/`: the system side, the detector and its search. Reads the corpus, the agent's traces and the index; never the answer key.
- `bench/system/`: benchmark runs on the system side: the baseline agent, detection, serving drafted facts.
- `bench/scorer/`: the scorer side, the only code that reads the benchmark's questions, gold answers and gold documents.
- `bench/results/`: every result, with its record.
- `tools/`: data preparation.
- `tests/test_boundary.py` fails if system code mentions answer-key files or fields.
- Paid benchmark runs are on-demand GitHub Actions workflows, with token budgets and dollar caps.

## How it's built

Every change is a small pull request with tests, reviewed independently by [Qodo](https://www.qodo.ai) against [`skills/ship-quality-code`](skills/ship-quality-code/SKILL.md). The working rules for people and coding agents are in [AGENTS.md](AGENTS.md).

## Benchmark data

EnterpriseRAG-Bench (MIT) by Onyx: https://github.com/onyx-dot-app/EnterpriseRAG-Bench. Benchmark data is not committed here and is never used to train models.

## License

[Apache 2.0](LICENSE).
