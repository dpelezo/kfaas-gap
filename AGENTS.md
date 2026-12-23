# Working rules for AI coding agents in this repo

These rules apply to any AI assistant and to humans. Add a rule whenever a mistake shows one was missing.

## What this repo is

kfaas-gap finds why an AI agent fails, from the agent's traces and the search index a company already has. It is the free, open-source core of KFaaS. Its first milestone proves the method on EnterpriseRAG-Bench (MIT, by Onyx); the test plan sets the tests and pass marks.

## The two sides (never mix them)

- **System side** (`src/`, `bench/system/`): the agent, the gap detector, the verifier, the factory. It reads the corpus, traces and the index. It never reads the benchmark's questions file, gold answers, answer facts, gold documents, question types or the split mapping.
- **Scorer side** (`bench/scorer/`): the only code that reads the answer key. System code never imports it.
- `tests/test_boundary.py` enforces this in CI. Never weaken it to make a change pass.
- The system side sees questions only through `public_questions.jsonl`: opaque IDs, shuffled, question text and split only.
- Never choose, sample or filter corpus documents using the answer key. A smaller corpus for fast work is a seeded random sample; results use the full corpus.
- The split is made once. Opaque IDs are an HMAC of each question ID under `SPLIT_KEY` (a repo secret, never committed or printed), so CI can rebuild the public file byte for byte; `make_split.py` refuses a key that doesn't reproduce an existing split. Tune on `tuning` only; run `held_out` once per condition.
- Benchmark data is never committed and never used to train models.

## Scope of the benchmark tools

The data tools in `tools/` and `bench/` are run by one trusted operator, on their own machine, one run at a time per output. They must fail loudly on interruption, partial or mismatched files, the wrong corpus and malformed data, and scorers must refuse anything they can't verify. Out of scope, by the owner's decision on PR #1: adversarial file-system races (files swapped mid-run, planted symlinks), concurrent runs on the same output, and file names containing newlines.

## Working rules

- Read the files you will touch and their tests; run the baseline first.
- One change per branch, cut from the current main (`git fetch origin && git switch -c <branch> origin/main`). Conventional Commits. Compare `git status --short` with your intent and add files by name.
- No new dependency, and no upgrade, without asking. `uv.lock` is committed. Pin GitHub Actions by commit SHA with the version in a comment, copied from an existing workflow or resolved from the tag, never from memory.
- Never print, log or commit secrets. Test keys are obviously fake.
- Unit tests never call the network or a paid model.
- Paid runs (model calls, and embeddings through an API) need the owner's go-ahead, run only on demand (`workflow_dispatch`) with a token budget, and have their pass condition written down before the run. A miss is recorded as a miss: never re-run until it passes, never move the bar afterwards.
- Report every score with its 95% interval and the count it comes from.
- Every pull request gets an independent review (Qodo). Fix or answer each finding before calling it ready. Merges happen when the owner says so.

## Before saying "done"

- `uv run ruff check .`, `uv run ruff format --check .`, `uv run pyright` and `uv run pytest -q` pass.
- New behaviour has tests, including failure paths.
- Every number in a PR body, README or results file is copied from the output that shows it.

## Project facts

- Python 3.11+, managed with uv. No runtime dependency: the command and the MCP server's logic use the standard library only. Optional extras: `vectors` is fastembed and numpy (local embeddings on CPU; numpy is in the dev group too, for `bench/`), and `mcp` is the MCP library, which only `src/kfaas_gaps/mcp_server.py` may import. Install both with `uv sync --all-extras`.
- The MCP server's standard output is its connection: nothing it calls may print. No tool takes a file path or an address, because an assistant can be steered by text in a trace.
- A tag `vX.Y.Z` releases (`.github/workflows/release.yml`): TestPyPI, a check of the installed package, then PyPI once the owner approves. `tools/package_smoke.py` is that check, and CI runs it too. PYPI.md is the PyPI page: its links are absolute.
- `src/kfaas_gaps/native/minhash.c` is compiled with `gcc -O3 -march=native -o minhash src/kfaas_gaps/native/minhash.c`.
- Dense vectors are built in CI by `.github/workflows/vectors.yml` (on demand, free: a local model, no API), because the model downloads from HuggingFace. Vectors stay in CI as artifacts (90 days); anything that needs them (vector retrieval, T3) runs in CI too. Local work uses the keyword index.
- Scorer scripts run from the repo root as modules, for example `uv run python -m bench.scorer.score_t6 ANSWER_KEY_DIR PAIRS_FILE`.
- Data tools write to a temporary name and rename when complete; a missing summary or manifest means an unfinished run, which scorers refuse. Scorers also refuse a run over less than the full corpus, or files from different runs.
