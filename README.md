# kfaas-gap

Find why an AI agent fails, from its own traces and the search index a company already has.
Work in progress: the first milestone proves the method on EnterpriseRAG-Bench.

## Layout

- `src/kfaas_gaps/`: the system side. Reads the corpus, the agent's traces and the index; never the answer key.
- `bench/system/`: benchmark runs on the system side.
- `bench/scorer/`: the scorer side. The only code that reads the benchmark's questions, gold answers and gold documents.
- `tools/`: one-off data preparation.
- `tests/test_boundary.py` fails if system code mentions answer-key files or fields.
- [AGENTS.md](AGENTS.md): working rules for people and coding agents.

## Results

- [Test plan and pass marks](bench/plan.md), fixed before the runs.
- [Phase 0](bench/results/phase0.md): corpus, split, keyword index, duplicate finder; T6 failed (0 of 20), with the reason.

## Benchmark data

EnterpriseRAG-Bench (MIT) by Onyx: https://github.com/onyx-dot-app/EnterpriseRAG-Bench.
Benchmark data is not committed here and is never used to train models.
