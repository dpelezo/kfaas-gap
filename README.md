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
- [T0](bench/results/t0.md): the judge (Claude Haiku 5.5, 46/50 agreement with the owner; 92%, 95% CI 81% to 97%).
- [T2 on tuning](bench/results/t2-tuning.md): 60 of 67 failures were retrieval (90%; 95% CI 80% to 95%).
- [T1 and T2 on held-out](bench/results/t1-held-out.md): T1 FAIL, the detector named the true cause for 81 of 140 (58%; 95% CI 50% to 66%) against a mark of 70% with a lower bound of 60%; T2 held, 113 of 140 failures were retrieval (81%; 95% CI 73% to 86%).
- [Gold-document loss and title/path search on tuning](bench/results/fields-tuning.md): of 232 gold documents, 106 never reach the agent's top 10, and only 2 are found cut before a fact. Adding 5 title-and-path results to the agent's 10 puts every gold document in front of it for 84 of 141 questions (60%; 95% CI 51% to 67%), up from 74 (52%; 44% to 61%); the baseline's own next 5 hits reach 77 (55%; 46% to 63%). Retrieval only, free.
- [T1 on tuning](bench/results/t1-tuning.md): the detector named the true cause for 52 of 67 (78%; 95% CI 66% to 86%) with Claude Haiku 5.5 as its checker, though many of its right verdicts rest on evidence that doesn't hold the answer; rerankers measured.
- [5 extra title-and-path files on tuning](bench/results/extra-fields-tuning.md): 84/147 correct (57%; 95% CI 49% to 65%) against the baseline's 80/147 (54%; 46% to 62%); 10 gained, 6 lost, McNemar p = 0.454, so within run-to-run variation. 17 questions were shown more gold and none fewer, but model failures rose from 7 to 14, none of them with a reply cut at the token limit.
- [HyDE on tuning](bench/results/hyde-tuning.md): PASS at its bar, every gold document in the pool for 112 of 141 (79%; 95% CI 72% to 85%) against 107 (76%; 68% to 82%); a deeper keyword + vector pool without HyDE reaches 111. Retrieval only.
- [Reflection step on tuning](bench/results/reflect-tuning.md): MISS, 87/147 correct (59%; 95% CI 51% to 67%) against a bar of 88 set before the run (#60). Against the baseline, 8 gained and 1 lost (McNemar p = 0.039, not the preregistered measure). It wrote a query for only 61 of 150 questions and showed more gold for 4.
- [T1 with quote-and-verify on tuning](bench/results/t1-quotes-tuning.md): MISS, 48/67 causes right (72%; 95% CI 60% to 81%) against 52 without quotes, and 42 answered verdicts citing no gold document against 34 (#65). Verified quotes show the words exist, not that they answer.
- [Fix condition 1 on tuning](bench/results/fix-units-tuning.md): PASS, 90/147 correct (61%; 95% CI 53% to 69%) against the baseline's 80/147 with units drafted from the detector's cited documents served beside the agent's documents; 12 gained, 2 lost, McNemar p = 0.0129 (dpelezo/kfaas#10). The units were unreviewed drafts, on tuning, one run each side. Every gain had units from its own failure; both losses were questions with no gap that got off-target units (classified by the author, not independently reviewed). $1.21 in all, against an estimate of $0.40. One of the two losses later proved to be run-to-run variation (see condition 2). Repeat runs of this condition scored 86 and 83, below its bar of 88 (see the repeat runs).
- [Fix condition 2 on tuning](bench/results/fix-units-floor-tuning.md): MISS, 89/147 correct (61%; 95% CI 52% to 68%) against a bar of 90, with units served only at bm25 -28 or better (dpelezo/kfaas#10). Against the baseline, 10 gained and 1 lost (p = 0.0117); against condition 1, 4 gained and 5 lost. 4 of 22 questions with an identical prompt changed result, so one run per condition can't resolve a few questions. $0.35.
- [Repeat runs of conditions 1 and 2](bench/results/fix-units-repeats-tuning.md): variation measurement, verdicts unchanged. 3 runs each. Condition 1 scored 90 (95% CI 53% to 69%), 86 (50% to 66%) and 83 (48% to 64%) of 147; condition 2 scored 89 (52% to 68%), 90 (53% to 69%) and 88 (52% to 67%); the baseline's single run is 80 (46% to 62%). 20 of 147 questions differ across the 6 runs, 6 of them with an identical prompt (sampling or provider changes; not separated). One run per condition can't resolve a few questions. $1.13.
- [Provider pinning on tuning](bench/results/provider-pinning-tuning.md): MISS, not adopted. Two baseline runs pinned to one provider (Relace, no fallbacks) gave identical answers on 56 of 150 questions, against a bar of 145. On the 107 questions both unpinned runs answered (both stopped at a $0.15 cap), the pinned pair was identical on 38 and the unpinned pair on 35, a difference that isn't significant. No judge was run, so score repeatability wasn't measured. Pinned answers cost about $0.0005 each, against $0.0012 to $0.0014 unpinned, so pinning stays available as an input. $0.45.
- [Drafting that keeps exact values](bench/results/drafting-exact-values-tuning.md): PASS. With dpelezo/kfaas#23's prompt, drafting kept 3,557 of 5,022 exact-looking values (70.8%), against 2,670 (53.2%) before, on the same 65 documents. 3,065 units against 2,285; units with words not in their evidence 73.4% against 78.3%. Answers not yet tested. $0.148.
- [Answers with exact-value units](bench/results/exact-values-answers-tuning.md): MISS. 88 (95% CI 52% to 67%), 89 (52% to 68%) and 87 (51% to 67%) of 147 in 3 runs, a total of 264 of 441 against a bar of 268; condition 1 got 259. The difference is within run-to-run spread. $0.62.

## Your own traces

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

## Benchmark data

EnterpriseRAG-Bench (MIT) by Onyx: https://github.com/onyx-dot-app/EnterpriseRAG-Bench.
Benchmark data is not committed here and is never used to train models.
