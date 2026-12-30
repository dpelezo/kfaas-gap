# Test plan: pass marks, fixed before the runs

This file fixes, in git, the pass mark and the prediction for every test of the EnterpriseRAG-Bench proof **before any paid run produces a result**. The plan itself is the doc "Proving the scale findings on EnterpriseRAG-Bench: test plan"; the marks below are copied from it. A mark changes only in its own pull request, before the run it governs, and never after seeing that run (AGENTS.md: "A miss is recorded as a miss").

Every score is reported with its 95% Wilson interval and the count it comes from. Held-out is run once per condition; tuning is for building and tuning.

## Working definitions

These turn the plan's words into rules code can apply. They are scorer-side: the system side never sees question types, gold documents or correctness.

- **Answer key:** the benchmark's `questions.jsonl` at commit `d36685e27371`, read by `bench/scorer/` only.
- **Correct:** the benchmark's own evaluator (`answer_evaluation`, run with `--no-correction`), using the judge chosen in T0, judges the answer correct. For Info Not Found questions, correct means the agent said the answer isn't in the records.
- **Failed question:** an answer the evaluator judges not correct.
- **Retrieved documents:** the documents in the agent's trace for that question (its top 10).
- **Cause of a failure** (ground truth for T1, T2 and T3), in this order:
  1. *missing knowledge:* an Info Not Found question that failed (the agent answered anyway);
  2. *retrieval:* at least one gold document is not among the retrieved documents;
  3. *model:* every gold document was retrieved and the answer still failed.
- **Excluded from cause scoring:** the 10 High Level questions (no gold documents), and any question on the disputed list (gold errors found in the data, such as `qst_0413`, which lists one gold document twice; the list is in `bench/results/`).
- **Gold documents with shared IDs:** four document IDs belong to two files each; a gold ID counts as retrieved if any file with that ID was retrieved.

## The tests

### T0. Choose the judge by measurement

*Claim: a judge's verdicts are only ground truth if they agree with careful human ones. Every other test inherits the judge's errors, so the judge is chosen first, by an eval.*

- **Reference:** the owner's hand labels: about 50 baseline-agent answers to tuning questions, each marked correct or incorrect against the official answer, written before any candidate's verdicts are seen. No candidate model produces the reference.
- **Candidates:** Claude Haiku 5.5, GPT-5 mini, GPT-5.4 (the evaluator's default) and Claude Sonnet 5.5, each run as the benchmark evaluator's judge on the same answers. DeepSeek, the answer model, is excluded: it would grade its own answers.
- **Measure:** agreement with the hand labels on correct/incorrect, with its 95% interval.
- **Floor:** at least 90% agreement, with the lower bound at 80% or more. A candidate under the floor can't win.
- **Winner:** the candidate with the highest agreement among those over the floor. Candidates whose intervals overlap the best one's count as tied, and among tied candidates the cheapest per full run wins.
- **If none clears the floor:** the results are recorded as they are, and the owner decides whether to label more answers or accept the best candidate with its measured agreement stated on every result.
- The winner judges every scored run in this plan; comparisons never mix judges.

### T1. Cause split: is it retrieval, missing knowledge or the model?

*Claim: the gap detector can tell the causes apart (AskALCF: 77% on held-out).*

- Detector (system side): reads the trace, searches the index deeper ("was it in the corpus?"), and labels the cause.
- **Pass:** at least 70% agreement with the ground-truth cause on held-out failures, with the 95% interval's lower bound at 60% or more. A per-cause confusion table is reported.

#### T1 on held-out: the condition, fixed before the run

Chosen on tuning (`bench/results/t1-tuning.md`) and frozen here; held-out runs once with exactly this.

- **Code:** the merge commit of the pull request that adds this section, on main; the evaluate and detect workflows refuse a held_out run whose agent or evaluate run is on another commit, or that isn't run from main.
- **Agent:** the baseline agent on all 350 held-out questions, with the repository variables `LLM_MODEL` `deepseek/deepseek-v4.1-flash` and `LLM_EXTRA_BODY` `{"reasoning":{"enabled":false},"provider":{"sort":"price"}}`, as for tuning run 49186609528; neither may change before the held-out runs. (The agent records the model it requested; the provider's reported model isn't kept.)
- **Judge:** Claude Haiku 5.5 (T0), through `evaluate.yml`.
- **Detector:** checker `anthropic/claude-haiku-5.5` (`detect.yml` input `model`); keyword and vector deeper search with vectors run 49050926700, pool 50, deep_k 100, no reranker; completeness check (complete_k 30); rewrites through keyword search (2 queries, 10 each); 1,500 words of a retrieved document and 800 of a deeper one, 10 a batch, up to 5 carried. As recorded in the settings of tuning run 49432028295.
- **Budgets (caps, not estimates; the workflows refuse others on held_out):** agent 12,000,000 tokens; judge 8,000,000; detector 22,000,000. The detector cap comes from tuning run 49432028295 (6,948,392 tokens for 68 failures, about 102,000 each) times about 160 held-out failures (tuning's failure rate, 67 of 147, on 350 questions) plus a third for headroom; at Haiku's measured rate (about $0.10 per million tokens) it caps the detector's spend at about $2.25.
- **The evaluation is bound to its answers:** `evaluate.yml` records the agent run and the hash of the answers it judged; `detect.yml` refuses a held_out evaluation that judged other answers.
- **Pass:** unchanged (above).
- **Reported beside T1, not pass/fail, fixed now:** (1) the evidence check, `bench/scorer/evidence.py` as merged in #44, run by `t1-rows.yml` with `evidence: true` on the held-out detect run (scorer side, no model calls): a fact counts as found in a file when 60% of its distinctive words (at least 3) fall within some 60-word stretch of it; for answered verdicts, how many cite a gold document, and facts found in the evidence against facts found in the gold documents, for evidence citing gold and citing none, with near-duplicates (80% of an evidence file's distinct words in a gold file); (2) the detector's logged problems, by kind; (3) per-cause and per-question-type agreement, each as successes out of total with its 95% Wilson interval, as the pass mark is.
- **If a run fails partway** (a budget stop, a provider outage), the partial result is recorded as it is and the owner decides whether the condition is re-run; nothing is re-run to change a score.

#### T1 through the MCP server: a new condition, fixed before any run

*Question: does the method `kfaas-gap mcp` ships (an assistant names the evidence, code decides the cause) name the true cause more often than the T1 detector?* This is a new condition, not a re-run of T1: T1's held-out result stands as recorded. The method was designed after T1's held-out result was published (#49, 2026-12-14; the MCP server is #99, 2026-12-23), from that file's summary of failure modes; no per-question held-out data was used. The result measures Claude Haiku 5.5 in a minimal harness, not the accuracy users get with their own assistant.

- **Method, as tagged in v0.1.0:** the `Session` in `src/kfaas_gaps/assistant.py` behind the MCP server's tools, with its own keyword search (SQLite FTS5, top `DEEP_K` plus `REWRITE_K` a rewrite) and no vectors or reranker. `assistant.py`, `mcp_server.py` and everything they import from `src/kfaas_gaps/` stay byte-identical to v0.1.0, checked in CI. The harness builds the plan with `report.prepare`, the function `find_wrong_answers` uses, once per run, in one Session shared across conversations; it never edits the session.
- **Inputs, frozen:** the answers and verdicts T1 diagnosed. Tuning: agent run 49186609528, evaluate run 49189602789 (68 diagnosed, 67 scored). Held-out: agent run 49440961511, evaluate run 49462965836 (145 diagnosed, 140 scored). The failures list comes from `detect.yml`'s scorer-side failures job (`failed_ids.json`); the system side reads only that file, the traces and the corpus. The corpus becomes pages in memory, one per document, named by its corpus path and cut into parts by `docs_folder.split`, as `docs_folder.load` does for a folder's files; paths are unique, so the four shared IDs stay apart, and a trace's documents match by the same path. The dry run must leave no failure in `left_out`.
- **Assistant:** `anthropic/claude-haiku-5.5`, one fresh conversation per failure, offered only `diagnose_wrong_answer` and `make_gap_report`. The server's instructions and tool descriptions come from `make_server`, never copied by hand. Fixed in the harness PR, before tuning, and recorded in each run's settings: the opening message, temperature, tokens per reply, reasoning off or on, the provider route and pinning, parallel tool calls, the tool-call limit, and prompt caching. Prompt caching is automatic (OpenRouter's top-level `cache_control`), as coding assistants cache prompts: it changes the price, not what the model is sent. The harness never nudges the assistant.
- **Labels:** the session's own rule turns the passages the assistant names into `missing_knowledge`, `retrieval` or `model`, the labels `bench/scorer/causes.py --detector` reads. The assistant never writes a label.
- **A wrong label, never a reason to re-run:** reaching the tool-call limit, ending without a `make_gap_report`, or a final call the session refuses. Tool errors count toward the limit.
- **Unfinished:** only a provider error after one retry, or a budget stop. More than 5% of the failures diagnosed (68, 145) unfinished makes the run INCOMPLETE. An INCOMPLETE run is recorded as it is; the owner may only resume the unfinished failures, with identical code and settings, as `detect.yml` resumes (#71), and a resume gets only what's left of the run's caps, so the whole condition stays within them. A complete run is never resumed. Nothing is re-run to change a score.
- **Order:** tuning once, then held-out once, both on the same commit on main and the same settings. Held-out runs only if tuning reaches 47 of 67 (70%); the held-out workflow refuses unless a recorded tuning run on that commit and those settings did. Below 47, the tuning result is recorded as a miss and held-out is not spent. A harness bug found on tuning is recorded; fixing it starts a new condition.
- **Pass:** unchanged from T1: at least 70% agreement with the true cause on the 140 scored held-out failures, the 95% Wilson lower bound at 60% or more (the smallest pass is 98 of 140).
- **Better than T1:** an exact McNemar test on the 140 shared held-out failures, gained against lost. "Improvement" only if p < 0.05; otherwise "no measured difference", whatever the raw counts.
- **Budgets:** ceilings of 12,000,000 tokens and $1.50 on tuning, 25,000,000 tokens and $3.00 on held-out; the token cap stops the run. Before any paid run, a free dry run with scripted replies takes the longest legal path on every tuning failure (every cut passage read, one extra search) and records calls and prompt tokens per failure from the real reply sizes. The tool-call limit and the caps are set from that measurement plus a third, in a plan PR before tuning; a cap above these ceilings needs the owner's approval first. The T1 detector used 108,000 tokens a failure on held-out (15,642,746 for 145); a multi-turn conversation can use several times that.
- **Limits, fixed from the dry run before any paid run (owner approved the caps above the ceilings, 2026-12-27):** dry runs [52065689790](https://github.com/dpelezo/kfaas-gap/actions/runs/52065689790) and [52068289505](https://github.com/dpelezo/kfaas-gap/actions/runs/52068289505) (caching estimate) finished all 68 tuning failures on the longest legal path, none left out: 11.4 tool calls a failure on average, 14 at most; 39,840,057 prompt tokens in all (estimated at 4 characters a token), 585,883 a failure on average, 934,353 at most; with automatic caching, 151,656 input-equivalent tokens a failure on average (215,202 at most); 5,129 MB of memory. Each limit is the measurement plus a third:
  - tool calls a conversation: 19 (14 x 4/3, rounded up);
  - tuning: 54,000,000 tokens (39,840,057 x 4/3 = 53,120,076) and $1.40 (68 x 151,656 input-equivalent tokens at $0.10 a million plus 16,808 completion tokens at $0.50 a million is $1.04; x 4/3 is $1.39);
  - held-out: 114,000,000 tokens (145 x 585,883 x 4/3 = 113,270,752) and $3.00 (145 failures at tuning's means: $2.22; x 4/3 is $2.96).
  - The token caps count every prompt token, cached or not, so they sit above the ceilings while the dollar caps sit within them. Whichever cap is reached first stops the run. Prices are OpenRouter's for Claude Haiku 5.5 on 2026-12-27, the same on all five providers: $0.10 a million input tokens, $0.50 output, $0.01 cache reads; cache writes at 1.25x input, per OpenRouter's caching docs.
- **The dry run also shows** the index build time and memory over the full corpus (511,962 documents) on one runner.
- **Reported beside it, not pass/fail:** per-cause and per-question-type agreement with 95% Wilson intervals, the confusion table, tool calls and tokens per failure, and the question-by-question comparison with the T1 detector (gained, lost, both right, both wrong).

#### T1 through the MCP server, search before "the agent had it": a second condition, fixed before any run

*Question: does requiring the extra search before the session may say "the agent had it", with the assistant asked to cover every part of the question, name the true cause more often?* The first condition missed at the tuning gate, 20/67 ([results](results/t1-mcp-tuning.md)). Its largest miss: 24 retrieval failures called model, in each of which the assistant named only passages from pages the agent retrieved, usually after about 3 tool calls and before any extra search. True cause retrieval means at least one gold document wasn't retrieved. The T1 detector, which always searched deeper and checked completeness, called 19 of those 24 right. This condition was designed after that tuning result, so tuning isn't fresh for it; held-out is.

- **The change, in the session (`src/kfaas_gaps/assistant.py`), one PR:**
  - Naming only passages from what the agent retrieved (a finding the rule calls "the agent had it") is refused until that failure's extra search has run (`looked_again`, as naming nothing already requires).
  - The diagnose reply asks the assistant to name the passages that together answer every part of the question, including any found by the extra search.
  - The rule that turns named passages into a cause is unchanged.
- **Recorded, not scored:**
  - The harness writes into `details.jsonl` the corpus document IDs of every page the assistant was shown for a failure (the agent's retrieved pages and the extra search's), and of each named passage. These are system-side IDs of pages it saw, not the answer key.
  - `bench/scorer/t1_mcp_rows.py` counts, per true cause and outcome, how many failures had a gold document shown and how many had one named. It prints counts only, never gold IDs.
  - A miss with a gold document shown but none named is the assistant's judgment; one with none shown is search.
- **Everything else as in the first condition:**
  - frozen inputs, the Haiku 5.5 assistant, settings, labels and the unfinished and resume rules;
  - the pass mark on held-out (at least 70%, lower bound at least 60%), and the tuning gate of 47 of 67;
  - the "better than T1" McNemar rule;
  - one chain of paid runs per split **and condition**. The change PR adds a `condition` input to `detect-mcp.yml`, one of `mcp-v0.1.0` (the first) and `mcp-search-first` (this one). The run title carries it, and `tools/mcp_lineage.py` keeps a chain per split and condition. The first condition's completed tuning run doesn't block this one's first paid run, and neither condition can resume the other's.
  - The session code is frozen at the merge commit of the change PR, not v0.1.0, and `frozen_files.py --against` checks it.
- **Also reported, against the first condition on tuning:** gained and lost question by question, and the retrieval → model count (24 in the first).
- **Budgets:** the extra search is now required more often, so tool calls rise. A free dry run measures the longest legal path again, and a plan PR sets the limit and caps from it plus a third before any paid run. The first condition's caps, 54,000,000 tokens and $1.40 on tuning and 114,000,000 and $3.00 on held-out, are the ceilings; above them needs the owner's approval.
- **Order:** the change PR, then the dry run, the limits PR, paid tuning once, and held-out once if tuning reaches 47 of 67.
- **Frozen and limited, from the dry run, before any paid run:**
  - The session code is frozen at 2dc9858, the merge of the change PR (#113).
  - Dry run [52473169558](https://github.com/dpelezo/kfaas-gap/actions/runs/52473169558) finished all 68 tuning failures on the longest legal path, none left out.
  - It averaged 11.4 tool calls a failure, 14 at most. Prompt tokens were 39,938,115 in all (estimated at 4 characters a token), 587,325 a failure on average and 936,514 at most. With automatic caching, 152,085 input-equivalent tokens a failure on average, 215,772 at most. Memory peaked at 5,181 MB.
  - Each limit is the measurement plus a third, the same as the first condition's, within its ceilings:
    - tool calls a conversation: 19 (14 x 4/3, rounded up);
    - tuning: 54,000,000 tokens (39,938,115 x 4/3 = 53,250,820) and $1.40 (68 failures at $0.10 a million input-equivalent tokens plus completion at $0.50 a million is $1.04; x 4/3 is $1.39);
    - held-out: 114,000,000 tokens (145 x 587,325.2 x 4/3 = 113,549,539, from the unrounded mean of 39,938,115 / 68) and $3.00 (145 failures at tuning's means: $2.22; x 4/3 is $2.96).

#### T1 through the MCP server, vector search in the extra search: a third condition, fixed before any run

*Question: with keyword and vector search together in the session's extra search, as the T1 detector's deeper search had, does the session name the true cause more often?* The second condition missed at the tuning gate, 26/67 ([results](results/t1-mcp-search-first-tuning.md)). In 29 of its 40 wrong retrieval failures, the assistant was never shown a gold document: neither the agent's pages nor the extra search held one, and the extra search is keyword only. The T1 detector, which pooled keyword and vector search, named 52 of 67. This condition was designed after both tuning results, so tuning isn't fresh for it; held-out is.

- **The change, in the product, one PR:**
  - `kfaas-gap mcp --vectors` (needs the `vectors` extra: `kfaas-gap[mcp,vectors]`) embeds the session's pages on the user's machine, with the model the benchmark's vectors use (`BAAI/bge-small-en-v1.5` through fastembed). The model is downloaded once; no page text leaves the machine. Without `--vectors`, the session is as in the second condition.
  - With vectors, the extra search pools both searches as the T1 detector's `kfaas_gaps.deep_search.HybridSearch` did: the question itself, keyword top 50 and vector top 50, interleaved without repeats and read to 100, no reranker; each `also_search` query, keyword top 10 and vector top 10, interleaved.
  - The session's keyword index holds one document per part (`path`, or `path#1` to `path#n` for a page in several parts), so the session embeds its parts and a vector hit is a part ID: the same IDs as keyword hits, and the passage shown is that part, from its start, as now. `HybridSearch`, keyed by corpus `(doc_id, path)`, isn't used as it is; its interleaving is.
  - What the reply shows is unchanged: the same room for passages (24,000 characters, 4,000 at most a passage), with weaker matches sent on `more=true`. The rule that turns named passages into a cause, and the second condition's "search before the agent had it", are unchanged.
- **In the benchmark:** 511,962 pages are too many to embed in each run, so the harness gives the session the vectors of run 49050926700, the 48 shards the T1 detector used (kept until 2027-03-13), checked against the sealed corpus SHA-256 and the model's SHA-256. Their chunks are keyed by corpus `(doc_id, path)`, not by part, so the harness resolves each vector hit to a part: the page by its path (session pages are named by corpus path), then the part holding the chunk's first word, or the first part when the chunk starts in the title. A page in one part resolves to `path`. Ranked by the best chunk per part, without repeats. This resolution is the one difference from the product path, which embeds its parts itself; the pooling and everything after it are the same code. The change PR tests the resolution for pages in one part and in several.
- **Recorded, as in the second condition:** the documents shown and named per failure, with gold shown and named as counts.
- **Written before the run:** the T1 detector's searches never showed a gold document for about 16 to 18 search failures ([t1-tuning.md](results/t1-tuning.md)), some of the 29 never-shown failures may be out of any search's reach too. Their committed records give counts, not which failures, so how many of the 29 are among them isn't known. The expected effect is on retrieval failures called missing knowledge with no gold shown (19 in the second condition). Reaching the gate of 47 needs 21 more than the second condition's 26, which this change alone is unlikely to give. The gate isn't lowered for that.
- **Everything else as in the second condition:** frozen inputs, the Haiku 5.5 assistant, settings, labels, the unfinished and resume rules, the pass mark on held-out (at least 70%, lower bound at least 60%), the tuning gate of 47 of 67, the "better than T1" McNemar rule, and one chain of paid runs per split and condition (`mcp-vector-search`). The session code is frozen at the change PR's merge commit.
- **Also reported, against the second condition on tuning:** gained and lost question by question, and gold never shown per true cause and label.
- **Budgets:** a free dry run measures the longest legal path and memory (the vectors add about 1.7 GB of shards), and a limits PR sets the limit and caps from it plus a third before any paid run. The second condition's caps, 54,000,000 tokens and $1.40 on tuning and 114,000,000 and $3.00 on held-out, are the ceilings; above them needs the owner's approval.
- **Order:** this plan PR, the change PR, the dry run, the limits PR, paid tuning once, and held-out once if tuning reaches 47 of 67.

### T2. Most "gaps" are really retrieval

*Claim: AskALCF found 76% of missing facts were already in the corpus.*

- A measurement, not pass/fail: the share of failed answerable questions whose cause is *retrieval*, with its interval, per question type.
- **Prediction, recorded now:** more than half.

### T3. The deeper search finds what top-k missed

*Claim: the customer's own index can answer "was it there?" without re-ingesting.*

- For held-out failures whose cause is *retrieval*: how often the detector's deeper search, read-only on the existing index, returns a gold document.
- **Pass:** at least 70%, with the lower bound at 60% or more, and zero writes to the index (a read-only database user, and the database log).
- Runs in CI, where the vectors are.

### T4. A small verifier catches unsupported answers cheaply

*Claim: sub-1B checkers (HHEM, MiniCheck) triage at a fraction of an LLM judge's cost.*

- The verifier, on CPU, scores each answer against the documents the agent retrieved. Ground truth: the evaluator's correctness, and the 20 Info Not Found questions.
- **Pass:** balanced accuracy of at least 70% against the evaluator's correctness on held-out, and it flags at least 15 of the 20 Info Not Found answers that the agent made up.
- **Also report:** time and cost per 1,000 checks on CPU, next to the LLM judge's cost for the same checks.

### T5. Conflicts and staleness, found around facts that matter

*Claim: retrieve-then-verify (as in CLAIRE) finds conflicts without comparing all pairs.*

- For each of the 20 Conflicting questions, starting only from what the agent retrieved: does the detector flag a conflict, and does it pick the newer document as current?
- **Pass:** a conflict flagged on at least 14 of 20, and the newer document picked in at least 12 of those flagged. With 20 cases the interval is wide, and the report says so.
- **Also count:** conflicts flagged on other questions, checked by hand on the tuning split.
- Since phase 0, T5 also carries the conflicting-pair question T6 failed on, with this mark unchanged.

### T6. The duplicate filter, on 500K documents: done, FAIL

*Claim: code-only near-duplicate detection shrinks the corpus before any model runs.*

- **Pass mark (as written):** it pairs at least 16 of the 20 Conflicting questions' near-duplicate pairs.
- **Result:** FAIL, 0/20 (95% CI 0% to 16%). See `bench/results/phase0.md`. Recorded as a miss; not re-run.

### T7. Cost and time at scale

*Claim: gap detection grows with conversations, not documents.*

- Recorded for every step: indexing, detector cost per failed conversation, verifier cost per 1,000 checks, duplicate-filter time.
- A one-line extrapolation to 1M documents, with its assumption stated.

### T8. Fix what the detector found, and prove it with the official score

*Claim: the gaps the detector finds are the ones worth fixing, and fixing them moves the benchmark's own score.*

- Four fixes, built and tuned on the tuning split only: a sufficient-context check before answering; current and superseded facts with dates; a claim check on the draft answer; reviewed facts only where gaps were found.
- How conflicts are resolved is tested on tuning, not assumed: recency alone against recency plus a source ranking.
- **The run:** baseline against baseline plus fixes, on held-out, scored by the official evaluator, per question type, with intervals and the list of questions that went from pass to fail.
- **Pass:** the overall score rises with a paired interval above zero; nothing in Info Not Found or Conflicting gets worse; every pass-to-fail question is explained. No point target is promised.

## Runs and their status

| Test | Needs | Status |
| --- | --- | --- |
| T0 | baseline answers on ~50 tuning questions, owner's hand labels, four candidate judges | Done: all four over the floor and tied; judge is Claude Haiku 5.5 (46/50, 92%; 95% CI 81% to 97%), the cheapest of the tied. See `bench/results/t0.md` |
| T6 | corpus, duplicate finder | Done: FAIL 0/20 |
| T7 | every step's timing | Collecting (corpus, keyword index, duplicates, vectors so far) |
| T1, T2 | baseline agent run, evaluator, detector | Done on held-out. T1: FAIL, 81/140 (58%; 95% CI 50% to 66%); on tuning 52/67 (78%; 95% CI 66% to 86%). T2: held, 113/140 failures were retrieval (81%; 95% CI 73% to 86%); on tuning 60/67 (90%; 95% CI 80% to 95%). See `bench/results/t1-held-out.md` |
| T1 through MCP | T1's agent and evaluate runs, the MCP session harness | MISS on tuning, 20/67 (30%; 95% CI 20% to 42%) against a gate of 47; held-out not run ([results](results/t1-mcp-tuning.md)) |
| T1 through MCP, search first | the same, with the session change | MISS on tuning, 26/67 (39%; 95% CI 28% to 51%) against a gate of 47; held-out not run ([results](results/t1-mcp-search-first-tuning.md)) |
| T1 through MCP, vector search | the same, with `--vectors` and vectors run 49050926700 | Change PR open; dry run not run |
| T3 | vectors (CI), detector | Not run |
| T4 | baseline agent run, verifier | Not run |
| T5 | baseline agent run, detector | Not run |
| T8 | T1 to T5, the fixes, your fact reviews | Not run |
