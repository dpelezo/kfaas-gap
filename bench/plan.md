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

#### Facts on held-out: the condition, fixed before the runs

Do drafted facts add right answers beyond better search on questions nothing was tuned on? On tuning, facts on top of hybrid document search passed exactly at their bar (272 against 257 of 441, p = 0.116 by question; `bench/results/hybrid-facts-answers-tuning.md`), with facts and settings built on those same questions. This is that comparison on held-out, run once. It is not T8, whose mark is unchanged.

**Frozen, exactly as on tuning:**

- **Failures:** the answers judged wrong in the held-out baseline (agent run 49440961511, evaluate run 49462965836). Neither is rerun.
- **Detector:** `deepseek/deepseek-v4.1-flash` with quotes on, keyword and vector deeper search (vectors run 49050926700, pool 50, deep_k 100, no reranker), as in the settings of detect run 50571786211. The earlier held-out detector run (49466820793) isn't reused: it had another checker model and no quotes.
- **Facts:** drafted by dpelezo/kfaas at b559a294f849116d5fe5c618841056da4d863b81, the compiler of fix-units run 50716851361.
- **H:** 10 documents from hybrid search, no facts. **H+F:** the same, plus the top 5 facts by keyword, default prompt.
- **Runs:** 3 of each on all 350 held-out questions, alternating H, H+F, on one commit of main. Agent and judge (Claude Haiku 5.5) as on tuning, unpinned.

**Pass, both needed:**

1. All six runs complete.
2. H+F's 3-run total is above H's, and a sign-flip test on each question's difference over the 3 runs gives p < 0.05 (two-sided, 200,000 draws, seed 1).

Runs of one question aren't independent, so the test is by question. From tuning's spread, that takes about 27 more right answers out of 1,026 (342 scored questions, 3 runs).

**What it can miss:** if facts help as much as on tuning, this passes about 72% of the time. If the true effect is half that, about 23%. So a miss would mean "not shown", not "facts don't help".

**Reported beside it, no bar:**

- each run with its 95% interval, the total difference with a 95% bootstrap interval over questions, and questions right in at least 2 of 3 runs;
- the same split by questions the baseline failed and questions it got right, since facts could harm the second group;
- Info Not Found and Conflicting questions on their own, with every question facts lose in a majority of runs listed by opaque ID;
- a review by the owner of 30 served facts, drawn with seed 68 and judged before the scores are shown to them, as on the Zulip drafts.

**How it will be read:**

- **Pass:** facts add right answers beyond better search, on held-out questions, when they are drafted from an agent's own failures. The facts are unreviewed drafts, and every statement of the result says so.
- **Miss:** the claim isn't made. Recorded as a miss, not rerun, and the bar isn't moved.

**What it can't show:** that facts help on questions the agent hasn't failed yet, that approved facts do better than drafts, or that customer data behaves like this benchmark.

**Cost, from tuning's runs scaled to 350 questions and 145 failures:**

| Step | Expected | Cap |
| --- | --- | --- |
| Detector, once | $1.23 | $1.75 |
| Drafting, once | $0.32 | $0.45 |
| Agent, 6 runs | $1.36 | $3.90 (6 x $0.65) |
| Judge, 6 runs | $1.91 | $2.70 (6 x $0.45) |
| **Total** | **$4.82** | **$8.80** |

A step that stops at a cap or an outage is incomplete, not a miss. Its result is recorded, and the owner decides whether to finish it.

**Needed first, with no paid call:**

1. The owner's decision on dpelezo/kfaas's rule that unreviewed facts never reach a held-out run. This condition needs a one-time exception, in its own pull request there. Without it, this doesn't run.
2. The workflows refuse facts and hybrid search on held-out today. A pull request lets through exactly this condition and nothing else.
3. A dry run of the whole path with a stand-in model.

## Runs and their status

| Test | Needs | Status |
| --- | --- | --- |
| T0 | baseline answers on ~50 tuning questions, owner's hand labels, four candidate judges | Done: all four over the floor and tied; judge is Claude Haiku 5.5 (46/50, 92%; 95% CI 81% to 97%), the cheapest of the tied. See `bench/results/t0.md` |
| T6 | corpus, duplicate finder | Done: FAIL 0/20 |
| T7 | every step's timing | Collecting (corpus, keyword index, duplicates, vectors so far) |
| T1, T2 | baseline agent run, evaluator, detector | Done on held-out. T1: FAIL, 81/140 (58%; 95% CI 50% to 66%); on tuning 52/67 (78%; 95% CI 66% to 86%). T2: held, 113/140 failures were retrieval (81%; 95% CI 73% to 86%); on tuning 60/67 (90%; 95% CI 80% to 95%). See `bench/results/t1-held-out.md` |
| T3 | vectors (CI), detector | Not run |
| T4 | baseline agent run, verifier | Not run |
| T5 | baseline agent run, detector | Not run |
| T8 | T1 to T5, the fixes, your fact reviews | Not run |
| Facts on held-out | the owner's exception for unreviewed facts, workflow changes, a dry run | Not run |
