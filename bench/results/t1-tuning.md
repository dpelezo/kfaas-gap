# T1 on the tuning split: with Haiku 5.5 as the checker, 52 of 67

**Reading: with Claude Haiku 5.5 as the checker, the detector named the true cause of 52 of 67 failed questions, 78% (95% CI 66% to 86%), against 34 of 67, 51% (95% CI 39% to 62%), with DeepSeek V4.1 Flash on the same code. But 34 of its answered verdicts rest on evidence that cites no gold document, and that evidence states almost none of the gold answer's facts (see below).** This is the tuning split; the pass mark (at least 70%, lower bound at least 60%) applies to held-out, which isn't run yet.

Both runs diagnose the same failures: agent run [49186609528](https://github.com/dpelezo/kfaas-gap/actions/runs/49186609528), judged by evaluate run [49189602789](https://github.com/dpelezo/kfaas-gap/actions/runs/49189602789) (see [T2](t2-tuning.md)). The detector's model is DeepSeek V4.1 Flash. True causes come from `bench/scorer/causes.py`; the per-question breakdown from `bench/scorer/t1_rows.py`.

| Deeper search | Detect run | Agreement (95% CI) | Calls | Prompt tokens | Cost |
| --- | --- | --- | --- | --- | --- |
| Keyword top 40 | [49195600579](https://github.com/dpelezo/kfaas-gap/actions/runs/49195600579) | 14/67 (21%; 13% to 32%) | 317 | 3,677,837 | $0.081692 |
| Keyword top 50 + vector top 50, no reranker, 100 read | [49222543898](https://github.com/dpelezo/kfaas-gap/actions/runs/49222543898) | 23/67 (34%; 24% to 46%) | 503 | 5,683,756 | $0.130205 |
| The same, with the completeness check (#27) | [49347837928](https://github.com/dpelezo/kfaas-gap/actions/runs/49347837928) | 34/67 (51%; 39% to 62%) | 531 | 6,379,860 | $0.147391 |
| The same, with keyword passage focus (#29, reverted in #30) | [49385623804](https://github.com/dpelezo/kfaas-gap/actions/runs/49385623804) | 34/67 (51%; 39% to 62%) | 504 | 5,782,705 | $0.13108 |
| The #27 run's code, with rewrites sent to vector search too (#33, reverted in #34) | [49405883551](https://github.com/dpelezo/kfaas-gap/actions/runs/49405883551) | 31/67 (46%; 35% to 58%) | 571 | 6,848,934 | $0.156515 |
| The #27 run's code, with the checker told to match on meaning (#37, reverted in #38) | [49419059050](https://github.com/dpelezo/kfaas-gap/actions/runs/49419059050) | 36/67 (54%; 42% to 65%) | 489 | 5,867,600 | $0.130643 |
| The #27 run's code, with Claude Haiku 5.5 as the checker (#40's `model` input) | [49432028295](https://github.com/dpelezo/kfaas-gap/actions/runs/49432028295) | 52/67 (78%; 66% to 86%) | 276 | 6,913,925 | $0.708626 |

## Per question

Breakdowns: runs [49345026222](https://github.com/dpelezo/kfaas-gap/actions/runs/49345026222) (keyword) and [49345048440](https://github.com/dpelezo/kfaas-gap/actions/runs/49345048440) (hybrid).

- Right in both: 10. Gained: 13. Lost: 4. Wrong in both: 40.
- The 4 lost: two retrieval failures where the hybrid run showed every gold document and the checker cited none (`q_2a827f2017ee`, `q_dc9889ef40ad`); one where it cited every gold document (as evidence or partial) and still never judged them enough (`q_4f5f78989c7d`); one called model after citing some gold among the retrieved documents (`q_62d8ee14e9da`). Each is a checker judgment on a different set of deeper documents; with one run per condition, the change's effect can't be separated from run-to-run variation for these four.

Where the gold documents got to in the hybrid run, by true and detector cause:

| True → detector | Gold never shown | Shown, none cited | Some cited | All cited |
| --- | --- | --- | --- | --- |
| retrieval → retrieval (right) | 4 | 0 | 2 | 13 |
| retrieval → missing knowledge | 17 | 8 (7 all shown, 1 partly) | 2 | 1 |
| retrieval → model | 2 | 0 | 11 | 0 |
| model → model (right) | 0 | 0 | 0 | 4 |
| model → missing knowledge | 0 | 3 | 0 | 0 |

## What the misses say

The hybrid run has 44 misses (67 less 23 right):

1. **Called model while some gold was still missing (11).** In 11 of the 13 retrieval failures called model, the checker cited some gold documents among those the agent retrieved and judged them enough, so it stopped. These are questions with several gold documents (project_related, completeness, constrained), where the agent missed 1 to 8 of them. The checker accepts part of the answer as the whole answer.
2. **Gold never reached (19).** 17 called missing knowledge checked 10 or 11 deeper batches without being shown any gold document. 2 more were called model on retrieved documents that aren't gold, so the deeper search never ran. This is reach (and, for the 2, a lenient checker): better search, not a better checker alone.
3. **Gold shown, judged not enough (11).** 8 retrieval failures and 3 model failures where the checker saw every gold document (or some) and cited none. The checker is too strict here, or saw too little of each document (800 words for deeper ones).
4. **Gold cited, still judged not enough (3).** Retrieval failures called missing knowledge where the checker cited some (2) or all (1) gold documents, as evidence or partial, across batches, but never said the facts were complete.

11 + 19 + 11 + 3 = 44. So the checker is wrong in both directions (too lenient on completeness, too strict on what it sees), and reach accounts for 19.

## The completeness check (#27)

The first hybrid run called 11 retrieval failures model after citing only some gold among the retrieved documents. #27 shows the batch that said yes, as context, with the top 30 deeper documents and asks which add a needed fact the context lacks; if any, the cause is retrieval. The expected effect, written before the run: at most +11, with the 4 true model failures at risk.

Against the hybrid run without it (breakdown in the run's score job), question by question: 20 right in both, 14 gained, 3 lost, 30 wrong in both.

- **Gained by the check (9):** it ran and named a needed deeper document: `q_12eff55ac800`, `q_410e03c29d1b`, `q_7e4fe321ea9f`, `q_a0089f662cc7`, `q_a229bfd9ece0`, `q_a7aebf992880`, `q_b4aa1aada60e`, `q_d6b1ecafa060`, `q_e484e441a36c`.
- **Gained otherwise (5):** the check didn't run; the checker judged the retrieved batch differently this time and the deeper search found the gold: `q_00e634cb2833`, `q_62d8ee14e9da`, `q_85d16240f985`, `q_c1463562ba8f`, `q_dc9889ef40ad`. Run-to-run variation.
- **Lost by the check (2):** true model failures turned into retrieval: `q_48f66090ab72`, `q_bb3b363a776b`. This is the risk named before the run.
- **Lost otherwise (1):** `q_3c458e6909e3`, gold all cited before and never shown now, with the check not run; the rewritten queries differ between runs. Run-to-run variation.

So the check accounts for +9 and −2, and variation for +5 and −1. 10 of the 11 targeted questions are now right.

Where the remaining 33 misses are:

| True → detector | Gold never shown | Shown, none cited | Some or all cited |
| --- | --- | --- | --- |
| retrieval → missing knowledge | 18 | 6 | 3 |
| model → missing knowledge | 0 | 3 | 0 |
| model → retrieval | 0 | 0 | 2 |
| retrieval → model | 0 | 0 | 1 |

Reach (18) and a strict checker on what it is shown (9, plus 3 cited but never judged complete) are what's left.

## Keyword passage focus (#29): a miss, reverted

The checker sees 800 words of each deeper document, and 119 of the 231 tuning gold documents are longer. #29 showed a file found only by keyword search from just before its 200-word passage with the most question terms, as vector matches already were. The expected effect, written before the run: the 9 search failures with gold shown and judged not enough; the risk, answers outside the chosen passage.

Against the run before it (49347837928): 29 right in both, 5 gained, 5 lost, 28 wrong in both; 34/67 both times. Of the 9 targeted, 1 moved (`q_4f5f78989c7d`). The other 8 were shown the gold documents and still rejected them, so their cause is the checker's judgment, not the passage shown. The change alters the text of every deeper keyword match, so no other movement can be put down to it or to variation with one run each. 3 of the 5 losses are completeness checks that no longer found the missing facts (`q_a384f52cd1bf`, `q_a7aebf992880`, `q_e484e441a36c`), which the changed passages may have caused. With no measured gain, the owner reverted it (#30). Late keyword evidence stays a known limit.

## Rewrites through vector search too (#33): a miss, reverted

A free check (`reach-tuning`'s pool sizes, #32) showed deeper pools of the same two searches reach little more: from keyword and vector top 50 to top 100, 119 to 122 of 141 tuning questions have any gold document in the pool. So #33 sent the detector's two rewritten queries to vector search as well (keyword and vector top 10 each). The expected effect, written before the run: the 18 search failures called missing knowledge with gold never shown.

Against the #27 run (49347837928): 28 right in both, 3 gained, 6 lost, 30 wrong in both. Of the 18 targeted, 2 are now right: `q_3c458e6909e3` found its gold in the main deeper search, before any rewrite, and was right in the first hybrid run too; `q_f6d79d08a433` was answered from documents that aren't gold. The other 16 still never saw a gold document. 3 of the 6 losses (`q_6974b45e5a67`, `q_a384f52cd1bf`, `q_e484e441a36c`) stopped before the rewrites, which the change can't reach: run-to-run variation. The other 3 (`q_00e634cb2833`, `q_54be29b21c49`, `q_dc9889ef40ad`) reached the rewrites; one run can't separate the change from variation there. With no measured gain, the owner reverted it (#34).

About 16 to 18 search failures have never been shown a gold document by any search tried: keyword and vector top 50, pools up to 200, and rewrites through both searches.

## Checker told to match on meaning (#37): a miss, reverted

In the three runs before it, 8 to 11 failures were called missing knowledge although the checker was shown gold documents and cited none; most were semantic questions, which share few words with their documents (#36). #37 told the checker to match on meaning, not wording, without relaxing its fact and topic rules. The expected effect, written before the run: the 9 such failures in 49347837928; the risk, a lenient checker accepting documents that aren't gold.

Against 49347837928: 31 right in both, 5 gained, 3 lost, 28 wrong in both. None of the 9 targeted is now right: 8 are unchanged, and `q_3f8ffa2dca86` moved from missing knowledge to model. 3 of the 5 gains (`q_7e40293ce98f`, `q_969156c5e710`, `q_f6d79d08a433`) were never shown a gold document and are now called retrieval on documents that aren't gold: the right label with the wrong evidence, the named risk. With the target unmoved, the owner reverted it (#38).

The same 8 or 9 failures have resisted every checker change. 3 of them are true model failures: the agent retrieved the gold documents and still answered wrong.

## Hand review of the stubborn failures

In the run on the current code (49347837928), 9 failures were called missing knowledge although the checker was shown every gold document (or some) and cited none; the same 8 or 9 resisted every checker change. The owner read each question, its gold answer and facts, and its gold documents in full (listed by benchmark ID through `t1-rows.yml --review`, run 49429669129; which were search and which model failures was kept from the reviewer).

| Benchmark ID | Type | Owner's verdict |
| --- | --- | --- |
| qst_0138 | basic | Answers |
| qst_0176 | semantic | Answers |
| qst_0180 | semantic | Answers |
| qst_0196 | semantic | Answers |
| qst_0239 | semantic | Answers |
| qst_0273 | semantic | Answers (the source gives no year; the question asks only for dates) |
| qst_0283 | semantic | Answers (the mitigations are stated as suggestions, not findings) |
| qst_0293 | semantic | Answers |
| qst_0405 | constrained | Answers (the PRD's required fields, FR-2, are clearest; an earlier example shows a different draft schema) |

9 of 9 answer. Every gold document is 1,305 words or shorter, and the facts sit early, mostly well within the 800 words the checker reads of a deeper document. So the gold labels hold, and these misses are the checker's: DeepSeek V4.1 Flash, reasoning off, judging 10 documents a batch, misses answers a reader sees at once. (Not verified here: that the checker was shown the same text the owner read; the per-batch details are in the run's artifacts.)

## Haiku 5.5 as the checker

The hand review showed the gold documents answer the 9 stubborn failures, so the next test was a stronger checker model with the same code (#40 added the `model` input). A 5-question probe (49427582539) cost $0.044125; the full run (49432028295) cost $0.708626.

Against the DeepSeek run on the same code (49347837928): 30 right in both, 22 gained, 4 lost, 11 wrong in both. The model change touches every verdict, so no movement is attributed to it one by one; the net +18 is beyond the about ±5 seen between runs. Of the 9 hand-reviewed failures, 5 are now right, including all 3 true model failures.

| True → detector | Gold never shown | Shown, none cited | Some cited | All cited |
| --- | --- | --- | --- | --- |
| retrieval → retrieval (right) | 24 | 2 | 11 | 10 |
| retrieval → model | 3 | 2 | 3 | 0 |
| retrieval → missing knowledge | 2 | 2 | 0 | 1 |
| model → model (right) | 0 | 0 | 0 | 5 |
| model → retrieval | 0 | 1 | 0 | 0 |
| model → missing knowledge | 0 | 1 | 0 | 0 |

**The evidence behind right labels.** 24 right "retrieval" verdicts never showed a gold document. A free check (`bench/scorer/evidence.py`, run 49437511148) looked for each gold answer's facts in the detector's evidence and in the gold documents the same lexical way:

| Evidence | Questions | Facts found in the evidence | in the gold documents | Evidence finds none where gold finds some | Near-duplicates of gold |
| --- | --- | --- | --- | --- | --- |
| Cites a gold document | 27 | 74 of 236 | 108 of 236 | 1 | 0 |
| Cites no gold document | 34 | 6 of 139 | 79 of 139 | 22 | 0 |

The lexical method reads whole files, not the excerpts the checker saw, and misses paraphrased facts (it finds 108 of 236 even in gold), so these are a comparison, not a count of correct evidence. But where Haiku cites no gold document, its evidence states almost none of what the gold states and isn't a near-duplicate of it: those verdicts are right by T1's rule (the cause label) on evidence that doesn't hold the answer. T1 scores the label only; a gap report also shows its evidence, so this is a product risk the pass mark doesn't measure.

**Problems logged** (47 notes over 31 questions): the completeness check named IDs not shown as new 26 times (ignored by design), and replies weren't the requested JSON 21 times (deeper 12, complete 5, retrieved 4), each counted as "no". Raw replies aren't kept, so the cause isn't known: a reply cut at the 300-token limit, or prose around the JSON, would both do it.

## Rerankers (free, reach only)

`reach-tuning.json`, on all 141 tuning questions with gold documents. The pool is keyword top 50 plus vector top 50; it holds every gold document for 107/141 (76%; 68% to 82%).

| | All gold within 10 (95% CI) | Within 40 (95% CI) | Seconds |
| --- | --- | --- | --- |
| Better of keyword and vector, per question | 88/141 (62%; 54% to 70%) | 107/141 (76%; 68% to 82%) | |
| Pool reranked by MiniLM-L-12 ([49205065822](https://github.com/dpelezo/kfaas-gap/actions/runs/49205065822)) | 85/141 (60%; 52% to 68%) | 101/141 (72%; 64% to 78%) | 6,312.4 |
| Pool reranked by Jina v1 turbo ([49213917392](https://github.com/dpelezo/kfaas-gap/actions/runs/49213917392)) | 86/141 (61%; 53% to 69%) | 101/141 (72%; 64% to 78%) | 6,843.8 |

bge-reranker-base ([49205077801](https://github.com/dpelezo/kfaas-gap/actions/runs/49205077801)) was cancelled at the 300-minute limit without a result. Neither finished reranker beat taking the better of the two searches, and the detector reads the whole pool, so the T1 run used no reranker.

## Caveats

- The detector diagnosed 68 questions (all three runs) (every one the evaluator judged wrong); the scorer leaves out 1 of them (High Level or disputed), so each run's `by_cause` in the summary file adds to 68 while T1 and its confusion table use 67 (`details_not_scored: 1` in the breakdown).

- One run per condition, on tuning. Held-out is run once, later. Movements a change can't reach show run-to-run variation of about ±5 questions, as large as the effects measured since #27.
- The true cause "retrieval" means at least one gold document wasn't retrieved. For a question with several gold documents, some answers may need fewer than all of them, so some "called model" misses could be the rule's strictness rather than the checker's.
- The judge (Haiku 5.5) agreed with the owner on 46/50 in T0, so some failures may not be failures to a human.
