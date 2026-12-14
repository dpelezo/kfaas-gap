# T1 on the tuning split: the detector names the cause for a third of failures

**Reading: with keyword and vector deeper search, the detector named the true cause of 23 of 67 failed questions, 34% (95% CI 24% to 46%), against 14 of 67, 21% (95% CI 13% to 32%), with keyword search alone.** The intervals overlap. This is the tuning split; the pass mark (at least 70%, lower bound at least 60%) applies to held-out, which isn't run yet.

Both runs diagnose the same failures: agent run [49186609528](https://github.com/dpelezo/kfaas-gap/actions/runs/49186609528), judged by evaluate run [49189602789](https://github.com/dpelezo/kfaas-gap/actions/runs/49189602789) (see [T2](t2-tuning.md)). The detector's model is DeepSeek V4.1 Flash. True causes come from `bench/scorer/causes.py`; the per-question breakdown from `bench/scorer/t1_rows.py`.

| Deeper search | Detect run | Agreement (95% CI) | Calls | Prompt tokens | Cost |
| --- | --- | --- | --- | --- | --- |
| Keyword top 40 | [49195600579](https://github.com/dpelezo/kfaas-gap/actions/runs/49195600579) | 14/67 (21%; 13% to 32%) | 317 | 3,677,837 | $0.081692 |
| Keyword top 50 + vector top 50, no reranker, 100 read | [49222543898](https://github.com/dpelezo/kfaas-gap/actions/runs/49222543898) | 23/67 (34%; 24% to 46%) | 503 | 5,683,756 | $0.130205 |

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

## Rerankers (free, reach only)

`reach-tuning.json`, on all 141 tuning questions with gold documents. The pool is keyword top 50 plus vector top 50; it holds every gold document for 107/141 (76%; 68% to 82%).

| | All gold within 10 (95% CI) | Within 40 (95% CI) | Seconds |
| --- | --- | --- | --- |
| Better of keyword and vector, per question | 88/141 (62%; 54% to 70%) | 107/141 (76%; 68% to 82%) | |
| Pool reranked by MiniLM-L-12 ([49205065822](https://github.com/dpelezo/kfaas-gap/actions/runs/49205065822)) | 85/141 (60%; 52% to 68%) | 101/141 (72%; 64% to 78%) | 6,312.4 |
| Pool reranked by Jina v1 turbo ([49213917392](https://github.com/dpelezo/kfaas-gap/actions/runs/49213917392)) | 86/141 (61%; 53% to 69%) | 101/141 (72%; 64% to 78%) | 6,843.8 |

bge-reranker-base ([49205077801](https://github.com/dpelezo/kfaas-gap/actions/runs/49205077801)) was cancelled at the 300-minute limit without a result. Neither finished reranker beat taking the better of the two searches, and the detector reads the whole pool, so the T1 run used no reranker.

## Caveats

- The detector diagnosed 68 questions (every one the evaluator judged wrong); the scorer leaves out 1 of them (High Level or disputed), so each run's `by_cause` in the summary file adds to 68 while T1 and its confusion table use 67 (`details_not_scored: 1` in the breakdown).

- One run per condition, on tuning. Held-out is run once, later.
- The true cause "retrieval" means at least one gold document wasn't retrieved. For a question with several gold documents, some answers may need fewer than all of them, so some "called model" misses could be the rule's strictness rather than the checker's.
- The judge (Haiku 5.5) agreed with the owner on 46/50 in T0, so some failures may not be failures to a human.
