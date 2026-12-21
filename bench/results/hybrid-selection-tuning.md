# Hybrid unit selection on tuning: MISS

**Result: serving the top 10 units by hybrid ranking (keyword bm25 fused with local dense vectors) gave 88, 88 and 87 of 147 correct, a total of 263 of 441 against a bar of 268. The same units served top 5 by keyword got 264.**

Selection did improve where it was aimed. The right unit reached the agent for 23 of 27 hand-labelled failures, against 16. But when it did, the agent answered correctly only about half the time, and serving more units cost a few more questions elsewhere.

The plan was written before the runs, in [the plan comment on dpelezo/kfaas#10](https://github.com/dpelezo/kfaas/issues/10#issuecomment-7906113047). Recorded as a miss, not rerun.

## The bars

1. All runs complete. **Met.**
2. A total of at least 268 of 441. **Not met:** 263.
3. No run below 83. **Met:** the lowest was 87.

## The runs

Units are from fix-units run [50716851361](https://github.com/dpelezo/kfaas-gap/actions/runs/50716851361) and ranked with the code from #83. The hybrid ranking is reciprocal rank fusion (k = 60) of bm25 top 100 and bge-small cosine top 100, with up to 10 units served. Otherwise it's as the exact-value condition: the same agent, model, judge and tuning split, unpinned.

| Run | Agent run | Evaluate run | Correct of 147 | Against condition 1 run 1 | Against the baseline (80) | Cost (agent + judge) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [50761899667](https://github.com/dpelezo/kfaas-gap/actions/runs/50761899667) | [50764081982](https://github.com/dpelezo/kfaas-gap/actions/runs/50764081982) | 88 (60%; 95% CI 52% to 67%) | +4 −6, p = 0.754 | +13 −5, p = 0.0963 | $0.242215 + $0.129829 |
| 2 | [50761934179](https://github.com/dpelezo/kfaas-gap/actions/runs/50761934179) | [50766520952](https://github.com/dpelezo/kfaas-gap/actions/runs/50766520952) | 88 (60%; 52% to 67%) | +4 −6, p = 0.754 | +12 −4, p = 0.0768 | $0.073504 + $0.128808 |
| 3 | [50764097863](https://github.com/dpelezo/kfaas-gap/actions/runs/50764097863) | [50768280812](https://github.com/dpelezo/kfaas-gap/actions/runs/50768280812) | 87 (59%; 51% to 67%) | +6 −9, p = 0.607 | +13 −6, p = 0.167 | $0.070724 + $0.130738 |

- **Total cost:** $0.775818.
- **Completeness:** every agent run answered all 150 questions, each with 10 units (1,500 served). Every judge run scored 147.

| Units served | Runs | Total of 441 | Right in at least 2 of 3 runs (of 150) |
| --- | --- | --- | --- |
| Keyword top 5 (exact-value condition) | 3 | 264 | 92 |
| **Hybrid top 10 (this)** | 3 | **263** | **91** |

## Where the right unit was served

Hand labels for 27 tuning failures mark which units state the answer (scorer side, one reader, kept outside the repo). Whether the right unit was served is computed offline with the same ranking code and model.

| | Keyword top 5 | Hybrid top 10 |
| --- | --- | --- |
| Right unit served | 16 / 27 | 23 / 27 |
| Right in at least 2 of 3 runs | 10 / 27 | 12 / 27 |
| Of those served, right in at least 2 of 3 runs | 8 / 16 | 11 / 23 |
| ... single-answer questions | 7 / 13 | 9 / 15 |
| ... multi-part questions | 1 / 3 | 2 / 8 |

**What this shows:**
- **Selection gains are real but small in answers:** 2 more labelled questions right.
- **Serving the right unit isn't enough.** About half the time the agent still answers wrong, and multi-part questions rarely come out right.
- **More units cost elsewhere:** against the baseline, hybrid lost 4 to 6 questions a run, against 2 to 4 for keyword top 5.

## A likely cause, not yet tested

The system prompt's rules speak only of the documents. "Use only facts stated in the documents", and if they don't contain the answer, reply "not found". The units are introduced as a side note. When the right unit is served but its document isn't among the 10 retrieved, the rules point the model toward "not found". That matches earlier cases where a unit stated the answer word for word.

Changing the prompt is the next condition to test.

## Caveats

- 3 runs.
- Unpinned routing.
- Unreviewed units.
- The labels are one reader's.
- Per-question status is derived from comparisons with condition 1 run 1.
