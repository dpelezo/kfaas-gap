# Answers with exact-value units: MISS

**Result: with units from the drafting that keeps exact values ([drafting-exact-values-tuning.md](drafting-exact-values-tuning.md)), the agent answered 88, 89 and 87 of 147 correctly in 3 runs, a total of 264 of 441 (mean 88.0). Condition 1, with the old units, got 259 (mean 86.3).**
- **Against the bar:** it was at least 268, so the condition is a miss by 4.
- **What that means:** the difference from condition 1, about 2 questions a run, is within the run-to-run spread measured in the [repeat runs](fix-units-repeats-tuning.md).
- **Drafting improved, answers didn't measurably:** the new drafting kept more exact values, but that didn't show up as better answers.

The plan was written before the runs, in [the plan comment on dpelezo/kfaas#10](https://github.com/dpelezo/kfaas/issues/10#issuecomment-7900889279). Recorded as a miss, not rerun.

## The bars

1. All 3 agent runs and judge runs complete. **Met.**
2. A total of at least 268 of 441. **Not met:** 264.
3. No run below 83. **Met:** the lowest was 87.

## The runs

Units come from fix-units run [50716851361](https://github.com/dpelezo/kfaas-gap/actions/runs/50716851361). Otherwise everything is as in condition 1: top 5 units always, the same agent, model, judge and tuning split, and unpinned routing.

| Run | Agent run | Evaluate run | Correct of 147 | Against condition 1 run 1 | Against the baseline (80) | Cost (agent + judge) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [50723454279](https://github.com/dpelezo/kfaas-gap/actions/runs/50723454279) | [50725030232](https://github.com/dpelezo/kfaas-gap/actions/runs/50725030232) | 88 (60%; 95% CI 52% to 67%) | +3 −5, p = 0.727 | +11 −3, p = 0.0574 | $0.080685 + $0.126657 |
| 2 | [50723478595](https://github.com/dpelezo/kfaas-gap/actions/runs/50723478595) | [50728095983](https://github.com/dpelezo/kfaas-gap/actions/runs/50728095983) | 89 (61%; 52% to 68%) | +3 −4, p = 1.0 | +11 −2, p = 0.0225 | $0.097953 + $0.128417 |
| 3 | [50725043813](https://github.com/dpelezo/kfaas-gap/actions/runs/50725043813) | [50726342870](https://github.com/dpelezo/kfaas-gap/actions/runs/50726342870) | 87 (59%; 51% to 67%) | +3 −6, p = 0.508 | +11 −4, p = 0.118 | $0.059568 + $0.128549 |

- **Comparisons:** each was a free compare run; their ids are in the JSON.
- **Total cost:** $0.621829.
- **Completeness:** every agent run answered all 150 questions, all with units; every judge run scored 147.

| Units served | Runs | Total of 441 | Mean | Range |
| --- | --- | --- | --- | --- |
| None (baseline) | 1 | — | 80 | — |
| Old drafting, top 5 (condition 1) | 3 | 259 | 86.3 | 83 to 90 |
| Old drafting, bm25 floor (condition 2) | 3 | 267 | 89.0 | 88 to 90 |
| **Exact-value drafting, top 5 (this)** | 3 | **264** | **88.0** | **87 to 89** |

## The 26 questions from the free check

Those were failures that got their own units under condition 1 and stayed wrong. Under this condition:
- **Right in at least 2 of 3 runs:** 3 of the 26: `q_48f66090ab72`, `q_b6a09cd23b3a` and `q_dc6967b70f14`.
- **Right in at least one run:** 4.
- **Already right sometimes before:** `q_48f66090ab72` was right in later condition 1 runs too. `q_b6a09cd23b3a`'s value was in condition 1's units already.
- **The rest:** most of the 12 questions classified as drafting misses are still wrong.

## Not established

**Why the extra values didn't reach the answers isn't known from these runs.** Two possibilities, unverified:
- with 3,065 units instead of 2,285, the unit that holds the value may not rank in the top 5;
- or the value is still not drafted for those questions.

Telling them apart needs the new units, which are in the run's encrypted detail.

## Caveats

- 3 runs.
- Unpinned routing.
- Unreviewed units.
- The bar was set against condition 1's mean, which is itself uncertain within a few questions.
