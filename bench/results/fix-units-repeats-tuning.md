# Repeat runs of fix conditions 1 and 2 on tuning

**Result (variation measurement, no new verdict): run 3 times each, condition 1 (top 5 units always) scored 90, 86 and 83 of 147 (mean 86.3), and condition 2 (units only at bm25 -28 or better) scored 89, 90 and 88 (mean 89.0). The baseline's single run is 80.**
- **Condition 1's first run was its best of three.** The PASS recorded for it stands as run, but its typical score is lower.
- **Condition 2's spread is narrower,** but 3 runs each is too few to tell the two conditions apart.
- **This measures variation; it has no pass or fail.** Both conditions were repeated, as planned before the runs in [the plan comment on dpelezo/kfaas#10](https://github.com/dpelezo/kfaas/issues/10#issuecomment-7890681351).
- **The verdicts don't change:** condition 1 PASS, condition 2 MISS (89 against its bar of 90). These repeats are not reruns against either bar.
- **Means and intervals:** each run's score has its 95% interval in the table below. The means carry no interval of their own, because 3 runs over the same 147 questions aren't independent samples. Their range is the honest measure: 83 to 90 for condition 1, and 88 to 90 for condition 2.

## The runs

Units, agent, model, judge and split are the same as in the first runs. Each run started fresh.

| Condition | Run | Agent run | Evaluate run | Correct of 147 | Cost (agent + judge) |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | [50586442393](https://github.com/dpelezo/kfaas-gap/actions/runs/50586442393) | [50589580462](https://github.com/dpelezo/kfaas-gap/actions/runs/50589580462) | 90 (61%; 95% CI 53% to 69%) | recorded in [fix-units-tuning.md](fix-units-tuning.md) |
| 1 | 2 | [50653054082](https://github.com/dpelezo/kfaas-gap/actions/runs/50653054082) | [50654312637](https://github.com/dpelezo/kfaas-gap/actions/runs/50654312637) | 86 (59%; 50% to 66%) | $0.210559 + $0.127124 |
| 1 | 3 | [50656290174](https://github.com/dpelezo/kfaas-gap/actions/runs/50656290174) | [50657487662](https://github.com/dpelezo/kfaas-gap/actions/runs/50657487662) | 83 (56%; 48% to 64%) | $0.124990 + $0.125062 |
| 2 | 1 | [50600018409](https://github.com/dpelezo/kfaas-gap/actions/runs/50600018409) | [50601316550](https://github.com/dpelezo/kfaas-gap/actions/runs/50601316550) | 89 (61%; 52% to 68%) | recorded in [fix-units-floor-tuning.md](fix-units-floor-tuning.md) |
| 2 | 2 | [50653069762](https://github.com/dpelezo/kfaas-gap/actions/runs/50653069762) | [50656288537](https://github.com/dpelezo/kfaas-gap/actions/runs/50656288537) | 90 (61%; 53% to 69%) | $0.174265 + $0.129084 |
| 2 | 3 | [50656307486](https://github.com/dpelezo/kfaas-gap/actions/runs/50656307486) | [50658893672](https://github.com/dpelezo/kfaas-gap/actions/runs/50658893672) | 88 (60%; 52% to 67%) | $0.113709 + $0.127225 |

- **Completeness:** every agent run answered 150 of 150 questions, and every judge run scored 147.
- **Cost of the 4 new runs:** $1.132018, under the plan's cap of $1.84.
- **Why agent cost varied ($0.11 to $0.21):** each run's log records a different mix of providers answering its calls. So the 6 runs share model, prompts and inputs, but not the serving provider.

## Question by question

Each run was compared with condition 1's first run. These comparisons were free: [50660165168](https://github.com/dpelezo/kfaas-gap/actions/runs/50660165168), [50660223531](https://github.com/dpelezo/kfaas-gap/actions/runs/50660223531), [50660302473](https://github.com/dpelezo/kfaas-gap/actions/runs/50660302473), [50660352850](https://github.com/dpelezo/kfaas-gap/actions/runs/50660352850), [50660403588](https://github.com/dpelezo/kfaas-gap/actions/runs/50660403588).

| | Questions |
| --- | --- |
| Same result in all 6 runs | 127 of 147 |
| Differing in at least one run | 20 |
| Not the same in all 3 runs of condition 1 | 12 |
| Not the same in all 3 runs of condition 2 | 10 |
| Same prompt in both conditions (all 5 units pass the floor), differing across the 6 runs | 6 of 22 |
| The same in every run of each condition, but different between them | 1: `q_02ba6a611006` |

- **Most of the movement isn't the change between conditions.** 6 of the 22 questions differed even though the prompt was the same in all 6 runs. That variation could come from the model's sampling, from the provider changing between calls, or both; these runs can't separate them.
- **The only stable difference between the conditions is `q_02ba6a611006`.** It was right in all 3 condition 1 runs and wrong in all 3 condition 2 runs. Under the floor, it gets no units.
- **Condition 1 run 3 against run 1:** 1 gained and 8 lost (p = 0.039). That's the same agent and inputs, so a "significant" difference between two single runs happens here without any change. This is why one run per condition can't resolve a few questions.

## What this changes

- **Condition 1's PASS** was measured on a single run, as the condition said. Its other two runs (86, 83) would not have met its bar of 88. A note is added to its record.
- **The baseline is also a single run (80).** Its own variation is unmeasured, so the size of the gain from units isn't known within a few questions. Every one of the 6 runs is above it, by 3 to 10 questions.
- **Next:** before any further tuning, pin the provider and sampling (which would separate the two sources of variation), or repeat the baseline to measure its own variation.

## Caveats

- 3 runs per condition.
- The floor was chosen on the same tuning questions.
- The units are unreviewed drafts.
- Per-question status is derived from pairwise comparisons with one reference run, not read from each run's answers.
