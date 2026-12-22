# Facts on top of hybrid document search, on tuning: PASS, exactly at the bar

**Result: with hybrid document search, the agent got 257 of 441 right over 3 runs. With drafted facts added, 272. The difference is 15, against a bar of 15.**

By the rule written before the runs, facts add value beyond better search. The evidence is thin: one fewer right answer would have been a miss, and counted by question the difference isn't statistically significant (p = 0.116).

The condition was fixed first, in [the comment on dpelezo/kfaas#10](https://github.com/dpelezo/kfaas/issues/10#issuecomment-7927424566).

## The bar

1. All six runs complete. **Met.**
2. H+F's 3-run total at least 15 above H's. **Met, exactly:** 272 against 257.

## The runs

- **H:** 10 documents from [hybrid search](hybrid-docs-tuning.md), no facts.
- **H+F:** the same, plus the top 5 facts by keyword from fix-units run [50716851361](https://github.com/dpelezo/kfaas-gap/actions/runs/50716851361), default prompt.

Same agent, model, judge and tuning split, unpinned, all on commit 4c9ad40. The arms alternated: H, H+F, H, H+F, H, H+F.

| Run | Agent run | Evaluate run | Correct of 147 | Against the keyword baseline (80, one run) | Cost (agent + judge) |
| --- | --- | --- | --- | --- | --- |
| H 1 | [50917321079](https://github.com/dpelezo/kfaas-gap/actions/runs/50917321079) | [50919863756](https://github.com/dpelezo/kfaas-gap/actions/runs/50919863756) | 87 (59%; 95% CI 51% to 67%) | +15 −8, p = 0.21 | $0.229012 + $0.139325 |
| H 2 | [50922648237](https://github.com/dpelezo/kfaas-gap/actions/runs/50922648237) | [50924872845](https://github.com/dpelezo/kfaas-gap/actions/runs/50924872845) | 85 (58%; 95% CI 50% to 66%) | +12 −7, p = 0.359 | $0.028615 + $0.138754 |
| H 3 | [50927232283](https://github.com/dpelezo/kfaas-gap/actions/runs/50927232283) | [50929705780](https://github.com/dpelezo/kfaas-gap/actions/runs/50929705780) | 85 (58%; 95% CI 50% to 66%) | +12 −7, p = 0.359 | $0.025926 + $0.141546 |
| H+F 1 | [50919884363](https://github.com/dpelezo/kfaas-gap/actions/runs/50919884363) | [50922625736](https://github.com/dpelezo/kfaas-gap/actions/runs/50922625736) | 89 (61%; 95% CI 52% to 68%) | +17 −8, p = 0.108 | $0.232967 + $0.134874 |
| H+F 2 | [50924894533](https://github.com/dpelezo/kfaas-gap/actions/runs/50924894533) | [50927213007](https://github.com/dpelezo/kfaas-gap/actions/runs/50927213007) | 91 (62%; 95% CI 54% to 69%) | +18 −7, p = 0.0433 | $0.030413 + $0.129256 |
| H+F 3 | [50929725075](https://github.com/dpelezo/kfaas-gap/actions/runs/50929725075) | [50931936275](https://github.com/dpelezo/kfaas-gap/actions/runs/50931936275) | 92 (63%; 95% CI 55% to 70%) | +19 −7, p = 0.029 | $0.037652 + $0.133797 |

Total cost: $1.402137. Every run answered all 150 questions, and every judge run scored 147.

## By question

| Set-up | 3-run total of 441 | Right in at least 2 of 3 runs |
| --- | --- | --- |
| H | 257 | 87 |
| H+F | 272 | 91 |

- Over 3 runs, 13 questions did better with facts and 4 did worse.
- Taking the majority of 3 runs, facts gained 7 questions and lost 3.
- 3 runs of one question aren't independent, so the test is by question. A sign-flip test on each question's difference gives p = 0.116 (two-sided). Resampling questions puts the total difference between −2 and 33 (95%).

## Against earlier set-ups

- **Better search alone:** H scored 87, 85 and 85, against 80 for keyword search. That baseline is a single run, and none of the three differences is significant (p = 0.21 to 0.36).
- **Facts with keyword search** scored 88, 89 and 87 (264 in all) with the same facts. H alone got 257, so better search recovers part of the gain credited to facts, and possibly most of it.
- **Both together** gave the highest 3-run total so far: 272.

## Caveats

- **The facts were drafted from this split's own failures.** The detector found them on these questions, so this is a favourable test for facts. Held-out questions would be the fair one.
- The facts were unreviewed drafts.
- 3 runs an arm, unpinned routing.

## Not verified

- Held-out questions.
- Whether each gain came from a fact that states the answer. The gained and lost questions are listed by opaque ID in [the JSON](hybrid-facts-answers-tuning.json).
