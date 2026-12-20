# Provider pinning on tuning: MISS, not adopted

**Result: pinning every agent call to one provider (Relace, no fallbacks) did not make runs repeatable.**
- **Pinned:** two pinned runs gave identical answers on 56 of 150 questions.
- **Pinned against unpinned:** on the 107 questions both unpinned runs answered, the pinned pair was identical on 38 and the unpinned pair on 35.
- **Verdict:** the bar was at least 145 of 150, so pinning isn't adopted as a way to make runs repeatable. The pinned runs still differed on 94 of 150 answers, and the unpinned pair differed on a similar share of the questions both answered.
- **What wasn't measured:** score repeatability. No judge was run, so this doesn't say how much of the score variation in the [repeat runs](fix-units-repeats-tuning.md) comes from the provider.

The plan was written before the runs, in [the plan comment on dpelezo/kfaas#10](https://github.com/dpelezo/kfaas/issues/10#issuecomment-7892076644). The pinning itself is #77.

## The bars

1. Both pinned runs complete, and every call went to Relace. **Met:** 150 of 150 each, and the run's own check found only Relace.
2. At least 145 of 150 answers identical in the pinned pair. **Not met:** 56.
3. More identical answers in the pinned pair than in the unpinned pair. **Directional, not significant:** 38 against 35 on the 107 questions both unpinned runs answered. That's a difference of 3 questions from one pair each.

## The runs

All four are baseline agent runs on tuning: no units, no judge, 150 questions.

| Routing | Run | Answered | Cost |
| --- | --- | --- | --- |
| Pinned to `relace` | [50664535280](https://github.com/dpelezo/kfaas-gap/actions/runs/50664535280) | 150, complete | $0.078690 |
| Pinned to `relace` | [50665617711](https://github.com/dpelezo/kfaas-gap/actions/runs/50665617711) | 150, complete | $0.075062 |
| Today's routing | [50665638955](https://github.com/dpelezo/kfaas-gap/actions/runs/50665638955) | 107, stopped at the $0.15 cap | $0.147520 |
| Today's routing | [50666845760](https://github.com/dpelezo/kfaas-gap/actions/runs/50666845760) | 125, stopped at the $0.15 cap | $0.148271 |

- **Total: $0.449543,** under the plan's $0.60 cap.
- **Unpinned cost:** about $0.0012 to $0.0014 per answer, against $0.0005 pinned (2 runs each). The unpinned figures come from runs that stopped at the $0.15 cap. I didn't expect that when setting the caps. Each unpinned run's calls went to 10 providers.
- **The two unpinned runs are incomplete,** so their answers aren't scored. They're used only for the fingerprint comparison, over the questions both answered.
- **A reporting bug:** their summaries say "token budget spent" when the cost cap stopped them. The agent labels both kinds of stop the same; it's logged as a follow-up.

## How answers are compared

The counts come from `tools/compare_fingerprints.py` run on the four logs. Each run prints, for every question, the first 16 hex characters of the SHA-256 of its answer text plus its sorted document ids (#77). Identical means the same text and the same documents. That's stricter than being judged equally right: an answer reworded but still right counts as different. So these numbers measure output repeatability, not score repeatability. Score repeatability across 6 judged runs is in the repeat runs file.

## What this means

- **Output varies on one provider.** The agent's calls use temperature 0: it calls `client.chat` without one, and `ChatClient.chat` defaults to 0.0 and sends it. Pinned to one provider, two runs still gave different answers on 94 of 150 questions.
- **For the next comparisons:** average 3 or more judged runs per condition, as in the repeat runs, and compare means and ranges.
- **Pinning stays available** (the `provider` input), off by default. The pinned runs cost less per answer than the capped unpinned runs, so pinning to Relace may be a cheaper way to run repeats. That's a cost choice, not a repeatability fix.

## Caveats

- One pair per routing.
- One provider tested.
- Fingerprints compare exact text, not correctness.
- The unpinned comparison covers 107 of 150 questions.
