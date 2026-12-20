# Fix condition 1 on tuning: PASS

> **Note (Dec 20, 2026):** two later runs of this same condition scored 86 and 83 of 147 ([repeat runs](fix-units-repeats-tuning.md)), so this run's 90 was the best of three. Neither of the other two would have met the bar of 88. The PASS stands as run, under a condition that asked for one run.

**Reading: with units drafted from the detector's cited documents served beside its documents, the agent answered 90/147 correctly (61%; 95% CI 53% to 69%), against the baseline's 80/147 (54%; 46% to 62%). 12 gained, 2 lost, exact McNemar p = 0.0129. All three bars of the condition, fixed in dpelezo/kfaas#10 before any paid run, are met.** This is the first step of T8 in [plan.md](../plan.md), on tuning, with unreviewed drafts. T8's held-out run, with reviewed units, is a separate condition.

## The condition (dpelezo/kfaas#10)

1. Both runs complete: agent and judge, `complete: true`, nothing skipped.
2. At least 88 of 147 correct, and gained minus lost positive with an exact paired p < 0.05.
3. Every question that went from pass to fail explained from the run's own record: caused by the units, run-to-run variation, or a scorer gap.

## The runs

| Step | Run | Result | Cost |
| --- | --- | --- | --- |
| Detector (DeepSeek V4.1 Flash, quotes on) | [50509993960](https://github.com/dpelezo/kfaas-gap/actions/runs/50509993960), resumed by [50571786211](https://github.com/dpelezo/kfaas-gap/actions/runs/50571786211) | 68 answers diagnosed, complete: the 67 scored failures plus 1 High Level question the scorer leaves out. The first run stopped out of credit (HTTP 402). | $0.420988 + $0.157453 |
| Drafts (kfaas 50c68dd) | [50584796513](https://github.com/dpelezo/kfaas-gap/actions/runs/50584796513) | 274 sections, complete; 2,285 units kept | $0.097404 |
| Agent, top 10 documents + top 5 units | [50586442393](https://github.com/dpelezo/kfaas-gap/actions/runs/50586442393) | 150 of 150 answered, complete, 0 errors | $0.221061 |
| Judge, Claude Haiku 5.5 (the baseline's) | [50589580462](https://github.com/dpelezo/kfaas-gap/actions/runs/50589580462) | 147 scored; 925 calls, all OK | $0.124212 |
| Comparison (free) | [50590504807](https://github.com/dpelezo/kfaas-gap/actions/runs/50590504807) | against evaluate run 49189602789 | — |

Three earlier draft runs didn't produce usable units:
- [50573387975](https://github.com/dpelezo/kfaas-gap/actions/runs/50573387975) couldn't import kfaas and made no calls (#72).
- [50574719362](https://github.com/dpelezo/kfaas-gap/actions/runs/50574719362) and [50577621017](https://github.com/dpelezo/kfaas-gap/actions/runs/50577621017) ($0.094502 and $0.097852) left 5 sections and then 1 section without drafts, because replies were cut at the token limit. The compiler fixes are dpelezo/kfaas#20 and #21.

No agent or judge run used those drafts. **Total: $1.213472**, against the condition's estimate of about $0.40. The overrun has three causes: the detector's model cost about 3x more per token than when the estimate was made (and its first run stopped out of credit); three draft runs were paid for; and the units added prompt tokens to every agent call. Each step ran under its own dollar cap.

| Step | Prompt (input) tokens | Completion (output) tokens | Calls | Token budget | Dollar cap |
| --- | --- | --- | --- | --- | --- |
| Detector (both runs) | 7,265,394 | 44,921 | 551 | 12,000,000 | $0.50 (resume) |
| Drafts (complete run) | 317,196 | 283,123 | 337 | 1,500,000 | $0.20 |
| Agent | 2,408,107 | 26,331 | 150 | 4,950,000 | $0.50 |
| Judge | 697,803 | 108,864 | 925 | 2,000,000 | $0.50 |

## Results

| | Baseline | With units |
| --- | --- | --- |
| Correct | 80/147 (54%; 46% to 62%) | **90/147 (61%; 53% to 69%)** |
| Retrieval failures | 60 | 50 |
| Model failures | 7 | 7 |
| Replies cut at 800 tokens | 2 | 4 |
| Agent cost | $0.071904 | $0.221061 |

- **Question by question:** right in both 78, wrong in both 55, gained 12, lost 2.
- **Gains:** 10 were retrieval failures and 2 model failures. By type: basic 6, project_related 4, completeness 1, miscellaneous 1.
- **Unchanged retrieval:** the gold documents in the top 10 are the same for every question (shown more 0, fewer 0), so the gains came through the units.
- **Cut replies:** none of the 4 cut replies is among the gains, losses or model failures.

## The two losses

Both were right in the baseline and are now model failures.

> **Correction (Dec 20, 2026):** [fix condition 2](fix-units-floor-tuning.md) showed `q_8c95203b8cf4` the identical prompt (the same 5 units passed its floor), and it was answered correctly. So that loss is better read as run-to-run variation, not caused by the units. `q_55de19b9250e` came back when its units were removed. The classification below is kept as first published.

| Question | Type | Gold document | Answer in the text shown | Units from the gold document | Answer now |
| --- | --- | --- | --- | --- | --- |
| `q_55de19b9250e` | basic | rank 1 | yes | 0 of 5 | "The information is not found in the company records." |
| `q_8c95203b8cf4` | semantic | rank 1 | yes | 0 of 5 | "The information is not found in the company records." |

- **Classified as caused by the units:** neither question was a failure, so no unit was drafted for it. The 5 units each got were related but came from other failures' documents. The units, placed before the documents, and the one paragraph introducing them are the only inputs that changed, so the two can't be told apart.
- **Who classified them:** I classified both from the traces; nobody has reviewed the classification independently. Bar 3 asks for each loss to be explained, and this is the explanation as read.
- **Run-to-run variation isn't excluded:** one run each side, and different providers answered. "Not found" answers moved both ways across all 150: 49 before, 47 after; 6 became "not found" and 8 stopped being.

## Reported, with no bar

- **Own units:** all 12 gains had units drafted from their own failure, and in all 12 at least one was served. Of the 39 failures with units, 38 got one of their own served.
- **Gains by the detector's label:** retrieval 8, model 4, missing knowledge 0. The detector labelled 29 failures missing knowledge; the answer key has none.
- **Gains by what the detector cited:** all gold documents cited 7, some cited 4, all shown but none cited 1. No gain came from the 23 failures whose gold documents the detector never saw.
- **Units:** 2,285 compiled, 1,790 flagged by the added-words check, 750 served (5 per question). 11 answers cite a document that reached the agent only through a unit.
- **The detector's labels** (over the 67 scored failures) agree with the answer key on 28 of 67 (42%; 95% CI 31% to 54%) on these settings. The condition uses its cited documents, not its labels.

## Caveats

- **Circularity:** the units come from the failures they're tested on. That is the product's claim ("fix what failed"), not generalization.
- **One run each side.** The paired test and the per-question classes account for some noise, not all.
- **Unreviewed drafts:** the units in this run weren't reviewed. They reached the benchmark's own agent on tuning only, under the exception recorded in kfaas's AGENTS.md. A real or held-out agent gets approved units only.
- **The losses point to the next change, on tuning:** serve units only when they match the question well, so questions with no gap don't get off-target units.

`fix-units-tuning.json` has the counts, the settings and the question IDs. It holds no unit, question or document text; the units and full traces stay encrypted.
