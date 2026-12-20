# Fix condition 2 on tuning: MISS

**Result: when units were served only when they matched the question well (bm25 at most -28, up to 5), the agent answered 89/147 correctly (61%; 95% CI 52% to 68%). The baseline got 80/147 (54%; 46% to 62%) and condition 1 got 90/147.**
- **Against the baseline:** 10 gained, 1 lost, exact McNemar p = 0.0117.
- **Against condition 1:** 4 gained, 5 lost, p = 1.0.
- **Verdict:** bar 2 asked for at least 90 of 147, so the condition is a miss by one question. Per the condition, it's recorded as a miss and not rerun.

The main finding is about noise, not the floor. In 22 questions every unit passed the floor, so the agent saw exactly what condition 1 showed it. 4 of those 22 changed between the two runs. Run-to-run variation on this set is about as large as the effect the floor was meant to remove.

## The condition (dpelezo/kfaas#10, written before the code and runs)

1. Both runs complete. **Met:** agent 150 of 150, judge 147 scored with 925 of 925 calls answered.
2. At least 90 of 147 correct, and gained minus lost against the baseline positive with an exact paired p < 0.05. **Not met:** 89 of 147; the p part is met at 0.0117.
3. At most 1 question that was right in the baseline is wrong now. **Met:** 1 (`q_02ba6a611006`).
4. Every pass-to-fail question explained from the run's record. **Met,** see below.

- **Where the condition is:** in [the condition comment](https://github.com/dpelezo/kfaas/issues/10#issuecomment-7882908444), plus [a correction made before the runs](https://github.com/dpelezo/kfaas/issues/10#issuecomment-7882910699).
- **What the correction said:** the paragraph introducing the units stays in the system prompt whether or not a unit is served, as in condition 1.
- **How -28 was picked:** on these same 150 tuning questions, from condition 1's traces. Of the floors tried (-20, -25, -28, -30, -35), it's the strictest that left each of condition 1's 12 gains at least one of its own units.

## The runs

| Step | Run | Result | Cost |
| --- | --- | --- | --- |
| Units (reused from condition 1, kfaas 50c68dd) | [50584796513](https://github.com/dpelezo/kfaas-gap/actions/runs/50584796513) | 2,285 units, unreviewed drafts | not spent again |
| Agent, top 10 documents + units with bm25 at most -28 | [50600018409](https://github.com/dpelezo/kfaas-gap/actions/runs/50600018409) | 150 of 150 answered, 0 errors; 66 questions got units, 84 none; 187 units served | $0.219623 |
| Judge, the baseline's | [50601316550](https://github.com/dpelezo/kfaas-gap/actions/runs/50601316550) | 147 scored; 925 calls, all OK | $0.131406 |
| Comparison with the baseline (free) | [50602505656](https://github.com/dpelezo/kfaas-gap/actions/runs/50602505656) | against evaluate run 49189602789 | — |
| Comparison with condition 1 (free) | [50602398828](https://github.com/dpelezo/kfaas-gap/actions/runs/50602398828) | against evaluate run 50589580462 | — |

**Total: $0.351029,** against an estimate of about $0.35. Each step had a $0.50 cap.

Before the run, the floor was checked on condition 1's real units with the same 150 questions. The served counts matched the offline analysis on every question: 187 units, 66 questions (#74). The run then served exactly that.

| Step | Prompt (input) tokens | Completion (output) tokens | Calls | Token budget |
| --- | --- | --- | --- | --- |
| Agent | 2,350,691 | 28,073 | 150 | 4,950,000 |
| Judge | 739,621 | 114,888 | 925 | 2,000,000 |

## Results

| | Baseline | Condition 1 (top 5 always) | Condition 2 (floor -28) |
| --- | --- | --- | --- |
| Correct | 80/147 (54%; 46% to 62%) | 90/147 (61%; 53% to 69%) | **89/147 (61%; 52% to 68%)** |
| Retrieval failures | 60 | 50 | 54 |
| Model failures | 7 | 7 | 4 |
| Replies cut at the token limit | 2 | 4 | 5 |
| Units served | — | 750 | 187 |

- **Against the baseline:**
  - right in both 79, wrong in both 57, gained 10, lost 1;
  - gains by type: basic 6, miscellaneous 2, completeness 1, project_related 1;
  - the one loss is semantic.
- **Against condition 1:** right in both 85, wrong in both 53, gained 4, lost 5.
- **Retrieval:** the same in all three runs. The gold documents in the top 10 were the same for every question (shown more 0, fewer 0).

## Every movement against condition 1

Questions are grouped by what changed in the prompt, recomputed from the units file:

| What the agent was shown, against condition 1 | Questions | Changed result |
| --- | --- | --- |
| The same prompt: all 5 units passed the floor | 22 | 4 |
| Fewer units: 1 to 4 passed | 44 | 3 |
| No units: none passed (the units paragraph still in the system prompt) | 84 | 2 |

These counts are over the 150 questions answered; 3 aren't scored.

| Question | Change against condition 1 | Units now (condition 1 had 5) | Class |
| --- | --- | --- | --- |
| `q_55de19b9250e` | lost in condition 1, right again | 0 | change: its 5 off-target units (bm25 -14 to -16) are gone |
| `q_8c95203b8cf4` | lost in condition 1, right again | 5, the same 5 | run-to-run variation: same prompt |
| `q_48f66090ab72` | gained | 5, the same 5, all its own | run-to-run variation: same prompt |
| `q_6014700807c9` | gained | 4 of its own 5 | can't be separated: one unit dropped |
| `q_5bb75ebb4b50` | lost a condition 1 gain | 5, the same 5 | run-to-run variation: same prompt |
| `q_e484e441a36c` | lost a condition 1 gain | 5, the same 5 | run-to-run variation: same prompt |
| `q_12eff55ac800` | lost a condition 1 gain | 1 of its own 5 | change is the likely cause: 4 of its own units dropped |
| `q_4eafd5eba065` | lost a condition 1 gain | 2 of its own 5 | change is the likely cause: 3 of its own units dropped |
| `q_02ba6a611006` | lost (right in baseline and condition 1) | 0 | can't be separated |

On `q_02ba6a611006` (semantic): the prompt now differs from the baseline's only by the units paragraph, and from condition 1's by the 5 off-target units being gone. The judge classifies it as a model failure. Its answer text is in the run's encrypted detail, which I didn't read for this record.

I classified these myself; nobody has reviewed the classification independently.

## What this says

- **The floor did what it was built to do mechanically.** It removed `q_55de19b9250e`'s off-target units, and that question came back. But -28 also cut own units from two of condition 1's gains, and both were lost. That trade was visible in the tuning analysis for `q_12eff55ac800` (best unit -28.85, others above -28).
- **Run-to-run variation is large on this set.** 4 of 22 identical prompts changed result, and condition 1's `q_8c95203b8cf4` loss came back with an identical prompt. One run per condition can't resolve a difference of a few questions. A follow-up should run each condition at least 3 times, or fix the provider and sampling, before trying another floor.
- **Not tuned further:** no other floor was tried after seeing these results.

## Correction to condition 1's record

[fix-units-tuning.md](fix-units-tuning.md) classified both of its losses as caused by the units. This run shows `q_8c95203b8cf4` answered correctly with the identical prompt, so that loss is better read as run-to-run variation. A note has been added there.

## Caveats

- One run per condition; different providers answered calls within each run.
- The floor was chosen on the questions it was scored on.
- The units are unreviewed drafts.
- The 5 cut replies weren't matched to the moved questions: the per-question traces are in the encrypted artifact.
