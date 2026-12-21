# Drafting that keeps exact values: PASS

**Result: with the prompt from dpelezo/kfaas#23, drafting kept 3,557 of the 5,022 exact-looking values in the sections it was sent (70.8%), against 2,670 (53.2%) for the old prompt on the same documents.**
- **Units without support:** fewer kept units had words not found in their evidence (73.4% against 78.3%).
- **Size:** kept units grew from 2,285 to 3,065.
- **What this shows and doesn't:** it measures drafting, not answers. Whether the agent answers better with these units is a separate test, not yet run.

## The condition

It was written before the run on dpelezo/kfaas#10. Its baseline and one bar were corrected before the run, after review found faults in the measure.

| Bar | Result |
| --- | --- |
| The run completes; all 39 failures that cite documents get units | Met: complete, 39 of 39 |
| `specifics_kept_share` at least 0.65 | Met: 0.7083 |
| `flagged_share` at most 0.83 | Met: 0.7341 |
| At most 4,570 kept units | Met: 3,065 |

## The runs

| | Old prompt | New prompt |
| --- | --- | --- |
| Run | [50584796513](https://github.com/dpelezo/kfaas-gap/actions/runs/50584796513), kfaas 50c68dd | [50716851361](https://github.com/dpelezo/kfaas-gap/actions/runs/50716851361), kfaas b559a29 (#23) |
| Documents / sections sent | 65 / 270 | 65 / 270 |
| Exact values kept | 2,670 / 5,022 (53.2%) | 3,557 / 5,022 (70.8%) |
| Units with words not in their evidence | 78.3% | 73.4% |
| Kept units | 2,285 | 3,065 |
| Cost | $0.097 | $0.148 (cap $0.25) |

- **Same inputs for both:** detect run 50571786211, agent run 49186609528, and model `deepseek/deepseek-v4.1-flash`.
- **How the old run was scored:** with the same `specifics_kept` function, offline, on its units and the local corpus. It found the same 270 sections and 5,022 values the new run counted.
- **New run tokens:** 416,296 prompt and 379,750 completion. 58 replies were cut at the token limit, 56 parts were split and resent, and 2 were retried with more room. All ended usable.

## Caveats

- `specifics()` is a rough net: it counts some names that aren't values and misses values written as words.
- A kept value means a unit states the value, not that the unit is right about it.
- The units are unreviewed drafts.
- This is one run.
