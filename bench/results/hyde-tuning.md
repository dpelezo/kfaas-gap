# HyDE on tuning: PASS at the bar, mostly what a bigger pool gives

**Reading: with HyDE added, the pool holds every gold document for 112 of 141 questions (79%; 95% CI 72% to 85%), against 107 (76%; 95% CI 68% to 82%) for keyword + vector in the same run.** That is +5 against the bar of at least 5 written before the run (#55), so it is a PASS. But the same run shows that simply making the keyword + vector pool deeper gains almost as much.

Retrieval only, no answers generated. Tuning split, one run, exploratory.

- Run [50361703063](https://github.com/dpelezo/kfaas-gap/actions/runs/50361703063) (`reach.yml`, `hyde: true`) on 097e8e6. Vectors from run 49050926700, pool 50, no rerankers.
- HyDE: one call per question to `deepseek/deepseek-v4.1-flash` for a hypothetical passage. 141 calls, 0 empty passages, 17,721 prompt and 19,726 completion tokens of a 300,000 budget, $0.010105.

## Results

| Pool | Every gold document (of 141) | At least one | Mean documents |
| --- | --- | --- | --- |
| keyword 50 + vector 50 | 107 (76%; 68% to 82%) | 119 | 94.4 |
| keyword 50 + HyDE 50 | 108 | 120 | 96.1 |
| keyword 50 + vector 50 + HyDE 50 | 112 (79%; 72% to 85%) | 124 | 132.7 |
| keyword 100 + vector 100 (no HyDE) | 111 | 122 | 187.9 |
| keyword 150 + vector 150 (no HyDE) | 115 | 126 | 281.5 |

- **HyDE is a little more efficient than a deeper pool, not a big win.** Doubling keyword + vector to 100 each gains 4 questions for about 93 more documents per question; HyDE gains 5 for about 38 more.
- **HyDE alone ranks worse than the plain vector search:** gold in its top 10 for 46 questions, against 58 for the prefixed vector search. It helps only as an addition to the pool.
- **Semantic questions (38):** every gold document in the three-way pool for 24 (63%; 95% CI 47% to 77%). The run doesn't report the keyword + vector pool by type, so there's no same-run comparison for them.

`hyde-tuning.json` is the run's `reach.json` as printed in its log (counts only).

## What it means

A depth-50 pool matters for the detector's deeper search, not the agent's top 10. HyDE earns a place there only if a cost-matched deeper pool doesn't do as well. Whether either improves answers is untested.

## Caveats

- One run. The pool-size rows were not part of the pass condition, which compared HyDE only against keyword 50 + vector 50.
