# Hybrid document search on tuning: met its rule, exactly at the bar

**Result: keyword and vector search fused put every gold document in the top 10 for 84 of 141 questions, against a bar of 84. Keyword search alone, which the agent uses today, does it for 74.**

This is retrieval only. It says the agent would see more of the right documents, not that it would answer more questions. The rule and the paid test it triggers were written first, on dpelezo/kfaas#10: [the plan](https://github.com/dpelezo/kfaas/issues/10#issuecomment-7927024264) and [the paid condition](https://github.com/dpelezo/kfaas/issues/10#issuecomment-7927424566).

## Why it was measured

The agent searches once, by keyword. Open-source RAG stacks now often combine keyword and vector search. The gain credited to drafted facts should hold on top of a stronger search, so this asks how much stronger that search would be.

## The numbers

141 tuning questions have gold documents. Each cell is the count, share and 95% interval.

| Every gold document in the top | Keyword | Vector | Hybrid | Gained / lost by hybrid | McNemar p |
| --- | --- | --- | --- | --- | --- |
| 5 | 70 (50%; 42% to 58%) | 46 (33%; 25% to 41%) | 74 (52%; 44% to 61%) | 15 / 11 | 0.557 |
| 10 | 74 (52%; 44% to 61%) | 58 (41%; 33% to 49%) | **84 (60%; 51% to 67%)** | 16 / 6 | 0.0525 |
| 20 | 77 (55%; 46% to 63%) | 66 (47%; 39% to 55%) | 94 (67%; 59% to 74%) | 18 / 1 | 0.0001 |

At least one gold document in the top 10: keyword 97 (69%; 61% to 76%), vector 75 (53%; 45% to 61%), hybrid 103 (73%; 65% to 80%).

- **Vector search alone is worse than keyword** at every depth here. The gain comes from combining them.
- **The gain grows with depth:** 4 questions at top 5, 10 at top 10, 17 at top 20.

## How to read it

- 84 is the bar, not above it. The intervals overlap, and p = 0.0525 for the paired comparison at top 10.
- The bar came from an earlier test: [5 extra title-and-path files](extra-fields-tuning.md) also reached 84, with 15 files instead of 10. Answers there moved by only +4, within run-to-run variation.

## How it was run

Reach run [50903255689](https://github.com/dpelezo/kfaas-gap/actions/runs/50903255689), commit 55e5268 (#86), with vectors from run 49050926700. The hybrid ranking is reciprocal rank fusion (k = 60) of the top 100 distinct documents of each search, with bge-small-en-v1.5 for the vectors. No model calls, no cost. Full output: [hybrid-docs-tuning.json](hybrid-docs-tuning.json).

An earlier run (50902532154) was cancelled before it gave a result. Review found that it counted files for keyword and documents for hybrid, which would have flattered hybrid.

## Not verified

- Whether answers improve. That is the paid condition.
- Other embedding models, fusion constants or depths. None were tried, so 84 isn't a tuned best.
- Held-out questions.
