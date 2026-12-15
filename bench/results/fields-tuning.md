# Where gold documents are lost, and whether titles and paths help (tuning, free)

Run on 2026-12-15 with `bench/scorer/fields.py` over the full keyword index (511,962 files) and the 150 tuning questions, 141 of them with gold documents. Scorer side, keyword search only, no model calls. Run locally: the split comes from the fixed seed, so the local tuning set is the one CI uses. Counts are in [`fields-tuning.json`](fields-tuning.json). A question counts when every one of its gold documents is in the top N documents.

The baseline is the benchmark agent's search: BM25 over title and text with the title weighted 2.0, top 10 documents, each cut to 1,500 words. Its count of 74 matches the earlier CI reach run (keyword, ranks 1 to 10: 74).

## Where the gold documents are lost

Of the 232 gold documents, at the agent's depth of 10:

| Stage | Gold documents |
| --- | --- |
| Not in the index | 0 |
| Not in the top 200 | 45 |
| Ranked 11 to 200 | 61 |
| Shown to the agent | 126 |

Only 2 of the 126 shown were cut at 1,500 words before a gold answer fact that the full file states. Cutting documents isn't the problem. Ranking is: 106 gold documents never reach the agent, 61 of them within the top 200.

## One change at a time

| Variant | Top 10 | Top 50 | Top 100 |
| --- | --- | --- | --- |
| Baseline | 74 (52%; 44% to 61%) | 91 (65%; 56% to 72%) | 99 (70%; 62% to 77%) |
| Title weight 5 | 73 (+0, −1) | 92 (+1, −0) | 101 (+2, −0) |
| Title weight 10 | 72 (+0, −2) | 94 (+3, −0) | 99 (+2, −2) |
| Title and path only | 37 (+8, −45) | 52 (+12, −51) | 59 (+11, −51) |
| Baseline fused with title and path (RRF) | 69 (+8, −13) | 101 (72%; 64% to 78%; +14, −4) | 107 (76%; 68% to 82%; +11, −3) |

Gains and losses are per question, against the baseline. Intervals are 95% Wilson intervals over 141.

- **Weighting the title more doesn't help.** It moves 1 to 3 questions either way.
- **Paths find what the body search misses.** 285,605 of the 511,962 files are Slack threads whose title is only the channel name, while the path names the topic. The title-and-path search alone gets 8 questions to the top 10 that the baseline doesn't.
- **Fusion helps deeper pools but hurts the top 10.** At 50 it gains 14 and loses 4. At 10 it loses 13 for its 8 gains.
- **Semantic questions get nothing from any of these.** The baseline has every gold document in the top 10 for 15 of 38. The title-and-path search alone has 0, and fusion has 13. These questions need vectors or rewritten queries, not more fields.

## Adding documents to the agent's context

Keeping the baseline's top 10 and adding the title-and-path search's first N documents that aren't already shown can only gain questions. It also shows more documents, which is a second factor (prompt length), so it is reported apart.

| Documents shown | Questions with every gold document | Gained |
| --- | --- | --- |
| Top 10 (baseline) | 74 (52%; 44% to 61%) | – |
| Top 10 + 2 (12 on average) | 79 (56%; 48% to 64%) | 5 |
| Top 10 + 3 (13) | 79 (56%; 48% to 64%) | 5 |
| Top 10 + 5 (15) | 84 (60%; 51% to 67%) | 10 |

## What it points to (to try on tuning)

1. **The agent:** its top 10 plus 5 documents from a title-and-path search. Retrieval gains 10 questions here. Whether answers improve needs one paid tuning agent run, because more documents can also distract the model.
2. **The detector's deeper search:** fuse the title-and-path search into its pool of 50. In CI, measure this together with the vector search, which this local run can't reach.
3. **Semantic questions:** a capped HyDE or query-rewrite test, as planned, because lexical fields don't reach them.

## Not verified

- One run. Keyword search is deterministic, so a rerun gives the same counts.
- Retrieval only: no answers were generated or judged.
- Vector search and the detector's hybrid pool weren't measured here, because the vectors are in CI.
- Held-out wasn't read.
