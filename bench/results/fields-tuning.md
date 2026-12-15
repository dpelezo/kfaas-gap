# Where gold documents are lost, and whether titles and paths help (tuning, free)

Run on 2026-12-15 with `bench/scorer/fields.py` over the full keyword index (511,962 files) and the 150 tuning questions, 141 of them with gold documents. Scorer side, keyword search only, no model calls. Run locally: the split comes from the fixed seed, so the local tuning set is the one CI uses. Counts are in [`fields-tuning.json`](fields-tuning.json).

A question counts when every one of its gold documents is in the top N. Top N means the first N file hits, as the agent receives them, so a document with two files in the top 10 uses two slots. This holds for every variant: fusion ranks files too. Shares carry 95% Wilson intervals over 141 questions.

The baseline is the benchmark agent's search: BM25 over title and text with the title weighted 2.0, top 10 files, each cut to 1,500 words. Its count of 74 matches the earlier CI reach run (keyword, ranks 1 to 10: 74).

## Where the gold documents are lost

Of the 232 gold documents, at the agent's depth of 10:

| Stage | Gold documents |
| --- | --- |
| Not in the index | 0 |
| Not in the top 200 | 45 |
| Ranked 11 to 200 | 61 |
| Shown to the agent | 126 |

The lexical fact check from `bench.scorer.evidence` finds a gold fact past the 1,500-word cut in only 2 of the 126 shown files. It misses paraphrased facts, so this is a lower bound, but cutting doesn't look like the main loss. Ranking does: 106 gold documents never reach the agent, 61 of them within the top 200.

## One change at a time

Gains and losses are per question, against the baseline.

| Variant | Top 10 | Top 50 | Top 100 |
| --- | --- | --- | --- |
| Baseline | 74 (52%; 44% to 61%) | 91 (65%; 56% to 72%) | 99 (70%; 62% to 77%) |
| Title weight 5 | 73 (52%; 44% to 60%; +0, −1) | 92 (65%; 57% to 73%; +1, −0) | 101 (72%; 64% to 78%; +2, −0) |
| Title weight 10 | 72 (51%; 43% to 59%; +0, −2) | 94 (67%; 59% to 74%; +3, −0) | 99 (70%; 62% to 77%; +2, −2) |
| Title only (control) | 35 (25%; 18% to 33%; +8, −47) | 47 (33%; 26% to 41%; +10, −54) | 48 (34%; 27% to 42%; +6, −57) |
| Title and path | 37 (26%; 20% to 34%; +8, −45) | 52 (37%; 29% to 45%; +12, −51) | 59 (42%; 34% to 50%; +11, −51) |
| Baseline fused with title and path (RRF) | 69 (49%; 41% to 57%; +8, −13) | 101 (72%; 64% to 78%; +14, −4) | 107 (76%; 68% to 82%; +11, −3) |

- **Weighting the title more inside the body search doesn't help.** It moves 1 to 3 questions either way.
- **A separate search over short fields finds what the body search misses.** Titles alone, in their own table, get 8 questions into the top 10 that the baseline doesn't, the same number as titles and paths together. Paths matter deeper down: 52 against 47 at 50, and 59 against 48 at 100. 285,605 of the 511,962 files are Slack threads whose title is only the channel name, and the path is where their topic shows.
- **Fusion helps deeper pools but hurts the top 10.** At 50 it gains 14 and loses 4. At 10 it loses 13 for its 8 gains.
- **No variant improves semantic questions.** The baseline has 15 of 38 (39%; 26% to 55%) at 10, and fusion has 13 (34%; 21% to 50%). Titles alone and titles with paths both reach 0.

## Adding documents to the agent's context

This keeps the baseline's top 10 and adds the title-and-path search's first file of each of up to N documents not already shown. The control adds as many of the baseline's own next hits as were added, question by question, so both show the same number of files. The baseline never ran out of hits before matching (0 questions). Neither can lose a question against the top 10 alone. Showing more files is a second factor (prompt length), so it is reported apart.

| Files shown | + Title and path (gained) | + Title only (gained) | Control: baseline's next hits (gained) |
| --- | --- | --- | --- |
| 10 + 2 (12.0 files on average) | 79 (56%; 48% to 64%; +5) | 81 (57%; 49% to 65%; +7) | 75 (53%; 45% to 61%; +1) |
| 10 + 3 (13.0) | 79 (56%; 48% to 64%; +5) | 81 (57%; 49% to 65%; +7) | 75 (53%; 45% to 61%; +1) |
| 10 + 5 (15.0) | 84 (60%; 51% to 67%; +10) | 82 (58%; 50% to 66%; +8) | 77 (55%; 46% to 63%; +3) |

Against 74 (52%; 44% to 61%) for the top 10 alone, five extra slots gain 10 questions from the title-and-path search, 8 from titles alone and 3 from the baseline's own next hits. With two extra slots, titles alone do slightly better (7 against 5). The gaps between the two short-field searches are 2 questions, well inside the intervals.

## What it points to (to try on tuning)

1. **The agent:** its top 10 plus 5 files from a title-and-path search. Retrieval gains 10 questions here, the most of any setting measured. Whether answers improve needs one paid tuning agent run, because more documents can also distract the model.
2. **The detector's deeper search:** fuse the title-and-path search into its pool of 50, measured in CI together with the vector search.
3. **Semantic questions:** these variants show no lift. The capped HyDE or query-rewrite test already planned is the next candidate, but it is unmeasured.

## Not verified

- One run. Keyword search is deterministic, so a rerun gives the same counts.
- Retrieval only: no answers were generated or judged.
- Vector search and the detector's hybrid pool weren't measured here, because the vectors are in CI.
- Held-out wasn't read.
