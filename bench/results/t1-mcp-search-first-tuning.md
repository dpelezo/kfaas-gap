# T1 through the MCP server, search first, on tuning: MISS at the tuning gate

**Reading: with the extra search required before the session may say "the agent had it", the MCP session named the true cause of 26 of 67 failures, 39% (95% CI 28% to 51%). The gate to run held-out was 47 of 67, set before the run ([bench/plan.md](../plan.md), the second condition). The first condition named 20 of 67 on the same failures, and the T1 detector 52. Held-out isn't run, and this is recorded as a miss: not rerun, and nothing is tuned against it.**

- Run [52475511081](https://github.com/dpelezo/kfaas-gap/actions/runs/52475511081) on ebb2735: `detect-mcp.yml`, condition `mcp-search-first`, paid tuning, at the limits #114 fixed: 19 tool calls a conversation, 54,000,000 tokens, $1.40, automatic prompt caching.
- The session code was as frozen at 2dc9858 (#113), checked before the run. It was the first paid run in this condition's tuning chain.
- It diagnosed the failures of agent run 49186609528, judged by evaluate run 49189602789, the inputs of the first condition and of T1's tuning runs.
- 68 diagnosed, `complete: true`, none unfinished, no budget stop; 67 scored.
- 378 model calls, 14,254,896 prompt and 82,658 completion tokens, **$0.690185**, spread over five providers by price.
- Per failure: 5.5 tool calls on average, 10 at most.
- Breakdown run [52481799434](https://github.com/dpelezo/kfaas-gap/actions/runs/52481799434) (`t1-mcp-rows.yml`, free), against T1's run [49432028295](https://github.com/dpelezo/kfaas-gap/actions/runs/49432028295), with the same provenance checks as the first condition's. The comparison with the first condition joins this breakdown with its breakdown, [52405808136](https://github.com/dpelezo/kfaas-gap/actions/runs/52405808136), by opaque ID. The same 67 failures carry the same true causes in both.

## Results

| | T1 detector | First condition | Search first | Gate |
| --- | --- | --- | --- | --- |
| Causes right | 52/67 (78%; 66% to 86%) | 20/67 (30%; 20% to 42%) | 26/67 (39%; 28% to 51%) | at least 47 |

By true cause, what the session said:

| True → MCP | First condition | Search first |
| --- | --- | --- |
| retrieval → retrieval (right) | 14 | 20 |
| retrieval → model | 24 | 15 |
| retrieval → missing knowledge | 18 | 20 |
| retrieval → none (last report refused) | 4 | 5 |
| model → model (right) | 6 | 6 |
| model → missing knowledge | 1 | 1 |

Question by question, against the first condition: **16 right in both, 10 gained, 4 lost, 37 wrong in both.**

- **The 10 gained** are all retrieval failures, now called retrieval: 6 the first condition called model, 3 missing knowledge, and 1 a refused report.
- **The 4 lost** are retrieval failures the first condition called right: 3 now called missing knowledge, and 1 model.
- **The 37 wrong in both:** model in both for 13 retrieval failures, missing knowledge in both for 14, refused in both for 3, and 7 that moved between wrong causes.

Against the T1 detector: 22 right in both, 4 gained, 30 lost, 11 wrong in both.

By question type (totals only): basic 11/23, semantic 7/26, project related 3/10, constrained 3/3, completeness 1/3, miscellaneous 1/2. The intervals are in `t1-mcp-search-first-tuning.json`, with the run's summary, settings and the moved questions by opaque ID.

## What the run shows

This condition records the corpus documents the assistant was shown and named, so each miss can now be split into search and judgment. The breakdown gives counts only, never gold IDs.

| True retrieval, called | Count | Gold document never shown | Gold shown, not named | Gold named |
| --- | --- | --- | --- | --- |
| retrieval (right) | 20 | 7 | 0 | 13 |
| model | 15 | 8 | 1 | 6 |
| missing knowledge | 20 | 19 | 1 | 0 |
| none (refused) | 5 | 2 | 3 | 0 |

- **Most misses are search.** In 29 of the 40 wrong retrieval failures (8 + 19 + 2), the assistant was never shown any gold document: neither the agent's pages nor the extra search held one. No judgment by the assistant could have named one.
- **Requiring the search cut "the agent had it" from 24 to 15,** and 6 of the 10 gains were failures the first condition called model. Each gain is now labelled retrieval, which the rule gives only when a named passage comes from the extra search. That is the change's mechanism. Whether each gain is only that, and not also run-to-run variation, one run can't separate.
- **6 of the 15 still called model named a gold document,** from the agent's own pages. True cause retrieval means at least one gold document wasn't retrieved. These questions have several, the agent had one of them, and the session's rule calls that "the agent had it". This is a definition gap between the session's rule and the answer key, not a search miss.
- **The 4 lost aren't explained by the change.** The change only refuses naming the agent's pages before the extra search. 3 of the lost now named nothing after a search that showed no gold document. The first condition's search had found a passage it named for them. The 4th named the agent's pages after the required search. They're read as run-to-run variation, which one run per condition can't confirm.
- **7 of the 20 right had no gold document shown.** The rule called them retrieval because the assistant named a passage from the extra search, from a page the answer key doesn't list. They count as right, for a reason the answer key doesn't support.
- **The limits weren't the problem.** No conversation passed 10 tool calls of the 19 allowed. The run used 26% of its token cap and 49% of its dollar cap, and nothing was unfinished.

## What it means

Requiring the search helps a little. But the session's extra search rarely reaches a gold document the agent missed, so its causes can't come close to the T1 detector's. That detector searched with keywords and vectors. Next, tried on tuning under a new condition with its own bar, never on held-out:

- **vector search in the extra search,** aimed at the 29 failures where no gold document was ever shown;
- **a rule for questions with several documents,** so a passage from a retrieved gold document doesn't settle a question that needs another one the agent missed. That's the 6.

## Caveats

- One run per condition, on tuning, with one assistant model (Claude Haiku 5.5) in a minimal harness. The 6-question difference between conditions is within run-to-run reach: the intervals overlap.
- This condition was designed after the first condition's tuning result, so tuning isn't fresh for it (bench/plan.md).
- The true causes are document-level: a passage can state the answer without being in a gold document, as the 7 right with no gold shown suggest.
- The comparison with the first condition joins two breakdowns by opaque ID, here, rather than in one workflow run.
