# T1 through the MCP server, on tuning: MISS at the tuning gate

**Reading: the method `kfaas-gap mcp` ships, with Claude Haiku 5.5 as the assistant, named the true cause of 20 of 67 failures, 30% (95% CI 20% to 42%). The gate to run held-out was 47 of 67, set before the run ([bench/plan.md](../plan.md), "T1 through the MCP server"). The T1 detector named 52 of 67 on the same failures. Held-out isn't run, and this is recorded as a miss: not rerun, and nothing is tuned against it.**

- Run [52388426830](https://github.com/dpelezo/kfaas-gap/actions/runs/52388426830) on 8a80ff8: `detect-mcp.yml`, paid tuning, at the limits #106 fixed: 19 tool calls a conversation, 54,000,000 tokens, $1.40, automatic prompt caching.
- It diagnosed the failures of agent run 49186609528, judged by evaluate run 49189602789, the inputs T1's tuning runs used.
- 68 diagnosed, `complete: true`, none unfinished, no budget stop; 67 scored.
- 280 model calls, 9,390,670 prompt and 62,837 completion tokens, **$0.544539**. The calls were spread over five providers by price.
- Per failure: 4.1 tool calls on average, 8 at most.
- The session code was as tagged in v0.1.0, checked before the run.
- Breakdown run [52405808136](https://github.com/dpelezo/kfaas-gap/actions/runs/52405808136) (`t1-mcp-rows.yml`, free). It checked that this run and T1's run [49432028295](https://github.com/dpelezo/kfaas-gap/actions/runs/49432028295) logged the same agent and evaluate runs. It also checked that this run read that agent run's traces (`f5e9be2a764e…`) and that both scored the same 67 failures with the same true causes.
- Before it, two free dry runs ([52065689790](https://github.com/dpelezo/kfaas-gap/actions/runs/52065689790), [52068289505](https://github.com/dpelezo/kfaas-gap/actions/runs/52068289505)) measured the longest legal path.

## Results

| | T1 detector (49432028295) | Through the MCP server | Gate |
| --- | --- | --- | --- |
| Causes right | 52/67 (78%; 66% to 86%) | 20/67 (30%; 20% to 42%) | at least 47 |

By true cause, what the MCP session said:

| True → MCP | Count | Outcome |
| --- | --- | --- |
| retrieval → retrieval (right) | 14 | labelled |
| retrieval → model | 24 | labelled |
| retrieval → missing knowledge | 18 | labelled |
| retrieval → none | 4 | the last report was refused |
| model → model (right) | 6 | labelled |
| model → missing knowledge | 1 | labelled |

Question by question, against the T1 detector: **17 right in both, 3 gained, 35 lost, 12 wrong in both.**

- **The 35 lost:** retrieval called model 19, called missing knowledge 12, and none 4. The T1 detector called all 35 retrieval.
- **The 3 gained:** 2 retrieval failures the T1 detector called model, and 1 model failure it called retrieval.
- **The 12 wrong in both:** both called missing knowledge for 5 retrieval failures and for 1 model failure; both called model for 5 retrieval failures; and for 1 retrieval failure, the MCP session said missing knowledge while the T1 detector said model.

By question type (totals only): basic 10/23, semantic 5/26, project related 2/10, completeness 1/3, constrained 1/3, miscellaneous 1/2. The types are small, and the intervals are in `t1-mcp-tuning.json`.

`t1-mcp-tuning.json` holds the run's summary and settings, the comparison, and the gained and lost questions by opaque ID.

## What the run shows

- **Most misses name the agent's own pages as the answer.** In all 24 retrieval failures called model, the assistant named only passages from pages the agent retrieved: one passage for 10 of them, up to ten for the rest. True cause retrieval means at least one gold document wasn't retrieved (bench/plan.md), so the answer key needs a page the agent never had. The session's rule turned what the assistant named into "the agent had it" all the same. Some named passages may come from a gold document the agent did retrieve, when a question has several. The record doesn't say which document a named passage came from, so the passages aren't shown to be non-gold. These conversations were short, 2.9 tool calls on average, so the assistant usually named a passage soon after its first look.
- **The rest named nothing.** All 18 retrieval failures called missing knowledge named no passage, after 5.4 tool calls on average. The record doesn't say whether the keyword extra search never surfaced a gold document or the assistant saw one and passed over it: details hold passage labels, not document IDs. Keyword-only search, the setting chosen for this condition, is one possible reason. It isn't shown.
- **4 conversations ended on a report the server refused** (5 to 7 tool calls), so they count as wrong.
- **The limits weren't the problem.** No conversation reached the 19-call limit, the run used 17% of its token cap and 39% of its dollar cap, and nothing was unfinished.

## What it means

On real failures, an assistant that reads the evidence and names passages does far worse than the T1 detector at telling search failures apart. It's too ready to accept a passage from a page the agent already had. The 15 of 15 on the planted test ([examples/broken-agent](../../examples/broken-agent)) doesn't carry over to this benchmark.

What this points to, as work to try on tuning under a new condition with its own bar, never on held-out:

- a check on a named passage before it counts as the answer, as T1's quote experiment tried for the detector ([t1-quotes-tuning.md](t1-quotes-tuning.md));
- vector search in the extra search;
- recording document IDs for named passages, so a miss like the 18 can be split into search and judgment.

## Caveats

- One run, on tuning, with one assistant model (Claude Haiku 5.5) in a minimal harness. The result measures that, not the product with a user's own assistant, which may be a larger model.
- The true causes are document-level: a passage can state the answer without being in a gold document. The T1 detector has the same caveat: 34 of its answered verdicts rest on evidence citing no gold document ([t1-tuning.md](t1-tuning.md)).
- The two runs differ in more than the method: the T1 detector had keyword plus vector search and a checker prompt tuned on this split; the MCP session had keyword search only and its v0.1.0 instructions.
- The breakdown's provenance checks ran in the workflow. The T1 detector's artifacts don't record traces of their own.
