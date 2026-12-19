# T1 on tuning with quote-and-verify: MISS on both parts of the bar

**Reading: with every citation needing a quote that code finds in the document (#64), the detector named the true cause of 48 of 67 failures, 72% (95% CI 60% to 81%), against 52/67 without quotes. 42 answered verdicts cite no gold document, against 34.** The bar, fixed in #65 before any run with quotes, was at least 52 right and fewer than 34. Both parts missed. It's recorded as a miss: not rerun, and the quotes prompt isn't tuned against this result.

- Run [50437737838](https://github.com/dpelezo/kfaas-gap/actions/runs/50437737838) on 24ac579: `detect.yml` with `quotes: true`, checker Claude Haiku 5.5, keyword top 50 + vector top 50, no reranker, 100 read, token budget 12,000,000. It diagnosed failures of agent run 49186609528, judged by evaluate run 49189602789, the same inputs as the run without quotes, [49432028295](https://github.com/dpelezo/kfaas-gap/actions/runs/49432028295) ([t1-tuning.md](t1-tuning.md)).
- 68 diagnosed, `complete: true`, 0 errors; 67 scored. 279 calls, 7,027,473 prompt and 63,751 completion tokens, **$0.734623**.
- A 10-failure probe before it, run [50434531635](https://github.com/dpelezo/kfaas-gap/actions/runs/50434531635), cost $0.099528 (not scored).

## Results

| | Without quotes | With quotes | Bar |
| --- | --- | --- | --- |
| Causes right | 52/67 (78%; 66% to 86%) | 48/67 (72%; 60% to 81%) | at least 52 |
| Answered verdicts citing no gold document | 34 | 42 | fewer than 34 |

By true cause and detector cause:

| True → detector | Without quotes | With quotes |
| --- | --- | --- |
| retrieval → retrieval (right) | 47 | 42 |
| retrieval → model | 8 | 13 |
| retrieval → missing knowledge | 5 | 5 |
| model → model (right) | 5 | 6 |
| model → retrieval | 1 | 1 |
| model → missing knowledge | 1 | 0 |

`t1-quotes-tuning.json` holds the detector's summary and the breakdown summary from `bench/scorer/t1_rows.py`, with no per-question rows.

## What the run shows

- **Verified quotes don't stop lenient verdicts.** Only 6 citations had their quote dropped across 272 checks. But retrieval failures called model with the gold never shown rose from 3 to 10. The checker quoted real words from documents that don't hold the answer. Code can check that the words are there, not that they answer the question.
- **The completeness check often didn't count.** 16 of its replies named documents in a form that counts for nothing (the problem line "named ids it wasn't shown as new, or not as a list"), most likely bare IDs instead of `{document_id, quote}`. Each leaves a model verdict standing that the check would have turned into retrieval. That fits the 5 extra retrieval → model, but one run per condition can't separate it from run-to-run variation.
- **31 check replies weren't the requested JSON** (11 retrieved, 18 deeper, 2 completeness). The run without quotes records no problem counts in its breakdown, so there's no same-measure comparison. Raw replies aren't kept, so whether the 600-token reply limit cut any is unknown.

## What it means

A quote check is a floor: the detector can't cite words that aren't there. It isn't a test of relevance. Whether the quoted words answer the question still needs a judgment, by a person in a review queue or by a separate check built for that. Any such change is a new condition with its own bar.

## Caveats

- One run per condition, 67 failures, on tuning. The earlier T1 runs varied by about ±5 questions from run to run.
