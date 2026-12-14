# T2 on the tuning split: most failures are retrieval

**Reading: 60 of the 67 failed answerable questions failed at retrieval, 90% (95% CI 80% to 95%).** The prediction recorded before any run ("more than half") held. This is the tuning split: the plan's held-out reading comes once, later.

- Agent: run [49186609528](https://github.com/dpelezo/kfaas-gap/actions/runs/49186609528). Baseline agent, keyword top-10, DeepSeek V4.1 Flash, all 150 tuning questions, `complete: true`, $0.071904. 2 replies were cut off at the 800-token answer limit and were not JSON, but were still answered.
- Judge: run [49189602789](https://github.com/dpelezo/kfaas-gap/actions/runs/49189602789). The benchmark evaluator with Claude Haiku 5.5 (T0's winner), `--no-correction`. 924 calls, all OK, all to and from Haiku; 731,427 input and 120,100 output tokens; $0.133193.
- Causes: `bench/scorer/causes.py`, rules from `bench/plan.md`. 3 High Level questions excluded, so 147 scored.

## Results

- Correct: 80/147 (54%; 95% CI 46% to 62%).
- Failed: 67, all answerable. Retrieval 60 (a gold document wasn't in the top 10), model 7 (every gold document retrieved, still wrong). No Info Not Found question failed, so there are no missing-knowledge failures.

| Question type | Retrieval share of failures (95% CI) |
| --- | --- |
| semantic | 23/26 (88%; 71% to 96%) |
| basic | 20/23 (87%; 68% to 95%) |
| project_related | 10/10 (100%; 72% to 100%) |
| completeness | 3/3 (100%; 44% to 100%) |
| constrained | 3/3 (100%; 44% to 100%) |
| miscellaneous | 1/2 (50%; 9% to 91%) |
| conflicting_info, intra_document_reasoning | no failures |

`t2-tuning.summary.json` is `causes.py`'s summary as printed in the run log (counts only, no text).

## What it means for the gap detector

With this baseline, 9 out of 10 failures look like gaps to someone reading the answers, but the facts are in the corpus: the agent didn't retrieve them. A detector that reports "missing knowledge" for these would be wrong most of the time. T1 measures whether the detector tells retrieval from model failures, against these causes.

## Caveats

- One agent run and one judge run. The judge agreed with the owner on 46 of 50 in T0, so some verdicts here will differ from a human's.
- "Retrieval" means at least one gold document missing from the top 10. A question with several gold documents can fail at retrieval with some of them retrieved.
