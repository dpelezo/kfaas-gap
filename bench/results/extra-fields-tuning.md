# 5 extra title-and-path files on tuning: more gold shown, answers within noise

**Reading: 84/147 correct (57%; 95% CI 49% to 65%) against the baseline's 80/147 (54%; 95% CI 46% to 62%).** Question by question, 10 were gained and 6 lost (exact McNemar p = 0.454), so the net +4 isn't distinguishable from run-to-run variation. The change did what it was built to do at retrieval: 17 questions were shown more of their gold documents and none fewer. Most of the losses were the model getting a question wrong with every gold document in front of it.

This is the tuning split, and one run per side. It's exploratory: no pass condition was set for answers before the run.

- Agent: run [49574540821](https://github.com/dpelezo/kfaas-gap/actions/runs/49574540821) on cd58672. Baseline agent with `extra_fields: 5`: keyword top 10, plus the first file of each of up to 5 new documents from the title-and-path index (#52). DeepSeek V4.1 Flash, all 150 tuning questions, `complete: true`. 3,438,099 prompt and 33,128 completion tokens, $0.096589. **11 replies stopped at the 800-token answer limit** (the baseline had 2), and 11 weren't the requested JSON but were still answered.
- Judge: run [49577628476](https://github.com/dpelezo/kfaas-gap/actions/runs/49577628476). Claude Haiku 5.5, as in T2. 925 calls, all OK, all to and from Haiku; 808,497 input and 114,880 output tokens; $0.13829.
- Comparison: run [50387159919](https://github.com/dpelezo/kfaas-gap/actions/runs/50387159919) (`compare.yml`, free), against the baseline's agent run 49186609528 and evaluation 49189602789 ([T2 on tuning](t2-tuning.md)).

## Results

| | Baseline | 5 extra files |
| --- | --- | --- |
| Correct | 80/147 (54%; 46% to 62%) | 84/147 (57%; 49% to 65%) |
| Retrieval failures | 60 | 49 |
| Model failures | 7 | 14 |

| Question by question | Count |
| --- | --- |
| Right in both | 74 |
| Wrong in both | 57 |
| Gained | 10 |
| Lost | 6 |

Moves between outcomes:

| Before → after | Count |
| --- | --- |
| retrieval → correct | 9 |
| model → correct | 1 |
| correct → model | 5 |
| correct → retrieval | 1 |
| retrieval → model | 3 |

By type, gains came from project_related (3), basic, constrained and miscellaneous (2 each) and completeness (1). Losses came from basic (3), semantic (2) and conflicting_info (1). Semantic questions gained none, which fits the free experiment: titles and paths don't help them ([fields-tuning.md](fields-tuning.md)).

`extra-fields-tuning.json` holds the run settings, token use, the evaluation's causes summary and the full comparison, with opaque question IDs only.

## Explaining the movements

- **Gains, mostly caused by the change:** 9 of the 10 were retrieval failures that became correct. Retrieval failure means a gold document was missing from what the agent saw, and 17 questions were shown more gold documents than before. The tenth gain (model → correct) was a question whose gold was already shown: run-to-run variation.
- **Losses, not caused by cut replies:** 5 of the 6 lost questions moved from correct to a model failure, and 8 questions became new model failures in all. When this file was first written (#58), two explanations fitted: the extra files distracting the model, or replies cut at the token limit (11, against 2 before). The comparison rerun with the cut flag (#57) rules out the second, see below. What's left is the extra context, or run-to-run variation, which one run per side can't separate.
- **The one correct → retrieval loss** can't come from the change, since no question was shown fewer gold documents. It is run-to-run variation in the model or the judge.

## Replies cut at the token limit

*Added after the first version of this file (#58), which left this open.* Comparison run [50409731956](https://github.com/dpelezo/kfaas-gap/actions/runs/50409731956) on 02ac98c, with each agent run's traces (`compare_runs --traces`, #57). A reply counts as cut when its answer generation stopped with `finish_reason` "length".

| Group | Cut replies |
| --- | --- |
| All compared questions, baseline | 2/147 |
| All compared questions, 5 extra files | 11/147 |
| Lost | 0/6 |
| Gained | 2/10 |
| Model failures after | 0/14 |
| New model failures | 0/8 |
| Model failures before (baseline) | 0/7 |

- **No model failure, in either run, had a cut reply.** The cut replies don't explain the losses, so a higher answer-token limit isn't the next test.
- Two cut replies were among the gains: a cut reply is still answered, and here the answer was judged correct.
- Each run has 3 traces outside the comparison, the High Level questions the evaluation doesn't score. 11 cut matches the agent's own summary.

## Caveats

- One agent run and one judge run per side. The judge agreed with the owner on 46 of 50 in T0.
- The extra files lengthen every prompt (3,438,099 prompt tokens over 150 calls), so the context changed along with the documents shown.
