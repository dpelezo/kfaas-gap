# Reflection step on tuning: MISS by one question

**Reading: 87/147 correct (59%; 95% CI 51% to 67%), against the bar of at least 88/147 fixed in #60 before the run. A miss.** It's recorded as a miss: the prompt isn't tuned and rerun, and nothing runs on held-out. Against the baseline (80/147; 54%; 95% CI 46% to 62%), 8 questions were gained and 1 lost, with an exact McNemar p of 0.0391. That wasn't the preregistered measure, and it is one run per side, so it doesn't show that the step works.

- Agent: run [50425854668](https://github.com/dpelezo/kfaas-gap/actions/runs/50425854668) on b68dc5d (#61). Baseline agent with `reflect: true`: a draft over the keyword top 10, one reflection call with the prompt fixed in #60, and, when that writes a query, up to 5 more documents and a second answer. DeepSeek V4.1 Flash, all 150 tuning questions, `complete: true`, 0 errors.
  - 361 calls; 6,114,758 prompt and 45,645 completion tokens of a 12,000,000 budget; **$0.547802**.
  - Reflection wrote a query for **61** questions and an empty one for 89. Every query added the full 5 documents (305 in all), and no reflection failed to return JSON.
  - 6 replies stopped at the 800-token limit (the baseline had 2), and all 6 weren't the requested JSON.
- Judge: run [50427666306](https://github.com/dpelezo/kfaas-gap/actions/runs/50427666306). Claude Haiku 5.5, requested and replied. 925 calls, all OK; 764,658 input and 115,170 output tokens; $0.134051.
- Comparisons (`compare.yml`, free, with `--traces`): against the baseline, run [50428977550](https://github.com/dpelezo/kfaas-gap/actions/runs/50428977550); against the extra-files run ([extra-fields-tuning.md](extra-fields-tuning.md)), run [50429099811](https://github.com/dpelezo/kfaas-gap/actions/runs/50429099811).

## Results

| | Baseline | 5 extra files | Reflection |
| --- | --- | --- | --- |
| Correct | 80/147 (54%; 46% to 62%) | 84/147 (57%; 49% to 65%) | 87/147 (59%; 51% to 67%) |
| Retrieval failures | 60 | 49 | 55 |
| Model failures | 7 | 14 | 5 |
| Replies cut at 800 tokens | 2 | 11 | 6 |
| Agent cost | — | $0.096589 | $0.547802 |

| Question by question | Against the baseline | Against 5 extra files |
| --- | --- | --- |
| Right in both | 79 | 78 |
| Wrong in both | 59 | 54 |
| Gained | 8 | 9 |
| Lost | 1 | 6 |
| Exact McNemar p | 0.0391 | 0.607 |
| Shown more gold / fewer | 4 / 0 | 3 / 16 |

Moves against the baseline: retrieval → correct 5, model → correct 3, correct → retrieval 1, retrieval → model 1. The gains by type were project_related 3, and basic, completeness, constrained, miscellaneous and semantic 1 each; the one loss was conflicting_info. None of the 8 gains or 5 model failures had a cut reply.

`reflect-tuning.json` holds the settings, the agent's summary, the judge's report, the causes summary and both comparisons, with opaque IDs only.

## Explaining the movements (against the baseline)

- **More gold shown, at most 4 gains:** 4 questions were shown more gold documents than before. 5 moved from retrieval failure to correct, so at least one of those was judged correct without every gold document shown.
- **Model → correct, 3:** the baseline had already shown every gold document for these. The comparison can't say whether reflection replaced their answer, or whether they are run-to-run variation in the draft. 89 drafts were kept as final, and each is a fresh answer with the baseline prompt.
- **The one loss (correct → retrieval)** can't come from fewer documents, since none were shown fewer: run-to-run variation.
- **Fewer model failures than with the extra files (5 against 14):** most questions kept a 10-file context, since 89 of 150 drafts were final. Against the extra-files run, 7 questions moved from model failure to correct.

## What it says about reflection

- **It searched rarely.** Only 61 of 150 reflections named a missing fact, although 60 of the baseline's 67 failures are retrieval failures. The model mostly judged its documents sufficient.
- **Its searches rarely found gold.** 61 queries and 305 added documents showed more gold for only 4 questions, while the title-and-path files showed more gold for 17 ([extra-fields-tuning.md](extra-fields-tuning.md)).
- These are where a different condition would start. Any such change is a new condition with its own bar, not a rerun of this one.

## Cost

Each token cost about 3 times what the extra-files run paid: $0.090 per million against $0.028. The extra-files run sent all 150 calls to one provider (Relace 150). This run spread 361 calls over 11 providers: Relace 117, River 112, CoreWeave 56, DeepInfra 18, DigitalOcean 16, Wafer 13, Cohere 12, InferenceNet 8, Alibaba 6, Makora 2 and Fireworks 1. The run records only one total cost, so the higher price is observed alongside the provider mix, not shown to come from it.

## Caveats

- One run per side, on tuning. Held-out has already been seen, so all of this is exploratory.
- The judge agreed with the owner on 46 of 50 in T0.
