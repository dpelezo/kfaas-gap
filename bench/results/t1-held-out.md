# T1 and T2 on held-out: T1 fails, T2 holds

**T1: FAIL. The gap detector named the true cause of 81 of 140 held-out failures, 58% (95% CI 50% to 66%), against a pass mark of at least 70% with a lower bound of at least 60%.** On tuning, the same condition scored 52/67 (78%; 66% to 86%). **T2 holds: 113 of 140 held-out failures are retrieval failures, 81% (95% CI 73% to 86%), against the prediction "more than half".**

This is the one held-out run of the condition fixed in `bench/plan.md` ("T1 on held-out"), all three runs on main at 6ff057d. It is recorded as a miss and is not re-run.

## The runs

| Step | Run | Result | Cost |
| --- | --- | --- | --- |
| Baseline agent, 350 held-out questions (DeepSeek V4.1 Flash) | [49440961511](https://github.com/dpelezo/kfaas-gap/actions/runs/49440961511) | 350 answered, no errors; 13 replies stopped at the token limit | $0.162361 |
| Evaluator, judge Claude Haiku 5.5 | [49462965836](https://github.com/dpelezo/kfaas-gap/actions/runs/49462965836) | 342 scored, 202 correct (59%; 95% CI 54% to 64%); 2,011 calls, all answered by Haiku 5.5; bound to the agent run's answers | $0.287091 |
| Gap detector, checker Claude Haiku 5.5 | [49466820793](https://github.com/dpelezo/kfaas-gap/actions/runs/49466820793) | 145 diagnosed (140 scored), no errors; 628 calls, 15,571,711 prompt and 71,035 completion tokens | $1.592689 |
| Breakdown and evidence check (free) | [49470947788](https://github.com/dpelezo/kfaas-gap/actions/runs/49470947788) | | |

Held-out total: $2.042141.

The counts narrow by rule, as on tuning: `bench/scorer/causes.py` leaves out High Level questions (no gold documents) and questions on the disputed list, so 342 of the 350 answers are scored. The detector diagnoses every answer the evaluator judged wrong, 145; 140 of them are scored failures with an answer in the corpus, and the other 5 (`details_not_scored`) are failures the scorer leaves out by the same rule.

## T2 by question type

| Type | Retrieval failures |
| --- | --- |
| semantic | 51/56 (91%; 81% to 96%) |
| basic | 27/32 (84%; 68% to 93%) |
| project_related | 12/19 (63%; 41% to 81%) |
| completeness | 12/14 (86%; 60% to 96%) |
| constrained | 5/7 (71%; 36% to 92%) |
| intra_document_reasoning | 3/6 (50%; 19% to 81%) |
| miscellaneous | 2/5 (40%; 12% to 77%) |
| conflicting_info | 1/1 (100%; 21% to 100%) |

## T1: where the detector went wrong

| True → detector | Count |
| --- | --- |
| retrieval → retrieval (right) | 73 |
| retrieval → model | 24 |
| retrieval → missing knowledge | 16 |
| model → model (right) | 8 |
| model → retrieval | 17 |
| model → missing knowledge | 2 |

By true cause: retrieval 73/113 (65%; 55% to 73%), model 8/27 (30%; 16% to 48%).

By question type: basic 22/32 (69%; 51% to 82%), semantic 30/56 (54%; 41% to 66%), project_related 10/19 (53%; 32% to 73%), completeness 7/14 (50%; 27% to 73%), constrained 4/7 (57%; 25% to 84%), intra_document_reasoning 3/6 (50%; 19% to 81%), miscellaneous 4/5 (80%; 38% to 96%), conflicting_info 1/1 (100%; 21% to 100%).

Where the gold documents got to:

- **Model failures called retrieval (17):** in 14 the checker cited every gold document. In 13 the checker said the agent's own documents answered, and the completeness check then named a deeper document as adding a needed fact; in the other 4 the checker found the agent's documents not enough and answered from deeper ones. On tuning with Haiku, 1 of the 6 true model failures went to retrieval; on held-out, 17 of 27.
- **Retrieval failures called model (24):** in 15 no gold document was shown; the checker accepted documents the agent retrieved, which aren't gold, as enough.
- **Retrieval failures called missing knowledge (16):** in 10 no gold document was shown; in 6 gold was shown or cited and still not judged enough.
- **Right "retrieval" verdicts (73):** 36 never showed a gold document.

## Reported beside T1 (fixed before the run)

**The evidence check** (`bench/scorer/evidence.py`; whole files, not the checker's excerpts; lexical, so it misses paraphrased facts even in gold):

| Evidence | Questions | Facts found in the evidence | in the gold documents | Evidence finds none where gold finds some | Near-duplicates of gold |
| --- | --- | --- | --- | --- | --- |
| Cites a gold document | 52 | 253 of 514 | 297 of 514 | 0 | 0 |
| Cites no gold document | 70 | 28 of 267 | 123 of 267 | 39 | 0 |

As on tuning, evidence that cites no gold document states few of the facts the gold documents state, and none is a near-duplicate of a gold document.

**The detector's logged problems** (92 notes over 65 of the 140 scored failures; 67 of all 145 diagnosed): the completeness check named IDs not shown as new 47 times; replies weren't the requested JSON 44 times (deeper 23, complete 11, retrieved 10); a deeper check cited IDs it wasn't shown once.

## What it means

- The tuning result didn't hold. The completeness check, added for a pattern seen on tuning (#27), misfires on held-out: it turned 13 of the 27 true model failures into retrieval. The checker also accepts non-gold documents as answering, in both directions. Both were visible on tuning at a smaller scale; tuning on 67 failures overfitted.
- T2's prediction holds on both splits: most failures are retrieval (90% on tuning, 81% on held-out).
- Not re-run, by the plan. What the run points to is work for a new condition, tuned on tuning and run on held-out once: a completeness check that needs the added fact to be stated in the new document, evidence the checker must quote, and a check of the JSON failures (raw replies aren't kept).
