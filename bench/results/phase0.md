# Phase 0 results (12 Dec 2026)

Free steps only; no model calls. Run in a 2-core, 7 GB workspace with no GPU.

| Step | Result |
| --- | --- |
| Corpus export (`tools/export_corpus.py`) | 511,962 of 511,962 documents from the benchmark's git repo at commit `d36685e27371`, 0 unreadable, 0 missing and 0 extra against a NUL-delimited listing of the tree; sealed with SHA-256 `b6479f8b8068` (the scorer only accepts a duplicate run over this exact corpus). The export predates export manifests, so it was sealed with its commit named explicitly; the evidence for that commit is that the benchmark clone is a depth-1 clone holding exactly one commit (`git rev-list --all --count` = 1). Every record passed the seal's field checks; about 617M tokens (characters / 4). By source: slack 285,605; gmail 121,390; linear 35,308; google_drive 25,108; hubspot 15,017; fireflies 10,173; github 8,052; jira 6,120; confluence 5,189. |
| Split (`bench/scorer/make_split.py`, seed 20261212) | 150 tuning, 350 held-out, 30/70 within each of the 10 question types. The public file's order was redrawn with system randomness after review (IDs and split unchanged), so it can't be reproduced from the seed. |
| Keyword index (`kfaas_gaps.keyword_index`, SQLite FTS5, BM25) | 511,962 documents indexed in 131 s; 4.3 GB. A contentless FTS5 index of NFKC-normalised text for search, plus the original fields in a separate table keyed by (doc_id, path), so lookups return the corpus text unchanged (checked on a sample hit). One sample query: search 214 ms, then 10 text lookups 1 ms. |
| Duplicate finder (`kfaas_gaps.duplicates`, MinHash 128, 32 bands of 4 rows, word 5-grams in any script, threshold 0.5) | 137 s. 4,084 candidate pairs, 3,889 kept; 3,738 groups holding 7,551 documents; at most 3,813 beyond one per group (0.7% of the corpus; an upper bound on what could be dropped, since groups are linked pair by pair); 11 documents too short to hash; 0 oversized buckets skipped. 84% of kept pairs (3,889) have estimated similarity 0.95 or more; 3,878 of 3,889 pairs are Slack with Slack. |

## T6: does the duplicate finder pair the Conflicting questions' documents?

Rule and bar written before the run: a question counts as found if at least two of its gold documents fall in one near-duplicate group; pass at 16 of 20.

**FAIL: 0/20** (0%; 95% CI 0% to 16%). Held-out 0/14 (95% CI 0% to 22%); tuning 0/6 (95% CI 0% to 39%). Groups are keyed by file path, and each distinct gold file counts once.

Diagnosis (scorer side, after the run, no retuning): the conflicting pairs are rewrites, mostly across sources (for example gmail to confluence, linear to jira). For each question's first two gold documents, Jaccard similarity of word 5-grams has median 0.045 and of word sets median 0.41. A copy detector cannot find them at a usable threshold. Finding conflicting versions moves to T5 (retrieval plus a meaning check), with T5's bar unchanged.

## Benchmark data issues (disputed list)

- Question `qst_0413` lists the same gold document ID twice.
- Four document IDs each belong to two different files:
  - `dsid_8a0c5430bac64f8da21c2cee5a7f4df5`: confluence account brief and hubspot company record
  - `dsid_f292876dbb47462d85997383af306490`: confluence sprint plan and google_drive doc
  - `dsid_feb1e9063ebb4947bb4f935393c01f0f`: confluence incident review and jira request
  - `dsid_6df52fdb96ae4edcb76464738bca3340`: two jira tickets
  `KeywordIndex.text` refuses an ambiguous ID without a path.
