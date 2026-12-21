"""Scorer side: how far down a search do the gold documents rank? (Tuning analysis for T1.)

For each question with gold documents, finds the rank of its worst-ranked gold document (the
one a deeper search must reach) under keyword search, vector search, the best of the two per
document, and, with --rerankers, a cross-encoder reranking a pool of keyword and vector
candidates. Prints counts per rank bucket: no IDs, no question or document text.

    python -m bench.scorer.reach ANSWER_KEY_DIR VECTORS_DIR OUT_JSON --corpus-sha256 HASH
        --index KEYWORD_SQLITE [--rerankers MODEL[,MODEL]] [--pool N] [--split tuning]

VECTORS_DIR holds the vectors workflow's shards; only a complete set is used (see
kfaas_gaps.vector_index). The question is embedded with and without BGE's retrieval prefix.

A keyword rank is a document's first hit position. A vector rank orders documents by their best
chunk. A reranked rank orders the pool (keyword top N, then vector top N, without repeats) by
each document's best window; a gold document outside the pool has no reranked rank.

`by_type` counts, per question type, the questions with every and with at least one gold document
in the pool (--pool). `gold_documents` counts the gold documents of the questions with none in the
pool: how many are in the keyword index at all, and how many keyword search finds in its top 10
when searching for one of the document's own titles (a document ID can have several files; is the
document findable, or only the question hard?).

With --hyde, each question also gets a hypothetical passage from the model (kfaas_gaps.hyde),
embedded as a document (no query prefix) and searched: `vector_hyde` ranks, and pools of keyword
plus HyDE and of keyword, vector and HyDE. This makes one model call per question (paid; the
LLM_* environment variables, with LLM_TOKEN_BUDGET).

`pool_sizes` reports, for each N in POOL_SIZES, how many questions have every gold document and
how many have at least one in the pool, and the pool's mean size in documents. A document can
have more than one file, so a detector reading the whole pool checks at least that many files.

`top_k` reports, for each K in TOP_KS, how many questions have every gold document and how many
have at least one in the top K of keyword search, vector search (query prefix) and hybrid search:
reciprocal rank fusion of the two, FUSION_DEPTH of each. All three rank distinct documents.
`keyword_files` is the keyword top K the agent reads today: K files, so fewer documents when one
has several. `hybrid_vs_keyword` counts the questions whose gold documents are all in one top K
and not in the other, over distinct documents.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable

import numpy as np

from kfaas_gaps.rerank import Scorer, rerank
from kfaas_gaps.vector_index import BGE_PREFIX, Found, VectorIndex

BUCKETS = ((10, "1-10"), (40, "11-40"), (100, "41-100"), (200, "101-200"))
DEPTH = 200
TOP_KS = (5, 10, 20)
RRF_K = 60  # reciprocal rank fusion constant, as bench/system/units.py uses
FUSION_DEPTH = 100  # ranks taken from each search before fusion
POOL_SIZES = (25, 50, 100, 150, 200)  # keyword top N + vector top N, as the detector reads them


def bucket(rank: int | None) -> str:
    for limit, name in BUCKETS:
        if rank is not None and rank <= limit:
            return name
    return "beyond 200 or not found"


def worst_rank(ranks: dict[str, int], gold: set[str]) -> int | None:
    """The rank a search must reach to have every gold document; None if one is never found."""
    found = [ranks.get(g) for g in gold]
    return None if any(r is None for r in found) else max(r for r in found if r is not None)


def keyword_ranks(hits: list) -> dict[str, int]:
    """Each document ID's first position in the hit list (hits are files; an ID can repeat)."""
    ranks: dict[str, int] = {}
    for position, h in enumerate(hits, 1):
        ranks.setdefault(h.doc_id, position)
    return ranks


def document_ranks(hits: list) -> dict[str, int]:
    """Each document ID's position among the distinct documents of the hit list."""
    return {d: i for i, d in enumerate(dict.fromkeys(h.doc_id for h in hits), 1)}


def summarise(worst: list[int | None]) -> dict[str, int]:
    counts = {name: 0 for _, name in BUCKETS} | {"beyond 200 or not found": 0}
    for r in worst:
        counts[bucket(r)] += 1
    return counts


def best_of(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {d: min(r for r in (a.get(d), b.get(d)) if r is not None) for d in set(a) | set(b)}


def pool(keyword: dict[str, int], vector: dict[str, int], n: int) -> list[str]:
    """Documents ranked n or better by keyword, then by vector, without repeats. Ranks are
    positions (a keyword rank is the first hit's position), so the depth is exactly n."""
    out: list[str] = []
    for ranks in (keyword, vector):
        for doc, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
            if rank <= n and doc not in out:
                out.append(doc)
    return out


def fuse(keyword: dict[str, int], vector: dict[str, int], depth: int = FUSION_DEPTH) -> dict[str, int]:
    """Hybrid ranks: documents by the sum of 1 / (RRF_K + rank) over the searches that rank them
    `depth` or better. Ties go to the better keyword rank, then the better vector rank."""
    score: dict[str, float] = {}
    for ranks in (keyword, vector):
        for doc, rank in ranks.items():
            if rank <= depth:
                score[doc] = score.get(doc, 0.0) + 1 / (RRF_K + rank)
    far = depth + 1
    order = sorted(score, key=lambda d: (-score[d], keyword.get(d, far), vector.get(d, far), d))
    return {d: i for i, d in enumerate(order, 1)}


def top_k_report(
    keyword_files: list[dict[str, int]],
    keyword: list[dict[str, int]],
    vector: list[dict[str, int]],
    gold: list[set[str]],
) -> dict:
    """`keyword_files` ranks by position among files, the other two among distinct documents."""
    searches = {
        "keyword_files": keyword_files,
        "keyword": keyword,
        "vector": vector,
        "hybrid": [fuse(k, v) for k, v in zip(keyword, vector, strict=True)],
    }
    report: dict = {}
    for n in TOP_KS:
        tops = {name: [{d for d, r in q.items() if r <= n} for q in qs] for name, qs in searches.items()}
        every = {name: [g <= t for g, t in zip(gold, ts, strict=True)] for name, ts in tops.items()}
        pairs = list(zip(every["hybrid"], every["keyword"], strict=True))
        report[str(n)] = {
            name: {
                "every_gold_document": sum(every[name]),
                "at_least_one_gold_document": sum(bool(g & t) for g, t in zip(gold, ts, strict=True)),
            }
            for name, ts in tops.items()
        } | {
            "hybrid_vs_keyword": {
                "gained": sum(h and not k for h, k in pairs),
                "lost": sum(k and not h for h, k in pairs),
            }
        }
    return report


def load_questions(answer_key_dir: str, split: str) -> tuple[list[dict], int]:
    """The split's questions with gold documents, and how many have none."""
    with open(os.path.join(answer_key_dir, "split.json"), encoding="utf-8") as fh:
        mapping = json.load(fh)["questions"]
    wanted = {m["question_id"] for m in mapping.values() if m["split"] == split}
    with open(os.path.join(answer_key_dir, "questions.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rows = [q for q in rows if q["question_id"] in wanted]
    if len(rows) != len(wanted):
        raise SystemExit(f"split.json names {len(wanted)} {split} questions; questions.jsonl has {len(rows)}")
    bad = [q["question_id"] for q in rows if not isinstance(q.get("expected_doc_ids"), list)]
    if bad:
        raise SystemExit(f"{len(bad)} questions have no expected_doc_ids list, for example {bad[0]}")
    return [q for q in rows if q["expected_doc_ids"]], sum(not q["expected_doc_ids"] for q in rows)


Embed = Callable[[list[str]], np.ndarray]


def main(
    argv: list[str] | None = None,
    embedder: tuple[Embed, str | None] | None = None,
    keyword_search: Callable[[str, int], list] | None = None,
    texts_of: Callable[[str], list[str]] | None = None,
    scorers: dict[str, Callable[[], Scorer]] | None = None,
    title_of: Callable[[str], list[str] | None] | None = None,
    chat: object | None = None,
) -> dict:
    parser = argparse.ArgumentParser(description="Where gold documents rank (tuning analysis).")
    parser.add_argument("answer_key_dir")
    parser.add_argument("vectors_dir")
    parser.add_argument("out")
    parser.add_argument("--corpus-sha256", required=True)
    parser.add_argument("--split", default="tuning", choices=["tuning"])
    parser.add_argument("--index")
    parser.add_argument("--rerankers", default="", help="comma-separated fastembed cross-encoder models")
    parser.add_argument("--pool", type=int, default=50, help="keyword top N plus vector top N are reranked")
    parser.add_argument("--hyde", action="store_true", help="also search with hypothetical passages (paid)")
    args = parser.parse_args(argv)
    if not 10 <= args.pool <= DEPTH:
        raise SystemExit(f"--pool must be from 10 to {DEPTH}, got {args.pool}")
    names = list(dict.fromkeys(m for m in args.rerankers.split(",") if m))
    if names and scorers is None:
        # check the names before any slow work, and load each model only when its turn comes
        from kfaas_gaps.rerank import fastembed_reranker, supported_rerankers

        known = {m.lower(): m for m in supported_rerankers()}
        unknown = [m for m in names if m.lower() not in known]
        if unknown:
            raise SystemExit(f"not a fastembed reranker: {', '.join(unknown)}")
        names = list(dict.fromkeys(known[m.lower()] for m in names))
        scorers = {m: (lambda m=m: fastembed_reranker(m)) for m in names}
    if args.hyde and not (args.index or keyword_search):
        raise SystemExit("--hyde needs --index: its pools add the keyword search")
    if args.hyde and chat is None:
        budget = os.environ.get("LLM_TOKEN_BUDGET", "")
        if not (budget.isdigit() and int(budget) > 0):
            raise SystemExit("--hyde makes paid calls: set LLM_TOKEN_BUDGET to a positive whole number")
    if scorers and not (args.index or (keyword_search and texts_of)):
        raise SystemExit("reranking needs --index, for the keyword pool and the documents' text")
    questions, without_gold = load_questions(args.answer_key_dir, args.split)
    if embedder is None:
        from kfaas_gaps.vectors import fastembed_embedder

        real = fastembed_embedder()
        embedder = (real.embed, real.model_sha256)
    embed, model_sha256 = embedder
    index = VectorIndex.load(args.vectors_dir, args.corpus_sha256, model_sha256)
    texts = [q["question"] for q in questions]
    gold = [set(q["expected_doc_ids"]) for q in questions]

    def ranks_of(results: list[list[Found]]) -> list[dict[str, int]]:
        return [{f.doc_id: i for i, f in enumerate(r, 1)} for r in results]

    plain = ranks_of(index.search_many(embed(texts), DEPTH))
    prefixed = ranks_of(index.search_many(embed([BGE_PREFIX + t for t in texts]), DEPTH))
    result: dict = {
        "split": args.split,
        "questions_with_gold": len(questions),
        "questions_without_gold": without_gold,
        "shards": len(index.shards),
        "vector": summarise([worst_rank(r, g) for r, g in zip(plain, gold, strict=True)]),
        "vector_with_prefix": summarise([worst_rank(r, g) for r, g in zip(prefixed, gold, strict=True)]),
    }
    if keyword_search is None and args.index:
        from kfaas_gaps.keyword_index import KeywordIndex

        kindex = KeywordIndex(args.index)
        keyword_search = kindex.search

        def all_files_text(doc_id: str) -> list[str]:
            paths = kindex.paths(doc_id)
            if not paths:
                raise SystemExit(f"document {doc_id} isn't in the keyword index; is it from another corpus?")
            return [kindex.text(doc_id, p) for p in paths]

        texts_of = all_files_text

        def all_titles(doc_id: str) -> list[str] | None:
            paths = kindex.paths(doc_id)
            return [kindex.hit(doc_id, p).title for p in paths] if paths else None

        title_of = all_titles

    if keyword_search is None:  # vector-only report
        _write(args.out, result)
        return result
    hits = [keyword_search(t, DEPTH) for t in texts]
    keyword = [keyword_ranks(h) for h in hits]
    result["keyword"] = summarise([worst_rank(r, g) for r, g in zip(keyword, gold, strict=True)])
    result["best_of_keyword_and_vector_with_prefix"] = summarise(
        [worst_rank(best_of(k, v), g) for k, v, g in zip(keyword, prefixed, gold, strict=True)]
    )
    result["top_k"] = top_k_report(keyword, [document_ranks(h) for h in hits], prefixed, gold)
    pools = [pool(k, v, args.pool) for k, v in zip(keyword, prefixed, strict=True)]
    result["pool"] = {
        "size": f"keyword top {args.pool} + vector top {args.pool}",
        "questions_with_every_gold_document_in_the_pool": sum(
            g <= set(p) for g, p in zip(gold, pools, strict=True)
        ),
    }
    by_type: dict[str, dict[str, int]] = {}
    for q, g, p in zip(questions, gold, pools, strict=True):
        row = by_type.setdefault(q.get("question_type") or "unknown", {"questions": 0, "every": 0, "any": 0})
        row["questions"] += 1
        row["every"] += g <= set(p)
        row["any"] += bool(g & set(p))
    result["by_type"] = dict(sorted(by_type.items()))
    if title_of is not None:
        unreached = {d for g, p in zip(gold, pools, strict=True) if not g & set(p) for d in g}
        titles = {d: title_of(d) for d in sorted(unreached)}
        result["gold_documents"] = {
            "of_questions_with_none_in_the_pool": len(unreached),
            "not_in_the_keyword_index": sum(t is None for t in titles.values()),
            "found_by_their_own_title_in_keyword_top_10": sum(
                any(
                    d in {h.doc_id for h in keyword_search(t, 10)}
                    for t in dict.fromkeys(ts or [])
                    if t.strip()
                )
                for d, ts in titles.items()
            ),
        }
    if args.hyde:
        hyde_result = _hyde(args, texts, gold, questions, keyword, prefixed, index, embed, chat)
        result.update(hyde_result)
        if "hyde_incomplete" in hyde_result:
            _write(args.out, result)  # the free measurements and the usage so far, marked incomplete
            raise SystemExit(f"HyDE stopped: {hyde_result['hyde_incomplete']['error']}")
    result["pool_sizes"] = {}
    for n in POOL_SIZES:
        sized = [set(pool(k, v, n)) for k, v in zip(keyword, prefixed, strict=True)]
        result["pool_sizes"][str(n)] = {
            "every_gold_document": sum(g <= p for g, p in zip(gold, sized, strict=True)),
            "at_least_one_gold_document": sum(bool(g & p) for g, p in zip(gold, sized, strict=True)),
            "mean_documents": round(sum(len(p) for p in sized) / len(sized), 1) if sized else 0.0,
        }
    for name, load in (scorers or {}).items():
        if texts_of is None:
            raise SystemExit("reranking needs the keyword index for document text")
        score = load()  # one model at a time; the last is released when the next loads
        started = time.monotonic()
        reranked = []
        for t, p in zip(texts, pools, strict=True):
            ordered = rerank(t, [(d, texts_of(d)) for d in p], score)
            reranked.append({doc: i for i, (doc, _) in enumerate(ordered, 1)})
        result[f"reranked by {name}"] = summarise(
            [worst_rank(r, g) for r, g in zip(reranked, gold, strict=True)]
        )
        result[f"reranked by {name}"]["seconds"] = round(time.monotonic() - started, 1)
        del score
    _write(args.out, result)
    return result


def _hyde(args, texts, gold, questions, keyword, prefixed, index, embed, chat) -> dict:
    from kfaas_gaps.hyde import hypothetical_passage

    if chat is None:
        from kfaas_gaps.llm import ChatClient

        chat = ChatClient.from_env()
    from kfaas_gaps.llm import LLMError

    def usage() -> dict:
        report = getattr(chat, "usage_report", lambda: {})()
        keys = (
            "model",
            "calls",
            "prompt_tokens",
            "completion_tokens",
            "unconfirmed_tokens",
            "budget",
            "cost_usd",
        )
        return {k: report.get(k) for k in keys}

    passages: list[str | None] = []  # None: no passage (an empty reply); that question gets no HyDE ranks
    for done, t in enumerate(texts):
        try:
            passage, problem = hypothetical_passage(t, chat)  # type: ignore[arg-type]
        except LLMError as err:  # a failed call or a spent budget: report what was spent, score nothing
            return {
                "hyde_incomplete": {"questions_done": done, "of": len(texts), "error": str(err)[:300]},
                "hyde_usage": usage(),
            }
        passages.append(None if problem else passage)
    problems = sum(p is None for p in passages)
    written = [i for i, p in enumerate(passages) if p is not None]
    found = index.search_many(embed([passages[i] for i in written]), DEPTH) if written else []
    hyde: list[dict[str, int]] = [{} for _ in texts]
    for i, ranks in zip(written, ranks_of_found(found), strict=True):
        hyde[i] = ranks

    def counts(pools: list[set[str]], golds: list[set[str]] = gold) -> dict:
        return {
            "every_gold_document": sum(g <= p for g, p in zip(golds, pools, strict=True)),
            "at_least_one_gold_document": sum(bool(g & p) for g, p in zip(golds, pools, strict=True)),
            "mean_documents": round(sum(len(p) for p in pools) / len(pools), 1) if pools else 0.0,
        }

    n = args.pool
    kw_hyde = [set(pool(k, h, n)) for k, h in zip(keyword, hyde, strict=True)]
    three = [
        set(pool(k, v, n)) | set(pool({}, h, n)) for k, v, h in zip(keyword, prefixed, hyde, strict=True)
    ]
    semantic = [i for i, q in enumerate(questions) if q.get("question_type") == "semantic"]
    return {
        "vector_hyde": summarise([worst_rank(r, g) for r, g in zip(hyde, gold, strict=True)]),
        "hyde_pools": {
            f"keyword {n} + HyDE {n}": counts(kw_hyde),
            f"keyword {n} + vector {n} + HyDE {n}": counts(three),
            f"keyword {n} + vector {n} + HyDE {n}, semantic questions only": counts(
                [three[i] for i in semantic], [gold[i] for i in semantic]
            )
            | {"questions": len(semantic)},
        },
        # questions whose reply was empty get no HyDE ranks, so no pool credit goes to a fallback
        "hyde_empty_passages": problems,
        "hyde_usage": usage(),
    }


def ranks_of_found(results: list[list[Found]]) -> list[dict[str, int]]:
    return [{f.doc_id: i for i, f in enumerate(r, 1)} for r in results]


def _write(path: str, result: dict) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    os.replace(path + ".tmp", path)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
