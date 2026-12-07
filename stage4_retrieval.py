"""Stage 4 runs every query against the patent source, dedupes while keeping each
patent's provenance, and builds a per-challenge FAISS index.

The dedupe is the part worth care. A patent found by six queries is a different
signal from a patent found by one, and a patent found only by a far-domain query
is what the pipeline is looking for. So dedupe is union-of-provenance, never
first-wins: every (query, family, domain, rank) that found a patent is retained
on that patent's record. Stage 5 reports on it and Stage 6 uses it.

Ranking uses cosine similarity against the Stage 3 abstracted problem rather
than against the raw challenge text. Scoring far-domain patents against the
challenge's own industry vocabulary would systematically rank them last, which
would undo the reach that produced them.
"""

from __future__ import annotations


import config
import embedding
from retrieval_sources import get_source

STAGE = "stage4_retrieval"


def run(
    queries_artifact: dict,
    challenge_id: str,
    store,
    source_name: str = "mock",
    source=None,
    build_index: bool = True,
) -> dict:
    queries = queries_artifact["queries"]
    abstracted = queries_artifact.get("abstracted_problem", "")

    src = source or get_source(source_name)
    store.chain.log(
        STAGE, f"retrieving with source={src.name} across {len(queries)} queries"
    )

    by_id: dict[str, dict] = {}
    per_query: list[dict] = []

    for q in queries:
        try:
            hits = src.search(q["text"], limit=config.RESULTS_PER_QUERY)
            error = None
        except Exception as exc:  # noqa: BLE001  # one bad query must not kill the run
            hits, error = [], str(exc)
            store.chain.warn(
                STAGE, f"query {q['query_id']} failed: {exc}", query=q["text"]
            )

        per_query.append(
            {
                "query_id": q["query_id"],
                "text": q["text"],
                "family": q["family"],
                "domain": q["domain"],
                "hits": len(hits),
                "error": error,
            }
        )

        for rank, hit in enumerate(hits, 1):
            pid = hit["patent_id"]
            tag = {
                "query_id": q["query_id"],
                "family": q["family"],
                "domain": q["domain"],
                "rank": rank,
            }
            if pid in by_id:
                # Union, not first-wins: keep every reach that found this patent.
                by_id[pid]["provenance"].append(tag)
            else:
                rec = dict(hit)
                rec["provenance"] = [tag]
                by_id[pid] = rec

    corpus = list(by_id.values())
    for rec in corpus:
        prov = rec["provenance"]
        rec["families"] = sorted({p["family"] for p in prov})
        rec["domains"] = sorted({p["domain"] for p in prov})
        rec["query_count"] = len(prov)
        rec["best_query_rank"] = min(p["rank"] for p in prov)
        # A patent no near-domain query found is one the sponsor's own field
        # would not have surfaced. That is the pipeline's differentiator.
        rec["far_only"] = rec["families"] == ["far"]

    index_info = {"vectors": 0, "index_path": None}
    scored_by_similarity = False

    if corpus and build_index:
        try:
            index_info = embedding.build_index(corpus, store.corpus_dir)
            ranked = embedding.search(
                abstracted or _fallback_query(queries), store.corpus_dir
            )
            sim = {r["patent_id"]: r["score"] for r in ranked}
            for rec in corpus:
                rec["similarity"] = sim.get(rec["patent_id"], 0.0)
            scored_by_similarity = True
        except ImportError as exc:
            store.chain.warn(
                STAGE,
                f"embedding stack unavailable ({exc}); "
                f"falling back to rank fusion for ordering",
            )
        except Exception as exc:  # noqa: BLE001
            store.chain.warn(
                STAGE,
                f"index build failed ({exc}); falling back to rank fusion for ordering",
            )

    if not scored_by_similarity:
        for rec in corpus:
            rec["similarity"] = _rank_fusion_score(rec["provenance"])

    corpus.sort(key=lambda r: (-r["similarity"], r["patent_id"]))

    if len(corpus) > config.CORPUS_MAX_SIZE:
        store.chain.warn(
            STAGE,
            f"corpus of {len(corpus)} exceeds cap "
            f"{config.CORPUS_MAX_SIZE}; truncating by similarity",
        )
        corpus = corpus[: config.CORPUS_MAX_SIZE]
        # The index above was built over the pre-truncation candidate set, so it
        # holds vectors for patents that are no longer in the corpus. Left alone,
        # a FAISS search returns ids with no corresponding record. Rebuild over
        # the final corpus so index and artifact always agree.
        if scored_by_similarity:
            try:
                index_info = embedding.build_index(corpus, store.corpus_dir)
            except Exception as exc:  # noqa: BLE001
                store.chain.warn(
                    STAGE,
                    f"post-truncation index rebuild failed "
                    f"({exc}); index and corpus disagree",
                )

    for i, rec in enumerate(corpus, 1):
        rec["corpus_rank"] = i

    total_hits = sum(p["hits"] for p in per_query)
    store.chain.log(
        STAGE, f"{total_hits} raw hits -> {len(corpus)} unique patents after dedupe"
    )
    store.chain.log(
        STAGE,
        f"scoring: "
        f"{'cosine vs abstracted problem' if scored_by_similarity else 'rank fusion (no embeddings)'}",
    )

    return {
        "source": src.name,
        "scored_by_similarity": scored_by_similarity,
        "index": index_info,
        "per_query": per_query,
        "corpus": corpus,
        "stats": corpus_stats(corpus, per_query),
    }


def _fallback_query(queries: list[dict]) -> str:
    return " ".join(q["text"] for q in queries[:3])


def _rank_fusion_score(provenance: list[dict]) -> float:
    """Reciprocal rank fusion, used only when embeddings are unavailable."""
    return round(sum(1.0 / (60 + p["rank"]) for p in provenance), 6)


def corpus_stats(corpus: list[dict], per_query: list[dict]) -> dict:
    near = [c for c in corpus if "near" in c["families"]]
    far = [c for c in corpus if "far" in c["families"]]
    far_only = [c for c in corpus if c["far_only"]]

    domain_counts: dict[str, int] = {}
    for c in corpus:
        for d in c["domains"]:
            domain_counts[d] = domain_counts.get(d, 0) + 1

    # A query that errored is not a query that found nothing. Bucketing both as
    # "empty" made empty_far_domains blame query phrasing for what was actually
    # an auth outage or a dropped connection.
    productive, empty, failed = [], [], []
    for q in per_query:
        row = {
            "query_id": q["query_id"],
            "family": q["family"],
            "domain": q["domain"],
            "hits": q["hits"],
        }
        if q.get("error"):
            failed.append({**row, "error": q["error"]})
        elif q["hits"] > 0:
            productive.append(row)
        else:
            empty.append(row)

    total = len(corpus)
    return {
        "total_candidates": total,
        "near_count": len(near),
        "far_count": len(far),
        "far_only_count": len(far_only),
        "far_share": round(len(far) / total, 3) if total else 0.0,
        "far_only_share": round(len(far_only) / total, 3) if total else 0.0,
        "domain_counts": dict(sorted(domain_counts.items(), key=lambda kv: -kv[1])),
        "productive_queries": productive,
        "empty_queries": empty,
        "failed_queries": failed,
        # Errors deliberately excluded, this list drives "rewrite these queries"
        # advice, which is wrong when the query never actually ran.
        "empty_far_domains": sorted(
            {q["domain"] for q in empty if q["family"] == "far"}
        ),
    }
