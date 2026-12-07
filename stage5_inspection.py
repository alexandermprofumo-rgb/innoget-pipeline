"""Stage 5 reports the near- and far-domain breakdown of what retrieval found and halts
the run until a person approves it.

The defense against silently under-reaching queries. Everything downstream is
expensive and everything downstream is capped by what Stage 4 returned, so this
is the last cheap place to catch a bad ceiling.

The specific failure it exists to catch: Stage 3 generates far-domain queries in
the challenge's own vocabulary, those queries return nothing, the corpus fills up
with near-domain results, and the pipeline produces a competent proposal about a
patent the sponsor already knew. Nothing errors. The output looks fine. The edge
is simply gone. Only the near/far breakdown makes that visible.

Writes a human-readable report and, while REQUIRE_INSPECTION_SIGNOFF is on,
parks the run in AWAITING_INSPECTION so it can resume after a human looks.
"""

from __future__ import annotations

import config
from challenge_store import STATUS_AWAITING_INSPECTION, STATUS_BLOCKED

STAGE = "stage5_inspection"


def run(retrieval: dict, queries_artifact: dict, challenge_id: str, store) -> dict:
    stats = retrieval["stats"]
    corpus = retrieval["corpus"]
    flags = _flags(stats, queries_artifact)

    report = build_report(retrieval, queries_artifact, challenge_id, flags)
    store.write_text("05_inspection_report.md", report)

    for f in flags:
        store.chain.warn(STAGE, f["message"], **f.get("detail", {}))
    if not flags:
        store.chain.log(STAGE, "retrieval looks healthy across both families")

    store.chain.log(
        STAGE,
        f"{stats['total_candidates']} candidates "
        f"({stats['near_count']} near / {stats['far_count']} far, "
        f"{stats['far_only_count']} far-only)",
    )

    return {
        "flags": flags,
        "stats": stats,
        "top_candidates": [_summarise(c) for c in corpus[: config.INSPECTION_TOP_N]],
        "report_path": "05_inspection_report.md",
        "requires_signoff": config.REQUIRE_INSPECTION_SIGNOFF,
    }


def _summarise(c: dict) -> dict:
    return {
        "corpus_rank": c["corpus_rank"],
        "patent_id": c["patent_id"],
        "title": c.get("title", ""),
        "similarity": round(c.get("similarity", 0.0), 4),
        "families": c["families"],
        "domains": c["domains"],
        "query_count": c["query_count"],
        "far_only": c["far_only"],
    }


def _error_kind(error: str) -> str:
    """Coarse bucket for a query error, so the flag says what actually broke."""
    low = (error or "").lower()
    if "auth" in low or "401" in low or "403" in low:
        return "auth"
    if "429" in low or "rate limit" in low:
        return "rate-limit"
    if "connection" in low or "timeout" in low:
        return "network"
    return "other"


def _flags(stats: dict, queries_artifact: dict) -> list[dict]:
    flags = []
    total = stats["total_candidates"]

    # Checked before the empty-corpus return: when queries errored AND the corpus
    # came back empty, "retrieval returned nothing" is the useless half of the
    # story. Which queries broke, and why, is what the operator needs.
    failed = stats.get("failed_queries") or []
    if failed:
        n_total = (
            len(failed)
            + len(stats.get("productive_queries", []))
            + len(stats.get("empty_queries", []))
        )
        kinds = sorted({_error_kind(q.get("error", "")) for q in failed})
        flags.append(
            {
                "code": "RETRIEVAL_ERRORS",
                "severity": "BLOCKING",
                "message": (
                    f"{len(failed)} of {n_total} queries failed ({', '.join(kinds)}); "
                    f"the corpus is partial. Re-run retrieval — cached queries cost "
                    f"nothing, so only the failed ones hit the API again."
                ),
                "detail": {"failed": [q["query_id"] for q in failed], "kinds": kinds},
            }
        )

    if total == 0:
        flags.append(
            {
                "code": "EMPTY_CORPUS",
                "severity": "BLOCKING",
                "message": "retrieval returned nothing; there is nothing to select from",
            }
        )
        return flags

    if (
        stats["far_count"] < config.FAR_DOMAIN_MIN_COUNT
        or stats["far_share"] < config.FAR_DOMAIN_MIN_SHARE
    ):
        flags.append(
            {
                "code": "FAR_DOMAIN_UNDER_REACHED",
                "severity": "HIGH",
                "message": (
                    f"far-domain returned {stats['far_count']} of {total} candidates "
                    f"({stats['far_share']:.0%}); queries likely under-reached and the "
                    f"cross-domain edge is largely lost"
                ),
                "detail": {
                    "far_count": stats["far_count"],
                    "far_share": stats["far_share"],
                },
            }
        )

    if stats["empty_far_domains"]:
        flags.append(
            {
                "code": "FAR_DOMAINS_EMPTY",
                "severity": "MEDIUM",
                "message": (
                    f"{len(stats['empty_far_domains'])} far-domain reach(es) returned "
                    f"nothing: {', '.join(stats['empty_far_domains'])} — usually means "
                    f"the query used the challenge's vocabulary rather than the target "
                    f"industry's"
                ),
                "detail": {"domains": stats["empty_far_domains"]},
            }
        )

    if stats["far_only_count"] == 0:
        flags.append(
            {
                "code": "NO_FAR_ONLY_CANDIDATES",
                "severity": "MEDIUM",
                "message": (
                    "every candidate was also found by a near-domain query; "
                    "nothing here is a reach the sponsor's own field would "
                    "have missed"
                ),
            }
        )

    cov = queries_artifact.get("coverage", {})
    if not cov.get("meets_far_minimum", True):
        flags.append(
            {
                "code": "FAR_QUERY_SHORTFALL",
                "severity": "MEDIUM",
                "message": (
                    f"Stage 3 produced only {cov.get('far_count')} far-domain "
                    f"queries; the ceiling was set low before retrieval ran"
                ),
            }
        )

    if total < 20:
        flags.append(
            {
                "code": "THIN_CORPUS",
                "severity": "MEDIUM",
                "message": f"only {total} candidates; selection has little to choose between",
            }
        )

    return flags


def build_report(
    retrieval: dict, queries_artifact: dict, challenge_id: str, flags: list[dict]
) -> str:
    stats = retrieval["stats"]
    corpus = retrieval["corpus"]
    L = []

    L.append(f"# Retrieval inspection — {challenge_id}\n")
    L.append(
        "Review this before the pipeline spends anything on evaluation. "
        "Everything downstream is capped by what is listed here.\n"
    )

    if flags:
        L.append("## Flags\n")
        for f in flags:
            L.append(f"- **{f['severity']} / {f['code']}** — {f['message']}")
        L.append("")
    else:
        L.append("## Flags\n\nNone. Both query families returned usable volume.\n")

    L.append("## Abstracted problem\n")
    L.append(f"> {queries_artifact.get('abstracted_problem', '(none)')}\n")

    L.append("## Corpus\n")
    L.append(f"- Unique candidates after dedupe: **{stats['total_candidates']}**")
    L.append(f"- Found by near-domain queries: {stats['near_count']}")
    L.append(
        f"- Found by far-domain queries: {stats['far_count']} "
        f"({stats['far_share']:.0%})"
    )
    L.append(
        f"- Found ONLY by far-domain queries: **{stats['far_only_count']}** "
        f"({stats['far_only_share']:.0%}) — the cross-domain yield"
    )
    L.append(
        f"- Ranking basis: "
        f"{'cosine similarity vs abstracted problem' if retrieval['scored_by_similarity'] else 'reciprocal rank fusion (embeddings unavailable)'}\n"
    )

    L.append("## Query performance\n")
    L.append("| Query | Family | Domain | Hits |")
    L.append("|---|---|---|---|")
    for q in retrieval["per_query"]:
        note = " (ERROR)" if q.get("error") else ""
        L.append(
            f"| {q['query_id']} | {q['family']} | {q['domain']} | {q['hits']}{note} |"
        )
    L.append("")

    if stats["empty_far_domains"]:
        L.append("### Far-domain reaches that returned nothing\n")
        for d in stats["empty_far_domains"]:
            L.append(f"- {d}")
        L.append(
            "\nThese are the reaches to rewrite first. A far query that "
            "returns nothing usually means it was phrased in the "
            "challenge's vocabulary instead of the target industry's.\n"
        )

    L.append(f"## Top {min(config.INSPECTION_TOP_N, len(corpus))} candidates\n")
    L.append("| # | Patent | Similarity | Families | Domains | Queries |")
    L.append("|---|---|---|---|---|---|")
    for c in corpus[: config.INSPECTION_TOP_N]:
        marker = " **[far-only]**" if c["far_only"] else ""
        title = (c.get("title") or "")[:60]
        L.append(
            f"| {c['corpus_rank']} | `{c['patent_id']}` {title}{marker} | "
            f"{c.get('similarity', 0):.4f} | {'/'.join(c['families'])} | "
            f"{', '.join(c['domains'][:2])} | {c['query_count']} |"
        )
    L.append("")

    L.append("## Sign-off\n")
    L.append("If retrieval looks right, approve and resume:\n")
    L.append("```bash")
    L.append(f"python3 run_challenge.py --approve-inspection {challenge_id}")
    L.append(f"python3 run_challenge.py --resume {challenge_id}")
    L.append("```\n")
    L.append(
        "If far-domain under-reached, fix Stage 3 rather than pushing on. "
        "Selection cannot recover a candidate that retrieval never returned.\n"
    )
    L.append("```bash")
    L.append(
        f"python3 run_challenge.py --rerun-from stage3_query_generation {challenge_id}"
    )
    L.append("```")

    return "\n".join(L)


def gate(store) -> bool:
    """
    True if the run may proceed past inspection.

    Blocking flags stop the run regardless of sign-off.
    """
    inspection = store.require("stage5_inspection")
    blocking = [f for f in inspection["flags"] if f["severity"] == "BLOCKING"]
    if blocking:
        codes = ", ".join(f["code"] for f in blocking)
        store.chain.warn(STAGE, f"blocking flag present ({codes}); run cannot proceed")
        # Record the halt in the status, so callers can tell a blocked run from a
        # run parked for sign-off, and from a clean success.
        store.set_status(STATUS_BLOCKED, blocking_flags=codes)
        return False

    if not config.REQUIRE_INSPECTION_SIGNOFF:
        return True

    if store.is_inspection_approved():
        store.chain.log(STAGE, "inspection approved by human; proceeding")
        return True

    store.set_status(STATUS_AWAITING_INSPECTION)
    store.chain.log(STAGE, "paused for human inspection (see 05_inspection_report.md)")
    return False
