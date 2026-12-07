"""Stage 7 picks the final candidate by a stated rule over the Tier B ranking and Tier C
evidence, with no model call.

No LLM call here, deliberately. Tier B produced the comparative ranking and
Tier C the deep evidence; asking a fourth model to re-decide on top of that
would add cost, add a place for the ranking to drift away from its evidence,
and make the outcome harder to audit. Selection is instead a stated rule over
Tier B and Tier C output, so a reviewer can check the arithmetic.

The rationale is assembled from what Tier B and Tier C already said rather than
regenerated, which keeps the "why this one won" traceable to the evaluation it
came from.
"""

from __future__ import annotations

import config

STAGE = "stage7_final_selection"

# Verdict ordering, worst last. NOT_VIABLE is excluded entirely.
VERDICT_RANK = {
    "STRONG_FIT": 0,
    "VIABLE_WITH_ADAPTATION": 1,
    "WEAK_FIT": 2,
    "NOT_VIABLE": 99,
}

BLOCKING = "BLOCKING"

# Verdicts that carry the deep evaluation's own judgement that the transfer works.
# A blocking gap alongside one of these is a contradiction inside a single Tier C
# response, not a settled disqualification, see _disqualifying_reason.
SURVIVABLE_VERDICTS = {"STRONG_FIT", "VIABLE_WITH_ADAPTATION"}


def run(tier_c: dict, tier_b: dict, tier_a: dict, challenge_id: str, store) -> dict:
    evaluations = tier_c.get("evaluations", [])
    if not evaluations:
        store.chain.warn(STAGE, "no deep evaluations; nothing to select")
        return {
            "selected": [],
            "rejected": [],
            "rationale": "",
            "criteria": tier_a["criteria"],
            "no_viable_candidate": True,
        }

    ranked = sorted(evaluations, key=_sort_key)

    selected, rejected = [], []
    for ev in ranked:
        reason = _disqualifying_reason(ev)
        if reason:
            rejected.append(
                {
                    "patent_id": ev.get("patent_id"),
                    "verdict": ev.get("verdict"),
                    "reason": reason,
                }
            )
        elif len(selected) < config.FINAL_SELECTION_MAX:
            selected.append(ev)
        else:
            rejected.append(
                {
                    "patent_id": ev.get("patent_id"),
                    "verdict": ev.get("verdict"),
                    "reason": f"ranked below the top {config.FINAL_SELECTION_MAX}",
                }
            )

    # Everything Tier B ranked but that never reached Tier C.
    deep_ids = {ev.get("patent_id") for ev in evaluations}
    for entry in tier_b.get("shortlist", []):
        if entry["patent_id"] not in deep_ids:
            rejected.append(
                {
                    "patent_id": entry["patent_id"],
                    "verdict": "NOT_DEEP_EVALUATED",
                    "reason": (
                        f"shortlisted at rank {entry.get('rank')} but did not "
                        f"reach deep evaluation"
                    ),
                }
            )

    # Near-domain winners become findings, not submissions. The sponsor has
    # already searched their own field, and drafting anyway with a "they may
    # already know this" warning attached is what produced a proposal
    # recommending a dental varnish to an oral-care company whose mechanism two
    # commercial products already use.
    near_domain_findings = []
    if config.NEAR_DOMAIN_ROUTES_TO_NO_SUBMISSION:
        keep = []
        for ev in selected:
            if (ev.get("_candidate") or {}).get("far_only"):
                keep.append(ev)
                continue
            finding = _near_domain_finding(ev)
            near_domain_findings.append(finding)
            rejected.append(
                {
                    "patent_id": ev.get("patent_id"),
                    "verdict": ev.get("verdict"),
                    "reason": "near-domain: routed to NO_SUBMISSION as a finding",
                }
            )
            store.chain.warn(
                STAGE,
                f"{ev.get('patent_id')} won on merit but sits in the sponsor's "
                f"own field ({finding['route']}); routed to NO_SUBMISSION. The "
                f"finding is recorded for a human rather than argued in a "
                f"proposal",
                patent_id=ev.get("patent_id"),
            )
        selected = keep

    for ev in selected:
        contradicted = ev.get("_blocking_gaps_under_survivable_verdict")
        if contradicted:
            store.chain.warn(
                STAGE,
                f"{ev.get('patent_id')} proceeds on a "
                f"{ev.get('verdict')} verdict despite {len(contradicted)} gap(s) "
                f"marked BLOCKING; the deep evaluation contradicts itself — "
                f"resolve before submitting",
                patent_id=ev.get("patent_id"),
                gaps=contradicted,
            )

    rationale = build_rationale(selected, rejected, tier_b, tier_a)

    if not selected and near_domain_findings:
        store.chain.log(
            STAGE,
            f"NO_SUBMISSION: {len(near_domain_findings)} "
            f"near-domain finding(s) recorded instead of a "
            f"proposal",
        )
    elif not selected:
        store.chain.warn(
            STAGE,
            "every deep-evaluated candidate was disqualified; "
            "no proposal should be drafted",
        )
    for ev in selected:
        cand = ev["_candidate"]
        marker = " [far-domain-only]" if cand["far_only"] else ""
        store.chain.log(
            STAGE, f"selected {ev['patent_id']}{marker} — {ev.get('verdict')}"
        )

    return {
        "selected": selected,
        "rejected": rejected,
        "rationale": rationale,
        "criteria": tier_a["criteria"],
        "comparative_note": tier_b.get("comparative_note", ""),
        "near_domain_findings": near_domain_findings,
        # NO_SUBMISSION is not the same as "nothing was found". A challenge whose
        # only winners were near-domain has a result worth reading; it just is
        # not a proposal.
        "outcome": (
            "PROPOSAL"
            if selected
            else (
                "NO_SUBMISSION_NEAR_DOMAIN"
                if near_domain_findings
                else "NO_VIABLE_CANDIDATE"
            )
        ),
        "no_viable_candidate": not selected,
    }


def _sort_key(ev: dict):
    verdict = str(ev.get("verdict", "")).upper()
    tier_b_score = ev.get("_tier_b", {}).get("weighted_score") or 0.0
    blocking = sum(
        1
        for g in ev.get("gap_analysis") or []
        if str(g.get("severity", "")).upper() == BLOCKING
    )
    confidence = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}.get(
        str(ev.get("mechanism_analysis", {}).get("transfer_confidence", "")).upper(), 3
    )
    return (VERDICT_RANK.get(verdict, 50), blocking, confidence, -float(tier_b_score))


def _near_domain_finding(ev: dict) -> dict:
    """
    Describe a near-domain winner as a finding rather than a submission.

    The sponsor has already searched their own field, so a near-domain patent is
    one they plausibly know. The earlier behaviour, draft the proposal anyway
    and staple a "they may already know this" warning to it, produced exactly
    the document nobody should send: a recommendation to an oral-care company of
    a dental varnish whose mechanism two commercial products already use.

    What the pipeline has to offer in that case is the finding itself, for a
    human to weigh. Not an argument for submitting it.
    """
    cand = ev.get("_candidate") or {}
    families = cand.get("families") or []
    route = (
        "found only by near-domain search"
        if families == ["near"]
        else "found by both near and far-domain search"
    )
    return {
        "patent_id": ev.get("patent_id"),
        "title": cand.get("title", ""),
        "verdict": ev.get("verdict"),
        "route": route,
        "domains": cand.get("domains", [])[:4],
        "why_not_submitted": (
            f"Sits in the sponsor's own field ({route}). They have already "
            f"searched it, so a submission arguing for this is likely to tell "
            f"them something they know."
        ),
        "what_would_change_this": (
            "Evidence the sponsor has not worked this specific art: the gate's "
            "sponsor-citation check clearing it, and no commercial product using "
            "the mechanism. Both are recorded in the gate artifact."
        ),
        "mechanism": ev.get("mechanism_analysis", {}).get("patent_mechanism", ""),
        "viability_case": ev.get("viability_case", ""),
    }


def _disqualifying_reason(ev: dict) -> str | None:
    """
    Why this candidate cannot be proposed, or None.

    A blocking gap used to disqualify outright, whatever the verdict. That let a
    single gap override the evaluation's own conclusion: the first live run had a
    candidate rated VIABLE_WITH_ADAPTATION rejected on "no clinical trial data
    demonstrating plaque reduction in humans", evidence no expired patent could
    contain for a use it never anticipated. Every cross-domain candidate fails
    that test by construction.

    So the verdict now leads. NOT_VIABLE still disqualifies. A blocking gap under
    a survivable verdict is treated as an internal contradiction in the Tier C
    response: the candidate proceeds, and the contradiction is surfaced so a human
    resolves it rather than the pipeline silently deciding.
    """
    verdict = str(ev.get("verdict", "")).upper()
    if verdict == "NOT_VIABLE":
        return "deep evaluation returned NOT_VIABLE"

    # Anything below the survivable bar is not proposal material. Slots were
    # previously filled by rank alone, so a WEAK_FIT with LOW transfer confidence
    # rode along as a "selected" candidate: Stage 8 sensibly ignored it, but the
    # selection artifact and review package still called it selected.
    if verdict not in SURVIVABLE_VERDICTS:
        conf = (
            str(ev.get("mechanism_analysis", {}).get("transfer_confidence", "")).upper()
            or "UNSTATED"
        )
        return (
            f"verdict {verdict or 'MISSING'} (transfer confidence {conf}) is "
            f"below the bar for a proposal"
        )

    blocking = [
        g
        for g in ev.get("gap_analysis") or []
        if str(g.get("severity", "")).upper() == BLOCKING
    ]
    if not blocking:
        return None

    if verdict in SURVIVABLE_VERDICTS:
        # Recorded on the evaluation, read by Stage 8/9, not a rejection.
        ev["_blocking_gaps_under_survivable_verdict"] = [
            g.get("gap", "") for g in blocking
        ]
        return None

    return (
        f"{len(blocking)} blocking gap(s) under a {verdict or 'missing'} "
        f"verdict: {'; '.join(g.get('gap', '') for g in blocking[:2])}"
    )


def build_rationale(
    selected: list[dict], rejected: list[dict], tier_b: dict, tier_a: dict
) -> str:
    if not selected:
        return (
            "No candidate survived deep evaluation. Every deep-evaluated "
            "patent was either NOT_VIABLE or carried a blocking gap."
        )

    L = []
    L.append("## Why this selection\n")

    if tier_b.get("comparative_note"):
        L.append(
            f"Comparative read across the shortlist: {tier_b['comparative_note']}\n"
        )

    for i, ev in enumerate(selected, 1):
        cand = ev["_candidate"]
        tb = ev.get("_tier_b", {})
        mech = ev.get("mechanism_analysis", {})

        L.append(f"### {i}. {ev['patent_id']} — {cand.get('title', '')}\n")
        L.append(f"- Verdict: **{ev.get('verdict')}**")
        L.append(
            f"- Retrieved via: {'/'.join(cand['families'])} family "
            f"({', '.join(cand['domains'][:3])})"
            + (" — found only by far-domain search" if cand["far_only"] else "")
        )
        L.append(f"- Transfer confidence: {mech.get('transfer_confidence', '?')}")
        L.append(f"- Tier B weighted score: {tb.get('weighted_score', '?')}")
        L.append(f"- Adaptation burden: {tb.get('adaptation_burden', '?')}")
        if tb.get("why_ranked_here"):
            L.append(f"- What separated it: {tb['why_ranked_here']}")
        if mech.get("transfer_argument"):
            L.append(f"\nTransfer argument: {mech['transfer_argument']}\n")

        mapped = ev.get("requirement_mapping") or []
        met = [m for m in mapped if str(m.get("status")).upper() == "MET"]
        unknown = [m for m in mapped if str(m.get("status")).upper() == "UNKNOWN"]
        L.append(
            f"- Requirements: {len(met)} MET with quoted support, "
            f"{len(unknown)} UNKNOWN of {len(mapped)} assessed"
        )
        if ev.get("_demoted_requirements"):
            L.append(
                f"- Demoted for lack of quote: "
                f"{', '.join(str(r) for r in ev['_demoted_requirements'])}"
            )
        L.append("")

    if rejected:
        L.append("### Why the others did not win\n")
        for r in rejected:
            L.append(f"- `{r['patent_id']}` ({r['verdict']}): {r['reason']}")
        L.append("")

    L.append("### Criteria this was judged against\n")
    for c in tier_a["criteria"].get("criteria", []):
        L.append(
            f"- **{c.get('name')}** (weight {c.get('weight')}, "
            f"{c.get('provenance', '?')}): {c.get('definition', '')}"
        )

    return "\n".join(L)
