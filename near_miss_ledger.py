"""Records every eliminated candidate, why it failed and what would rescue it.

On several challenges the disqualification gate and the computability floor leave
nothing to submit, and there the ledger is the only artifact that says what was
found, why each candidate failed and which failures are worth attacking.

Two fields do the real work.

`supplement_needed` states in one concrete sentence what would make the
candidate viable, a rheology dataset, a bench measurement, a second patent
covering the requirement it misses. Without it the ledger is a list of
rejections, which nobody can act on.

`pairs_with` flags candidates whose coverage gaps are complementary. Two patents
that each miss what the other supplies are the seed of a two-patent proposal,
and that pairing is invisible when each is judged alone.

Sorted by `rescuable` so a reader sees the recoverable ones first, rather than
scrolling through unrecoverable ones to find them.
"""

from __future__ import annotations

import config

# Elimination points, in pipeline order.
AT_GATE = "gate"
AT_TIER_B = "6B"
AT_TIER_C = "6C"
AT_STAGE_7 = "7"

# Whether a reason can plausibly be overturned by supplying something.
# A patent the sponsor already cites cannot be un-cited, and a mechanism on sale
# cannot be un-sold; those are facts about the world. A missing dataset or an
# unquantified transfer is work someone could do.
UNRESCUABLE_REASONS = {
    "SPONSOR_CITES",
    "ALREADY_COMMERCIALISED",
    "NO_TRANSFERABLE_MECHANISM",
}


def _requirement_split(entry: dict) -> tuple[list[str], list[str]]:
    """Which requirements a candidate covered, and which it missed."""
    covered, missed = [], []
    coverage = (
        entry.get("requirement_coverage") or entry.get("must_have_compliance") or []
    )
    for item in coverage:
        rid = item.get("id")
        if not rid:
            continue
        status = str(item.get("status", "")).upper()
        (covered if status in ("MET", "PARTIAL") else missed).append(rid)
    return covered, missed


def _supplement_for(reason_code: str, entry: dict, scores: dict) -> str:
    """
    One concrete sentence: what would make this candidate viable.

    Deliberately specific to the reason it failed. "More evidence needed" is the
    kind of line that makes a ledger unreadable, because it is true of
    everything and actionable for nothing.
    """
    if reason_code == "SPONSOR_CITES":
        return (
            "Nothing. The sponsor's own portfolio cites this patent, so they "
            "already know it; no supplement changes that."
        )
    if reason_code == "ALREADY_COMMERCIALISED":
        return (
            "Nothing. The mechanism is on sale in this market, so the sponsor "
            "can buy it rather than be told about it."
        )
    if reason_code == "NO_TRANSFERABLE_MECHANISM":
        return (
            "Nothing from this patent. Its claims are a composition list or a "
            "bare use claim, so there is no mechanism to carry across."
        )
    if reason_code == "NOT_COMPUTABLE":
        return (
            "A named model and the parameters to run it. Identify one quantity "
            "this transfer would change, and a published relation that "
            "predicts it from the patent's disclosed geometry or composition."
        )
    if reason_code == "LOW_BOTTLENECK_FIT":
        missed = _requirement_split(entry)[1]
        return (
            "A second patent covering the binding constraint this one does "
            "not address"
            + (f" (misses {', '.join(missed[:3])})" if missed else "")
            + ", or evidence that the mechanism bears on it after all."
        )
    if reason_code == "WEAK_VERDICT":
        return (
            "Evidence for the transfer the deep evaluation could not find in "
            "the patent: a worked example, a measured parameter, or "
            "literature showing the mechanism holds under this challenge's "
            "conditions."
        )
    if reason_code == "NEAR_DOMAIN":
        return (
            "Evidence the sponsor has not worked this specific art. The "
            "citation check clearing it, plus no commercial product using "
            "the mechanism, would make it submittable."
        )
    if reason_code == "NOT_DEEP_EVALUATED":
        return (
            "Nothing missing — it cleared every floor but ranked below the "
            "candidates that reached deep evaluation. Re-runnable as-is if "
            "the leaders fall through."
        )
    return (
        "Unclear. This candidate was eliminated for a reason the ledger does "
        "not have a supplement rule for; read the evidence line."
    )


def _rescuable(reason_code: str, scores: dict) -> bool:
    if reason_code in UNRESCUABLE_REASONS:
        return False
    # A candidate that addresses nothing about the bottleneck is not rescued by
    # supplying data; it is the wrong candidate.
    if (
        reason_code == "LOW_BOTTLENECK_FIT"
        and int(scores.get("bottleneck_fit", 0)) <= 1
    ):
        return False
    return True


def from_gate(gate: dict) -> list[dict]:
    """Ledger entries for everything the disqualification gate removed."""
    out = []
    for e in gate.get("eliminated") or []:
        code = e.get("reason_code", "UNKNOWN")
        out.append(
            {
                "patent": e.get("patent_id"),
                "title": e.get("title", ""),
                "far_only": e.get("far_only", False),
                "eliminated_at": AT_GATE,
                "reason_code": code,
                "evidence": e.get("evidence", ""),
                "requirements_covered": [],
                "requirements_missed": [],
                "supplement_needed": _supplement_for(code, {}, {}),
                "rescuable": _rescuable(code, {}),
                "pairs_with": [],
            }
        )
    return out


def from_tier_b(tier_b: dict, survivors: list[dict]) -> list[dict]:
    """
    Entries for candidates Tier B scored but did not shortlist.

    Scores are carried through: which floor a candidate missed, and by how much,
    is the difference between "nearly made it" and "wrong candidate", and a
    ledger that hides that is a list nobody can triage.
    """
    by_id = {c["patent_id"]: c for c in survivors}
    out = []
    for entry in tier_b.get("not_shortlisted") or []:
        pid = entry.get("patent_id")
        cand = by_id.get(pid) or {}
        scores = entry.get("scores") or {}
        bn = int(scores.get("bottleneck_fit", 0) or 0)
        comp = int(scores.get("computability", 0) or 0)
        if (
            comp < config.TIER_B_MIN_COMPUTABILITY
            and bn >= config.TIER_B_MIN_BOTTLENECK_FIT
        ):
            code = "NOT_COMPUTABLE"
        elif bn < config.TIER_B_MIN_BOTTLENECK_FIT:
            code = "LOW_BOTTLENECK_FIT"
        else:
            code = "RANKED_BELOW_CAP"
        covered, missed = _requirement_split(entry)
        out.append(
            {
                "patent": pid,
                "title": cand.get("title", ""),
                "far_only": cand.get("far_only", False),
                "eliminated_at": AT_TIER_B,
                "reason_code": code,
                "evidence": entry.get("reason", ""),
                "scores": scores,
                "requirements_covered": covered,
                "requirements_missed": missed,
                "supplement_needed": _supplement_for(code, entry, scores),
                "rescuable": _rescuable(code, scores),
                "pairs_with": [],
            }
        )
    return out


def from_selection(selection: dict, tier_b: dict | None = None) -> list[dict]:
    """
    Entries for candidates that reached deep evaluation and lost there.

    Requirement coverage is pulled back off the Tier B shortlist. Tier B only
    emits per-requirement coverage for candidates it shortlists, so without this
    the shortlisted-but-not-deep-evaluated entries arrive with empty coverage and
    pairing has nothing to work on, which is how the ledger reported zero
    complementary pairs on its first real run.
    """
    coverage_by_id = {}
    for entry in (tier_b or {}).get("shortlist") or []:
        cov = entry.get("requirement_coverage") or entry.get("must_have_compliance")
        if cov:
            coverage_by_id[entry.get("patent_id")] = entry
    out = []
    for r in selection.get("rejected") or []:
        verdict = str(r.get("verdict", "")).upper()
        reason = r.get("reason", "")
        if "near-domain" in reason:
            code, at = "NEAR_DOMAIN", AT_STAGE_7
        elif verdict == "NOT_DEEP_EVALUATED":
            code, at = "NOT_DEEP_EVALUATED", AT_TIER_B
        else:
            code, at = "WEAK_VERDICT", AT_TIER_C
        src = coverage_by_id.get(r.get("patent_id"))
        covered, missed = _requirement_split(src) if src else ([], [])
        cand = (src or {}).get("_candidate") or {}
        out.append(
            {
                "patent": r.get("patent_id"),
                "title": cand.get("title", ""),
                "far_only": cand.get("far_only", False),
                "eliminated_at": at,
                "reason_code": code,
                "evidence": reason,
                "requirements_covered": covered,
                "requirements_missed": missed,
                "supplement_needed": _supplement_for(code, {}, {}),
                "rescuable": _rescuable(code, {}),
                "pairs_with": [],
            }
        )
    return out


def find_pairs(entries: list[dict]) -> None:
    """
    Link candidates whose coverage gaps are complementary, in place.

    Two patents that each supply what the other misses are the seed of a
    two-patent proposal. That is invisible when candidates are judged one at a
    time, which is the only way anything else in this pipeline judges them.
    """
    considered = [
        e
        for e in entries
        if e["rescuable"]
        and (e.get("requirements_missed") or e.get("requirements_covered"))
    ]
    for a in considered:
        a_missed, a_covered = (
            set(a["requirements_missed"]),
            set(a["requirements_covered"]),
        )
        if not a_missed:
            continue
        for b in considered:
            if b.get("patent") == a.get("patent"):
                continue
            b_covered = set(b["requirements_covered"])
            supplied = a_missed & b_covered
            # Complementary means it fills a gap AND does not simply duplicate
            # what this candidate already covers.
            if supplied and not b_covered.issubset(a_covered):
                a["pairs_with"].append(
                    {
                        "patent": b["patent"],
                        "supplies": sorted(supplied),
                    }
                )
        a["pairs_with"] = a["pairs_with"][: config.LEDGER_MAX_PAIRS]


_STAGE_ORDER = {AT_GATE: 0, AT_TIER_B: 1, AT_TIER_C: 2, AT_STAGE_7: 3}


def _dedupe(entries: list[dict]) -> list[dict]:
    """
    Keep one entry per patent: whichever recorded its earliest elimination.

    Before the gate-ranking fix, a gate-disqualified candidate could still be
    ranked downstream, so the same patent entered the ledger twice -- once
    correctly unrescuable from the gate, once "rescuable" from whichever later
    stage ranked it anyway. The same double-entry also happens gate-independent
    when a candidate reaches both Tier B's not_shortlisted and Stage 7's
    rejected list. Either way the ledger's counts were inflated and its two
    entries for one patent could disagree with each other.
    """
    best: dict[str, dict] = {}
    for e in entries:
        pid = e.get("patent")
        if pid is None:
            continue
        rank = _STAGE_ORDER.get(e.get("eliminated_at"), len(_STAGE_ORDER))
        cur = best.get(pid)
        cur_rank = (
            _STAGE_ORDER.get(cur.get("eliminated_at"), len(_STAGE_ORDER))
            if cur
            else None
        )
        if cur is None or rank < cur_rank:
            best[pid] = e
    return list(best.values())


def build(
    gate: dict | None,
    tier_b: dict | None,
    selection: dict | None,
    survivors: list[dict] | None = None,
    store=None,
) -> dict:
    """Assemble the full ledger, sorted rescuable-first."""
    entries: list[dict] = []
    if gate:
        entries += from_gate(gate)
    if tier_b:
        entries += from_tier_b(tier_b, survivors or [])
    if selection:
        entries += from_selection(selection, tier_b)

    entries = _dedupe(entries)
    find_pairs(entries)
    # Rescuable first, then far-only ahead of near-domain: a recoverable
    # cross-domain candidate is the most valuable thing in this list, because it
    # is what the pipeline exists to find and it nearly worked.
    entries.sort(
        key=lambda e: (not e["rescuable"], not e.get("far_only"), str(e.get("patent")))
    )

    rescuable = [e for e in entries if e["rescuable"]]
    paired = [e for e in entries if e["pairs_with"]]
    summary = {
        "total": len(entries),
        "rescuable": len(rescuable),
        "rescuable_far_only": sum(1 for e in rescuable if e.get("far_only")),
        "with_pairs": len(paired),
        "by_reason": _count(entries, "reason_code"),
        "by_stage": _count(entries, "eliminated_at"),
    }

    if store:
        store.chain.log(
            "near_miss_ledger",
            f"{summary['total']} eliminated candidates recorded; "
            f"{summary['rescuable']} rescuable "
            f"({summary['rescuable_far_only']} of them far-domain), "
            f"{summary['with_pairs']} with a complementary pair",
        )
    return {"entries": entries, "summary": summary}


def _count(entries: list[dict], key: str) -> dict:
    out: dict[str, int] = {}
    for e in entries:
        out[e.get(key, "?")] = out.get(e.get(key, "?"), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def render(ledger: dict) -> str:
    """Markdown for the review package."""
    s = ledger["summary"]
    L = [
        "# Near misses\n",
        f"{s['total']} candidates were eliminated. **{s['rescuable']} are "
        f"rescuable** — something specific would make them viable — and "
        f"{s['rescuable_far_only']} of those are cross-domain.\n",
        "This is the part of the run worth reading when nothing was submitted: "
        "it says what was found and what it would take.\n",
    ]

    rescuable = [e for e in ledger["entries"] if e["rescuable"]]
    if rescuable:
        L.append("## Rescuable\n")
        for e in rescuable:
            marker = " **[cross-domain]**" if e.get("far_only") else ""
            L.append(f"### `{e['patent']}`{marker} — {e.get('title', '')}\n")
            L.append(f"- Eliminated at: {e['eliminated_at']} ({e['reason_code']})")
            if e.get("evidence"):
                L.append(f"- Why: {e['evidence']}")
            if e.get("scores"):
                sc = e["scores"]
                L.append(
                    f"- Scores: bottleneck {sc.get('bottleneck_fit')}, "
                    f"novelty {sc.get('novelty_distance')}, computability "
                    f"{sc.get('computability')}, evidence "
                    f"{sc.get('patent_evidence')}"
                )
            L.append(f"- **What would fix it:** {e['supplement_needed']}")
            for p in e.get("pairs_with") or []:
                L.append(
                    f"- **Pairs with `{p['patent']}`** — supplies "
                    f"{', '.join(p['supplies'])}"
                )
            L.append("")

    unrescuable = [e for e in ledger["entries"] if not e["rescuable"]]
    if unrescuable:
        L.append("## Not rescuable\n")
        L.append("| Patent | Stage | Reason | Evidence |")
        L.append("|---|---|---|---|")
        for e in unrescuable:
            ev = (e.get("evidence") or "").replace("|", "/")[:90]
            L.append(
                f"| `{e['patent']}` | {e['eliminated_at']} | "
                f"{e['reason_code']} | {ev} |"
            )
        L.append("")
    return "\n".join(L)
