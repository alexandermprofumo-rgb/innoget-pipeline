"""Stage 9 builds the review package a person uses to check the proposal claim by claim
before submitting it by hand.

The pipeline drafts. A human reviews and submits. Nothing here submits anything
anywhere, and no stage in this pipeline holds a submission credential.

The package is built around one question: can a reviewer verify this proposal
without rerunning the pipeline. That means the grounding note is not a summary,
it is a claim-by-claim trace back to the patent text, so overclaiming is
findable by reading rather than by trusting.

The synthesized criteria appear here as well as in Stage 6's artifact, because
a weak proposal has two causes with opposite fixes: a bad candidate, or good
candidates measured against bad criteria. The reviewer needs both in front of
them to tell which.
"""

from __future__ import annotations

from datetime import datetime, timezone

STAGE = "stage9_review_package"


def run(
    proposal: dict,
    selection: dict,
    tier_a: dict,
    tier_b: dict,
    retrieval: dict,
    queries_artifact: dict,
    structured: dict,
    parsed: dict,
    intake: dict,
    challenge_id: str,
    store,
    ledger: dict | None = None,
    analysis: dict | None = None,
) -> dict:
    files = {}

    grounding = build_grounding_note(proposal, selection, analysis)
    criteria_md = build_criteria_note(tier_a, structured)
    rationale = selection.get("rationale", "")
    evidence_gaps = build_evidence_gaps(selection, retrieval)
    attachments = build_attachments_note(
        selection, retrieval, queries_artifact, analysis
    )
    index = build_index(
        proposal,
        selection,
        tier_a,
        retrieval,
        queries_artifact,
        parsed,
        intake,
        challenge_id,
        store,
    )

    if proposal.get("proposal_markdown"):
        files["proposal.md"] = proposal["proposal_markdown"]
    files["grounding_note.md"] = grounding
    files["evaluation_criteria.md"] = criteria_md
    files["selection_rationale.md"] = rationale
    files["evidence_gaps.md"] = evidence_gaps
    files["suggested_attachments.md"] = attachments
    if ledger and ledger.get("entries"):
        # Included whatever the outcome: on a run that submits nothing this is
        # the only artifact carrying a result.
        import near_miss_ledger

        files["near_misses.md"] = near_miss_ledger.render(ledger)
    files["README.md"] = index

    for name, content in files.items():
        store.write_text(f"review/{name}", content)

    store.chain.log(
        STAGE,
        f"review package written to {store.review_dir.name}/ ({len(files)} files)",
    )
    store.chain.log(STAGE, "pipeline drafts only; submission stays manual")

    return {
        "files": sorted(files),
        "review_dir": str(store.review_dir),
        "proposal_included": bool(proposal.get("proposal_markdown")),
        "auto_submit": False,
    }


def build_grounding_note(
    proposal: dict, selection: dict, analysis: dict | None = None
) -> str:
    L = ["# Claim grounding note\n"]
    L.append(
        "Every claim the proposal is entitled to make, traced to its source. "
        "Read the proposal against this. Anything asserted there that is not "
        "supported here is an overclaim and should be cut before submission.\n"
    )

    if proposal.get("skipped"):
        L.append(f"No proposal was drafted: {proposal.get('skip_reason')}\n")
        return "\n".join(L)

    # The headline figure gets its own warning, first, because it is the one
    # number a sponsor will test and the reviewer is the last person who can
    # catch it.
    pred = (analysis or {}).get("prediction_check") or {}
    if pred.get("verdict") == "OUTSIDE":
        L.append("## The headline figure did not match its own prediction\n")
        L.append(
            f"The analysis predicted **{pred.get('expected_low')} to "
            f"{pred.get('expected_high')}** before running, and the script "
            f"printed **{pred.get('headline')}** — outside that range by "
            f"{pred.get('miss_band_widths')} band width(s).\n"
        )
        L.append(
            "Either the script is wrong or the physical reasoning behind it "
            "is. Read `analysis.py` against the mechanism before this figure "
            "goes anywhere near a submission.\n"
        )
        if pred.get("expected_headline"):
            L.append(
                f"What it expected, in its own words: {pred['expected_headline']}\n"
            )
    elif pred.get("verdict") == "UNCHECKABLE":
        L.append("## The headline figure was not checked\n")
        L.append(
            f"{pred.get('why', 'no reason recorded')}. The number stands on "
            f"the script alone.\n"
        )

    interp = (analysis or {}).get("interpretation") or {}
    spread = (analysis or {}).get("spread") or {}
    if interp.get("ambiguous"):
        L.append("## The patent's claim admits more than one reading\n")
        L.append(f"{interp.get('fork', '')}\n")
        if spread.get("computed_branches", 0) > 1:
            L.append(
                f"Computed under each: **{spread.get('low')} to "
                f"{spread.get('high')} {spread.get('units', '')}** "
                f"(a factor of {spread.get('spread_ratio')}).\n"
            )
        for r in interp.get("readings") or []:
            value = (spread.get("by_branch") or {}).get(r.get("id"))
            L.append(f"- **[{r.get('id')}]** {r.get('reading', '')}  ")
            L.append(f'  quoting: *"{r.get("claim_quote", "")}"*  ')
            if value is not None:
                L.append(f"  gives: {value} {spread.get('units', '')}")
        L.append("")
        L.append(
            f"The step reported `{interp.get('resolution')}` as the reading "
            f"the patent supports: {interp.get('resolution_basis', '')}\n"
        )
        L.append(
            "Treat that resolution with suspicion. Across seven live runs "
            "every fork resolved to the first-listed reading and "
            "UNRESOLVED never fired, so the pipeline computes both branches "
            "rather than letting it choose. The reading is a judgement you "
            "or a domain expert should make, and it is the highest-value "
            "thing to check in this package.\n"
        )
        if interp.get("distinguishing_test"):
            L.append(f"**What would settle it:** {interp['distinguishing_test']}\n")

    for ev in selection["selected"]:
        cand = ev["_candidate"]
        L.append(f"## {ev.get('patent_id')} — {cand.get('title', '')}\n")

        fto = ev.get("fto_analysis", {})
        L.append(
            f"**Public domain status:** {fto.get('public_domain_status', 'UNKNOWN')} "
            f"({fto.get('confidence', '?')} confidence)  "
        )
        L.append(f"**Basis:** {fto.get('basis', '(none recorded)')}  ")
        L.append(f"**Residual risk:** {fto.get('residual_risk', '(none recorded)')}\n")

        # Every quote is checked against the text actually retrieved for this
        # patent before it is printed as "Patent text supporting it". Without
        # this, a quote the model produced but the corpus cannot corroborate
        # reaches the reviewer indistinguishable from a verified one -- and
        # this is the document that tells them to treat anything unsupported
        # here as an overclaim. Measured on the live set: 5 of 35 quotes were
        # genuinely absent, including the one carrying one
        # proposal's lead requirement. Elided quotes are matched fragment by
        # fragment, since exact substring matching alone wrongly flagged 4
        # legitimate quotations of retrieved text.
        import stage6_selection

        retrieved = stage6_selection._normalize_for_match(
            " ".join(
                str(x)
                for x in (
                    cand.get("title", ""),
                    cand.get("abstract", ""),
                    cand.get("claims") or cand.get("claims_text") or "",
                )
                if x
            )
        )

        L.append("### Requirement-by-requirement\n")
        L.append("| Requirement | Status | Patent text supporting it |")
        L.append("|---|---|---|")
        unverified = []
        for m in ev.get("requirement_mapping") or []:
            raw_quote = (m.get("source_quote") or "").strip()
            quote = raw_quote.replace("|", "\\|")
            quote = (quote[:180] + "...") if len(quote) > 180 else quote
            status = m.get("status", "?")
            if m.get("demoted_from"):
                status = f"{status} (demoted from {m['demoted_from']})"
            if (
                raw_quote
                and retrieved
                and not stage6_selection.quote_is_grounded(raw_quote, retrieved)
            ):
                unverified.append(str(m.get("requirement_id")))
                quote = f"**NOT FOUND in retrieved text** — {quote}"
            L.append(
                f"| [{m.get('requirement_id')}] "
                f"{(m.get('requirement_text') or '')[:70]} | {status} | "
                f"{quote or '*nothing in the patent addresses this*'} |"
            )
        L.append("")

        if unverified:
            L.append(
                f"> **{len(unverified)} quote(s) above could not be found in the "
                f"text retrieved for this patent** ({', '.join(unverified)}). "
                f"Only {len(retrieved)} characters were retrieved — title, "
                f"abstract and the first claim; the full specification was not. "
                f"Those quotes may well be genuine specification language, but "
                f"nothing on record corroborates them. Do not rely on them, and "
                f"do not repeat them to the sponsor as patent text, until they "
                f"are checked against the patent itself.\n"
            )

        unknown = [
            m
            for m in ev.get("requirement_mapping") or []
            if str(m.get("status")).upper() in ("UNKNOWN", "NOT_MET")
        ]
        if unknown:
            L.append("### Requirements the patent does NOT establish\n")
            L.append("The proposal must not claim these. If it does, cut it.\n")
            for m in unknown:
                L.append(
                    f"- [{m.get('requirement_id')}] {m.get('requirement_text', '')} "
                    f"({m.get('status')})"
                )
            L.append("")

        if ev.get("unsupported_claims_avoided"):
            L.append("### Claims deliberately not made\n")
            for c in ev["unsupported_claims_avoided"]:
                L.append(f"- {c}")
            L.append("")

    lint = proposal.get("marker_lint") or {}
    if lint.get("total"):
        L.append("## AI-marker hits to edit out by hand\n")
        L.append(
            "These were flagged, not stripped. Rewrite the sentence rather "
            "than deleting the word: deletion leaves the shape that wanted it.\n"
        )
        for cat, items in lint.get("hits", {}).items():
            if items:
                L.append(f"**{cat}** ({len(items)})")
                for h in items[:8]:
                    L.append(f"- `{h}`")
                L.append("")
    return "\n".join(L)


def build_criteria_note(tier_a: dict, structured: dict) -> str:
    criteria = tier_a["criteria"]
    L = ["# Evaluation criteria\n"]
    L.append(
        'What this pipeline decided "good" meant for this challenge. '
        "Check these first. If a proposal looks weak, the cause is either a "
        "bad candidate or bad criteria, and only these tell you which.\n"
    )

    stated = structured.get("stated_eval_criteria") or []
    if stated:
        L.append("## Criteria the challenge stated itself\n")
        for c in stated:
            L.append(f"- {c.get('criterion')}")
        L.append("")
    else:
        L.append(
            "The challenge stated no evaluation criteria, so all of the "
            "below were synthesized by the pipeline.\n"
        )

    L.append("## Synthesized criteria\n")
    L.append("| Criterion | Weight | Provenance | Derived from |")
    L.append("|---|---|---|---|")
    for c in criteria.get("criteria", []):
        L.append(
            f"| **{c.get('name')}** | {c.get('weight')} | "
            f"{c.get('provenance', '?')} | {c.get('derived_from', '')} |"
        )
    L.append("")

    for c in criteria.get("criteria", []):
        L.append(f"### {c.get('name')}\n")
        L.append(f"{c.get('definition', '')}\n")
        L.append(f"*Discriminating test:* {c.get('discriminating_test', '')}\n")

    if criteria.get("disqualifiers"):
        L.append("## Disqualifiers\n")
        for d in criteria["disqualifiers"]:
            L.append(f"- {d}")
        L.append("")

    if criteria.get("what_good_looks_like"):
        L.append("## What a good candidate looks like here\n")
        L.append(criteria["what_good_looks_like"] + "\n")

    ps = structured.get("provenance_summary", {})
    L.append("## Requirement provenance\n")
    L.append(f"- STATED by the challenge: {ps.get('stated', 0)}")
    L.append(
        f"- INFERRED by the pipeline: {ps.get('inferred', 0)} "
        f"({ps.get('inferred_ratio', 0):.0%})\n"
    )
    if ps.get("inferred_ratio", 0) > 0.5:
        L.append(
            "Most requirements are inferred. Candidates were gated partly on "
            "assumptions the sponsor never made. Worth checking before "
            "submission.\n"
        )
    return "\n".join(L)


def build_evidence_gaps(selection: dict, retrieval: dict) -> str:
    L = ["# Evidence gaps\n"]
    L.append(
        "Where outside evidence would strengthen the submission, and what "
        "to go find. The pipeline searched patents only, so anything from "
        "the trade literature, standards bodies or field trials is outside "
        "what it could see.\n"
    )

    if not selection.get("selected"):
        L.append("No candidate selected, so there is nothing to strengthen.\n")
        return "\n".join(L)

    for ev in selection["selected"]:
        L.append(f"## {ev.get('patent_id')}\n")
        gaps = ev.get("gap_analysis") or []
        if not gaps:
            L.append(
                "No gaps recorded by the deep evaluation. Treat that with "
                "suspicion rather than relief: a transfer across industries "
                "with genuinely no open questions is unusual.\n"
            )
        for g in gaps:
            L.append(f"### [{g.get('severity')}] {g.get('gap')}\n")
            L.append(f"- **What would close it:** {g.get('validation_path', '')}")
            L.append(
                f"- **Found in the patent corpus:** "
                f"{'yes' if g.get('evidence_in_corpus') else 'no, look outside'}"
            )
            if not g.get("evidence_in_corpus"):
                L.append(
                    f"- **Where to look:** trade literature, standards "
                    f"documents or supplier data for "
                    f"{', '.join(ev['_candidate'].get('domains', [])[:2])}"
                )
            L.append("")

        for m in ev.get("requirement_mapping") or []:
            if str(m.get("status")).upper() == "UNKNOWN":
                L.append(
                    f"- Requirement [{m.get('requirement_id')}] is UNKNOWN "
                    f"from the patent alone. Evidence that the mechanism "
                    f"holds under this condition would convert a hedge into "
                    f"a claim."
                )
        L.append("")

    stats = retrieval.get("stats", {})
    if stats.get("empty_far_domains"):
        L.append("## Reaches that returned nothing\n")
        L.append(
            "These far-domain searches came back empty. If the sponsor "
            "pushes back on novelty, a manual look at these is the next "
            "place to go.\n"
        )
        for d in stats["empty_far_domains"]:
            L.append(f"- {d}")
        L.append("")
    return "\n".join(L)


def build_attachments_note(
    selection: dict,
    retrieval: dict,
    queries_artifact: dict,
    analysis: dict | None = None,
) -> str:
    L = ["# Suggested attachments\n"]
    L.append("What to attach to the submission, and what to add by hand.\n")
    L.append("## From the pipeline\n")
    L.append("| Attachment | Source file | Attach? |")
    L.append("|---|---|---|")

    # The analysis artifacts lead the table. The proposal states a computed
    # figure and points at them; a reader who wants to check it has nowhere
    # else to go, and this note used to omit the three files that make the
    # estimate checkable rather than asserted.
    if analysis and analysis.get("computed"):
        d = analysis.get("artifacts_dir") or ""
        res = (analysis.get("execution") or {}).get("result") or {}
        # Units are a free-text field and run long ("dimensionless (melting rate
        # ratio patent/conventional)"), which turns one table cell into a
        # paragraph. The full string is in the CSV being pointed at.
        headline = f"{res.get('headline')} {(res.get('units') or '')[:24]}".strip()
        L.append(
            f"| Assumptions table ({headline}) | `{d}/assumptions.csv` | "
            "Yes. Every parameter behind the estimate, with its source and "
            "the range it is believed to lie in. |"
        )
        L.append(
            f"| Analysis script | `{d}/analysis.py` | "
            "Yes. It is what separates a computed estimate from a claimed "
            "one, and it is short enough to read. |"
        )
        if analysis.get("figure"):
            L.append(
                f"| Sensitivity figure | `{analysis['figure']}` | "
                "Yes. Shows which assumptions the result actually turns on. |"
            )
    elif analysis is not None:
        L.append(
            "| Analysis artifacts | none produced | "
            f"N/A. No number was computed: "
            f"{analysis.get('why_not') or 'the analysis did not run'}. |"
        )

    L.append(
        "| Requirement mapping table | `review/grounding_note.md` | "
        "Yes. It is the credibility of the whole submission. |"
    )
    L.append(
        "| Public-domain / FTO note | `review/grounding_note.md` | "
        "Yes, if status is EXPIRED or LIKELY_EXPIRED. |"
    )
    L.append(
        "| Evaluation criteria | `review/evaluation_criteria.md` | "
        "Only if the sponsor stated no criteria of its own. |"
    )
    L.append(
        "| Retrieval provenance | `05_inspection_report.md` | "
        "Optional. Shows how wide the search reached. |"
    )

    if len(selection.get("selected", [])) > 1:
        L.append(
            "| Combination diagram | not generated; draw by hand | "
            "Yes. Two patents are being proposed together. |"
        )
    L.append("")

    ev = (analysis or {}).get("evidence") or {}
    if ev.get("unused"):
        # What the analysis passed over. A reviewer asking "was there anything
        # better available" cannot answer it from the citations alone, because
        # those only record what was taken.
        L.append("## Evidence that was found and not used\n")
        L.append(
            f"{ev.get('offered')} source(s) were retrieved and "
            f"{len(ev.get('used') or [])} were cited. The rest are below, "
            f"in case one of them belongs in the submission by hand.\n"
        )
        for o in ev["unused"]:
            L.append(
                f"- [{o.get('need_id')}] `{o.get('ref')}` "
                f"({o.get('retriever')}, {o.get('support')}) "
                f"{o.get('label', '')}"
            )
        L.append("")

    unsourced = (analysis or {}).get("unsourced_parameters") or []
    if unsourced:
        L.append(
            "**Do not attach the assumptions table until these are "
            "traced.** They carry no recorded source, and a sponsor's "
            "engineer reading the CSV will find them before you do:\n"
        )
        for a in unsourced:
            L.append(
                f"- [ ] `{a.get('parameter')}` = {a.get('value')} "
                f"{a.get('units', '')}".rstrip()
            )
        L.append("")

    L.append("## To source externally\n")
    for ev in selection.get("selected", []):
        for g in ev.get("gap_analysis") or []:
            if not g.get("evidence_in_corpus"):
                L.append(
                    f"- [ ] Evidence for: {g.get('gap')} "
                    f"(would come from: {g.get('validation_path', '')})"
                )
    L.append("- [ ] Any independent confirmation of the patent's legal status")
    L.append("")

    L.append("## Before sending\n")
    L.append(
        "- [ ] Read the proposal against `grounding_note.md`; cut anything unsupported"
    )
    L.append("- [ ] Fix the flagged AI markers by rewriting, not deleting")
    L.append("- [ ] Confirm the patent status independently")
    L.append("- [ ] Confirm no exclusion in the challenge is violated")
    L.append(
        '- [ ] Check nothing reads as "we": the document is impersonal on '
        "purpose, and a plural implies a team behind a submission made by "
        "one person"
    )
    return "\n".join(L)


def build_index(
    proposal,
    selection,
    tier_a,
    retrieval,
    queries_artifact,
    parsed,
    intake,
    challenge_id,
    store,
) -> str:
    stats = retrieval.get("stats", {})
    L = [f"# Review package — {challenge_id}\n"]
    L.append(f"Challenge: **{parsed.get('title', '(untitled)')}**  ")
    L.append(f"Generated: {datetime.now(timezone.utc).isoformat()}  ")
    L.append(
        f"Fit screen: {intake['fit_screen']['decision']} "
        f"({intake['fit_screen'].get('reason', '')})\n"
    )
    L.append(
        "**This is a draft. Nothing was submitted. Review, edit, then submit "
        "by hand.**\n"
    )

    findings = selection.get("near_domain_findings") or []
    if findings:
        # A near-domain winner is a result rather than a failure, though not a
        # submission. Leading with it keeps the reader from reading
        # "no proposal" as "nothing was found".
        L.append("## No submission — near-domain finding\n")
        L.append(
            "The strongest candidate sits in the sponsor's own field, so "
            "the pipeline recorded it rather than arguing for it.\n"
        )
        for f in findings:
            L.append(f"### `{f['patent_id']}` — {f.get('title', '')}\n")
            L.append(f"- Deep-evaluation verdict: {f.get('verdict')}")
            L.append(f"- Route: {f.get('route')}")
            if f.get("domains"):
                L.append(f"- Domains: {', '.join(f['domains'])}")
            L.append(f"- Why not submitted: {f.get('why_not_submitted', '')}")
            L.append(f"- What would change this: {f.get('what_would_change_this', '')}")
            if f.get("mechanism"):
                L.append(f"\nMechanism: {f['mechanism']}\n")
        L.append("")

    if proposal.get("skipped"):
        L.append(f"## No proposal\n\n{proposal.get('skip_reason')}\n")
    else:
        ev = selection["selected"][0]
        cand = ev["_candidate"]
        L.append("## Selected\n")
        L.append(f"- Patent: `{ev.get('patent_id')}` — {cand.get('title', '')}")
        L.append(f"- Verdict: {ev.get('verdict')}")
        L.append(
            f"- Found via: {'/'.join(cand['families'])} family, "
            f"{', '.join(cand['domains'][:3])}"
        )
        if cand["far_only"]:
            L.append(
                "- **Found only by cross-domain search.** The sponsor's own "
                "field would not have surfaced it."
            )
        L.append(f"- Proposal length: {proposal.get('word_count', 0)} words")
        lint_total = (proposal.get("marker_lint") or {}).get("total", 0)
        L.append(f"- AI markers to fix by hand: {lint_total}\n")

    L.append("## Retrieval\n")
    L.append(
        f"- Candidates: {stats.get('total_candidates', 0)} "
        f"({stats.get('near_count', 0)} near / {stats.get('far_count', 0)} far)"
    )
    L.append(f"- Found only by far-domain search: {stats.get('far_only_count', 0)}\n")

    L.append("## Files\n")
    L.append("| File | What it is |")
    L.append("|---|---|")
    L.append("| `proposal.md` | The draft. |")
    L.append(
        "| `grounding_note.md` | Every claim traced to patent text. Read the "
        "proposal against this. |"
    )
    L.append("| `evaluation_criteria.md` | What the pipeline decided good meant. |")
    L.append("| `selection_rationale.md` | Why this candidate beat the others. |")
    L.append("| `evidence_gaps.md` | What outside evidence would strengthen it. |")
    L.append(
        "| `suggested_attachments.md` | What to attach, plus a pre-send checklist. |"
    )
    L.append("")
    L.append("## Quality chain\n")
    L.append("```")
    L.append(store.chain.summary())
    L.append("```")
    return "\n".join(L)
