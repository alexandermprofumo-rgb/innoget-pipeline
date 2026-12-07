"""Stage 8 (Opus) drafts the proposal in one call and checks it against style and
content rules.

One call, no cleanup pass. A second model editing Opus prose flattens exactly
what makes it worth reading: the specificity, the varying section weight, the
willingness to spend four paragraphs on the mechanism that matters and two
sentences on the one that does not. A cleanup pass optimises toward the mean,
and the mean is what "bulk AI" reads like.

Marker avoidance is therefore a drafting constraint, not a post-process. The
instruction is "restructure so these never appear," not "write then delete."
Deleting an em dash leaves the sentence that wanted one; recasting the sentence
does not.

The substance requirements and the not-bulk-AI requirements are the same
requirement. Text dense with exact mechanisms, patent numbers and named
trade-offs cannot be produced without understanding the material, and reads that
way. Generic text reads generic because it is.

Everything is grounded in the Stage 6C/7 evaluation. The model is given the
evaluation output and told not to reach past it, because a fabricated
performance figure in a document a company reads is the one failure that costs
more than sending nothing.

A deterministic linter runs afterward. It only reports. It never edits, because
edit-after-generation is the thing this stage is built to avoid.
"""

from __future__ import annotations

import re

import config
import llm_client

STAGE = "stage8_proposal"

BANNED_WORDS = [
    "delve",
    "leverage",
    "underscore",
    "testament to",
    "navigate",
    "landscape",
    "realm",
    "crucial",
    "pivotal",
    "seamless",
    "robust",
]

SYSTEM = """\
You are writing a submission to an open-innovation challenge, for an engineer \
at the sponsoring company who has never heard of you and does not know why this \
document has arrived.

WHO IS READING, AND WHAT THEY NEED FIRST

They posted a technical problem publicly and are working through the responses. \
They do not know what you are proposing, where it came from, or why a patent is \
involved. Orient them in the first paragraph or you lose them.

What you are proposing is an ADAPTATION. An expired patent from another field \
describes a mechanism that bears on their problem; the submission is that \
mechanism carried across and reworked for their conditions, not the patent as \
written. Say this plainly at the top. A reader who thinks you are handing them \
someone else's screw design will reject it correctly, because the patent as \
filed does not solve their problem and was never meant to.

The opening must establish, in a few sentences a non-specialist could follow:
  what the proposed solution does about their specific bottleneck
  that its origin is an expired, public-domain patent, and from which field
  that adapting it is the work, and roughly what that adaptation involves

WHAT MAKES IT STRONG

The argument that this actually solves their problem. That is the document. \
Lead with what the sponsor gains and why the mechanism does something their \
current approach cannot, in their vocabulary and against their constraint.

Being public domain is a commercial argument, not a footnote. They can use it \
without licensing, royalty or negotiation. Say so early and once.

Specificity that proves you read the patent: the mechanism as claimed, at most \
one short quoted fragment with a claim number in parentheses, and a clear \
statement of what must change for their process.

Supporting evidence, in proportion. You are given a computed estimate and a \
measured cross-citation count. Both are support for the argument, NOT the \
argument. Give the headline figure and its range in plain terms, say what model \
produced it and what it assumes, and move on. Do not build the document around \
the arithmetic, do not lead a section with a model's name, and do not let \
parameter tables crowd out the reason any of it matters. An engineer who wants \
to check the numbers has the attachment; an engineer deciding whether to care \
needs the argument.

Where a measured non-obviousness figure is available, state it once, in a \
sentence a reader can absorb. Where it is not, say nothing about non-obviousness \
rather than reaching for an unfalsifiable claim.

Honesty about what is not established. Gaps belong in the document, ranked, at \
most three, each with who closes it and roughly how long. A gap you name is \
credible; a gap their engineer finds is fatal.

Never claim a performance figure the analysis did not compute or the patent \
does not state. If the evaluation marked a requirement UNKNOWN, it is unknown \
here too.

WHAT THE DOCUMENT IS NOT

It is not a story about how the patent was found. No account of searching, \
screening, ranking, corpora or patent family trees. The patent is identified and \
its expiry verified; how it surfaced is irrelevant to whether it works.

It carries no author biography, affiliation, age, credentials or institution.

It never mentions AI, models, LLMs, automated analysis, pipelines or tooling — \
not in passing, not as a methodology note, not as a caveat, not as a disclosure.

It uses no first person, singular or plural. "We propose", "our submission", \
"I have found" all say something about who is behind the document, and the \
plural says there is a team. Neither is established anywhere else in the \
document and the plural may simply be false. Write impersonally: "this proposal \
adapts", "the estimate assumes", "the redesign required is". The single \
exception is the quoted fragment of the patent, reproduced as its authors \
wrote it.

HOW IT MUST READ

Every section has a word cap and they are hard. The argument sections carry \
the document; uniform section lengths are themselves a tell.

The following constructions mark text as machine-written. Compose so they never \
arise rather than writing them and deleting them, which mostly means writing \
the sentence a different way from the start.

  Never use an em dash. Use a colon, a full stop, or a different clause order.
  Never use "it's not just X, it's Y", or any variant.
  Never group adjectives or examples in threes. Use two, or four, or one.
  Never open a paragraph with Moreover, Furthermore, Additionally, In conclusion.
  Never use: delve, leverage as a verb, underscore, testament to, navigate, \
landscape, realm, crucial, pivotal, seamless, robust as filler.
  Never end with a paragraph restating what was just said.
  Never restate the challenge back to the sponsor. They wrote it.
  Never close on a parallel-antithesis flourish ("X rather than Y", "not A but B").
  Never assert the quality of your own reasoning. Phrases like "an honest \
accounting", "mechanistically grounded", "the right physics" evaluate your own \
work instead of doing it. State the finding and let it stand.
  Outside the gaps section, avoid hedged verbs in load-bearing positions: \
"would quantify", "should reduce", "must be computed". Either it was computed or \
it belongs in the gaps.

Return the proposal as markdown. No preamble, no meta-commentary."""

USER = """\
THE CHALLENGE

Title: {title}
Sponsor's desired outcome: {desired_outcome}

Must-have requirements:
{must_haves}

Operational constraints:
{constraints}

Approaches the sponsor has already ruled out (do not propose these):
{exclusions}

The sponsor's own evaluation criteria:
{stated_criteria}

Criteria the pipeline synthesized for this challenge:
{synth_criteria}

THE UNDERLYING TECHNICAL PROBLEM (as abstracted by the pipeline)

{abstracted}

THE PROPOSED PATENT

[{patent_id}] {patent_title}
Assignee: {assignee}
Filing: {filing_date}   Grant: {grant_date}   Jurisdiction: {jurisdiction}
Anticipated expiry: {expiry_date}   Recorded legal status: {legal_status}
Public domain status: {pd_status} ({pd_basis})

If you state an expiry date in the proposal, use the anticipated expiry above
verbatim. Do not derive one from the grant or filing date.

Abstract:
{abstract}

NON-OBVIOUSNESS, MEASURED (use these numbers verbatim; do not soften or estimate)

{novelty}

COMPUTED ANALYSIS (this is the centre of the document)

{analysis}

MECHANISM ANALYSIS

What the patent does: {patent_mechanism}
What the challenge needs: {needed_mechanism}
Transfer argument: {transfer_argument}
Physical basis: {physical_basis}
Transfer confidence: {transfer_confidence}

REQUIREMENT MAPPING (this is your evidence base; do not exceed it)

{requirement_mapping}

GAPS FOUND (present these honestly, with validation paths)

{gaps}

ADAPTATION PLAN

{adaptation_plan}

RISKS

{risks}

VIABILITY CASE FROM THE EVALUATION

{viability_case}

CLAIMS THE EVALUATION EXPLICITLY DECLINED TO MAKE (do not make them either)

{avoided_claims}

{second_candidate}

---
Write the proposal to exactly this structure. The word caps are hard.

| Section | Cap | Content |
|---|---|---|
| Header block | 5 lines | Challenge, what is proposed in one line, patent number + expiry + public-domain status, the field it comes from, attachments |
| What this is | 120 w | Orient a reader who knows nothing. What the solution does about their bottleneck, that it originates in an expired public-domain patent from another field, and that the proposal is the adaptation of that mechanism rather than the patent as filed |
| Why it solves your problem | 220 w | The case, in their vocabulary, against their binding constraint. What their current approach cannot do and why this mechanism can. The strongest section |
| The mechanism, and what changes | 250 w | How it works as claimed, at most one quoted fragment with claim number, then specifically what must be redesigned for their conditions |
| Why this is not already in your field | 100 w | The measured figures if available, stated in one or two readable sentences. If not available, say nothing about non-obviousness |
| Estimated effect | 180 w | Headline figure and range in plain terms, the model behind it, the assumptions that most affect it, and a pointer to the attached table. Support, not centrepiece |
| Prediction and kill test | 100 w | A falsifiable prediction, the cheapest test using equipment they already have, and the threshold at which they should discard this |
| Gaps | 80 w, max 3 | Only gaps that could sink it, ranked, each with who closes it and how long |
| IP status | 40 w | Expiry confirmed and its source, one line recommending a family and continuation check before manufacture |
| Attached files | 120 w | Each attachment named, and one clause on what it lets the reader check. The parameter table is the one to point at: it records which values were sourced and which were chosen, and that is where the estimate is weakest. Say so plainly rather than presenting the attachments as corroboration |

Ground every claim in the material above. Where the requirement mapping says \
UNKNOWN, do not upgrade it. Where it gives a quote, you may quote it too.

Do not describe how the patent was found. Do not mention the author. Do not \
mention AI, models or automated analysis anywhere in the document. Do not write \
in the first person, singular or plural, outside a quotation from the patent.

List only attachments that exist and that were produced for THIS patent. An \
attachment naming a different candidate, or a calculation made under a reading \
of the claim the proposal does not take, is worse than sending nothing with it: \
the reader opens it, finds it describes something else, and stops believing the \
document. Where no calculation accompanies the proposal, say so and say why.

Never list grounding_note.md, or anything else from a review/ directory, as an \
attachment. It is a fact-checking tool addressed to whoever prepares this \
submission -- its own text says "read the proposal against this... cut before \
submission" -- not something for the sponsor to receive. Sending it would read \
as an admission the document was AI-drafted and never finished being checked."""


def _fmt_reqs(items: list[dict]) -> str:
    if not items:
        return "(none stated)"
    out = []
    for it in items:
        tag = "" if it.get("provenance") == "STATED" else "  [INFERRED by pipeline]"
        if "variable" in it:
            lo, hi, units = it.get("min"), it.get("max"), it.get("units") or ""
            bound = (
                f"{lo} to {hi} {units}".strip()
                if lo is not None or hi is not None
                else it.get("text", "")
            )
            out.append(f"- [{it.get('id')}] {it['variable']}: {bound}{tag}")
        else:
            out.append(f"- [{it.get('id')}] {it.get('text', '')}{tag}")
    return "\n".join(out)


def _fmt_mapping(mapping: list[dict]) -> str:
    if not mapping:
        return "(no requirement mapping produced)"
    out = []
    for m in mapping:
        out.append(
            f"- [{m.get('requirement_id')}] {m.get('requirement_text', '')}\n"
            f"    status: {m.get('status')}\n"
            f"    patent says: {m.get('source_quote') or '(nothing on this point)'}\n"
            f"    reasoning: {m.get('reasoning', '')}"
            + (
                f"\n    adaptation: {m['adaptation_required']}"
                if m.get("adaptation_required")
                else ""
            )
        )
    return "\n".join(out)


def _fmt_gaps(gaps: list[dict]) -> str:
    if not gaps:
        return "(none identified)"
    return "\n".join(
        f"- [{g.get('severity')}] {g.get('gap')}\n"
        f"    would be closed by: {g.get('validation_path', '')}\n"
        f"    evidence present in corpus: {g.get('evidence_in_corpus')}"
        for g in gaps
    )


def _fmt_plan(plan: list[dict]) -> str:
    if not plan:
        return "(none produced)"
    return "\n".join(
        f"- {p.get('step')} (effort: {p.get('effort')})"
        + (f"; precedent: {p['precedent']}" if p.get("precedent") else "")
        for p in plan
    )


def _fmt_list(items) -> str:
    if not items:
        return "(none)"
    return "\n".join(f"- {i}" for i in items)


def _fmt_novelty(novelty: dict | None, cand: dict) -> str:
    """
    The measured non-obviousness numbers.

    Given verbatim because this is the one claim in the proposal that is fully
    checkable, and a model asked to characterise it will reach for "rarely
    connected", which is unfalsifiable and therefore worthless.
    """
    if not novelty or not novelty.get("measurable"):
        return (
            "Not measurable for this patent (unclassified). Do NOT make a "
            "non-obviousness claim; omit that section's numbers."
        )
    src = (novelty.get("source_cpc") or ["?"])[0]
    dom = ", ".join(novelty.get("domain_cpc") or []) or "?"
    rate = novelty.get("cross_citation_rate")
    lines = [
        f"- Patent's classification: {src}",
        f"- Challenge's field: {dom}",
        f"- Cross-citations between the two fields: "
        f"{novelty.get('cross_citations', 0)} out of "
        f"{novelty.get('cross_citation_denominator', 0)} citation links "
        f"involving {src}",
    ]
    if rate is not None:
        lines.append(
            f"- That is a rate of {rate:.4f}. For comparison, patents "
            f"within the challenge's own field cite each other at "
            f"roughly 0.037."
        )
    # CLEARED means the check ran and found nothing; UNKNOWN means the check
    # never ran (e.g. a failed Lens lookup). Asserting the negative on
    # anything other than CLEARED would print a confident finding for a
    # question that was never actually answered.
    if (
        novelty.get("sponsor_cites_family") is False
        and novelty.get("sponsor_cites_state") == "CLEARED"
    ):
        lines.append("- The sponsor's own patent portfolio does not cite this patent.")
    return "\n".join(lines)


def _fmt_analysis(analysis: dict | None) -> str:
    """The computed result and the assumptions it rests on."""
    if not analysis or not analysis.get("computed"):
        return (
            "NO COMPUTED RESULT. Do not invent one, and do not claim any "
            "performance figure."
        )

    interp = analysis.get("interpretation") or {}
    spread = analysis.get("spread") or {}
    # On ambiguity alone, not on having computed both branches. When a branch
    # crashed, falling back to the ordinary single-figure format would restore
    # exactly the silent choice this path exists to prevent, and would do it at
    # the moment the evidence for the ambiguity is strongest.
    if interp.get("ambiguous"):
        return _fmt_ambiguous(analysis, interp, spread)

    res = (analysis.get("execution") or {}).get("result") or {}
    L = [
        f"Quantity: {analysis.get('quantity')}",
        f"Headline: {res.get('headline')} {res.get('units', '')} "
        f"(range {res.get('low')} to {res.get('high')})",
        f"Model: {analysis.get('model_used')}",
        f"Why that model applies: {analysis.get('model_justification', '')}",
        f"Basis: {res.get('basis', '')}",
        "",
        "Assumptions (state these in the proposal's table):",
    ]
    for a in analysis.get("assumptions") or []:
        rng = ""
        if a.get("range_low") is not None:
            rng = f" [range {a['range_low']}-{a.get('range_high')}]"
        L.append(
            f"  - {a.get('parameter')} = {a.get('value')} "
            f"{a.get('units', '')}{rng} — {a.get('source_kind')}: "
            f"{a.get('source', '')}"
        )
    if analysis.get("what_would_falsify_this"):
        L.append("")
        L.append(f"What would falsify this: {analysis['what_would_falsify_this']}")
    if analysis.get("unsourced_parameters"):
        L.append("")
        L.append(
            "WARNING: some parameters carry no recorded source. Do not "
            "present the number as verified."
        )
    return "\n".join(L)


def _fmt_ambiguous(analysis: dict, interp: dict, spread: dict) -> str:
    """
    The estimate when the patent's own claim admits more than one reading.

    Presented as a range with the reason for the range, never as a preferred
    value with a caveat. The two numbers are not competing estimates of one
    quantity: each is the correct answer to a different question about what the
    patent claims, and only a measurement decides which question is real. A
    proposal that picks one and stays quiet is the failure this whole path
    exists to prevent, and it is the failure a sponsor's engineer finds.
    """
    computed = spread.get("computed_branches", 0)
    L = [
        "THE CLAIM ADMITS MORE THAN ONE READING, AND THE ESTIMATE DEPENDS ON "
        "WHICH ONE.",
        "",
        f"The interpretive question: {interp.get('fork', '')}",
        "",
    ]
    if computed > 1 and spread.get("comparable") is False:
        # Never a range across different quantities. One live run produced a
        # dimensionless ratio and an absolute rate, and the proposal reported
        # the gap between them as a hundredfold improvement.
        L.append(
            "The readings could not be reduced to one quantity, so there "
            "is NO range to quote and you must not compute one:"
        )
        for bid, value in (spread.get("by_branch") or {}).items():
            L.append(
                f"  {bid}: {value} {(spread.get('units_by_branch') or {}).get(bid, '')}"
            )
        L.append(
            "These answer different questions. Report at most the one that "
            "bears on the sponsor's bottleneck, name the reading it "
            "assumes, and say the other reading was quantified differently "
            "and is not comparable."
        )
    elif computed > 1:
        L.append(
            f"Computed under each reading: {spread.get('low')} to "
            f"{spread.get('high')} {spread.get('units', '')}"
            + (
                f" (a factor of {spread['spread_ratio']} between them)"
                if spread.get("spread_ratio")
                else ""
            )
        )
    elif computed == 1:
        only = next(iter((spread.get("by_branch") or {}).items()), (None, None))
        L.append(
            f"Only one reading could be quantified: {only[0]} gives "
            f"{only[1]} {spread.get('units', '')}. The other reading's "
            f"calculation did not complete, so its value is unknown rather "
            f"than equal, smaller, or larger."
        )
    else:
        L.append("Neither reading could be quantified.")
    L.append("")
    for reading in interp.get("readings") or []:
        value = (spread.get("by_branch") or {}).get(reading.get("id"))
        L.append(f"  [{reading.get('id')}] {reading.get('reading', '')}")
        L.append(f'      resting on: "{reading.get("claim_quote", "")}"')
        if value is not None:
            L.append(f"      gives: {value} {spread.get('units', '')}")
    L.append("")
    if interp.get("distinguishing_test"):
        L.append(
            f"What separates the readings in practice: {interp['distinguishing_test']}"
        )
        L.append("")
    if computed > 1 and spread.get("comparable") is False:
        L.append(
            "HOW TO WRITE THIS. There is no range. Give one figure, say which "
            "reading of the claim it assumes, and state that the other reading "
            "was not quantified on the same basis. Do not put the two numbers "
            "either side of a dash, do not divide one by the other, and do not "
            "describe the gap between them as an improvement. Then give the "
            "measurement that settles which reading is right."
        )
    elif computed > 1:
        L.append(
            "HOW TO WRITE THIS. Give the range as the headline, and say in one "
            "sentence why there is a range: the claim language is open on this "
            "point. Then give the measurement that settles it, as something the "
            "sponsor can do early and cheaply. Do not present one figure as the "
            "real one, do not average them, and do not bury the ambiguity in a "
            "caveat at the end. Noticing that a claim is open to two readings is "
            "evidence the patent was read properly, so state it as a finding "
            "rather than apologising for it."
        )
    else:
        L.append(
            "HOW TO WRITE THIS. The figure you have applies to ONE reading of "
            "the claim, and you must say which. State the reading it assumes, "
            "give the figure, and say plainly that the other reading was not "
            "quantified. Do not present the figure as the answer for the patent "
            "in general, and do not quietly drop the second reading: a sponsor "
            "who reads the claim the other way will get a different number and "
            "will conclude the analysis was careless. Then give the measurement "
            "that settles which reading is right."
        )
    L.append("")
    L.append(
        "Assumptions behind the branch computed first are below; state the "
        "headline range, not the parameter tables."
    )
    L.append(_fmt_assumption_lines(analysis))
    return "\n".join(L)


def _fmt_assumption_lines(analysis: dict) -> str:
    out = []
    for a in analysis.get("assumptions") or []:
        rng = ""
        if a.get("range_low") is not None:
            rng = f" [range {a['range_low']}-{a.get('range_high')}]"
        out.append(
            f"  - {a.get('parameter')} = {a.get('value')} "
            f"{a.get('units', '')}{rng} — {a.get('source_kind')}: "
            f"{a.get('source', '')}"
        )
    return "\n".join(out) or "  (none recorded)"


def _second_candidate_block(selection: dict) -> str:
    selected = selection["selected"]
    if len(selected) < 2:
        return ""
    ev = selected[1]
    cand = ev["_candidate"]
    return (
        "SECOND CANDIDATE (a supporting or combination option; include it only "
        "if it genuinely strengthens the case, and say plainly how the two "
        "relate)\n\n"
        f"[{ev.get('patent_id')}] {cand.get('title', '')}\n"
        f"Verdict: {ev.get('verdict')}\n"
        f"Mechanism: {ev.get('mechanism_analysis', {}).get('patent_mechanism', '')}\n"
        f"Viability: {ev.get('viability_case', '')}\n"
    )


def run(
    selection: dict,
    structured: dict,
    queries_artifact: dict,
    parsed: dict,
    challenge_id: str,
    store,
    analysis: dict | None = None,
    novelty: dict | None = None,
) -> dict:
    if selection.get("no_viable_candidate") or not selection["selected"]:
        store.chain.warn(
            STAGE,
            "no viable candidate; skipping proposal. "
            "Drafting one would mean arguing for a patent "
            "the evaluation rejected",
        )
        return {
            "proposal_markdown": None,
            "skipped": True,
            "skip_reason": "no viable candidate survived Stage 7",
        }

    ev = selection["selected"][0]
    cand = ev["_candidate"]
    mech = ev.get("mechanism_analysis", {})
    fto = ev.get("fto_analysis", {})
    criteria = selection["criteria"].get("criteria", [])

    user_prompt = USER.format(
        title=parsed.get("title") or "(untitled)",
        desired_outcome=structured.get("desired_outcome", ""),
        must_haves=_fmt_reqs(structured.get("must_haves", [])),
        constraints=_fmt_reqs(structured.get("constraints", [])),
        exclusions=_fmt_reqs(structured.get("exclusions", [])),
        stated_criteria=_fmt_list(
            [c.get("criterion") for c in structured.get("stated_eval_criteria", [])]
        ),
        synth_criteria="\n".join(
            f"- {c.get('name')} (weight {c.get('weight')}): {c.get('definition', '')}"
            for c in criteria
        )
        or "(none)",
        abstracted=queries_artifact.get("abstracted_problem", ""),
        patent_id=ev.get("patent_id", ""),
        patent_title=cand.get("title", ""),
        assignee=cand.get("assignee", "(unknown)"),
        filing_date=cand.get("filing_date", "(unknown)"),
        grant_date=cand.get("grant_date", "(unknown)"),
        expiry_date=cand.get("expiry_date") or "(not stated)",
        legal_status=cand.get("legal_status") or "(unknown)",
        jurisdiction=cand.get("jurisdiction", "(unknown)"),
        pd_status=fto.get("public_domain_status", "UNKNOWN"),
        pd_basis=fto.get("basis", "no basis recorded"),
        novelty=_fmt_novelty(novelty, cand),
        analysis=_fmt_analysis(analysis),
        abstract=cand.get("abstract", ""),
        patent_mechanism=mech.get("patent_mechanism", ""),
        needed_mechanism=mech.get("challenge_mechanism_needed", ""),
        transfer_argument=mech.get("transfer_argument", ""),
        physical_basis=mech.get("physical_basis", ""),
        transfer_confidence=mech.get("transfer_confidence", ""),
        requirement_mapping=_fmt_mapping(ev.get("requirement_mapping")),
        gaps=_fmt_gaps(ev.get("gap_analysis")),
        adaptation_plan=_fmt_plan(ev.get("adaptation_plan")),
        risks=_fmt_list(ev.get("risks")),
        viability_case=ev.get("viability_case", ""),
        avoided_claims=_fmt_list(ev.get("unsupported_claims_avoided")),
        second_candidate=_second_candidate_block(selection),
    )

    result = llm_client.call(
        step=STAGE,
        challenge_id=challenge_id,
        candidate_id=ev.get("patent_id"),
        stage="stage8",
        model=config.MODEL_DEEP,
        system_prompt=SYSTEM,
        user_prompt=user_prompt,
        max_tokens=config.PROPOSAL_MAX_TOKENS,
        temperature=config.PROPOSAL_TEMPERATURE,
        expect_json=False,
    )

    text = result.get("text") or result.get("raw_response") or ""
    lint = lint_markers(text)
    validation = validate_draft(text)

    store.write_text("08_proposal.md", text)
    plaintext = render_plaintext(text)
    store.write_text("08_proposal_plaintext.txt", plaintext)
    store.chain.log(
        STAGE, f"drafted {len(text.split())} words for {ev.get('patent_id')}"
    )
    if lint["total"]:
        store.chain.warn(
            STAGE,
            f"{lint['total']} AI-marker hit(s) survived drafting; "
            f"reported for human edit, not auto-stripped",
            markers={k: len(v) for k, v in lint["hits"].items() if v},
        )
    else:
        store.chain.log(STAGE, "no AI markers detected")

    if not validation["ok"]:
        # Reported and blocked, not silently stripped. Editing the sentence out
        # afterwards leaves the paragraph that wanted it, and this stage exists
        # partly to avoid edit-after-generation.
        store.chain.warn(
            STAGE,
            f"draft failed validation on "
            f"{', '.join(sorted(validation['failures']))}; it is not shippable "
            f"as written",
            **{k: v[:2] for k, v in validation["failures"].items()},
        )

    return {
        "proposal_markdown": text,
        "proposal_plaintext": plaintext,
        "patent_id": ev.get("patent_id"),
        "word_count": len(text.split()),
        "marker_lint": lint,
        "validation": validation,
        "shippable": validation["ok"],
        "skipped": False,
    }


# Marker linter, reports only, never edits


def lint_markers(text: str) -> dict:
    """
    Flag AI markers that survived drafting.

    Reports for a human to fix by rewriting. It does not edit, because
    stripping a marker leaves the sentence that wanted it, which is exactly the
    flattened result this stage exists to avoid.
    """
    hits: dict[str, list[str]] = {}
    body = _strip_code_blocks(text)

    hits["em_dash"] = [
        _context(body, m.start()) for m in re.finditer(r"—|--(?!-)", body)
    ]

    hits["not_just_x_but_y"] = [
        _context(body, m.start())
        for m in re.finditer(
            r"\b(?:it'?s|this is|that'?s|they'?re)\s+not\s+(?:just|only|merely)\b",
            body,
            re.IGNORECASE,
        )
    ]

    # Sentence-initial as well as paragraph-initial: these connectives most
    # often show up mid-paragraph, after a full stop.
    hits["scaffolding"] = [
        _context(body, m.start())
        for m in re.finditer(
            r"(?:(?:^|\n)\s*|(?<=[.!?])\s+)"
            r"(?:Moreover|Furthermore|Additionally|In conclusion)\b",
            body,
            re.IGNORECASE,
        )
    ]

    hits["banned_words"] = []
    for w in BANNED_WORDS:
        pattern = (
            r"\bleverag(?:e|es|ed|ing)\b"
            if w == "leverage"
            else rf"\b{re.escape(w)}\w*\b"
        )
        for m in re.finditer(pattern, body, re.IGNORECASE):
            hits["banned_words"].append(f"{w}: {_context(body, m.start())}")

    hits["stock_opener"] = [
        _context(body, m.start())
        for m in re.finditer(
            r"\b(?:in today'?s\s+(?:world|market|industry)|as we all know|"
            r"in an era (?:of|where))\b",
            body,
            re.IGNORECASE,
        )
    ]

    hits["rule_of_three"] = _find_triads(body)

    return {
        "hits": hits,
        "total": sum(len(v) for v in hits.values()),
        "by_category": {k: len(v) for k, v in hits.items()},
    }


def render_plaintext(md: str) -> str:
    """
    Convert the drafted markdown into plain text safe for an Innoget text-box
    paste.

    Innoget's submission field is not a markdown renderer: **bold**, ##
    headings, and --- rules show as literal punctuation, and a proposal pasted
    as raw markdown reads as visibly broken to the reviewer on the other end.
    A second-pass audit found this affected all 14 drafts in the first live
    batch. This is a lossless, mechanical transform -- every word survives,
    only the markup is stripped -- not a rewrite.

    The H1 is the document title, destined for Innoget's separate title field.
    It is pulled out and labelled rather than left in the body, and is not
    shouted in caps the way a body section heading is.
    """
    lines = md.split("\n")
    title = None
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        lines = lines[1:]

    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped == "---":
            if out and out[-1] != "":
                out.append("")
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            text = m.group(2).strip()
            if out and out[-1] != "":
                out.append("")
            out.append(text.upper())
            out.append("")
            continue
        out.append(line)
    text = "\n".join(out)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)  # bold
    # Single-asterisk italics, used for journal names in the references
    # section. The lookbehind protects an escaped asterisk: a whitening
    # proposal writes Delta-b\* and must keep the literal star, so
    # unescaping happens only after this substitution has run.
    text = re.sub(r"(?<!\\)\*([^*\n]+?)(?<!\\)\*", r"\1", text)
    text = text.replace("\\*", "*")  # escaped asterisk
    text = re.sub(r"`([^`]+)`", r"\1", text)  # inline code
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse blank runs
    body = text.strip() + "\n"

    return f"[Title field: {title}]\n\n{body}" if title else body


def validate_draft(text: str) -> dict:
    """
    Hard checks. Unlike lint_markers, a hit here means the draft is not shippable.

    The distinction matters. An em dash is a stylistic tell a human fixes in
    thirty seconds; a sentence describing the tooling that produced the document
    is a disclosure that cannot be edited out after it is sent. The first is
    reported, the second blocks.

    Everything checked here is a prohibition the prompt already states. A prompt
    is a request, and this stage runs at temperature 0.7 because cadence
    variation is a requirement, so the prohibitions that actually matter are
    enforced afterwards rather than trusted.
    """
    body = _strip_code_blocks(text or "")
    failures: dict[str, list[str]] = {}

    def flag(name, pattern, *, source=None, flags=re.IGNORECASE):
        src = body if source is None else source
        hits = [_context(src, m.start()) for m in re.finditer(pattern, src, flags)]
        if hits:
            failures.setdefault(name, []).extend(hits[:4])

    # Provenance narrative: how the patent was found, in any form.
    flag(
        "mentions_ai_or_tooling",
        r"\b(?:AI|A\.I\.|artificial intelligence|LLM|large language model|"
        r"machine learning|automated (?:search|screening|analysis)|"
        r"language model)\b",
    )
    # "screening" and "shortlist" need an object that belongs to the search.
    # Bare, they hit ordinary technical prose: a cleaning-agent draft was held
    # back for "cytotoxicity screening on oral epithelial cell lines", which is
    # a laboratory assay and exactly the specificity this stage wants.
    flag(
        "describes_the_search",
        r"\b(?:corpus|corpora|patent family tree|"
        r"we searched|I searched|our search|traversing|ranked candidates)\b"
        r"|\bscreen(?:ing|ed)?\s+(?:\w+\s+){0,2}"
        r"(?:patents?|candidates?|the corpus|prior art)\b"
        r"|\bshortlist(?:ed|ing)?\s+(?:\w+\s+){0,2}(?:patents?|candidates?)\b"
        r"|\b(?:this|the|our)\s+pipeline\b",
    )
    flag(
        "author_biography",
        r"\b(?:high school|highschool|undergraduate|my age|self-taught|"
        r"as a researcher I|I am a |I'm a )",
    )

    # First person says something about who is behind the document that nothing
    # else in it establishes, and the plural says there is a team. The submitter
    # here is one person, so "we propose" is not a style choice, it is a claim
    # that happens to be false.
    #
    # Case-sensitive and outside quoted spans, for two reasons that both produce
    # false positives otherwise: "US" is a jurisdiction prefix on half the patent
    # numbers in the corpus, and the patent fragment the proposal is allowed to
    # quote may itself be written in the first person.
    # Bare "I" is matched only before a first-person verb. Unanchored, it hit
    # IGF-I in a growth-factor proposal and marked a clean draft unshippable:
    # a hyphen is a word boundary, so every protein suffix and Roman numeral
    # ("Type I collagen", "IL-1") reads as the pronoun. "we", "our" and "us"
    # need no such guard, but they do need the hyphen exclusion for the same
    # reason.
    flag(
        "first_person",
        r"(?<![-\w])(?:[Ww]e|[Ww]e['’](?:re|ve|ll|d)|[Oo]ur|[Oo]urs|"
        r"[Oo]urselves|us|[Mm]y|[Mm]ine)(?![-\w])"
        r"|(?<![-\w])I['’](?:m|ve|ll|d)(?![-\w])"
        r"|(?<![-\w])I(?=\s+(?:am|have|has|had|will|would|can|could|do|did|"
        r"propose|believe|found|find|think|note|expect|assume|suggest|"
        r"recommend|consider|argue|show|present)\b)",
        source=_strip_quotes(body),
        flags=0,
    )

    # Asserting the quality of one's own reasoning instead of doing it.
    flag(
        "self_evaluative",
        r"\b(?:an honest accounting|mechanistically grounded|the right physics|"
        r"rigorous(?:ly)? (?:analysis|approach)|careful analysis)\b",
    )

    # Parallel-antithesis closing flourish.
    tail = "\n".join(body.strip().splitlines()[-4:])
    for m in re.finditer(
        r"[\w\s,]{4,60}?\s+rather than\s+[\w\s,]{4,60}?[.!?]\s*$", tail, re.IGNORECASE
    ):
        failures.setdefault("antithesis_closer", []).append(m.group(0).strip()[:100])

    return {
        "ok": not failures,
        "failures": failures,
        "total": sum(len(v) for v in failures.values()),
    }


def _strip_code_blocks(text: str) -> str:
    return re.sub(r"```[\s\S]*?```", "", text)


def _strip_quotes(text: str) -> str:
    """
    Blank out short quoted spans, for checks that must not read the patent's
    own words as the proposal's.

    Bounded in length so one unbalanced quotation mark cannot swallow the rest
    of the document and hide everything after it from the check.
    """
    return re.sub(r"[\"“][^\"”]{0,400}[\"”]", " ", text)


def _context(text: str, pos: int, width: int = 45) -> str:
    start = max(0, pos - width)
    end = min(len(text), pos + width)
    return "..." + text[start:end].replace("\n", " ").strip() + "..."


def _find_triads(text: str) -> list[str]:
    """
    'a, b, and c' where all three are single words. Catches adjective and
    example triads while leaving genuine three-item lists of phrases alone.
    """
    out = []
    for m in re.finditer(r"\b([a-z]{4,}),\s+([a-z]{4,}),\s+and\s+([a-z]{4,})\b", text):
        out.append(_context(text, m.start()))
    return out
