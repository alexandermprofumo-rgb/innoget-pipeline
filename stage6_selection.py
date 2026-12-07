"""Stage 6 selection funnel, with a Haiku screen, Sonnet ranking and Opus deep
evaluation.

Mirrors the health pipeline's tiering but asks a different question. That funnel
screened a fixed corpus for RELEVANCE: is this candidate even about the right
thing. This corpus arrives relevance-filtered by construction, so the question
becomes QUALITY AND FIT: which of these already-plausible candidates is best for
this specific challenge.

That difference is why Tier A starts by synthesizing criteria instead of
applying a rubric. There is no fixed notion of "good" across challenges, a
food-processing sponsor and a defense sponsor weigh throughput, cost and
maturity completely differently. The criteria are derived per challenge, stored,
and surfaced.

Surfacing matters more than it might look. A weak proposal has two possible
causes: a bad candidate, or good candidates judged against bad criteria. Those
need opposite fixes, and only visible criteria let a reviewer tell them apart.
"""

from __future__ import annotations

import re

import config
import llm_client

STAGE_A = "stage6a_tier_a"
STAGE_B = "stage6b_tier_b"
STAGE_C = "stage6c_tier_c"

# Criteria synthesis is a separate LLM step from the Tier A screen even though
# both are logged under Tier A. They need distinct step names so mocks and cost
# lines can tell them apart.
STEP_A_CRITERIA = "stage6a_criteria"


# TIER A, criteria synthesis + cheap elimination (Haiku)

CRITERIA_SYSTEM = """\
You define what "a good solution" means for one specific open-innovation \
challenge, before any candidate is looked at.

Do not produce a generic technology-assessment rubric. Novelty, feasibility and \
cost apply to everything and therefore discriminate nothing. Derive criteria \
from THIS challenge's requirements, constraints and desired outcome, so that two \
plausible candidates would actually score differently against them.

Weight by what the challenge itself emphasises. If it names its own evaluation \
criteria, those dominate. If it repeats a constraint, that constraint matters. \
If a requirement is marked INFERRED, weight it lower — it is the pipeline's \
assumption, not the sponsor's stated need.

Each criterion needs a discriminating test: a question with different answers \
for different candidates. "Is it feasible" is not discriminating. "Does the \
mechanism hold film thickness within tolerance on non-uniform geometry without \
per-part tooling" is.

State each criterion in terms of what the technology must DO, not the industry it \
must already come from. Candidates are drawn deliberately from other fields — a \
criterion phrased around this sector's own regulatory categories, product \
formats, or approval pathways cannot be met by any of them, however well the \
underlying mechanism transfers. "Holds an adherent film on a wet mineral surface \
for 8+ hours under abrasion" discriminates on physics and any field can answer \
it; "is eligible under the OTC monograph" is a market question a patent from \
another industry fails by definition rather than on merit.

Commercial and regulatory realities still matter, so keep them — but as their own \
clearly-labelled criteria with weights reflecting that they are pathway \
questions, resolvable by the sponsor after a mechanism is chosen. Do not fold \
them into the mechanism criteria, where they would quietly disqualify every \
cross-domain candidate before its physics is assessed.

Respond ONLY with valid JSON. No prose, no markdown fences."""

CRITERIA_USER = """\
CHALLENGE: {title}

DESIRED OUTCOME:
{desired_outcome}

MUST-HAVES:
{must_haves}

CONSTRAINTS:
{constraints}

EXCLUSIONS:
{exclusions}

BONUSES:
{bonuses}

CHALLENGE'S OWN STATED EVALUATION CRITERIA:
{stated_criteria}

ABSTRACTED TECHNICAL PROBLEM:
{abstracted}

---
Derive the evaluation criteria for this challenge. Between 4 and 7 of them. \
Weights must sum to 1.0.

Note that candidates will be public-domain patents, often from other industries. \
Adaptation effort is legitimate to weigh; being from another industry is not \
itself a defect.

Respond with this JSON object and nothing else:
{{
  "criteria": [
    {{"id": "EC1",
      "name": "<short name>",
      "definition": "<what this measures for THIS challenge>",
      "discriminating_test": "<the question to ask of each candidate>",
      "weight": <float>,
      "derived_from": "<which requirement/constraint/outcome this comes from>",
      "provenance": "<STATED|INFERRED>"}}
  ],
  "disqualifiers": ["<conditions that rule a candidate out regardless of score>"],
  "what_good_looks_like": "<one paragraph: the shape of an ideal candidate here>"
}}"""

TIER_A_SYSTEM = """\
You are screening patent candidates against challenge-specific criteria.

These candidates are already topically relevant. You are not asking "is this \
about the right thing" — retrieval settled that. You are eliminating candidates \
that clearly cannot serve this challenge, and keeping everything that plausibly \
could. A later, more expensive pass does the careful comparison.

Bias toward keeping. Eliminating a workable candidate here is unrecoverable; \
keeping a weak one costs one cheap evaluation downstream.

Eliminate only for concrete reasons: the mechanism cannot do the required job, \
the patent violates a stated exclusion, or it fails a hard constraint outright. \
Do not eliminate for coming from an unrelated industry — cross-domain transfer \
is the point of this exercise.

Respond ONLY with valid JSON. No prose, no markdown fences."""

TIER_A_USER = """\
CHALLENGE: {title}

WHAT GOOD LOOKS LIKE:
{what_good}

EVALUATION CRITERIA:
{criteria}

DISQUALIFIERS:
{disqualifiers}

EXCLUSIONS (sponsor has ruled these out):
{exclusions}

CANDIDATES:
{candidates}

---
For each candidate return KEEP or ELIMINATE.

Respond with this JSON object and nothing else:
{{
  "verdicts": [
    {{"patent_id": "<id>",
      "verdict": "<KEEP|ELIMINATE>",
      "reason": "<one line, specific to this patent>",
      "strongest_criterion": "<criterion id it does best on, or null>",
      "confidence": "<HIGH|MEDIUM|LOW>"}}
  ]
}}"""


def _fmt_reqs(items: list[dict]) -> str:
    """
    Requirement lines, carrying the Stage 2b annotations where they exist.

    The DELIVERABLE tag is the load-bearing part: without it a model scores
    patents against "must include a virtual prototype", which no patent can
    satisfy, and marks every candidate down identically.
    """
    if not items:
        return "(none)"
    out = []
    for it in items:
        tag = "" if it.get("provenance") == "STATED" else "  [INFERRED]"
        if it.get("requirement_kind") == "DELIVERABLE":
            tag += (
                "  [DELIVERABLE — not a technical constraint, do not score against it]"
            )
        elif it.get("weight") is not None:
            tag += f"  [weight {float(it['weight']):.2f}]"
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


def _fmt_criteria(criteria: list[dict]) -> str:
    if not criteria:
        return "(none)"
    return "\n".join(
        f"- [{c['id']}] {c['name']} (weight {c.get('weight', 0)}): "
        f"{c.get('definition', '')}\n    test: {c.get('discriminating_test', '')}"
        for c in criteria
    )


def _fmt_candidates(cands: list[dict], with_provenance: bool = True) -> str:
    blocks = []
    for c in cands:
        prov = ""
        if with_provenance:
            prov = (
                f"\n  found via: {'/'.join(c['families'])} "
                f"({', '.join(c['domains'][:3])}), {c['query_count']} queries"
            )
        blocks.append(
            f"[{c['patent_id']}] {c.get('title', '')}{prov}\n"
            f"  {(c.get('abstract') or '')[:700]}"
        )
    return "\n\n".join(blocks)


def _fmt_list(items) -> str:
    if not items:
        return "(none)"
    return "\n".join(f"- {i}" for i in items)


def synthesize_criteria(
    structured: dict, queries_artifact: dict, parsed: dict, challenge_id: str, store
) -> dict:
    user_prompt = CRITERIA_USER.format(
        title=parsed.get("title") or "(untitled)",
        desired_outcome=structured.get("desired_outcome", ""),
        must_haves=_fmt_reqs(structured.get("must_haves", [])),
        constraints=_fmt_reqs(structured.get("constraints", [])),
        exclusions=_fmt_reqs(structured.get("exclusions", [])),
        bonuses=_fmt_reqs(structured.get("bonuses", [])),
        stated_criteria=_fmt_list(
            [c.get("criterion") for c in structured.get("stated_eval_criteria", [])]
        ),
        abstracted=queries_artifact.get("abstracted_problem", ""),
    )

    result = llm_client.call(
        step=STEP_A_CRITERIA,
        challenge_id=challenge_id,
        candidate_id=None,
        stage="stage6a_criteria",
        model=config.MODEL_CHEAP,
        system_prompt=CRITERIA_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=3000,
        temperature=0.2,
    )

    criteria = []
    for i, c in enumerate(result.get("criteria") or [], 1):
        c.setdefault("id", f"EC{i}")
        try:
            c["weight"] = float(c.get("weight", 0) or 0)
        except (TypeError, ValueError):
            c["weight"] = 0.0
        criteria.append(c)

    total_w = sum(c["weight"] for c in criteria)
    if criteria and abs(total_w - 1.0) > 0.01:
        # Renormalise rather than reject; the ratios carry the intent.
        for c in criteria:
            c["weight"] = (
                round(c["weight"] / total_w, 4)
                if total_w
                else round(1 / len(criteria), 4)
            )
        store.chain.log(
            STAGE_A, f"criteria weights renormalised (summed {total_w:.2f})"
        )

    out = {
        "criteria": criteria,
        "disqualifiers": result.get("disqualifiers") or [],
        "what_good_looks_like": result.get("what_good_looks_like", ""),
    }

    store.chain.log(STAGE_A, f"synthesized {len(criteria)} evaluation criteria")
    for c in criteria:
        store.chain.log(
            STAGE_A,
            f"  [{c['id']}] {c.get('name')} "
            f"(w={c['weight']}, {c.get('provenance', '?')})",
        )
    if not criteria:
        store.chain.warn(
            STAGE_A,
            "no criteria synthesized; selection would be "
            "unanchored and its verdicts unauditable",
        )
    inferred = [c for c in criteria if c.get("provenance") != "STATED"]
    if criteria and len(inferred) == len(criteria):
        store.chain.warn(
            STAGE_A,
            "every criterion is INFERRED; selection rests "
            "entirely on the pipeline's own reading",
        )
    return out


_CONFIDENCE_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


def _survivor_rank(rec: dict):
    """
    Order survivors by similarity, sinking only the ones Tier A never judged.

    An earlier version led on Tier A confidence, on the reasoning that the verdict
    this tier just paid for should outrank a cosine score. Measured, that was
    wrong and actively harmful: Haiku is legitimately less confident judging a
    patent from an unfamiliar industry, so confidence tracks domain familiarity.
    Leading on it cut far-domain-only survivors from 21 of 40 to 2 of 44 across
    otherwise identical runs, it encoded exactly the bias the pipeline exists to
    defeat. Similarity leads again; defaulted (unjudged) keeps still sink last.
    """
    defaulted = 1 if rec.get("tier_a", {}).get("defaulted") else 0
    return (defaulted, -float(rec.get("similarity") or 0.0), rec["patent_id"])


def _cap_survivors(survivors: list[dict], cap: int, pool_split: float) -> list[dict]:
    """
    Trim to `cap`, filling each pool's allocation separately.

    Tier B now ranks far-only candidates against far-only and near against near,
    but that cannot recover anything this cap has already thrown away, and the
    cap sorts on cosine similarity against the challenge's own problem
    statement, which far-domain patents score lower on by construction. One
    challenge held 34 far-only candidates and passed 3 forward; pool ranking
    downstream would have had almost nothing to rank.

    Each pool gets its share, then whichever pool has candidates left backfills
    the other's unused slots, so a challenge with few far-only candidates still
    fills all `cap` places rather than shrinking the survivor set.
    """
    if len(survivors) <= cap:
        return survivors
    if pool_split <= 0:
        return survivors[:cap]

    far = [r for r in survivors if r.get("far_only")]  # already rank-sorted
    near = [r for r in survivors if not r.get("far_only")]

    far_slots = min(len(far), int(round(cap * pool_split)))
    near_slots = min(len(near), cap - far_slots)
    # Backfill: an unused allocation in one pool goes to the other rather than
    # leaving the survivor set short.
    far_slots = min(len(far), cap - near_slots)

    keep_ids = {r["patent_id"] for r in far[:far_slots]} | {
        r["patent_id"] for r in near[:near_slots]
    }
    return [r for r in survivors if r["patent_id"] in keep_ids][:cap]


def run_tier_a(
    corpus: list[dict],
    criteria_block: dict,
    structured: dict,
    parsed: dict,
    challenge_id: str,
    store,
) -> dict:
    verdicts: dict[str, dict] = {}
    unparsed_batches: list[int] = []
    batches = [
        corpus[i : i + config.TIER_A_BATCH_SIZE]
        for i in range(0, len(corpus), config.TIER_A_BATCH_SIZE)
    ]

    for bi, batch in enumerate(batches, 1):
        user_prompt = TIER_A_USER.format(
            title=parsed.get("title") or "(untitled)",
            what_good=criteria_block.get("what_good_looks_like", ""),
            criteria=_fmt_criteria(criteria_block["criteria"]),
            disqualifiers=_fmt_list(criteria_block.get("disqualifiers")),
            exclusions=_fmt_reqs(structured.get("exclusions", [])),
            candidates=_fmt_candidates(batch),
        )
        result = llm_client.call(
            step=STAGE_A,
            challenge_id=challenge_id,
            candidate_id=None,
            stage=f"stage6a_batch{bi}",
            model=config.MODEL_CHEAP,
            system_prompt=TIER_A_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=config.TIER_A_MAX_TOKENS,
            temperature=0.1,
        )
        # Tier A already keeps unscored candidates by default, so a truncated
        # batch does not silently eliminate them, but it does silently downgrade
        # 20 real verdicts to "kept, LOW confidence, defaulted", which distorts
        # the survivor set without any signal. Count and report instead.
        if result.get("_parse_error"):
            raw = result.get("raw_response") or ""
            unparsed_batches.append(bi)
            store.chain.warn(
                STAGE_A,
                f"batch {bi}/{len(batches)} returned unparseable JSON "
                f"({len(raw):,} chars); its {len(batch)} candidates fall through "
                f"as unscored keeps. Raise TIER_A_MAX_TOKENS if this recurs.",
                batch=bi,
                chars=len(raw),
            )
            continue

        for v in result.get("verdicts") or []:
            if v.get("patent_id"):
                verdicts[v["patent_id"]] = v

    survivors = []
    eliminated = []
    for c in corpus:
        v = verdicts.get(c["patent_id"])
        # An unscored candidate survives. Silent elimination through a parse
        # failure is the one outcome this tier must never produce.
        if v is None:
            rec = dict(c)
            rec["tier_a"] = {
                "verdict": "KEEP",
                "reason": "no verdict returned; kept by default",
                "confidence": "LOW",
                "defaulted": True,
            }
            survivors.append(rec)
            continue
        rec = dict(c)
        rec["tier_a"] = v
        (
            survivors
            if str(v.get("verdict", "")).upper() != "ELIMINATE"
            else eliminated
        ).append(rec)

    survivors.sort(key=_survivor_rank)
    capped = _cap_survivors(
        survivors, config.TIER_A_SURVIVORS, config.TIER_A_POOL_SPLIT
    )

    defaulted = sum(1 for s in survivors if s["tier_a"].get("defaulted"))
    store.chain.log(
        STAGE_A,
        f"{len(corpus)} candidates -> {len(survivors)} kept, "
        f"{len(eliminated)} eliminated",
    )
    if defaulted:
        store.chain.warn(
            STAGE_A,
            f"{defaulted} candidate(s) received no verdict and were kept by default",
        )
    if unparsed_batches:
        store.chain.warn(
            STAGE_A,
            f"{len(unparsed_batches)} of {len(batches)} Tier-A "
            f"batches failed to parse (batches "
            f"{unparsed_batches[:8]}); those candidates are "
            f"unscored, not judged",
        )
    if len(survivors) > config.TIER_A_SURVIVORS:
        far_avail = sum(1 for s in survivors if s.get("far_only"))
        far_capped = sum(1 for s in capped if s.get("far_only"))
        store.chain.log(
            STAGE_A,
            f"capping {len(survivors)} survivors at "
            f"{config.TIER_A_SURVIVORS} by similarity; "
            f"{far_capped} far-only kept of {far_avail} available "
            f"(pool split {config.TIER_A_POOL_SPLIT:.0%})",
        )

    far_only_kept = sum(1 for s in capped if s["far_only"])
    store.chain.log(
        STAGE_A, f"{far_only_kept} of {len(capped)} survivors are far-domain-only"
    )
    if capped and far_only_kept == 0:
        store.chain.warn(
            STAGE_A,
            "no far-domain-only candidate survived Tier A; "
            "the cross-domain edge died in selection, not retrieval",
        )

    return {
        "criteria": criteria_block,
        "survivors": capped,
        "eliminated": [
            {
                "patent_id": e["patent_id"],
                "title": e.get("title", ""),
                "reason": e["tier_a"].get("reason", ""),
            }
            for e in eliminated
        ],
        "stats": {
            "in": len(corpus),
            "kept": len(survivors),
            "eliminated": len(eliminated),
            "passed_on": len(capped),
            "far_only_kept": far_only_kept,
        },
    }


# TIER B, comparative ranking (Sonnet)

TIER_B_SYSTEM = """\
You are scoring patent candidates on one question: how strong a proposal would \
this candidate support?

Not how good the patent is. Not how relevant it looks. Not how easy it would be \
to adopt. A proposal is strong when it says something specific, quantified and \
non-obvious about the sponsor's hardest problem, so those are the things you \
score.

Every candidate here comes from the same pool — all cross-domain, or all \
near-domain. You are not comparing across that line, so never reason about \
whether a candidate is "too far" from the sponsor's field.

Score four axes, 0 to 5 each.

BOTTLENECK_FIT — does the mechanism address the challenge's BINDING CONSTRAINT?
  5  directly solves the binding constraint; the mechanism is aimed at exactly
     the physics that makes this problem hard
  4  addresses the binding constraint by a route that needs one stated
     assumption to hold
  3  addresses a requirement adjacent to the binding constraint, and plausibly
     helps with the binding one
  2  addresses real requirements, none of them the binding constraint
  1  touches the problem only generically
  0  does not address the technical problem at all
Requirements marked DELIVERABLE are not technical constraints — they are things \
the submitter supplies later. Never score a patent up or down against them.

NOVELTY_DISTANCE — you are GIVEN this number. Do not estimate it, do not \
second-guess it, and do not reason about whether the fields "feel" related. It \
was computed from classification distance and measured cross-citation rates \
across 44,000 patents. Copy the supplied score into your answer.

COMPUTABILITY — could someone estimate a specific quantity for this transfer, \
with a script, from public data?
  5  the patent discloses geometry or parameters that feed a named standard
     model directly, and the material properties needed are published
  4  as above, but one parameter would have to be assumed within a stated range
  3  a quantity is estimable, but the model needs simplifying assumptions that
     materially affect the answer
  2  something could be bounded, order-of-magnitude only
  1  only a qualitative argument is available
  0  nothing quantitative can be computed
You MUST name the quantity and the model that would produce it, or score 0. \
"Performance could be modelled" is a 0. "Melting rate along the screw, from the \
disclosed flight geometry via the Tadmor melting model, using published HDPE \
thermal properties" is a 5. A 0 here means no proposal can be built on this \
candidate, so score it honestly rather than generously.

PATENT_EVIDENCE — what does the patent itself contain?
  5  worked examples with data that transfer to this use
  4  examples with data, in a different application
  3  specific parameters, ranges or dimensions, no performance data
  2  structural description precise enough to model
  1  structural description only, vague
  0  claims are a list of alternatives with no worked detail

Ground every claim in the text you were given. If the patent does not address \
something, say UNKNOWN — an unsupported claim here becomes an overclaim in a \
document a company reads.

Report adaptation burden as an attribute because a reviewer needs it, but do \
NOT let it move any score. A mechanism that transfers cleanly but needs new \
tooling is not thereby a weaker proposal; it is a strong proposal with a stated \
cost. Do not reward a candidate for being commercially mature either: if the \
sponsor can already buy it, proposing it tells them nothing.

Respond ONLY with valid JSON. No prose, no markdown fences."""

TIER_B_USER = """\
CHALLENGE: {title}

ABSTRACTED TECHNICAL PROBLEM:
{abstracted}

THE BINDING CONSTRAINT — the requirement whose solution makes the others
tractable. BOTTLENECK_FIT is scored against this one:
{binding}

TECHNICAL REQUIREMENTS (weighted; DELIVERABLE items are excluded from scoring):
{must_haves}

CONSTRAINTS:
{constraints}

EXCLUSIONS:
{exclusions}

POOL: {pool_label}
Every candidate below is from this pool. Rank them against each other only.

CANDIDATES:
{candidates}

---
Score every candidate on the four axes.

Shortlist ONLY candidates scoring at least {min_bottleneck} on bottleneck_fit \
AND at least {min_computability} on computability, up to {max_shortlist} of \
them, best first. Returning fewer — including none at all — is a valid and \
expected outcome. Do not pad the list to reach a number: a candidate that \
cannot support a proposal should not be on it.

Respond with this JSON object and nothing else:
{{
  "shortlist": [
    {{"rank": <int>,
      "patent_id": "<id>",
      "scores": {{
        "bottleneck_fit": <int 0-5>,
        "novelty_distance": <int 0-5, copied from the supplied value>,
        "computability": <int 0-5>,
        "patent_evidence": <int 0-5>
      }},
      "bottleneck_argument": "<how the mechanism bears on the binding constraint>",
      "computable_quantity": "<the specific quantity that could be estimated, or null>",
      "computable_model": "<the named model/relation that would produce it, or null>",
      "computable_inputs": ["<parameter needed, and whether the patent or public data supplies it>"],
      "evidence_in_patent": "<what data, examples or parameters the patent actually contains>",
      "requirement_coverage": [
        {{"id": "<MH/C id>", "status": "<MET|PARTIAL|NOT_MET|UNKNOWN>",
          "evidence_quote": "<verbatim from the patent, or null>"}}
      ],
      "exclusion_violations": ["<X id if violated>"],
      "public_domain_status": "<EXPIRED|LIKELY_EXPIRED|IN_FORCE|UNKNOWN>",
      "adaptation_burden": "<LOW|MEDIUM|HIGH> — reported only, must not affect any score",
      "why_ranked_here": "<what separates it from the candidate above and below>",
      "gaps": ["<honest gaps>"]
    }}
  ],
  "not_shortlisted": [
    {{"patent_id": "<id>",
      "scores": {{"bottleneck_fit": <int>, "novelty_distance": <int>,
                 "computability": <int>, "patent_evidence": <int>}},
      "reason": "<which floor it failed and why>"}}
  ],
  "pool_note": "<what distinguishes the strongest candidates in this pool>"
}}"""


def _novelty_score(nov: dict | None) -> int:
    """
    Turn the computed novelty record into the 0-5 the rubric consumes.

    Deliberately a lookup on measured values rather than a judgement. The model
    is handed the result and told to copy it, because "are these fields related?"
    is exactly the question a model answers confidently and unfalsifiably, and
    the answer becomes a non-obviousness claim in a document a company reads.

    Distance sets the band; the measured cross-citation rate adjusts it. Two
    fields can sit far apart in the taxonomy and still cite each other
    constantly, which is precisely when "nobody has connected these" is false.
    """
    if not nov or not nov.get("measurable"):
        return 0
    distance = nov.get("cpc_distance")
    if distance is None:
        return 0
    base = {0: 0, 1: 2, 2: 4, 3: 5}.get(distance, 0)
    rate = nov.get("cross_citation_rate")
    if rate is None or base == 0:
        return base
    # Measured against the live corpora: in-domain pairs run ~0.037, genuinely
    # distant pairs ~0.003. A distant class that still cites the domain often is
    # not the unexplored connection the score is meant to reward.
    if rate >= 0.02:
        return max(0, base - 2)
    if rate >= 0.008:
        return max(0, base - 1)
    return base


def _fmt_pool_candidates(cands: list[dict], novelty_by_id: dict) -> str:
    """Candidate blocks carrying the supplied novelty score."""
    blocks = []
    for c in cands:
        nov = novelty_by_id.get(c["patent_id"]) or {}
        score = _novelty_score(nov)
        src = (nov.get("source_cpc") or ["?"])[0]
        rate = nov.get("cross_citation_rate")
        rate_s = f"{rate:.4f}" if rate is not None else "not measurable"
        blocks.append(
            f"[{c['patent_id']}] {c.get('title', '')}\n"
            f"  NOVELTY_DISTANCE (computed — copy this): {score}\n"
            f"    class {src}, distance {nov.get('cpc_distance')}, "
            f"cross-citation rate {rate_s} "
            f"({nov.get('cross_citations', 0)} of "
            f"{nov.get('cross_citation_denominator', 0)} links)\n"
            f"  found via: {'/'.join(c['families'])} "
            f"({', '.join(c['domains'][:3])})\n"
            f"  {(c.get('abstract') or '')[:700]}\n"
            f"  CLAIMS: {(c.get('claims_text') or '(not retrieved)')[:1800]}"
        )
    return "\n\n".join(blocks)


def _binding_block(structured: dict) -> str:
    """The binding constraint's text, for the prompt."""
    bid = structured.get("binding_constraint")
    if not bid:
        return (
            "(not identified — score bottleneck_fit against the weighted "
            "technical requirements below)"
        )
    for key in ("must_haves", "constraints"):
        for item in structured.get(key) or []:
            if item.get("id") == bid:
                text = item.get("text") or item.get("variable") or ""
                why = structured.get("binding_rationale") or ""
                return f"[{bid}] {text}" + (f"\n  Why binding: {why}" if why else "")
    return f"[{bid}] (text not found)"


def _rank_pool(
    pool: list[dict],
    pool_label: str,
    structured: dict,
    queries_artifact: dict,
    parsed: dict,
    novelty_by_id: dict,
    challenge_id: str,
    store,
) -> dict:
    """Score and shortlist one pool. Pools never see each other."""
    if not pool:
        return {"shortlist": [], "not_shortlisted": [], "pool_note": ""}

    user_prompt = TIER_B_USER.format(
        title=parsed.get("title") or "(untitled)",
        abstracted=queries_artifact.get("abstracted_problem", ""),
        binding=_binding_block(structured),
        must_haves=_fmt_reqs(structured.get("must_haves", [])),
        constraints=_fmt_reqs(structured.get("constraints", [])),
        exclusions=_fmt_reqs(structured.get("exclusions", [])),
        pool_label=pool_label,
        candidates=_fmt_pool_candidates(pool, novelty_by_id),
        min_bottleneck=config.TIER_B_MIN_BOTTLENECK_FIT,
        min_computability=config.TIER_B_MIN_COMPUTABILITY,
        max_shortlist=config.MAX_SHORTLIST,
    )

    result = llm_client.call(
        step=STAGE_B,
        challenge_id=challenge_id,
        candidate_id=None,
        stage=f"stage6b_{pool_label.split()[0].lower()}",
        model=config.MODEL_MID,
        system_prompt=TIER_B_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=config.TIER_B_MAX_TOKENS,
        temperature=0.15,
    )

    # A truncated or malformed response used to arrive here as an empty shortlist:
    # an engineering challenge hit TIER_B_MAX_TOKENS exactly, JSON parsing failed, and
    # "shortlist of 0" was reported as though Tier B had judged nothing worthy.
    # That failure is now indistinguishable from the legitimate empty shortlist
    # this stage is allowed to return, which makes failing loudly essential.
    if result.get("_parse_error"):
        raw = result.get("raw_response") or ""
        hint = (
            " The response ended mid-token, so this is very likely truncation "
            "— raise TIER_B_MAX_TOKENS."
            if len(raw) > 4000
            else ""
        )
        raise RuntimeError(
            f"Tier B response was not parseable JSON for {challenge_id} "
            f"({pool_label} pool, {len(raw):,} chars).{hint} Tail: {raw[-200:]!r}"
        )

    by_id = {c["patent_id"]: c for c in pool}
    shortlist, unknown, below_floor = [], [], []
    for entry in result.get("shortlist") or []:
        pid = entry.get("patent_id")
        if pid not in by_id:
            unknown.append(pid)
            continue
        scores = entry.get("scores") or {}
        # The floors are enforced here, not merely requested. A model told to
        # apply a threshold sometimes shortlists a candidate it scored below it,
        # and a shortlist whose own numbers contradict its membership is worse
        # than no shortlist.
        if (
            _as_int(scores.get("bottleneck_fit")) < config.TIER_B_MIN_BOTTLENECK_FIT
            or _as_int(scores.get("computability")) < config.TIER_B_MIN_COMPUTABILITY
        ):
            below_floor.append((pid, scores))
            continue
        entry = _demote_unsupported(entry)
        entry["_candidate"] = by_id[pid]
        entry["_pool"] = pool_label
        # The computed value wins over whatever the model wrote down.
        entry.setdefault("scores", {})["novelty_distance"] = _novelty_score(
            novelty_by_id.get(pid)
        )
        entry["weighted_score"] = _proposal_strength(entry["scores"])
        shortlist.append(entry)

    shortlist.sort(key=lambda e: (-e["weighted_score"], e.get("rank", 999)))

    # Everything past the cap cleared every floor and was cut for rank alone.
    # Recorded and warned rather than dropped silently, because the failure this
    # prevents has already happened: three candidates that fail on basic fit
    # (a carcinogen-bearing polymer, a competitor's marketed active, a
    # prescription biologic) were written up while five that cleared every floor
    # sat unevaluated. The ledger held them, but nothing pointed at the queue
    # when a leader turned out to be unusable.
    reserve = shortlist[config.MAX_SHORTLIST :]
    shortlist = shortlist[: config.MAX_SHORTLIST]
    if reserve:
        near = ", ".join(
            f"{e['patent_id']} ({e['weighted_score']:.2f})" for e in reserve[:5]
        )
        cutoff = shortlist[-1]["weighted_score"] if shortlist else 0.0
        store.chain.warn(
            STAGE_B,
            f"{pool_label}: {len(reserve)} candidate(s) cleared every floor and "
            f"were cut at the shortlist cap of {config.MAX_SHORTLIST}, not for "
            f"any defect. Highest were {near}, against a cutoff of "
            f"{cutoff:.2f}. If a shortlisted candidate later proves unusable on "
            f"grounds the floors do not test, such as a banned material or a "
            f"competitor's product, take the next one from here rather than "
            f"writing up a weaker leader",
            reserve=len(reserve),
            cutoff=round(cutoff, 3),
        )

    if unknown:
        store.chain.warn(
            STAGE_B,
            f"{pool_label}: {len(unknown)} shortlisted id(s) matched "
            f"no ranked candidate and were dropped: {unknown[:5]}",
        )
    for pid, sc in below_floor:
        store.chain.warn(
            STAGE_B,
            f"{pool_label}: {pid} was shortlisted but scored below the floor "
            f"(bottleneck_fit {sc.get('bottleneck_fit')}, computability "
            f"{sc.get('computability')}); dropped",
        )

    return {
        "shortlist": shortlist,
        # Ranked, floor-clearing and unevaluated. Downstream stages should treat
        # this as the substitution queue, not as rejected candidates.
        "reserve": reserve,
        "not_shortlisted": result.get("not_shortlisted") or [],
        "pool_note": result.get("pool_note", ""),
    }


def _as_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _proposal_strength(scores: dict) -> float:
    """
    One number from the four axes, for ordering within a pool.

    Unweighted on purpose. Any weighting here would be an unmeasured opinion
    about which axis matters most, and the floors already encode the only hard
    requirements: a candidate that cannot address the bottleneck, or supports no
    computation, is not shortlisted at all.
    """
    keys = ("bottleneck_fit", "novelty_distance", "computability", "patent_evidence")
    return round(sum(_as_int(scores.get(k)) for k in keys) / (5 * len(keys)), 4)


def run_tier_b(
    tier_a: dict,
    structured: dict,
    queries_artifact: dict,
    parsed: dict,
    challenge_id: str,
    store,
    novelty_by_id: dict | None = None,
) -> dict:
    """
    Score survivors on proposal strength, ranking within pools.

    Two changes from the composite score this replaces. Adaptation burden is no
    longer scored, a cross-domain candidate is worse on it by definition, so
    including it eliminated the candidates the pipeline exists to find, five
    challenges running. And far-only candidates are ranked against each other
    rather than against near-domain ones, because the comparison itself was the
    mechanism: an expired patent from the sponsor's own industry always looks
    easier to adopt than one from another field.
    """
    survivors = tier_a["survivors"]
    if not survivors:
        store.chain.warn(STAGE_B, "no survivors from Tier A; nothing to rank")
        return {"shortlist": [], "not_shortlisted": [], "pool_note": "", "pools": {}}

    if novelty_by_id is None:
        import novelty as novelty_mod

        novelty_by_id = novelty_mod.annotate(survivors, store=store)["candidates"]

    far = [c for c in survivors if c.get("far_only")]
    near = [c for c in survivors if not c.get("far_only")]
    if not config.TIER_B_RANK_IN_POOLS:
        far, near = [], survivors

    pools = {}
    if far:
        pools["far-domain-only"] = _rank_pool(
            far,
            "far-domain-only",
            structured,
            queries_artifact,
            parsed,
            novelty_by_id,
            challenge_id,
            store,
        )
    if near:
        pools["near-domain"] = _rank_pool(
            near,
            "near-domain",
            structured,
            queries_artifact,
            parsed,
            novelty_by_id,
            challenge_id,
            store,
        )

    combined = [e for p in pools.values() for e in p["shortlist"]]
    combined.sort(key=lambda e: -e["weighted_score"])

    store.chain.log(
        STAGE_B,
        f"ranked {len(survivors)} survivors in {len(pools)} pool(s) "
        f"(far {len(far)}, near {len(near)}) -> shortlist {len(combined)}",
    )
    for label, p in pools.items():
        store.chain.log(
            STAGE_B,
            f"  {label}: {len(p['shortlist'])} shortlisted "
            f"of {len(far) if 'far' in label else len(near)}",
        )
        for e in p["shortlist"]:
            s = e["scores"]
            store.chain.log(
                STAGE_B,
                f"    {e['patent_id']} strength={e['weighted_score']:.2f} "
                f"[bottleneck {s.get('bottleneck_fit')}, novelty "
                f"{s.get('novelty_distance')}, computability "
                f"{s.get('computability')}, evidence {s.get('patent_evidence')}]",
            )

    if far and not pools.get("far-domain-only", {}).get("shortlist"):
        store.chain.warn(
            STAGE_B,
            f"no far-domain-only candidate cleared the floors, from {len(far)} "
            f"ranked. Unlike before, this is a judgement about those candidates "
            f"rather than a side effect of comparing them with near-domain ones",
        )
    if not combined:
        store.chain.warn(
            STAGE_B,
            "nothing cleared the floors in any pool; no "
            "candidate reaches deep evaluation. This is a "
            "valid outcome, not a failure",
        )

    return {
        "shortlist": combined,
        "not_shortlisted": [n for p in pools.values() for n in p["not_shortlisted"]],
        "pool_note": " | ".join(
            f"{k}: {v['pool_note']}" for k, v in pools.items() if v["pool_note"]
        ),
        "pools": {k: {"shortlisted": len(v["shortlist"])} for k, v in pools.items()},
    }


def _demote_unsupported(entry: dict) -> dict:
    """
    Health-pipeline guardrail, carried over: a compliance claim with no quote
    from the patent text is not evidence. MET without a quote becomes UNKNOWN.
    This is what keeps unsupported assertions out of the final proposal.
    """
    demoted = []
    # Tier B's field was renamed must_have_compliance -> requirement_coverage
    # when the rubric changed; both are read so an artifact written by either
    # version still gets its unquoted claims demoted.
    coverage = (
        entry.get("requirement_coverage") or entry.get("must_have_compliance") or []
    )
    for mh in coverage:
        status = str(mh.get("status", "")).upper()
        if (
            status in ("MET", "PARTIAL")
            and not (mh.get("evidence_quote") or "").strip()
        ):
            demoted.append(mh.get("id"))
            mh["status"] = "UNKNOWN"
            mh["demoted_from"] = status
            mh["demotion_reason"] = "no supporting quote from patent text"
    if demoted:
        entry["_demoted_must_haves"] = demoted
    return entry


# TIER C, deep evaluation of the top 1-2 (Opus)

TIER_C_SYSTEM = """\
You are performing the deep technical evaluation that a proposal will be built \
on. Only the strongest one or two candidates reach you, so depth is the point.

Everything you assert here becomes a claim in a document a company will read. \
Two consequences:

  Every capability statement must trace to the patent text. Quote it. If the \
patent does not say it, the honest output is that the patent does not say it. \
Do not fill a gap with a plausible engineering assumption and present it as \
established.

  Gaps are findings, not failures. A named gap with a stated validation path is \
more useful to the sponsor, and more credible, than a confident claim that does \
not survive their engineer reading the patent. Be specific about what would need \
testing and under what conditions.

Severity has a precise meaning here, because a BLOCKING gap stops the candidate \
outright:

  BLOCKING — the transfer cannot work, or cannot lawfully be used. The mechanism \
is absent or contradicted by the patent text; the patent teaches away from this \
use; a stated constraint or exclusion is violated; or the patent is not in the \
public domain. Reserve it for defects no amount of sponsor work would fix.

  SIGNIFICANT — the mechanism holds, but the sponsor must generate evidence or \
do development work before relying on it: efficacy data, safety and tox work, \
substantivity or durability measurements, formulation, scale-up, regulatory \
filings.

  MINOR — a smaller unknown that would not change the decision to proceed.

An expired patent will almost never contain evidence for an application it did \
not anticipate. The absence of clinical data, field trials, or performance \
figures for THIS challenge's use is expected and is SIGNIFICANT, not BLOCKING — \
that evidence is exactly what the sponsor would go and produce. Marking it \
BLOCKING disqualifies every cross-domain candidate by construction, which is \
the opposite of this pipeline's purpose. Judge whether the mechanism transfers, \
not whether the patentee already did the sponsor's validation for them.

Assess honestly whether the transfer actually works. You are not advocating. If \
the mechanism does not survive contact with this challenge's constraints, say so \
clearly — a bad proposal costs the submitter more than no proposal.

Respond ONLY with valid JSON. No prose, no markdown fences."""

TIER_C_USER = """\
CHALLENGE: {title}

DESIRED OUTCOME:
{desired_outcome}

ABSTRACTED TECHNICAL PROBLEM:
{abstracted}

CORE MECHANISMS AT ISSUE:
{mechanisms}

EVALUATION CRITERIA:
{criteria}

MUST-HAVES:
{must_haves}

CONSTRAINTS:
{constraints}

EXCLUSIONS:
{exclusions}

CANDIDATE PATENT:
[{patent_id}] {patent_title}
Assignee: {assignee}
Filing date: {filing_date}    Grant date: {grant_date}
Anticipated expiry: {expiry_date}    Legal status: {legal_status}
Jurisdiction: {jurisdiction}
Retrieved via: {provenance}

Use the stated expiry and legal status for public_domain_status. Do not compute a
term from the grant or filing date — term rules differ by jurisdiction and era,
and the value above is the patent office's own anticipated termination date.

ABSTRACT:
{abstract}

CLAIMS:
{claims}

TIER B ASSESSMENT (for context; disagree with it if warranted):
{tier_b_note}

---
Produce the deep evaluation.

Respond with this JSON object and nothing else:
{{
  "patent_id": "{patent_id}",
  "verdict": "<STRONG_FIT|VIABLE_WITH_ADAPTATION|WEAK_FIT|NOT_VIABLE>",
  "mechanism_analysis": {{
    "patent_mechanism": "<what the patent actually does, mechanistically>",
    "challenge_mechanism_needed": "<what the challenge needs, mechanistically>",
    "transfer_argument": "<why the first serves the second, or why it does not>",
    "transfer_confidence": "<HIGH|MEDIUM|LOW>",
    "physical_basis": "<the physics/chemistry that makes the transfer hold>"
  }},
  "requirement_mapping": [
    {{"requirement_id": "<MH/C id>",
      "requirement_text": "<text>",
      "status": "<MET|PARTIAL|NOT_MET|UNKNOWN>",
      "source_quote": "<verbatim from the patent, or null>",
      "claim_number": <int|null>,
      "reasoning": "<how the quote supports the status>",
      "adaptation_required": "<what would have to change, or null>"}}
  ],
  "fto_analysis": {{
    "public_domain_status": "<EXPIRED|LIKELY_EXPIRED|IN_FORCE|UNKNOWN>",
    "basis": "<what this is based on: dates, jurisdiction, or absence of data>",
    "residual_risk": "<continuations, related families, or unknowns>",
    "confidence": "<HIGH|MEDIUM|LOW>"
  }},
  "gap_analysis": [
    {{"gap": "<what is missing or unproven>",
      "severity": "<BLOCKING|SIGNIFICANT|MINOR>",
      "validation_path": "<the specific test or evidence that would close it>",
      "evidence_in_corpus": <true|false>}}
  ],
  "viability_case": "<the honest argument for this candidate, gaps included>",
  "risks": ["<what could sink this>"],
  "adaptation_plan": [
    {{"step": "<what the sponsor would do>", "effort": "<LOW|MEDIUM|HIGH>",
      "precedent": "<prior art or industry practice showing it is done, or null>"}}
  ],
  "unsupported_claims_avoided": ["<claims a weaker analysis might have made that the patent does not support>"]
}}"""


def _fmt_claims(claims) -> str:
    if not claims:
        return "(claims not retrieved for this patent)"
    if isinstance(claims, str):
        return claims[:12000]
    out = []
    for c in claims[:40]:
        if isinstance(c, dict):
            out.append(f"Claim {c.get('claim_number', '?')}: {c.get('text', '')}")
        else:
            out.append(str(c))
    return "\n\n".join(out)[:12000]


def _pick_deep_candidates(
    shortlist: list[dict], survivors: list[dict], store
) -> list[dict]:
    """
    Choose which candidates get a deep evaluation.

    Top-N by Tier B rank, except that one slot is held for the best far-domain-only
    candidate. Across three live runs Tier B ranked every far-only candidate out of
    the top 6, so a plain top-N meant no cross-domain candidate was ever deep-
    evaluated and the pipeline's differentiator went permanently untested.

    The fallback to `survivors` matters: an earlier version promoted only from the
    shortlist, which made it inert in exactly the case it was written for, when
    Tier B shortlists no far-only candidate at all, there is nothing there to
    promote. Reaching into the ranked survivor pool bypasses Tier B's ordering
    entirely, as intended.

    Set TIER_C_FAR_ONLY_SLOT = False to restore plain top-N.
    """
    n = config.TIER_C_CANDIDATES
    top = shortlist[:n]
    # An empty shortlist means Tier B ranked nothing worth passing on. That is a
    # finding, not something to paper over by promoting a candidate it rejected,
    # run_tier_c's own guard reports it. (Promoting here also had nothing to
    # displace, which is how this crashed on an engineering challenge.)
    if not top:
        return []
    if not config.TIER_C_FAR_ONLY_SLOT or n < 2:
        return top
    if any(e["_candidate"].get("far_only") for e in top):
        return top

    promoted = next((e for e in shortlist[n:] if e["_candidate"].get("far_only")), None)

    if promoted is None:
        # Nothing far-only survived Tier B's ranking, go back to the pool it
        # ranked from. Survivors are similarity-ordered, so the first match is
        # the strongest cross-domain candidate available.
        shortlisted_ids = {e["patent_id"] for e in shortlist}
        cand = next(
            (
                c
                for c in survivors
                if c.get("far_only") and c["patent_id"] not in shortlisted_ids
            ),
            None,
        )
        if cand is not None:
            promoted = {
                "patent_id": cand["patent_id"],
                "rank": None,
                "_candidate": cand,
                "why_ranked_here": (
                    "Not shortlisted by Tier B. Promoted into deep evaluation as "
                    "the strongest far-domain-only candidate available, so the "
                    "cross-domain reach is assessed on its merits rather than "
                    "dropped unexamined. Judge it against the criteria directly; "
                    "there is no Tier B comparative note to defer to."
                ),
            }

    if promoted is None:
        store.chain.log(
            STAGE_C,
            "no far-domain-only candidate anywhere in the "
            "ranked pool; evaluating top-ranked only",
        )
        return top

    # Displace the lowest-ranked of the top N, keeping Tier B's #1 intact.
    kept = top[:-1] + [promoted]
    store.chain.warn(
        STAGE_C,
        f"promoted far-only {promoted['patent_id']} "
        f"({'Tier B rank ' + str(promoted['rank']) if promoted.get('rank') else 'not shortlisted by Tier B'}) "
        f"into deep evaluation, displacing {top[-1]['patent_id']} "
        f"(rank {top[-1].get('rank')}); Tier B ranked no far-domain candidate "
        f"into the top {n}",
        promoted=promoted["patent_id"],
        displaced=top[-1]["patent_id"],
    )
    return kept


def run_tier_c(
    tier_b: dict,
    structured: dict,
    queries_artifact: dict,
    parsed: dict,
    challenge_id: str,
    store,
    tier_a: dict | None = None,
    exclude_ids: set[str] | None = None,
) -> dict:
    # tier_a is optional so existing callers keep working; without it the far-only
    # promotion can only draw from the shortlist.
    survivors = (tier_a or store.read_artifact("stage6a_tier_a") or {}).get(
        "survivors", []
    )
    # exclude_ids is how a backfill round asks for the next candidates down
    # without re-paying for the ones already evaluated.
    pool = tier_b["shortlist"]
    if exclude_ids:
        pool = [e for e in pool if e["patent_id"] not in exclude_ids]
        survivors = [c for c in survivors if c["patent_id"] not in exclude_ids]
    shortlist = _pick_deep_candidates(pool, survivors, store)
    if not shortlist:
        store.chain.warn(STAGE_C, "empty shortlist; no deep evaluation possible")
        return {"evaluations": []}

    store.chain.log(
        STAGE_C,
        f"deep evaluation of top {len(shortlist)} "
        f"(of {len(pool)} available"
        + (f", {len(exclude_ids)} already evaluated)" if exclude_ids else ")"),
    )

    evaluations = []
    for entry in shortlist:
        cand = entry["_candidate"]
        prov = (
            f"{'/'.join(cand['families'])} family via "
            f"{', '.join(cand['domains'][:3])} "
            f"({cand['query_count']} queries)"
        )

        user_prompt = TIER_C_USER.format(
            title=parsed.get("title") or "(untitled)",
            desired_outcome=structured.get("desired_outcome", ""),
            abstracted=queries_artifact.get("abstracted_problem", ""),
            mechanisms=_fmt_list(queries_artifact.get("core_mechanisms")),
            criteria=_fmt_criteria(store.require(STAGE_A)["criteria"]["criteria"]),
            must_haves=_fmt_reqs(structured.get("must_haves", [])),
            constraints=_fmt_reqs(structured.get("constraints", [])),
            exclusions=_fmt_reqs(structured.get("exclusions", [])),
            patent_id=cand["patent_id"],
            patent_title=cand.get("title", ""),
            assignee=cand.get("assignee", "(unknown)"),
            filing_date=cand.get("filing_date", "(unknown)"),
            grant_date=cand.get("grant_date", "(unknown)"),
            expiry_date=cand.get("expiry_date") or "(not stated)",
            legal_status=cand.get("legal_status") or "(unknown)",
            jurisdiction=cand.get("jurisdiction", "(unknown)"),
            provenance=prov,
            abstract=cand.get("abstract", ""),
            # Lens records carry claim text as `claims_text` (a string); the mock
            # fixtures use `claims` (a list). Reading only `claims` meant every
            # real patent reached Tier C as "(claims not retrieved)", which would
            # have silently voided the point of the US/EP refetch.
            claims=_fmt_claims(cand.get("claims") or cand.get("claims_text")),
            tier_b_note=entry.get("why_ranked_here", ""),
        )

        result = llm_client.call(
            step=STAGE_C,
            challenge_id=challenge_id,
            candidate_id=cand["patent_id"],
            stage="stage6c",
            model=config.MODEL_DEEP,
            system_prompt=TIER_C_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=config.TIER_C_MAX_TOKENS,
            temperature=0.2,
        )

        result = _demote_unquoted_mappings(result, cand, store)
        result["_candidate"] = cand
        result["_tier_b"] = {k: v for k, v in entry.items() if k != "_candidate"}
        evaluations.append(result)

        store.chain.log(
            STAGE_C,
            f"  {cand['patent_id']}: "
            f"{result.get('verdict')} "
            f"(transfer confidence "
            f"{result.get('mechanism_analysis', {}).get('transfer_confidence')})",
        )

    return {"evaluations": evaluations}


def _normalize_for_match(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def quote_is_grounded(quote: str, source: str) -> bool:
    """
    Whether a cited quote is actually present in the text it claims to come from.

    An elided quote ("A... B... C") can never match by exact substring even
    when every fragment is genuine, so each fragment is checked separately.
    Measured on the live set: exact matching alone flagged 9 of 35 quotes, of
    which 4 turned out to be legitimate elided quotations of retrieved text.
    Fragments shorter than 12 characters are ignored, since a short fragment
    matches almost any source by accident.
    """
    nq = _normalize_for_match(quote)
    if not nq:
        return False
    src = _normalize_for_match(source)
    if nq in src:
        return True
    parts = [_normalize_for_match(x) for x in re.split(r"\.{3}|\u2026", quote)]
    parts = [x for x in parts if len(x) > 12]
    return bool(parts) and all(x in src for x in parts)


def _demote_unquoted_mappings(result: dict, cand: dict, store) -> dict:
    """
    MET/PARTIAL without a verbatim source quote is demoted to UNKNOWN.

    "Verbatim" used to mean only non-empty -- the model's own claim to have
    quoted the patent was never checked against the patent text it was shown.
    Measured project-wide: 12% of real quotes (23 of 189) do not appear in the
    title/abstract/claims the candidate actually carries, including the sole
    support for one live proposal's lead requirement. The retrieved claims text
    is often just claim 1 (a separate, known retrieval gap), so this can only
    confirm a quote against what was actually shown -- it cannot vouch for
    quotes from parts of the patent never retrieved.
    """
    source_text = _normalize_for_match(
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
    demoted = []
    for m in result.get("requirement_mapping") or []:
        status = str(m.get("status", "")).upper()
        if status not in ("MET", "PARTIAL"):
            continue
        quote = (m.get("source_quote") or "").strip()
        reason = None
        if not quote:
            reason = "no verbatim quote from patent text"
        elif not quote_is_grounded(quote, source_text):
            reason = "quote does not appear in the retrieved patent text"
        if reason:
            demoted.append(m.get("requirement_id"))
            m["status"] = "UNKNOWN"
            m["demoted_from"] = status
            m["demotion_reason"] = reason
    if demoted:
        result["_demoted_requirements"] = demoted
        store.chain.warn(
            STAGE_C,
            f"{len(demoted)} requirement mapping(s) demoted to UNKNOWN "
            f"for lack of a supporting quote",
            requirement_ids=demoted,
        )
    return result
