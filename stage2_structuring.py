"""Stage 2 (Sonnet) turns the parsed challenge into requirements, constraints and
exclusions, each tagged STATED or INFERRED.

Turns the parsed challenge into a requirement set the rest of the pipeline can
gate and score against. Sonnet rather than Haiku because the hard part is
reading operational ranges out of prose and turning them into bounds
("batter held between 4 and 8 degrees C" -> a numeric constraint with units),
which Haiku does unreliably.

Every requirement is tagged STATED or INFERRED. Innoget challenges are often
loose, and a pipeline that quietly invents requirements will confidently
disqualify good candidates against criteria the sponsor never set. INFERRED
items stay in play but carry lower weight downstream, and Stage 9 surfaces them
so a human can see what the pipeline assumed.
"""

from __future__ import annotations

import config
import llm_client

STAGE = "stage2_structuring"
STAGE_ANNOTATE = "stage2b_requirements"
STEP_ANNOTATE = "stage2b_annotate"

STATED = "STATED"
INFERRED = "INFERRED"

SYSTEM = """\
You convert open-innovation challenge text into a structured requirement set.

The single most important rule: distinguish what the challenge ACTUALLY SAYS \
from what you are inferring. Mark every item STATED or INFERRED.

  STATED   — the challenge text says this, explicitly. You could point at the \
sentence. Paraphrasing is fine; adding specificity is not.
  INFERRED — you derived it because the challenge was loose. Any numeric bound \
the text does not give, any requirement implied by context, any industry norm \
you are importing.

If a challenge says "must work at low temperature" and you write a 4-8 degree C \
bound, that bound is INFERRED, not STATED, even if the range is obviously right \
for the industry. Getting this wrong causes the pipeline to disqualify good \
candidates against requirements the sponsor never set.

Constraints should carry machine-checkable bounds where the text supports it: \
variable, min, max, units. Leave a bound null rather than guessing it, and say \
so in the constraint's note.

Respond ONLY with valid JSON. No prose, no markdown fences."""

USER = """\
CHALLENGE: {title}

DESIRED OUTCOME:
{desired_outcome}

INNOVATION NEED:
{innovation_need}

TECHNICAL REQUIREMENTS (as published):
{technical_requirements}

NICE-TO-HAVE (as published):
{nice_to_have}

OPERATIONAL RANGES (as published):
{operational_ranges}

DISCARDED SOLUTIONS (as published):
{discarded_solutions}

POSSIBLE SOLUTION AREAS:
{possible_solution_areas}

EXPECTED TRL: {expected_trl}
GEOGRAPHIC SCOPE: {geographic_scope}
RELATED KEYWORDS: {related_keywords}

FIT-SCREEN NOTE: {fit_note}
SERVICEABLE THREADS IDENTIFIED: {threads}

---
Produce the structured requirement set.

  must_haves  — hard requirements. Failing one disqualifies a candidate.
  constraints — operational ranges as bounds. Include units. Null out any bound
                the text does not give.
  exclusions  — discarded solutions. A candidate matching one is rejected
                outright, so only list what the challenge actually rules out.
  bonuses     — nice-to-haves. These score, they do not gate.

Respond with this JSON object and nothing else:
{{
  "desired_outcome": "<one paragraph: the target the proposal must argue toward>",
  "must_haves": [
    {{"id": "MH1", "text": "<requirement>", "provenance": "<STATED|INFERRED>",
      "confidence": "<HIGH|MEDIUM|LOW>", "rationale": "<why, if INFERRED>"}}
  ],
  "constraints": [
    {{"id": "C1", "variable": "<what is bounded>", "min": <number|null>,
      "max": <number|null>, "units": "<units|null>",
      "text": "<verbatim-ish source phrasing>",
      "provenance": "<STATED|INFERRED>", "note": "<null, or what is missing/assumed>"}}
  ],
  "exclusions": [
    {{"id": "X1", "text": "<what is ruled out>", "provenance": "<STATED|INFERRED>",
      "reason": "<why the challenge rules it out, if given>"}}
  ],
  "bonuses": [
    {{"id": "B1", "text": "<nice-to-have>", "provenance": "<STATED|INFERRED>"}}
  ],
  "stated_eval_criteria": [
    {{"criterion": "<the challenge's own evaluation criterion>", "provenance": "STATED"}}
  ],
  "trl_target": "<expected TRL as stated, or null>",
  "structuring_notes": "<anything ambiguous a human should look at>"
}}"""


ANNOTATE_SYSTEM = """\
You are marking up a requirement list that has already been extracted. Do not \
rewrite, merge, split or re-number anything. Every id you are given must appear \
exactly once in your answer, with the same meaning it has now.

Two judgements per requirement, and one about the set.

FIRST: is this a technical constraint or a deliverable?

  TECHNICAL — a property the solution itself must have. Something physics, \
chemistry or engineering decides. "Must reduce extrusion pressure". "Must hold \
an adherent film for 8 hours".

  DELIVERABLE — a requirement about the SUBMISSION rather than the technology: \
how many concepts to supply, what modelling to include, what to hand over. \
"Must include several alternative concepts". "Must include a virtual prototype". \
"Must include simulation-based validation".

The distinction matters because candidates here are existing patents. A patent \
cannot satisfy "include three concepts" or "include a CFD model" — that is work \
the submitter does afterwards. Scoring patents against deliverables marks every \
candidate down equally and tells you nothing about any of them.

SECOND: a weight from 0.0 to 1.0 for how much this requirement should count \
when judging whether a mechanism fits. Deliverables get 0.0. Weight the rest by \
how central they are to the technical problem, not by how emphatically the \
challenge states them.

THIRD: which single TECHNICAL requirement is the binding constraint — the one \
whose solution makes the others tractable. Usually the hard physics the rest \
follow from: solve it and several other requirements are met as consequences; \
fail it and no amount of work on the others rescues the solution. It is rarely \
the first-listed requirement and rarely the most specific one.

Respond ONLY with valid JSON. No prose, no markdown fences."""

ANNOTATE_USER = """\
CHALLENGE: {title}

DESIRED OUTCOME:
{desired_outcome}

MUST-HAVES:
{must_haves}

CONSTRAINTS:
{constraints}

---
Annotate every id above. Return every must-have and constraint id exactly once.

Respond with this JSON object and nothing else:
{{
  "requirements": [
    {{"id": "<the id, unchanged>",
      "requirement_kind": "<TECHNICAL|DELIVERABLE>",
      "weight": <float 0.0-1.0>,
      "why": "<one line: what makes it technical or a deliverable>"}}
  ],
  "binding_constraint": "<the id of the single binding technical requirement>",
  "binding_rationale": "<why this one is binding: which other requirements follow from solving it>",
  "deliverables_excluded": ["<ids you marked DELIVERABLE>"]
}}"""


def annotate_requirements(
    structured: dict, parsed: dict, challenge_id: str, store=None
) -> dict:
    """
    Mark which requirements are technical, which are submission boilerplate, and
    which single one is binding.

    Stage 2 produces a flat list and everything downstream treats it as equal
    weight, which is wrong in two ways. Deliverable requirements ("include a
    virtual prototype", "include several concepts") cannot be met by any patent,
    so scoring candidates against them penalises all of them identically, the
    engineering proposal that motivated this reported three of its eleven gaps against exactly those. And
    treating a peripheral requirement as equal to the binding one lets a
    candidate that solves nothing important look competitive on count.

    Deliberately an annotation pass over the existing requirements rather than a
    re-run of Stage 2. Re-extracting would let the model renumber or reword
    requirements that Stage 3's queries and the Tier B/C artifacts already refer
    to by id, so a cheap enrichment would silently invalidate work upstream and
    down.
    """
    must_haves = structured.get("must_haves") or []
    constraints = structured.get("constraints") or []
    if not must_haves and not constraints:
        return {
            "requirements": {},
            "binding_constraint": None,
            "binding_rationale": "",
            "deliverables_excluded": [],
        }

    result = llm_client.call(
        step=STEP_ANNOTATE,
        challenge_id=challenge_id,
        candidate_id=None,
        stage="stage2b",
        model=config.MODEL_MID,
        system_prompt=ANNOTATE_SYSTEM,
        user_prompt=ANNOTATE_USER.format(
            title=parsed.get("title") or "(untitled)",
            desired_outcome=structured.get("desired_outcome", ""),
            must_haves="\n".join(
                f"- [{m.get('id')}] {m.get('text', '')}" for m in must_haves
            )
            or "(none)",
            constraints="\n".join(
                f"- [{c.get('id')}] {c.get('variable') or ''}: {c.get('text', '')}"
                for c in constraints
            )
            or "(none)",
        ),
        max_tokens=config.ANNOTATE_MAX_TOKENS,
        temperature=0.0,
    )

    known = {m.get("id") for m in must_haves} | {c.get("id") for c in constraints}
    if result.get("_parse_error"):
        raise RuntimeError(
            f"Requirement annotation returned unparseable JSON for {challenge_id}. "
            f"Downstream scoring depends on knowing which requirements are "
            f"deliverables; defaulting them all to TECHNICAL would reinstate the "
            f"bug this pass exists to fix."
        )

    annotations: dict[str, dict] = {}
    for r in result.get("requirements") or []:
        rid = r.get("id")
        if rid not in known:
            continue
        kind = str(r.get("requirement_kind", "")).upper()
        kind = kind if kind in ("TECHNICAL", "DELIVERABLE") else "TECHNICAL"
        try:
            weight = float(r.get("weight", 0) or 0)
        except (TypeError, ValueError):
            weight = 0.0
        annotations[rid] = {
            "requirement_kind": kind,
            # A deliverable's weight is not a judgement call; it is zero by
            # definition, whatever the model returned.
            "weight": 0.0 if kind == "DELIVERABLE" else max(0.0, min(1.0, weight)),
            "why": r.get("why", ""),
        }

    missing = sorted(known - set(annotations))
    binding = result.get("binding_constraint")
    if binding not in known:
        binding = None

    out = {
        "requirements": annotations,
        "binding_constraint": binding,
        "binding_rationale": result.get("binding_rationale", ""),
        "deliverables_excluded": sorted(
            r for r, a in annotations.items() if a["requirement_kind"] == "DELIVERABLE"
        ),
        "unannotated": missing,
    }

    if store:
        n_del = len(out["deliverables_excluded"])
        store.chain.log(
            STAGE_ANNOTATE,
            f"{len(annotations)} requirements annotated; {n_del} are "
            f"deliverables, excluded from mechanism scoring",
        )
        if binding:
            btext = next(
                (
                    m.get("text", "")
                    for m in must_haves + constraints
                    if m.get("id") == binding
                ),
                "",
            )
            store.chain.log(
                STAGE_ANNOTATE, f"binding constraint {binding}: {btext[:90]}"
            )
        else:
            store.chain.warn(
                STAGE_ANNOTATE,
                "no binding constraint identified; bottleneck_fit "
                "has nothing to score against",
            )
        if missing:
            store.chain.warn(
                STAGE_ANNOTATE,
                f"{len(missing)} requirement(s) came back "
                f"unannotated and default to TECHNICAL: {missing[:6]}",
            )
        if n_del == len(annotations) and annotations:
            store.chain.warn(
                STAGE_ANNOTATE,
                "every requirement was marked a deliverable; nothing "
                "technical is left to score a mechanism against",
            )
    return out


def merge_annotations(structured: dict, annotations: dict) -> dict:
    """
    Fold annotations onto the requirement objects downstream stages already read.

    Kept as a merge rather than a rewrite so the annotation artifact stays the
    single source of the new fields, and a stale one can be regenerated without
    touching Stage 2's output.
    """
    ann = (annotations or {}).get("requirements") or {}
    merged = dict(structured)
    for key in ("must_haves", "constraints"):
        merged[key] = [
            {**item, **ann.get(item.get("id"), {})}
            for item in structured.get(key) or []
        ]
    merged["binding_constraint"] = (annotations or {}).get("binding_constraint")
    merged["binding_rationale"] = (annotations or {}).get("binding_rationale", "")
    return merged


def _fmt(value) -> str:
    if value is None or value == [] or value == "":
        return "(not stated)"
    if isinstance(value, list):
        return "\n".join(f"- {v}" for v in value)
    return str(value)


def _normalise(items: list, prefix: str) -> list[dict]:
    """Guarantee ids and a valid provenance tag on everything."""
    out = []
    for i, item in enumerate(items or [], 1):
        if not isinstance(item, dict):
            item = {"text": str(item)}
        item.setdefault("id", f"{prefix}{i}")
        prov = str(item.get("provenance", "")).upper()
        # Unmarked provenance is treated as INFERRED. Assuming STATED would let
        # an unverifiable requirement gate candidates at full weight.
        item["provenance"] = prov if prov in (STATED, INFERRED) else INFERRED
        out.append(item)
    return out


def run(intake: dict, challenge_id: str, store=None) -> dict:
    parsed = intake["parsed"]
    screen = intake["fit_screen"]

    user_prompt = USER.format(
        title=parsed.get("title") or "(untitled)",
        desired_outcome=_fmt(parsed.get("desired_outcome")),
        innovation_need=_fmt(parsed.get("innovation_need") or parsed.get("preamble")),
        technical_requirements=_fmt(
            parsed.get("must_have") or parsed.get("technical_requirements")
        ),
        nice_to_have=_fmt(parsed.get("nice_to_have")),
        operational_ranges=_fmt(parsed.get("operational_ranges")),
        discarded_solutions=_fmt(parsed.get("discarded_solutions")),
        possible_solution_areas=_fmt(parsed.get("possible_solution_areas")),
        expected_trl=_fmt(parsed.get("expected_trl")),
        geographic_scope=_fmt(parsed.get("geographic_scope")),
        related_keywords=_fmt(parsed.get("related_keywords")),
        fit_note=screen.get("reason", ""),
        threads=_fmt(screen.get("serviceable_threads")),
    )

    result = llm_client.call(
        step=STAGE,
        challenge_id=challenge_id,
        candidate_id=None,
        stage="stage2",
        model=config.MODEL_MID,
        system_prompt=SYSTEM,
        user_prompt=user_prompt,
        max_tokens=6000,
        temperature=0.1,
    )

    structured = {
        "desired_outcome": result.get("desired_outcome", ""),
        "must_haves": _normalise(result.get("must_haves"), "MH"),
        "constraints": _normalise(result.get("constraints"), "C"),
        "exclusions": _normalise(result.get("exclusions"), "X"),
        "bonuses": _normalise(result.get("bonuses"), "B"),
        "stated_eval_criteria": result.get("stated_eval_criteria") or [],
        "trl_target": result.get("trl_target"),
        "structuring_notes": result.get("structuring_notes", ""),
    }
    structured["provenance_summary"] = provenance_summary(structured)

    if store:
        ps = structured["provenance_summary"]
        store.chain.log(
            STAGE,
            f"{len(structured['must_haves'])} must-haves, "
            f"{len(structured['constraints'])} constraints, "
            f"{len(structured['exclusions'])} exclusions, "
            f"{len(structured['bonuses'])} bonuses",
        )
        store.chain.log(
            STAGE, f"provenance: {ps['stated']} STATED / {ps['inferred']} INFERRED"
        )
        if ps["inferred_ratio"] > 0.5:
            store.chain.warn(
                STAGE,
                "over half of requirements are INFERRED; selection "
                "will gate on assumptions the sponsor never stated",
                inferred_ratio=ps["inferred_ratio"],
            )
        if not structured["stated_eval_criteria"]:
            store.chain.log(
                STAGE,
                "challenge states no evaluation criteria; "
                "Stage 6A will synthesize them",
            )

    return structured


def provenance_summary(structured: dict) -> dict:
    stated = inferred = 0
    for key in ("must_haves", "constraints", "exclusions", "bonuses"):
        for item in structured.get(key, []):
            if item.get("provenance") == STATED:
                stated += 1
            else:
                inferred += 1
    total = stated + inferred
    return {
        "stated": stated,
        "inferred": inferred,
        "total": total,
        "inferred_ratio": round(inferred / total, 3) if total else 0.0,
    }
