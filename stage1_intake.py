"""Stage 1 (Haiku) splits the challenge text by its headings and screens whether the
pipeline can serve it.

Two halves. The parse is deterministic: Innoget challenges use a consistent set
of headings, so no model is needed to split them, and a regex parse cannot
hallucinate a requirement that was not in the text. Only the judgement call —
is this challenge worth pursuing given what this pipeline supplies, goes to a
model, and the cheapest one, because it is a gate rather than an analysis.

The gate is deliberately reluctant to decline. This pipeline supplies expired /
public-domain patents, usually via cross-domain adaptation. A challenge whose
headline ask is a commercial off-the-shelf product may still carry a sub-ask
that a public-domain patent serves, and those are exactly the challenges with
the least competition. So: decline only what can never bear fruit, and let
mixed challenges through carrying a flag.
"""

from __future__ import annotations

import re

import config
import llm_client
from quality_chain import CEILING  # noqa: F401  (stage layering lives in quality_chain)

STAGE = "stage1_intake"

# Canonical field name -> heading variants seen on Innoget challenge pages.
FIELD_PATTERNS = {
    "desired_outcome": [r"desired\s+outcome"],
    "innovation_need": [
        r"details?\s+of\s+the\s+innovation\s+need",
        r"innovation\s+need",
        r"description\s+of\s+the\s+need",
    ],
    "technical_requirements": [r"technical\s+requirements?"],
    "must_have": [r"must[\s-]?have(?:s)?(?:\s+requirements?)?"],
    "nice_to_have": [
        r"nice[\s-]?to[\s-]?have(?:s)?(?:\s+requirements?)?",
        r"desirable\s+requirements?",
    ],
    "operational_ranges": [r"operational\s+ranges?", r"operating\s+ranges?"],
    "discarded_solutions": [
        r"discarded\s+solutions?",
        r"solutions?\s+(?:already\s+)?discarded",
        r"not\s+of\s+interest",
    ],
    "possible_solution_areas": [
        r"possible\s+solution\s+areas?",
        r"potential\s+solution\s+areas?",
    ],
    "expected_trl": [r"expected\s+trl", r"trl\s+expected", r"technology\s+readiness"],
    "geographic_scope": [r"geographic(?:al)?\s+scope", r"geograph(?:y|ic)\s+"],
    "related_keywords": [r"related\s+keywords?", r"keywords?"],
}

LIST_FIELDS = {
    "operational_ranges",
    "discarded_solutions",
    "possible_solution_areas",
    "related_keywords",
    "must_have",
    "nice_to_have",
}

DECISION_PROCEED = "proceed"
DECISION_FLAG = "proceed-with-flag"
DECISION_DECLINE = "decline"
VALID_DECISIONS = {DECISION_PROCEED, DECISION_FLAG, DECISION_DECLINE}


# Deterministic parse


def _match_field(heading: str) -> str | None:
    h = heading.strip().lower()
    for field, pats in FIELD_PATTERNS.items():
        for p in pats:
            if re.fullmatch(rf"\s*{p}\s*:?\s*", h, re.IGNORECASE):
                return field
    return None


def _split_list(block: str) -> list[str]:
    """Bullets, numbered items, or one-per-line; falls back to comma split."""
    items = []
    for line in block.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[-*•‣●]\s*", "", line)
        line = re.sub(r"^\d+[\.\)]\s*", "", line)
        if line:
            items.append(line.strip())
    if len(items) == 1 and "," in items[0] and len(items[0]) < 300:
        return [s.strip() for s in items[0].split(",") if s.strip()]
    return items


def parse_challenge(raw_text: str) -> dict:
    """
    Split raw challenge text into the known Innoget fields.

    Anything before the first recognised heading becomes `preamble`; anything
    under an unrecognised heading is preserved in `unparsed` so no source text
    is silently dropped.
    """
    lines = raw_text.splitlines()
    sections: list[tuple[str | None, list[str]]] = [(None, [])]

    for line in lines:
        stripped = re.sub(r"^\s*(?:#+\s*|\*\*\s*|\d+[\.\)]\s*)", "", line).strip()
        stripped = re.sub(r"\**\s*$", "", stripped)
        field = _match_field(stripped) if stripped else None
        if field:
            sections.append((field, []))
        else:
            sections[-1][1].append(line)

    parsed: dict = {f: None for f in FIELD_PATTERNS}
    parsed["preamble"] = ""
    parsed["unparsed"] = {}

    for field, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        if field is None:
            parsed["preamble"] = body
        elif field in LIST_FIELDS:
            existing = parsed.get(field) or []
            parsed[field] = existing + _split_list(body)
        else:
            parsed[field] = (
                (parsed[field] + "\n" + body).strip() if parsed[field] else body
            )

    # Must/nice-to-have often nest under "Technical requirements".
    if parsed["technical_requirements"] and not (
        parsed["must_have"] or parsed["nice_to_have"]
    ):
        parsed["must_have"] = _split_list(parsed["technical_requirements"])

    parsed["title"] = _extract_title(raw_text, parsed)
    parsed["parse_coverage"] = _coverage(parsed)
    return parsed


def _extract_title(raw_text: str, parsed: dict) -> str:
    for line in raw_text.splitlines():
        s = re.sub(r"^#+\s*", "", line).strip()
        if s and _match_field(s) is None:
            return s[:200]
    return "(untitled challenge)"


def _coverage(parsed: dict) -> dict:
    present = [f for f in FIELD_PATTERNS if parsed.get(f)]
    missing = [f for f in FIELD_PATTERNS if not parsed.get(f)]
    return {
        "fields_present": present,
        "fields_missing": missing,
        "ratio": round(len(present) / len(FIELD_PATTERNS), 3),
    }


# Fit-screen (Haiku)

FIT_SCREEN_SYSTEM = """\
You are screening open-innovation challenges for a pipeline whose only asset is \
expired and public-domain patents, frequently applied through cross-domain \
adaptation: a mechanism proven in one industry, repurposed for another.

Your job is to decide whether this challenge can EVER bear fruit for that asset. \
You are not judging how likely a win is, or how strong the eventual match would \
be. You are filtering out only the structurally impossible.

Decline is expensive and rarely correct. A challenge headlined "we want to buy a \
product" often still contains a thread a patent can serve, and those threads face \
the least competition. Prefer proceed-with-flag whenever any thread exists.

Return AUTO_DECLINE only when one of these clearly holds:
  (a) The challenge wants ONLY in-market commercial products, with sales, \
support and industrial references required, AND contains no sub-ask that a \
public-domain patent could serve.
  (b) The challenge asks for something a public-domain patent structurally \
cannot supply: a service contract, a funding partner, a distribution agreement, \
regulatory certification as such, ongoing manufacturing capacity, or personnel.

Respond ONLY with valid JSON. No prose, no markdown fences."""

FIT_SCREEN_USER = """\
CHALLENGE TITLE: {title}

DESIRED OUTCOME:
{desired_outcome}

INNOVATION NEED:
{innovation_need}

TECHNICAL REQUIREMENTS:
{technical_requirements}

DISCARDED SOLUTIONS:
{discarded_solutions}

POSSIBLE SOLUTION AREAS:
{possible_solution_areas}

EXPECTED TRL: {expected_trl}
GEOGRAPHIC SCOPE: {geographic_scope}

---
Decide the fit of this challenge for a public-domain patent pipeline.

"decision" must be exactly one of:
  "proceed"            — a public-domain patent could plausibly serve the main ask.
  "proceed-with-flag"  — the main thrust wants commercial product, but at least
                         one thread exists that a patent could serve. Name the
                         thread in serviceable_threads.
  "decline"            — condition (a) or (b) above clearly holds.

Respond with this JSON object and nothing else:
{{
  "decision": "<proceed|proceed-with-flag|decline>",
  "reason": "<one line, concrete, referencing this challenge specifically>",
  "serviceable_threads": ["<sub-asks a public-domain patent could serve; [] if none>"],
  "blocking_factors": ["<only for decline: what makes it structurally impossible>"],
  "expected_trl_gap": "<does the challenge's expected TRL exceed what a raw patent supplies? one line>",
  "confidence": "<HIGH|MEDIUM|LOW>"
}}"""


def _fmt(value) -> str:
    if value is None or value == [] or value == "":
        return "(not stated)"
    if isinstance(value, list):
        return "\n".join(f"- {v}" for v in value)
    return str(value)


def fit_screen(parsed: dict, challenge_id: str) -> dict:
    user_prompt = FIT_SCREEN_USER.format(
        title=parsed.get("title") or "(untitled)",
        desired_outcome=_fmt(parsed.get("desired_outcome")),
        innovation_need=_fmt(parsed.get("innovation_need") or parsed.get("preamble")),
        technical_requirements=_fmt(
            parsed.get("must_have") or parsed.get("technical_requirements")
        ),
        discarded_solutions=_fmt(parsed.get("discarded_solutions")),
        possible_solution_areas=_fmt(parsed.get("possible_solution_areas")),
        expected_trl=_fmt(parsed.get("expected_trl")),
        geographic_scope=_fmt(parsed.get("geographic_scope")),
    )

    result = llm_client.call(
        step=STAGE,
        challenge_id=challenge_id,
        candidate_id=None,
        stage="stage1",
        model=config.MODEL_CHEAP,
        system_prompt=FIT_SCREEN_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=1024,
        temperature=0.1,
    )

    decision = str(result.get("decision", "")).strip().lower()
    threads = result.get("serviceable_threads") or []

    # Guardrail, same spirit as the health pipeline's evidence demotions: a
    # decline that names a serviceable thread contradicts itself. Since the
    # instruction is to decline only what can never bear fruit, resolve the
    # contradiction toward proceeding and record the override.
    override = None
    if decision == DECISION_DECLINE and threads:
        override = decision
        decision = DECISION_FLAG
    if decision not in VALID_DECISIONS:
        override = decision or "(missing)"
        decision = DECISION_FLAG

    return {
        "decision": decision,
        "decision_override": override,
        "reason": result.get("reason", ""),
        "serviceable_threads": threads,
        "blocking_factors": result.get("blocking_factors") or [],
        "expected_trl_gap": result.get("expected_trl_gap", ""),
        "confidence": result.get("confidence", "MEDIUM"),
    }


def run(raw_text: str, challenge_id: str, store=None) -> dict:
    parsed = parse_challenge(raw_text)
    screen = fit_screen(parsed, challenge_id)

    if store:
        cov = parsed["parse_coverage"]
        store.chain.log(
            STAGE,
            f"parsed {len(cov['fields_present'])}/{len(FIELD_PATTERNS)} known fields",
        )
        if cov["ratio"] < 0.4:
            store.chain.warn(
                STAGE,
                "challenge text is sparse; downstream requirements "
                "will lean on INFERRED rather than STATED",
                missing=cov["fields_missing"],
            )
        store.chain.log(STAGE, f"fit-screen: {screen['decision']} — {screen['reason']}")
        if screen["decision_override"]:
            store.chain.warn(
                STAGE,
                f"fit-screen decision overridden from "
                f"{screen['decision_override']!r} by guardrail",
            )

    return {"parsed": parsed, "fit_screen": screen}
