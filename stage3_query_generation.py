"""Stage 3 (Opus) abstracts the challenge's technical problem and writes near-domain and
far-domain search queries.

This stage sets the ceiling for everything downstream: a patent that
no query retrieves cannot be selected in Stage 6 no matter how good the
selection prompt is, and cannot be written about in Stage 8 no matter how good
the writing is. Opus, and the highest temperature in the pipeline, because the
job is deliberate breadth rather than a careful verdict.

Two moves:

1. ABSTRACT the challenge to its core technical problem with the industry
   stripped out. "Tempura battering" becomes "uniform adhesion of a viscous
   fluid to irregular solid surfaces at controlled low temperature, at
   continuous high throughput." The abstraction is what makes far-domain search
   possible, so it is generated first and stored, not left implicit.

2. Generate NEAR and FAR query families from that abstraction. Near searches the
   challenge's own field. Far searches the same abstract problem as solved in
   other industries. Both families are generated for every challenge, including
   when near-domain looks sufficient, because the cross-domain match is this
   pipeline's entire differentiator and "near-domain looked fine" is exactly how
   you lose it.

Every query carries family + domain provenance. That provenance survives dedupe
in Stage 4 and is reported in Stage 5, so it stays visible which reach produced
which candidate.
"""

from __future__ import annotations

import config
import llm_client

STAGE = "stage3_query_generation"

NEAR = "near"
FAR = "far"

SYSTEM = """\
You generate patent search queries for a pipeline whose differentiator is \
cross-domain transfer: finding a mechanism proven in one industry and applying \
it to a problem in another.

Work in two moves.

FIRST, abstract the challenge to its core technical problem with all industry \
context stripped out. Name the physics, the mechanics, the process. No product \
names, no industry jargon, no company context. Done well, an engineer in an \
unrelated field should read the abstraction and recognise their own problem.

  Weak:   "a better way to batter tempura shrimp"
  Strong: "uniform adhesion of a viscous shear-thinning fluid to irregular solid
           surfaces at controlled low temperature, maintained across continuous
           high-throughput flow"

SECOND, generate two clearly separated query families.

  NEAR-DOMAIN: direct searches within the challenge's own field. These find what \
the sponsor has probably already seen. They are the baseline.

  FAR-DOMAIN: the SAME abstract problem as solved in OTHER industries. This is \
where the value is. Reach deliberately and specifically. For the battering \
example: electrostatic powder coating from automotive and appliance finishing, \
film coating from pharmaceutical tablet manufacture, conformal coating from \
electronics, spray uniformity control from industrial painting, viscous fluid \
metering from adhesives and sealants dispensing.

Rules for far-domain queries:
  - Reach into genuinely different industries, not adjacent sub-specialities of \
the same one. Food coating to food glazing is not a far reach.
  - Use the target industry's OWN vocabulary. A pharmaceutical coating patent \
says "pan coating" and "spray rate", not "batter". Querying far domains in the \
challenge's language is the most common way this stage fails: it returns nothing \
and the pipeline silently loses its edge.
  - Name a specific domain per query. "Other industries" is not a domain; \
"pharmaceutical tablet film coating" is.
  - Generate far-domain queries even when near-domain coverage looks complete.

Respond ONLY with valid JSON. No prose, no markdown fences."""

USER = """\
CHALLENGE: {title}

DESIRED OUTCOME:
{desired_outcome}

MUST-HAVE REQUIREMENTS:
{must_haves}

OPERATIONAL CONSTRAINTS:
{constraints}

EXCLUSIONS (approaches the sponsor has already ruled out — do not search for these):
{exclusions}

POSSIBLE SOLUTION AREAS SUGGESTED BY THE SPONSOR:
{solution_areas}

CHALLENGE KEYWORDS:
{keywords}

---
Produce the abstraction, then both query families.

Generate at least {min_near} near-domain queries and at least {min_far} \
far-domain queries reaching into at least {min_domains} distinct industries.

Each query should be a search string suitable for a patent full-text search: \
technical noun phrases, the target domain's own terminology, no boolean operators.

Respond with this JSON object and nothing else:
{{
  "abstracted_problem": "<2-4 sentences. The core technical problem, industry stripped out.>",
  "core_mechanisms": ["<the physical/chemical/mechanical mechanisms at issue>"],
  "why_hard": "<one paragraph: what makes this technically difficult, in the abstract>",
  "queries": [
    {{"query_id": "Q1",
      "text": "<the search string>",
      "family": "<near|far>",
      "domain": "<the specific industry this reaches into>",
      "rationale": "<why this reach is plausible: what the two problems share>",
      "expected_mechanism": "<the mechanism you expect the results to use>"}}
  ],
  "reaches_considered_and_rejected": [
    {{"domain": "<industry>", "why_rejected": "<why this reach would not pay off>"}}
  ]
}}"""


def _fmt_reqs(items: list[dict]) -> str:
    if not items:
        return "(none)"
    out = []
    for it in items:
        tag = "" if it.get("provenance") == "STATED" else "  [INFERRED]"
        if "variable" in it:
            lo, hi = it.get("min"), it.get("max")
            units = it.get("units") or ""
            bound = (
                f"{lo} to {hi} {units}".strip()
                if lo is not None or hi is not None
                else it.get("text", "")
            )
            out.append(f"- {it['variable']}: {bound}{tag}")
        else:
            out.append(f"- {it.get('text', '')}{tag}")
    return "\n".join(out)


def _fmt(value) -> str:
    if not value:
        return "(none)"
    if isinstance(value, list):
        return "\n".join(f"- {v}" for v in value)
    return str(value)


def run(structured: dict, parsed: dict, challenge_id: str, store=None) -> dict:
    user_prompt = USER.format(
        title=parsed.get("title") or "(untitled)",
        desired_outcome=structured.get("desired_outcome", ""),
        must_haves=_fmt_reqs(structured.get("must_haves", [])),
        constraints=_fmt_reqs(structured.get("constraints", [])),
        exclusions=_fmt_reqs(structured.get("exclusions", [])),
        solution_areas=_fmt(parsed.get("possible_solution_areas")),
        keywords=_fmt(parsed.get("related_keywords")),
        min_near=config.MIN_NEAR_QUERIES,
        min_far=config.MIN_FAR_QUERIES,
        min_domains=config.MIN_FAR_DOMAINS,
    )

    result = llm_client.call(
        step=STAGE,
        challenge_id=challenge_id,
        candidate_id=None,
        stage="stage3",
        model=config.MODEL_DEEP,
        system_prompt=SYSTEM,
        user_prompt=user_prompt,
        max_tokens=config.QUERY_GEN_MAX_TOKENS,
        temperature=config.QUERY_GEN_TEMPERATURE,
    )

    # A response that would not parse used to fall through as an empty query set:
    # the artifact was written, cached, and every later run skipped Stage 3 and
    # stayed empty. Fail loudly instead, and keep the raw text for diagnosis.
    if result.get("_parse_error"):
        raise RuntimeError(
            f"Stage 3 response was not parseable JSON for {challenge_id}. "
            f"First 500 chars of the raw response: "
            f"{(result.get('raw_response') or '')[:500]!r}"
        )

    queries = _normalise_queries(result.get("queries") or [])
    if not queries:
        raise RuntimeError(
            f"Stage 3 produced zero queries for {challenge_id}. Refusing to write "
            f"an empty artifact — it would cache and silently skip retrieval."
        )

    out = {
        "abstracted_problem": result.get("abstracted_problem", ""),
        "core_mechanisms": result.get("core_mechanisms") or [],
        "why_hard": result.get("why_hard", ""),
        "queries": queries,
        "reaches_considered_and_rejected": result.get("reaches_considered_and_rejected")
        or [],
        "coverage": query_coverage(queries),
    }

    if store:
        cov = out["coverage"]
        store.chain.log(
            STAGE, f"abstracted problem: {out['abstracted_problem'][:110]}..."
        )
        store.chain.log(
            STAGE,
            f"{cov['near_count']} near-domain, "
            f"{cov['far_count']} far-domain queries across "
            f"{cov['far_domain_count']} distinct far domains",
        )
        for msg, detail in _coverage_warnings(cov):
            store.chain.warn(STAGE, msg, **detail)
        if not out["abstracted_problem"]:
            store.chain.warn(
                STAGE,
                "no abstracted problem statement returned; "
                "far-domain queries have nothing to derive from",
            )

    return out


def _normalise_queries(raw: list) -> list[dict]:
    out = []
    for i, q in enumerate(raw, 1):
        if not isinstance(q, dict) or not q.get("text"):
            continue
        family = str(q.get("family", "")).strip().lower()
        family = family if family in (NEAR, FAR) else NEAR
        domain = (q.get("domain") or "").strip() or "(unspecified)"
        out.append(
            {
                "query_id": q.get("query_id") or f"Q{i}",
                "text": q["text"].strip(),
                "family": family,
                "domain": domain,
                "rationale": q.get("rationale", ""),
                "expected_mechanism": q.get("expected_mechanism", ""),
            }
        )
    return out


def query_coverage(queries: list[dict]) -> dict:
    near = [q for q in queries if q["family"] == NEAR]
    far = [q for q in queries if q["family"] == FAR]
    far_domains = sorted({q["domain"] for q in far if q["domain"] != "(unspecified)"})
    return {
        "total": len(queries),
        "near_count": len(near),
        "far_count": len(far),
        "far_domains": far_domains,
        "far_domain_count": len(far_domains),
        "meets_near_minimum": len(near) >= config.MIN_NEAR_QUERIES,
        "meets_far_minimum": len(far) >= config.MIN_FAR_QUERIES,
        "meets_domain_minimum": len(far_domains) >= config.MIN_FAR_DOMAINS,
    }


def _coverage_warnings(cov: dict) -> list[tuple[str, dict]]:
    warns = []
    if not cov["meets_far_minimum"]:
        warns.append(
            (
                f"only {cov['far_count']} far-domain queries "
                f"(minimum {config.MIN_FAR_QUERIES}); the cross-domain edge is "
                f"under-exercised at the source",
                {"far_count": cov["far_count"]},
            )
        )
    if not cov["meets_domain_minimum"]:
        warns.append(
            (
                f"far queries reach only {cov['far_domain_count']} distinct domains "
                f"(minimum {config.MIN_FAR_DOMAINS}); reaches may be too clustered",
                {"far_domains": cov["far_domains"]},
            )
        )
    if not cov["meets_near_minimum"]:
        warns.append(
            (
                f"only {cov['near_count']} near-domain queries "
                f"(minimum {config.MIN_NEAR_QUERIES}); the baseline is thin",
                {"near_count": cov["near_count"]},
            )
        )
    return warns
