"""Lists the possible readings of an ambiguous patent claim before Stage 7b does
arithmetic on it, so each reading is computed separately.

Stage 7b ran four times on the same engineering candidate and printed 1.9, 1.446, 1.015
and 1.008. That looked like an unstable analysis, but each run had modelled the
same patent sentence differently:

  "two speeds, a very high one to the melted material, and to slow the cores of
   the granules that are still solid"

One run took the melt to be accelerated, another took the solid bed to be
retarded. In Tadmor's formulation those are nearly opposite claims about the
mechanism, so the arithmetic downstream of the choice was never going to agree.
No run mentioned that it had chosen.

The failure was in the schema, not the model. Stage 7b asks for a number, so a
model facing an ambiguous claim picks a reading silently and reports a single
figure with no trace that a fork existed. This module gives the fork somewhere
to go.

Three rules the implementation enforces rather than requests:

  A reading must quote the claim. The quote is checked against the claim text,
because a reading argued from a paraphrase is a reading argued from the model's
memory of the patent rather than the patent.

  Unresolved is a real answer. A claim that genuinely admits two readings is a
fact about the patent, and the honest output is both readings and the
measurement that separates them. Forcing a resolution here would reproduce the
silent choice this module exists to surface, just one stage earlier.

  Nothing is decided by preference. The text settles it or it does not, and
"which reading makes the better proposal" is never a reason.
"""

from __future__ import annotations

import re

import config
import llm_client

STAGE = "interpretation"
STEP = "interpretation"

UNRESOLVED = "UNRESOLVED"

SYSTEM = """\
You are reading one patent claim to find out whether it says one thing or more \
than one thing.

WHY THIS IS ASKED SEPARATELY

An estimate is about to be computed from this patent's mechanism. If the claim \
admits two readings that imply different physics, the estimate depends on which \
reading is taken, and picking one silently produces a confident number that is \
only right half the time. Naming the fork is the job. Resolving it is the job \
only when the text resolves it.

WHAT COUNTS AS A FORK

Two readings of the same claim language that would change the quantity being \
computed. Typically: what moves relative to what, which of two things a \
comparative refers to, whether a stated effect is a cause or a consequence, \
whether a limitation applies to one element or the assembly.

WHAT DOES NOT COUNT

Vagueness that does not change the physics. A claim that omits a dimension is \
incomplete, not ambiguous: an unstated channel depth is a missing parameter, and \
the analysis handles those as assumptions. Do not report a fork because the \
patent is short, old, broadly drafted, or poorly translated. Most claims are \
not ambiguous in the sense that matters here, and reporting a fork that is not \
there sends the estimate down two branches for nothing.

EVIDENCE

Every reading quotes the claim language it rests on, verbatim. The quote is \
checked against the claim text you were given; a paraphrase fails the check and \
the reading is discarded. Quote the words that create the ambiguity, not the \
whole claim.

Then argue from the rest of the patent. The other claims, the description, the \
figures and the stated purpose are evidence about what the drafter meant. Say \
what supports each reading and what tells against it.

RESOLVING, OR NOT

Resolve only when the patent's own text decides it. Say which reading and why, \
pointing at the language that settles it.

If the text does not decide it, say UNRESOLVED. That is a legitimate and common \
answer, and it is far more useful than a guess: the analysis will compute both \
branches and report the range. Never resolve on the grounds that one reading \
gives a better result, a larger effect, or a stronger proposal. Those are \
reasons to distrust a resolution, not to make one.

Whether or not you resolve it, give the measurement that would tell the readings \
apart in practice.

Respond ONLY with valid JSON. No prose, no markdown fences."""

USER = """\
PATENT: [{patent_id}] {patent_title}

THE QUANTITY ABOUT TO BE COMPUTED FROM THIS MECHANISM:
{quantity}

WHAT THE DEEP EVALUATION TOOK THE MECHANISM TO BE:
{mechanism}

ABSTRACT:
{abstract}

CLAIMS:
{claims}

DESCRIPTION (may be absent):
{description}

---
Respond with this JSON object and nothing else:
{{
  "ambiguous": <true|false>,
  "fork": "<one sentence naming the interpretive question, or null if not ambiguous>",
  "readings": [
    {{"id": "R1",
      "reading": "<what the claim is taken to mean, in mechanical terms>",
      "claim_quote": "<verbatim fragment of the claims that creates the ambiguity>",
      "supported_by": "<what elsewhere in the patent favours this reading>",
      "contradicted_by": "<what tells against it, or null>",
      "effect_on_quantity": "<how the quantity above changes under this reading>"}}
  ],
  "resolution": "<the id of the reading the patent's text supports, or UNRESOLVED>",
  "resolution_basis": "<the language that settles it, or why nothing does>",
  "distinguishing_test": "<the measurement that would tell the readings apart>"
}}"""


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def quote_is_verbatim(quote: str, claims: str) -> bool:
    """
    Whether a reading's quote is actually in the claims.

    Same discipline Tier B, Tier C and the literature screen already apply: the
    model is trusted for judgement and checked on evidence. A reading argued
    from a paraphrase is argued from a memory of the patent.
    """
    q = _normalise(quote)
    if len(q) < config.INTERPRETATION_QUOTE_MIN_CHARS:
        return False
    return q in _normalise(claims)


def run(
    candidate: dict, quantity: str, mechanism: str, challenge_id: str, store
) -> dict:
    """
    Find out whether the claim says one thing or more than one thing.

    Never blocks and never fails the run. A patent with no retrieved claims, an
    unparseable response, or no ambiguity all produce the same downstream
    behaviour the pipeline had before this existed: one reading, one branch.
    """
    claims = (candidate.get("claims_text") or "").strip()
    if not claims:
        store.chain.log(
            STAGE,
            "no claims retrieved; the mechanism is read as "
            "the deep evaluation stated it",
        )
        return _single(reason="claims were not retrieved for this patent")

    result = llm_client.call(
        step=STEP,
        challenge_id=challenge_id,
        candidate_id=candidate.get("patent_id"),
        stage="interpretation",
        model=config.MODEL_DEEP,
        system_prompt=SYSTEM,
        user_prompt=USER.format(
            patent_id=candidate.get("patent_id", ""),
            patent_title=candidate.get("title", ""),
            quantity=quantity or "(not named)",
            mechanism=mechanism or "(not stated)",
            abstract=(candidate.get("abstract") or "")[:2000],
            claims=claims[: config.INTERPRETATION_CLAIMS_CHARS],
            description=(candidate.get("description_text") or "(not retrieved)")[
                : config.INTERPRETATION_DESCRIPTION_CHARS
            ],
        ),
        max_tokens=config.INTERPRETATION_MAX_TOKENS,
        temperature=0.0,
    )

    if result.get("_parse_error"):
        store.chain.warn(
            STAGE,
            "interpretation response was unparseable; the "
            "mechanism is read as the deep evaluation "
            "stated it",
        )
        return _single(reason="interpretation response unparseable")

    if not result.get("ambiguous"):
        store.chain.log(STAGE, "claim reads one way; no interpretive fork")
        return _single(reason="the claim admits one reading")

    readings, discarded = [], []
    for r in result.get("readings") or []:
        quote = (r.get("claim_quote") or "").strip()
        if not quote_is_verbatim(quote, claims):
            discarded.append({"id": r.get("id"), "quote": quote[:120]})
            continue
        readings.append(
            {
                "id": r.get("id"),
                "reading": r.get("reading", ""),
                "claim_quote": quote,
                "supported_by": r.get("supported_by", ""),
                "contradicted_by": r.get("contradicted_by"),
                "effect_on_quantity": r.get("effect_on_quantity", ""),
            }
        )

    if discarded:
        store.chain.warn(
            STAGE,
            f"{len(discarded)} reading(s) quoted claim language that is "
            f"not in the claims, and were discarded",
            readings=[d["id"] for d in discarded],
        )

    if len(readings) < 2:
        # One surviving reading is not a fork. Reporting it as one would send
        # the analysis down a second branch it has no evidence for.
        store.chain.log(
            STAGE,
            "fewer than two readings survived the quote "
            "check; treated as a single reading",
        )
        return _single(
            reason="no second reading survived the quote check", discarded=discarded
        )

    resolution = str(result.get("resolution") or UNRESOLVED).strip().upper()
    known = {r["id"].upper() for r in readings if r.get("id")}
    if resolution not in known:
        resolution = UNRESOLVED

    if resolution == UNRESOLVED:
        store.chain.warn(
            STAGE,
            f"the claim admits {len(readings)} readings and its own text does "
            f"not settle which: {result.get('fork', '')}. The analysis computes "
            f"both branches and the proposal reports the range",
            readings=[r["id"] for r in readings],
        )
    else:
        store.chain.log(
            STAGE,
            f"the claim admits {len(readings)} readings; the "
            f"patent's text supports {resolution}",
        )

    return {
        "ambiguous": True,
        "fork": result.get("fork"),
        "readings": readings,
        "resolution": resolution,
        "resolution_basis": result.get("resolution_basis", ""),
        "distinguishing_test": result.get("distinguishing_test", ""),
        "discarded_readings": discarded,
        "branches": _branches(readings, resolution),
    }


def _single(reason: str, discarded: list | None = None) -> dict:
    return {
        "ambiguous": False,
        "fork": None,
        "readings": [],
        "resolution": None,
        "resolution_basis": reason,
        "distinguishing_test": None,
        "discarded_readings": discarded or [],
        "branches": [],
    }


def _branches(readings: list[dict], resolution: str) -> list[dict]:
    """
    The readings the analysis must actually compute.

    Every reading, not the resolved one, unless the resolution is explicitly
    trusted in config. Across seven live runs on five patents every fork
    resolved to R1, which is always the first reading listed, and UNRESOLVED
    never fired, a pattern that says the model picks first and enumerates
    afterwards. Letting that narrow the analysis to one branch would restore
    exactly the silent choice this module exists to surface.

    Capped, because a claim reported as admitting five readings is a model
    listing possibilities rather than finding an ambiguity, and each branch
    costs a separate Opus analysis.
    """
    if config.INTERPRETATION_TRUST_RESOLUTION and resolution != UNRESOLVED:
        return [r for r in readings if r["id"].upper() == resolution]
    return readings[: config.INTERPRETATION_MAX_BRANCHES]


def branch_block(interp: dict, branch: dict | None) -> str:
    """The reading an analysis run is to compute under, for its prompt."""
    if not interp.get("ambiguous") or branch is None:
        return (
            "The claim admits one reading. Model the mechanism as the deep "
            "evaluation describes it."
        )
    return (
        f"THIS CLAIM ADMITS MORE THAN ONE READING, AND YOU ARE COMPUTING ONE OF "
        f"THEM.\n\n"
        f"The interpretive question: {interp.get('fork', '')}\n\n"
        f"Compute under this reading and no other:\n"
        f"  [{branch['id']}] {branch['reading']}\n"
        f'  resting on the claim language: "{branch["claim_quote"]}"\n'
        f"  which changes the quantity thus: {branch['effect_on_quantity']}\n\n"
        f"Do not hedge between the readings, average them, or mention the other "
        f"one. Another run computes that branch, and the proposal reports the "
        f"range across them. Your job is this branch, done properly."
    )
