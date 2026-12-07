"""Stage 7b has Opus write an analysis script for the chosen candidate, runs it, and
records where every parameter comes from.

The stage that changes what a proposal offers. Everything before this reads
patents and argues about them; this one computes a number.

An early engineering proposal is the argument for it. Its evaluation section reported six of
eleven requirements as Unknown, each with a validation path beginning "CFD
simulation would settle this". That document asks the sponsor to fund the work
that would have made it a proposal. A submission that instead says "we estimate
this geometry cuts peak pressure 22-31% at your throughput, here is the model,
here are the assumptions, here is the script" is a different kind of object.

Three rules the implementation enforces rather than requests:

  The script runs. A model's arithmetic about its own model is not a result; the
number in the proposal is the number the script printed.

  Every parameter records where it came from. A value the model could not source
is flagged, never invented, an unsourced constant is how a fabricated
performance figure reaches a document a company reads.

  No defensible number means no proposal. Stage 8 is blocked rather than allowed
to fall back on prose, because prose is exactly what this stage exists to
replace.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import config
import interpretation
import literature
import llm_client

STAGE = "stage7b_analysis"
STEP = "stage7b_analysis"

ANALYSIS_SYSTEM = """\
You are computing one quantity that a sponsor could check.

Not describing what could be computed. Not listing what would need measuring. \
Producing a script that prints a number, from parameters you can actually \
source, using a model you can name.

WHAT TO COMPUTE

Tier B already identified the quantity and the model for this candidate. Use \
them unless they are wrong, in which case say so and pick better ones. The \
quantity must be something the transfer would CHANGE — a rate, a pressure, a \
thickness, an energy per unit — not a static property of either field.

WHERE PARAMETERS COME FROM

Every parameter is one of:
  PATENT     — disclosed in the patent text you are given. Quote it.
  PUBLISHED  — a standard material property or an established correlation, with \
a citation a reader can follow to the number itself.
  ASSUMED    — you chose it. State the value, the range you believe it lies in, \
and what it is based on.

WHAT MAKES A PARAMETER PUBLISHED RATHER THAN ASSUMED

A locator, not a gesture. "Standard HDPE thermal conductivity from polymer \
handbooks" is not a source: it tells a reader the number exists somewhere and \
gives them nowhere to go. PUBLISHED requires one of:

  a DOI from the retrieved literature below, or
  a named work with a specific place in it: an edition and a table, a section, \
a page, a figure or an equation number, or
  a standard's designation, such as an ASTM, ISO or DIN number.

For a standard material constant a handbook is the better source, not the \
weaker one. "Tadmor and Gogos, Principles of Polymer Processing, 2nd ed., Table \
5.1" is stronger evidence for HDPE thermal conductivity than any journal \
article, and a polymer engineer will accept it immediately. Give the edition and \
the table.

A parameter whose source has neither a verified citation nor a locator is \
demoted to ASSUMED automatically. That is not a penalty: an honest ASSUMED with \
a stated range is a perfectly good parameter, and it is far better than a \
PUBLISHED a reader cannot check. Do not describe a value as published in order \
to make it sound firmer than it is.

An ASSUMED parameter is legitimate. An unsourced one is not: never write a \
number into the script without recording which of the three it is. If a \
parameter cannot be sourced at all, say so and either bound it or drop the \
calculation. A fabricated constant becomes a fabricated performance claim in a \
document a company's engineers will read.

CITING THE LITERATURE

You are given articles retrieved from this challenge's own scholarly corpus, \
each with a DOI. When one of them supports a parameter, mark it PUBLISHED and \
write the DOI into its source field as doi:10.xxxx/yyyy.

Cite ONLY those DOIs. Every DOI in your response is checked against the list you \
were given, and one that is not on it is deleted and its parameter demoted, \
because a citation that resolves to nothing is worse for this submission than \
an honest ASSUMED. If you know a reference that is not on the list, name it in \
prose without a DOI.

Read what each article was found to be. An article marked as stating the value \
in its abstract can be cited for that value. An article marked as where the \
quantity is established cannot: its number is not in front of you, so cite it \
for the method or the correlation and keep the value you actually used ASSUMED \
unless you can source it another way.

THE SCRIPT

Plain Python, run against these exact library versions:

{versions}

Write for the versions listed, not the ones you remember. A branch of this \
analysis was lost to np.trapz, which numpy 2 removed and renamed np.trapezoid: \
the physics was right and the run produced nothing. Where an API changed across \
a major version, use the current spelling.

Nothing outside those libraries. No network, no file reads. It must:
  print a single headline result, with units and a range
  run a sensitivity sweep over the three assumptions that most affect it
  save exactly one matplotlib figure to the path given in the prompt
  print a JSON object on the last line: {{"headline": <float>, "units": "<str>", \
"low": <float>, "high": <float>, "basis": "<one line>"}}

Keep it short and readable. A sponsor's engineer should be able to check the \
physics by reading it, which they cannot do if it is clever.

PREDICT YOUR OWN RESULT FIRST

Before the script runs you must state the range you expect it to print, as \
expected_low and expected_high, in the same units as the headline. This is not \
a formality and it is not a summary of the script: it is your physical \
judgement about the size of the effect, recorded before the arithmetic is \
checked.

The script's output is compared against that range. Falling outside it means \
the script and your understanding of the mechanism disagree, which means one of \
them is wrong, and a number produced that way does not belong in a document a \
company reads. A wide miss stops the proposal.

So give the range you would genuinely be unsurprised by. Widen it where the \
physics is uncertain: an honest wide band costs nothing, and a narrow one you \
cannot hit costs the candidate its submission. Do not widen it to cover every \
possibility either, because a band from zero to infinity tests nothing and you \
would be the only one fooled.

HONESTY

If the honest answer is that no quantity can be computed from what you have, \
say that. Returning computed: false costs this candidate its proposal, which is \
the correct outcome — a proposal with no number is the document this stage \
exists to prevent.

Respond ONLY with valid JSON. No prose, no markdown fences."""

ANALYSIS_USER = """\
CHALLENGE: {title}

THE BINDING CONSTRAINT:
{binding}

CANDIDATE PATENT: [{patent_id}] {patent_title}
Assignee: {assignee}

WHAT TIER B SAID COULD BE COMPUTED:
  quantity: {quantity}
  model:    {model}
  inputs:   {inputs}

MECHANISM (from the deep evaluation):
{mechanism}

PATENT ABSTRACT:
{abstract}

PATENT CLAIMS:
{claims}

SPONSOR'S OPERATING CONDITIONS (from the challenge):
{conditions}

HOW TO READ THE CLAIM:

{branch}

LITERATURE RETRIEVED FOR THESE PARAMETERS (the only DOIs you may cite):

{literature}

---
Write the analysis. Save your figure to exactly this path: {figure_path}

Respond with this JSON object and nothing else:
{{
  "computed": <true|false>,
  "why_not": "<if computed is false, what is missing — otherwise null>",
  "quantity": "<what is being computed, with units>",
  "model_used": "<the named model or relation>",
  "model_justification": "<why this model applies to this transfer>",
  "assumptions": [
    {{"parameter": "<name>",
      "value": <number>,
      "units": "<str>",
      "source_kind": "<PATENT|PUBLISHED|ASSUMED>",
      "source": "<quote, citation, or basis for the assumption>",
      "range_low": <number|null>,
      "range_high": <number|null>}}
  ],
  "script": "<the complete Python script, as a single string>",
  "expected_headline": "<what you expect it to print, in words>",
  "expected_low": <number: the low end of the range you would be unsurprised by>,
  "expected_high": <number: the high end, same units as the headline>,
  "what_would_falsify_this": "<the measurement that would show the estimate wrong>"
}}"""


def _versions() -> str:
    """
    The library versions the generated script will actually run against.

    Read from the interpreter rather than written down, because a hardcoded list
    drifts silently and the failure it causes looks like bad physics: the R2
    branch of one analysis died on np.trapz with a correct model behind it.
    """
    import importlib

    out = []
    for name in ("numpy", "scipy", "pandas", "matplotlib"):
        try:
            out.append(f"  {name} {importlib.import_module(name).__version__}")
        except (ImportError, AttributeError):
            out.append(f"  {name} (not installed)")
    return "\n".join(out)


def _fmt_conditions(structured: dict) -> str:
    out = []
    for c in structured.get("constraints") or []:
        lo, hi, units = c.get("min"), c.get("max"), c.get("units") or ""
        if lo is not None or hi is not None:
            out.append(f"- {c.get('variable')}: {lo} to {hi} {units}".rstrip())
        elif c.get("text"):
            out.append(f"- {c.get('variable')}: {c['text']}")
    return "\n".join(out) or "(none stated numerically)"


def _binding_text(structured: dict) -> str:
    bid = structured.get("binding_constraint")
    for key in ("must_haves", "constraints"):
        for item in structured.get(key) or []:
            if item.get("id") == bid:
                return f"[{bid}] {item.get('text') or item.get('variable', '')}"
    return "(not identified)"


WITHIN = "WITHIN"
OUTSIDE = "OUTSIDE"
UNCHECKABLE = "UNCHECKABLE"


def _as_float(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


def check_prediction(result: dict, run_result: dict) -> dict:
    """
    Compare what the script printed against the range the model predicted.

    The stage has always asked for an expected headline "so a mismatch is
    visible", and nothing ever read it. Two runs on one challenge missed their own
    prediction: one expected 1.35-1.55 and printed 1.9, the other expected
    1.08-1.15 and printed 1.015, and both shipped. A model that cannot bracket
    the output of a script it just wrote is telling you that the script and its
    understanding of the mechanism disagree.

    The miss is measured in widths of the model's own predicted band, not as a
    percentage of the value. A ratio near 1.0 makes every relative tolerance
    look generous: 1.9 against an expected 1.45 is only 31% off and is in fact
    a different claim about the mechanism. Measuring against the band the model
    chose also removes the arbitrary constant, because the model sets its own
    tolerance and is told it is doing so.
    """
    if not run_result.get("ok"):
        return {"verdict": UNCHECKABLE, "why": "the script produced no result"}

    headline = _as_float((run_result.get("result") or {}).get("headline"))
    low = _as_float(result.get("expected_low"))
    high = _as_float(result.get("expected_high"))

    if headline is None:
        return {"verdict": UNCHECKABLE, "why": "the result carried no headline"}
    if low is None or high is None:
        # Old artifacts and older prompts carry only the prose expectation.
        # Unpredicted is not the same as wrong, so this never blocks.
        return {
            "verdict": UNCHECKABLE,
            "why": "the analysis stated no numeric expected range",
            "headline": headline,
            "expected_headline": result.get("expected_headline"),
        }
    if low > high:
        low, high = high, low

    # A point prediction has no band, and dividing by its zero width would make
    # any deviation an infinite miss. The floor gives it a band proportional to
    # its own magnitude instead.
    midpoint = (low + high) / 2.0
    width = max(high - low, abs(midpoint) * config.ANALYSIS_PREDICTION_MIN_BAND)
    if width <= 0:
        return {
            "verdict": UNCHECKABLE,
            "why": "the predicted range has no measurable width",
            "headline": headline,
        }

    distance = max(low - headline, headline - high, 0.0)
    miss = distance / width
    within = distance == 0.0

    return {
        "verdict": WITHIN if within else OUTSIDE,
        "headline": headline,
        "expected_low": low,
        "expected_high": high,
        "expected_headline": result.get("expected_headline"),
        "miss_band_widths": round(miss, 2),
        "blocks": (
            not within
            and miss > config.ANALYSIS_PREDICTION_MAX_MISS
            and config.ANALYSIS_PREDICTION_BLOCKS_PROPOSAL
        ),
    }


def _needs_from(tier_b: dict, cand: dict) -> list[dict]:
    """
    What to look for in the literature, taken from what Tier B said the
    calculation would need.

    The inputs are the parameters, and the model itself is a need of its own:
    whether Tadmor's melting model applies to a shear-thinning polyolefin is a
    question the literature answers and the analysis otherwise asserts.
    """
    needs = []
    for i, text in enumerate(tier_b.get("computable_inputs") or [], 1):
        if str(text).strip():
            needs.append({"id": f"P{i}", "kind": "PARAMETER", "text": str(text)})
    model = (tier_b.get("computable_model") or "").strip()
    if model:
        needs.append(
            {
                "id": "M1",
                "kind": "MODEL",
                "text": f"{model}, applied to {cand.get('title') or 'this mechanism'}",
            }
        )
    return needs


def _run_branch(
    branch,
    ev,
    cand,
    tier_b,
    structured,
    parsed,
    support,
    out_dir,
    challenge_id,
    store,
    interp,
    pinned=None,
) -> dict:
    """
    One analysis, under one reading of the claim.

    Everything the stage used to do for the single implicit reading, now done
    once per branch. The figure and script filenames carry the branch id so two
    branches do not overwrite each other's workings, which are the attachments.
    """
    suffix = f"_{branch['id'].lower()}" if branch else ""
    figure_path = out_dir / f"sensitivity{suffix}.png"
    script_path = out_dir / f"analysis{suffix}.py"

    result = llm_client.call(
        step=STEP,
        challenge_id=challenge_id,
        candidate_id=ev.get("patent_id"),
        stage="stage7b",
        model=config.MODEL_DEEP,
        system_prompt=ANALYSIS_SYSTEM.format(versions=_versions()),
        user_prompt=ANALYSIS_USER.format(
            title=parsed.get("title") or "(untitled)",
            binding=_binding_text(structured),
            patent_id=ev.get("patent_id"),
            patent_title=cand.get("title", ""),
            assignee=cand.get("assignee", "(unknown)"),
            quantity=tier_b.get("computable_quantity") or "(not named by Tier B)",
            model=tier_b.get("computable_model") or "(not named by Tier B)",
            inputs="; ".join(tier_b.get("computable_inputs") or []) or "(none listed)",
            mechanism=ev.get("mechanism_analysis", {}).get("patent_mechanism", ""),
            abstract=cand.get("abstract", "")[:1500],
            claims=(cand.get("claims_text") or "(not retrieved)")[:8000],
            conditions=_fmt_conditions(structured),
            branch=interpretation.branch_block(interp, branch) + _pin_block(pinned),
            literature=literature.sourceable_block(support),
            figure_path=str(figure_path),
        ),
        max_tokens=config.ANALYSIS_MAX_TOKENS,
        temperature=0.1,
    )

    label = branch["id"] if branch else "single reading"

    if result.get("_parse_error"):
        return {
            "branch": branch,
            "computed": False,
            "why_not": "analysis response unparseable",
        }
    if not result.get("computed"):
        return {
            "branch": branch,
            "computed": False,
            "why_not": result.get("why_not") or "no quantity could be computed",
        }
    script = result.get("script") or ""
    if not script.strip():
        return {"branch": branch, "computed": False, "why_not": "no script returned"}

    run_result = _execute(script, out_dir, store, script_path)

    # Citations before anything else reads the assumptions: a DOI that is not in
    # the corpus the model was given was not retrieved from anywhere, and it
    # would otherwise reach assumptions.csv and from there the submission.
    citations = literature.verify_citations(result.get("assumptions") or [], support)
    assumptions = citations["assumptions"]
    unsourced = [
        a
        for a in assumptions
        if str(a.get("source_kind", "")).upper()
        not in ("PATENT", "PUBLISHED", "ASSUMED")
        or not a.get("source")
    ]
    prediction = check_prediction(result, run_result)
    range_check = check_range_informative(
        (run_result.get("result") or {}) if run_result.get("ok") else {}
    )

    out = {
        "branch": branch,
        "range_check": range_check,
        "branch_id": branch["id"] if branch else None,
        "computed": run_result["ok"],
        "quantity": result.get("quantity"),
        "model_used": result.get("model_used"),
        "model_justification": result.get("model_justification"),
        "assumptions": assumptions,
        "unsourced_parameters": unsourced,
        "citations": {k: v for k, v in citations.items() if k != "assumptions"},
        "evidence": literature.evidence_ledger(support, assumptions),
        "expected_headline": result.get("expected_headline"),
        "prediction_check": prediction,
        "what_would_falsify_this": result.get("what_would_falsify_this"),
        "execution": run_result,
        "script_path": str(script_path),
        "figure": str(figure_path) if figure_path.exists() else None,
    }

    _write_assumptions_csv(out, out_dir, suffix)

    if run_result["ok"]:
        r = run_result.get("result") or {}
        store.chain.log(
            STAGE,
            f"[{label}] computed {result.get('quantity')}: "
            f"{r.get('headline')} {r.get('units', '')} "
            f"(range {r.get('low')}\u2013{r.get('high')})",
        )
    else:
        store.chain.warn(
            STAGE,
            f"[{label}] script failed to produce a result: "
            f"{run_result.get('error', '')[:200]}",
        )
    if unsourced:
        store.chain.warn(
            STAGE,
            f"[{label}] {len(unsourced)} parameter(s) carry "
            f"no recorded source; treat the number as "
            f"unverified until they are traced",
            parameters=[a.get("parameter") for a in unsourced][:5],
        )
    if citations["fabricated"]:
        store.chain.warn(
            STAGE,
            f"[{label}] {len(citations['fabricated'])} parameter(s) cited a DOI "
            f"that is not in this challenge's scholarly corpus; the citation was "
            f"removed and the parameter demoted. A reference that resolves to "
            f"nothing discards the whole submission",
            parameters=[f["parameter"] for f in citations["fabricated"]][:5],
        )
    if citations["unlocated"]:
        store.chain.warn(
            STAGE,
            f"[{label}] {len(citations['unlocated'])} parameter(s) claimed "
            f"PUBLISHED with no DOI and no locator into a named work, and were "
            f"demoted to ASSUMED. The value stands; a reader cannot follow it",
            parameters=[u["parameter"] for u in citations["unlocated"]][:5],
        )

    if prediction["verdict"] == OUTSIDE:
        detail = (
            f"script printed {prediction['headline']}, the analysis "
            f"predicted {prediction['expected_low']} to "
            f"{prediction['expected_high']} \u2014 outside its own range by "
            f"{prediction['miss_band_widths']} band width(s)"
        )
        if prediction["blocks"]:
            store.chain.warn(
                STAGE,
                f"[{label}] the computed result contradicts the "
                f"prediction made before it ran: {detail}. Either the "
                f"script is wrong or the physical reasoning is",
            )
        else:
            store.chain.warn(
                STAGE,
                f"[{label}] the computed result sits outside the "
                f"predicted range: {detail}. Not far enough out to block, "
                f"but the headline is worth a human look",
            )
    elif prediction["verdict"] == UNCHECKABLE and run_result["ok"]:
        store.chain.warn(
            STAGE,
            f"[{label}] the headline could not be checked "
            f"against a prediction: {prediction.get('why', '')}",
        )

    if range_check.get("verdict") == "WIDE":
        store.chain.warn(
            STAGE,
            f"[{label}] the result's own range spans "
            f"{range_check['span']}x ({range_check['low']} to "
            f"{range_check['high']}), past the {range_check['threshold']}x "
            f"mark. The headline {range_check['headline']} carries little "
            f"information at that width and should not be quoted as a "
            f"figure without the range beside it",
        )
    elif range_check.get("verdict") == "ZERO_FLOOR":
        store.chain.warn(
            STAGE,
            f"[{label}] {range_check['why']}: range {range_check['low']} "
            f"to {range_check['high']}",
        )
    return out


def _pin_block(pinned: dict | None) -> str:
    """
    Hold later branches to the quantity the first one computed.

    Each branch chooses its own quantity otherwise, and on the first live
    branching run one returned a dimensionless melting-rate ratio and the other
    an absolute rate in kg/hr. The range across them was arithmetically a factor
    of 208 and meant nothing, and the proposal reported it as a hundredfold
    improvement. The readings must differ; the question they answer must not.
    """
    if not pinned or not pinned.get("quantity"):
        return ""
    return (
        f"\n\nCOMPUTE THE SAME QUANTITY AS THE OTHER READING, IN THE SAME UNITS.\n"
        f"  quantity: {pinned['quantity']}\n"
        f"  units:    {pinned.get('units') or '(as stated above)'}\n"
        f"The two readings are compared directly, so a different quantity or a "
        f"different unit makes the comparison meaningless. If this reading "
        f"genuinely cannot produce that quantity, return computed: false and say "
        f"why, rather than computing something else."
    )


def _spread(branches: list[dict]) -> dict:
    """
    The range across readings, which is the honest headline when a claim is
    ambiguous.

    Reported as a range rather than a preferred value because the readings are
    not competing estimates of one quantity: each is the right answer to a
    different question about what the patent claims, and only the sponsor's own
    measurement decides which question is the real one.
    """
    # A branch that contradicted its own prediction does not get to set the
    # headline. One did, on the first live branching run, and its 131 kg/hr
    # reached the proposal as "a ratio above 100".
    done = [
        b
        for b in branches
        if b.get("computed") and not (b.get("prediction_check") or {}).get("blocks")
    ]
    excluded = [
        b["branch_id"]
        for b in branches
        if b.get("computed") and (b.get("prediction_check") or {}).get("blocks")
    ]
    if not done:
        return {"computed_branches": 0, "excluded_branches": excluded}

    heads, unit_set = [], set()
    for b in done:
        res = (b.get("execution") or {}).get("result") or {}
        heads.append((b["branch_id"], res.get("headline")))
        unit_set.add(_unit_key(res.get("units")))
    values = [h for _, h in heads if isinstance(h, (int, float))]
    if not values:
        return {"computed_branches": 0, "excluded_branches": excluded}

    by_branch = {bid: h for bid, h in heads if h is not None}
    units = ((done[0].get("execution") or {}).get("result") or {}).get("units", "")

    # Comparable only if the branches answered the same question. They are free
    # to choose their own quantity, and on the first live run one returned a
    # dimensionless ratio and the other kilograms per hour; the range across
    # them read as a factor of 208 and the proposal reported it as a hundredfold
    # improvement. A range between different quantities is not a range.
    if len(unit_set) > 1:
        return {
            "computed_branches": len(values),
            "comparable": False,
            "by_branch": by_branch,
            "excluded_branches": excluded,
            "units_by_branch": {
                b["branch_id"]: ((b.get("execution") or {}).get("result") or {}).get(
                    "units", ""
                )
                for b in done
            },
            "why_not_comparable": "the branches computed different quantities, so there is no "
            "range between them",
        }

    lo, hi = min(values), max(values)
    return {
        "computed_branches": len(values),
        "comparable": True,
        "low": lo,
        "high": hi,
        "by_branch": by_branch,
        "excluded_branches": excluded,
        "units": units,
        # How far apart the readings put the answer. 1.0 means they agree.
        "spread_ratio": round(hi / lo, 3) if lo else None,
    }


def _unit_key(units) -> str:
    """
    Units compared on their dimensional part, not the whole free-text string.

    Branches describe their own units, and a trailing parenthetical is where
    they explain what the number specifically means -- "micrometers (coating
    thickness at median aggregate size)" vs "micrometers (dense coating
    thickness at 20-mesh median)" are the same unit with different
    descriptions. Comparing the whole string previously called two branches
    39.7 and 40.9 micrometers -- 7% apart -- incomparable, hiding a strong
    agreement across the two readings of an ambiguous claim. The parenthetical
    is stripped before comparison; two branches that report genuinely
    different quantities (a ratio against a kg/hr rate, say) still have no
    shared parenthetical-free key and stay correctly marked incomparable.
    """
    s = re.sub(r"[\s_]+", " ", str(units or "").strip().lower())
    return re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()


def run(
    selection: dict, structured: dict, parsed: dict, challenge_id: str, store
) -> dict:
    """
    Compute a defensible number for the selected candidate, or block the proposal.

    When the claim admits more than one reading, one number is not the honest
    output. Four runs of this stage on one candidate printed 1.9, 1.446, 1.015 and
    1.008 because each silently read the claim differently; the arithmetic was
    never the unstable part. Each surviving reading is now computed separately
    and the spread between them is reported.
    """
    selected = selection.get("selected") or []
    if not selected:
        store.chain.log(STAGE, "nothing selected; no analysis to run")
        return {
            "computed": False,
            "why_not": "no candidate was selected",
            "blocks_proposal": False,
        }

    ev = selected[0]
    cand = ev["_candidate"]
    tier_b = ev.get("_tier_b") or {}
    out_dir = Path(config.ANALYSIS_DIR) / challenge_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Interpretation first: which question the arithmetic is answering has to be
    # settled, or at least named, before the arithmetic answers one of them by
    # accident.
    interp = {"ambiguous": False, "branches": []}
    if config.INTERPRETATION_ENABLED:
        interp = interpretation.run(
            cand,
            tier_b.get("computable_quantity") or "",
            ev.get("mechanism_analysis", {}).get("patent_mechanism", ""),
            challenge_id,
            store,
        )

    # Literature next, so the model chooses its parameters knowing what can be
    # sourced. Retrieved evidence never blocks: a challenge with no scholarly
    # corpus produces the analysis this stage produced before the corpus was
    # read at all.
    support = literature.find_support(
        needs=_needs_from(tier_b, cand),
        context=f"{parsed.get('title') or challenge_id}: {_binding_text(structured)}",
        challenge_id=challenge_id,
        store=store,
    )

    branches = interp.get("branches") or [None]
    results, pinned = [], None
    for b in branches:
        r = _run_branch(
            b,
            ev,
            cand,
            tier_b,
            structured,
            parsed,
            support,
            out_dir,
            challenge_id,
            store,
            interp,
            pinned,
        )
        results.append(r)
        if pinned is None and r.get("computed"):
            res = (r.get("execution") or {}).get("result") or {}
            pinned = {"quantity": r.get("quantity"), "units": res.get("units")}

    computed = [r for r in results if r.get("computed")]
    spread = _spread(results)
    primary = computed[0] if computed else results[0]

    # Blocked when nothing computed, or when every branch that did contradicted
    # its own prediction. One branch surviving is enough to have something to
    # say, and the review package records which did not.
    all_blocked = bool(computed) and all(
        (r.get("prediction_check") or {}).get("blocks") for r in computed
    )

    artifact = {
        "computed": bool(computed),
        "patent_id": ev.get("patent_id"),
        "interpretation": {k: v for k, v in interp.items() if k != "branches"},
        "branches": [{k: v for k, v in r.items() if k != "branch"} for r in results],
        "spread": spread,
        "literature": support,
        "artifacts_dir": str(out_dir),
        "blocks_proposal": not computed or all_blocked,
        # Primary-branch fields, kept flat so Stage 8 and Stage 9 read the same
        # shape they always have. The range is what the proposal leads with when
        # the claim is ambiguous; these are what it says about one reading.
        "quantity": primary.get("quantity"),
        "model_used": primary.get("model_used"),
        "model_justification": primary.get("model_justification"),
        "assumptions": primary.get("assumptions") or [],
        "unsourced_parameters": primary.get("unsourced_parameters") or [],
        "citations": primary.get("citations") or {},
        "evidence": primary.get("evidence") or {},
        "expected_headline": primary.get("expected_headline"),
        "prediction_check": primary.get("prediction_check") or {},
        "what_would_falsify_this": primary.get("what_would_falsify_this"),
        "execution": primary.get("execution") or {"ok": False},
        "figure": primary.get("figure"),
        "why_not": None
        if computed
        else (results[0].get("why_not") or "no branch produced a result"),
    }

    (out_dir / "summary.json").write_text(json.dumps(artifact, indent=2))

    if spread.get("comparable") is False:
        store.chain.warn(
            STAGE,
            f"the readings computed different quantities "
            f"({spread.get('units_by_branch')}), so no range between them is "
            f"reported. The proposal states each separately",
            branches=list((spread.get("by_branch") or {}).keys()),
        )
    if spread.get("excluded_branches"):
        store.chain.warn(
            STAGE,
            f"branch(es) {spread['excluded_branches']} contradicted their own "
            f"prediction and were kept out of the headline range",
        )
    if (
        interp.get("ambiguous")
        and spread.get("comparable")
        and spread.get("computed_branches", 0) > 1
    ):
        store.chain.warn(
            STAGE,
            f"the claim admits {len(interp.get('readings') or [])} readings and "
            f"the estimate depends on which: {spread['low']} to {spread['high']} "
            f"{spread.get('units', '')} (a factor of {spread.get('spread_ratio')}). "
            f"The proposal reports the range and the test that separates them, "
            f"because picking one silently is how the same stage printed four "
            f"different answers for this patent",
            readings=list((spread.get("by_branch") or {}).keys()),
        )
    if not computed:
        store.chain.warn(
            STAGE,
            f"no defensible number: {artifact['why_not']}. "
            f"The proposal is blocked \u2014 a submission whose "
            f"evaluation section is a list of unknowns asks "
            f"the sponsor to fund the work that would have "
            f"made it a proposal",
        )
    elif all_blocked:
        store.chain.warn(
            STAGE,
            "every computed branch contradicted its own "
            "prediction; the proposal is blocked rather than "
            "shipping a number produced that way",
        )
    return artifact


def _execute(
    script: str, out_dir: Path, store, script_path: Path | None = None
) -> dict:
    """
    Run the generated script and read its last-line JSON.

    Executed in a subprocess with a timeout because a generated script can loop
    forever, and in the analysis directory so a stray relative write lands with
    the other artifacts rather than in the repo.
    """
    script_path = script_path or (out_dir / "analysis.py")
    script_path.write_text(script)
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=config.ANALYSIS_TIMEOUT_SEC,
            cwd=str(out_dir),
            # MPLBACKEND: the script saves a figure, and without a headless
            # backend matplotlib tries to open a window and hangs.
            env={"PATH": "/usr/bin:/bin", "MPLBACKEND": "Agg", "HOME": str(out_dir)},
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"timed out after {config.ANALYSIS_TIMEOUT_SEC}s",
            "stdout": "",
            "stderr": "",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "stdout": "",
            "stderr": "",
        }

    stdout, stderr = proc.stdout or "", proc.stderr or ""
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": f"exit {proc.returncode}",
            "stdout": stdout[-2000:],
            "stderr": stderr[-2000:],
        }

    parsed = _last_json_line(stdout)
    if parsed is None:
        return {
            "ok": False,
            "error": "script ran but printed no JSON result line",
            "stdout": stdout[-2000:],
            "stderr": stderr[-2000:],
        }
    if parsed.get("headline") is None:
        return {
            "ok": False,
            "error": "result line carried no headline value",
            "stdout": stdout[-2000:],
            "stderr": stderr[-2000:],
            "result": parsed,
        }

    notes = _check_result_bounds(parsed)
    for note in notes:
        store.chain.warn(STAGE, f"the script's own result line is inconsistent: {note}")
    return {
        "ok": True,
        "result": parsed,
        "stdout": stdout[-4000:],
        "stderr": stderr[-1000:],
        "error": "",
        "result_notes": notes,
    }


def check_range_informative(result: dict) -> dict:
    """
    Whether the result's own range leaves the headline meaning anything.

    A separate question from the prediction check, which asks whether the script
    agreed with its author. This asks whether the script agreed with itself. The
    analysis for one challenge printed 1158.3 against a range of 0.41 to
    1,633,742 and passed every check there was.
    """
    lo, hi, head = result.get("low"), result.get("high"), result.get("headline")
    if not all(isinstance(v, (int, float)) for v in (lo, hi, head)):
        return {"verdict": UNCHECKABLE, "why": "the result carried no numeric range"}
    if lo <= 0:
        # A range reaching zero cannot be spanned multiplicatively, and a zero
        # headline is its own finding: the model computed no effect.
        return {
            "verdict": "ZERO_FLOOR",
            "low": lo,
            "high": hi,
            "headline": head,
            "why": (
                "the range reaches zero, so the calculation does not "
                "exclude the mechanism having no effect at all"
            ),
        }
    span = hi / lo
    return {
        "verdict": "WIDE" if span > config.ANALYSIS_MAX_RANGE_SPAN else "OK",
        "span": round(span, 1),
        "low": lo,
        "high": hi,
        "headline": head,
        "threshold": config.ANALYSIS_MAX_RANGE_SPAN,
    }


def _check_result_bounds(result: dict) -> list[str]:
    """
    Sanity-check the low/high/headline the script printed about itself.

    One reading's branch printed low 1.83 and high 0.55, which the proposal would
    have reproduced verbatim as "range 1.83 to 0.55". Nothing read those three
    numbers against each other, and a range printed backwards in a document a
    company reads costs more credibility than the estimate buys.

    Inverted bounds are repaired because the intent is unambiguous. A headline
    outside its own bounds is only reported: which of the three numbers is wrong
    is not knowable from here.
    """
    notes = []
    lo, hi = result.get("low"), result.get("high")
    head = result.get("headline")
    numeric = all(isinstance(v, (int, float)) for v in (lo, hi))

    if numeric and lo > hi:
        result["low"], result["high"] = hi, lo
        lo, hi = hi, lo
        notes.append(
            f"low and high were printed the wrong way round "
            f"({result['high']} to {result['low']}); swapped"
        )
    if numeric and isinstance(head, (int, float)) and not (lo <= head <= hi):
        notes.append(
            f"the headline {head} sits outside the range {lo} to {hi} "
            f"the same script printed"
        )
    return notes


def _last_json_line(stdout: str) -> dict | None:
    for line in reversed((stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def _write_assumptions_csv(artifact: dict, out_dir: Path, suffix: str = "") -> None:
    """
    Assumptions as CSV, because this is the table a reviewer argues with.

    Written by hand rather than through pandas: it is a handful of columns, and
    the dependency buys nothing here.

    cited_doi carries only DOIs that were verified against the challenge's
    scholarly corpus. An unverified one never reaches this file: it is stripped
    upstream, because this table is an attachment and a citation in it that
    resolves to nothing is read as the submission's own carelessness.
    """
    rows = [
        "parameter,value,units,source_kind,source,cited_doi,cited_url,"
        "range_low,range_high"
    ]
    for a in artifact.get("assumptions") or []:

        def esc(v):
            s = "" if v is None else str(v)
            return '"' + s.replace('"', '""') + '"' if ("," in s or '"' in s) else s

        row = dict(a)
        row["cited_doi"] = " ".join(a.get("cited_dois") or [])
        row["cited_url"] = " ".join(a.get("cited_urls") or [])
        rows.append(
            ",".join(
                esc(row.get(k))
                for k in (
                    "parameter",
                    "value",
                    "units",
                    "source_kind",
                    "source",
                    "cited_doi",
                    "cited_url",
                    "range_low",
                    "range_high",
                )
            )
        )
    (out_dir / f"assumptions{suffix}.csv").write_text("\n".join(rows) + "\n")
