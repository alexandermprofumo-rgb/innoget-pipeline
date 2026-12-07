"""Mock model responses for dry runs, with one builder registered per pipeline step.

The health pipeline hardcoded its mocks inside llm_client as an if/elif chain on
step name, which meant a new step silently fell through to a stub. Here each
stage registers a builder, and llm_client raises on an unregistered step rather
than returning something meaningless.

These mocks read the prompt they were given and respond to its actual content:
Tier A returns verdicts for the patent ids present in the prompt, Tier B ranks
what Tier A passed it. That is what makes them useful for testing wiring. They
are not a model of what Claude would say, and no test should assert on the
quality of their content.
"""

from __future__ import annotations

import re

import config
import llm_client


def _ids_in_prompt(user_prompt: str) -> list[str]:
    # Requires a digit in the third position so requirement tags like [INFERRED]
    # are not mistaken for patent numbers.
    ids = re.findall(r"\[([A-Z]{2}\d[0-9A-Z\-]{3,})\]", user_prompt)
    return list(dict.fromkeys(ids))


def mock_stage1(*, user_prompt: str, **_) -> dict:
    commercial = "commercially available" in user_prompt.lower()
    return {
        "decision": "proceed-with-flag" if commercial else "proceed",
        "reason": (
            "MOCK: main ask is a market-ready product, but the challenge "
            "also invites identification of patented non-market solutions"
            if commercial
            else "MOCK: the core ask is a mechanism, which a public-domain "
            "patent can supply"
        ),
        "serviceable_threads": (
            ["identification of non-market patented solutions"] if commercial else []
        ),
        "blocking_factors": [],
        "expected_trl_gap": "MOCK: a raw patent sits below the stated TRL target",
        "confidence": "MEDIUM",
    }


def mock_stage2(*, user_prompt: str, **_) -> dict:
    return {
        "desired_outcome": "MOCK: achieve uniform coating coverage on irregular "
        "pieces at line speed without manual rework.",
        "must_haves": [
            {
                "id": "MH1",
                "text": "MOCK: uniform coverage on irregular geometry",
                "provenance": "STATED",
                "confidence": "HIGH",
                "rationale": "",
            },
            {
                "id": "MH2",
                "text": "MOCK: continuous operation at production line speed",
                "provenance": "STATED",
                "confidence": "HIGH",
                "rationale": "",
            },
            {
                "id": "MH3",
                "text": "MOCK: no per-part tooling",
                "provenance": "INFERRED",
                "confidence": "MEDIUM",
                "rationale": "MOCK: implied by the throughput requirement",
            },
        ],
        "constraints": [
            {
                "id": "C1",
                "variable": "process temperature",
                "min": 4,
                "max": 8,
                "units": "degrees C",
                "text": "MOCK: held between 4 and 8 C",
                "provenance": "STATED",
                "note": None,
            },
            {
                "id": "C2",
                "variable": "piece mass",
                "min": 20,
                "max": 250,
                "units": "g",
                "text": "MOCK: pieces from 20 to 250 g",
                "provenance": "STATED",
                "note": None,
            },
        ],
        "exclusions": [
            {
                "id": "X1",
                "text": "MOCK: manual dipping",
                "provenance": "STATED",
                "reason": "MOCK: already tried, does not scale",
            },
        ],
        "bonuses": [
            {
                "id": "B1",
                "text": "MOCK: reduced material waste",
                "provenance": "STATED",
            },
        ],
        "stated_eval_criteria": [
            {"criterion": "MOCK: coverage uniformity", "provenance": "STATED"},
        ],
        "trl_target": "TRL 6",
        "structuring_notes": "MOCK: temperature bound stated, throughput implied.",
    }


def mock_stage2b_annotate(*, user_prompt: str, **_) -> dict:
    """
    Annotate whichever ids appear in the prompt.

    MH3 is marked DELIVERABLE so the exclusion path is exercised: a mock where
    everything is TECHNICAL would never catch a regression that stops
    deliverables being filtered out of mechanism scoring.
    """
    ids = re.findall(r"\[((?:MH|C)\d+)\]", user_prompt)
    ids = list(dict.fromkeys(ids))
    reqs = []
    for rid in ids:
        deliverable = rid == "MH3"
        reqs.append(
            {
                "id": rid,
                "requirement_kind": "DELIVERABLE" if deliverable else "TECHNICAL",
                "weight": 0.0 if deliverable else 0.8,
                "why": (
                    "MOCK: about the submission, not the technology"
                    if deliverable
                    else "MOCK: a property the solution must have"
                ),
            }
        )
    binding = next(
        (r["id"] for r in reqs if r["requirement_kind"] == "TECHNICAL"), None
    )
    return {
        "requirements": reqs,
        "binding_constraint": binding,
        "binding_rationale": "MOCK: the others follow once this one is solved",
        "deliverables_excluded": [
            r["id"] for r in reqs if r["requirement_kind"] == "DELIVERABLE"
        ],
    }


def mock_stage3(*, user_prompt: str, **_) -> dict:
    near = [
        ("batter application equipment food coating", "food processing"),
        ("breading machine uniform coverage conveyor", "food processing"),
        ("waterfall coating applicator food", "food processing"),
        ("tempura coating apparatus", "food processing"),
        ("food enrobing curtain coater", "food processing"),
    ]
    far = [
        ("electrostatic powder coating irregular substrate", "automotive finishing"),
        (
            "tablet film coating pan spray rate uniformity",
            "pharmaceutical manufacturing",
        ),
        (
            "conformal coating selective deposition assembly",
            "electronics manufacturing",
        ),
        ("spray uniformity control atomiser overlap", "industrial painting"),
        ("viscous fluid metering dispensing rate control", "adhesives and sealants"),
        (
            "fluidised bed particle coating shear thinning",
            "chemical process engineering",
        ),
        ("rotary atomiser film thickness feedback", "automotive finishing"),
        ("dip coating withdrawal rate viscosity control", "optical coatings"),
    ]
    queries = []
    for i, (text, domain) in enumerate(near, 1):
        queries.append(
            {
                "query_id": f"Q{i}",
                "text": text,
                "family": "near",
                "domain": domain,
                "rationale": "MOCK: direct field search",
                "expected_mechanism": "MOCK: mechanical application",
            }
        )
    for j, (text, domain) in enumerate(far, len(near) + 1):
        queries.append(
            {
                "query_id": f"Q{j}",
                "text": text,
                "family": "far",
                "domain": domain,
                "rationale": "MOCK: same adhesion-uniformity problem",
                "expected_mechanism": "MOCK: controlled deposition",
            }
        )
    return {
        "abstracted_problem": (
            "MOCK: uniform adhesion of a viscous shear-thinning "
            "fluid to irregular solid surfaces at controlled low "
            "temperature, maintained across continuous high "
            "throughput flow."
        ),
        "core_mechanisms": ["MOCK: viscous adhesion", "MOCK: deposition uniformity"],
        "why_hard": "MOCK: irregular geometry defeats fixed-gap application.",
        "queries": queries,
        "reaches_considered_and_rejected": [
            {
                "domain": "textile dyeing",
                "why_rejected": "MOCK: wrong viscosity regime",
            },
        ],
    }


def mock_stage6a_criteria(*, user_prompt: str, **_) -> dict:
    return {
        "criteria": [
            {
                "id": "EC1",
                "name": "MOCK coverage uniformity on irregular geometry",
                "definition": "MOCK: holds film thickness across varied shape",
                "discriminating_test": "MOCK: does it adapt without per-part tooling?",
                "weight": 0.4,
                "derived_from": "MH1",
                "provenance": "STATED",
            },
            {
                "id": "EC2",
                "name": "MOCK throughput compatibility",
                "definition": "MOCK: works at continuous line speed",
                "discriminating_test": "MOCK: is it continuous or batch?",
                "weight": 0.3,
                "derived_from": "MH2",
                "provenance": "STATED",
            },
            {
                "id": "EC3",
                "name": "MOCK low-temperature operation",
                "definition": "MOCK: functions in the 4-8 C band",
                "discriminating_test": "MOCK: does viscosity control hold when cold?",
                "weight": 0.2,
                "derived_from": "C1",
                "provenance": "STATED",
            },
            {
                "id": "EC4",
                "name": "MOCK adaptation burden",
                "definition": "MOCK: how much the sponsor must rebuild",
                "discriminating_test": "MOCK: retrofit or new line?",
                "weight": 0.1,
                "derived_from": "desired_outcome",
                "provenance": "INFERRED",
            },
        ],
        "disqualifiers": ["MOCK: requires manual dipping (violates X1)"],
        "what_good_looks_like": (
            "MOCK: a continuous applicator with feedback "
            "control over deposition, retrofittable to an "
            "existing line."
        ),
    }


def mock_stage6a_screen(*, user_prompt: str, **_) -> dict:
    ids = _ids_in_prompt(user_prompt)
    verdicts = []
    for i, pid in enumerate(ids):
        # Eliminate roughly one in four so the funnel visibly narrows.
        eliminate = i % 4 == 3
        verdicts.append(
            {
                "patent_id": pid,
                "verdict": "ELIMINATE" if eliminate else "KEEP",
                "reason": (
                    "MOCK: mechanism cannot hold tolerance on irregular geometry"
                    if eliminate
                    else "MOCK: mechanism plausibly transfers"
                ),
                "strongest_criterion": None if eliminate else "EC1",
                "confidence": "MEDIUM",
            }
        )
    return {"verdicts": verdicts}


def mock_stage6b(*, user_prompt: str, **_) -> dict:
    """
    Tier B is called once per pool now, so this returns a shortlist drawn from
    whichever candidates appear in the prompt it was handed.

    The last candidate in each pool is scored below the floors on purpose. Tier B
    is allowed to return an empty shortlist, which means a genuine "nothing
    qualified" and a silently broken response now look identical, the mock has
    to exercise the floor enforcement, or nothing would catch a regression that
    lets sub-threshold candidates through.
    """
    ids = _ids_in_prompt(user_prompt)
    shortlist, not_shortlisted = [], []
    for rank, pid in enumerate(ids[: config.MAX_SHORTLIST], 1):
        below = rank == len(ids[: config.MAX_SHORTLIST]) and len(ids) > 1
        scores = {
            "bottleneck_fit": 1 if below else max(3, 5 - (rank - 1)),
            "novelty_distance": 3,
            "computability": 0 if below else max(2, 5 - (rank - 1)),
            "patent_evidence": 3,
        }
        if below:
            not_shortlisted.append(
                {
                    "patent_id": pid,
                    "scores": scores,
                    "reason": "MOCK: below the bottleneck_fit and computability floors",
                }
            )
            continue
        shortlist.append(
            {
                "rank": rank,
                "patent_id": pid,
                "scores": scores,
                "bottleneck_argument": "MOCK: adaptive deposition bears directly on "
                "uniform adhesion over irregular geometry",
                "computable_quantity": "MOCK: film thickness variance across the part",
                "computable_model": "MOCK: thin-film drag-out relation",
                "computable_inputs": [
                    "MOCK: nozzle standoff (patent)",
                    "MOCK: batter viscosity (published)",
                ],
                "evidence_in_patent": "MOCK: worked example with deposition rates",
                "requirement_coverage": [
                    {
                        "id": "MH1",
                        "status": "MET",
                        "evidence_quote": "MOCK QUOTE: the applicator adjusts deposition "
                        "rate in response to substrate profile",
                    },
                    # Deliberately unquoted so the demotion guardrail is exercised.
                    {"id": "MH2", "status": "MET", "evidence_quote": None},
                    {"id": "MH3", "status": "UNKNOWN", "evidence_quote": None},
                ],
                "exclusion_violations": [],
                "public_domain_status": "LIKELY_EXPIRED",
                "adaptation_burden": "MEDIUM",
                "why_ranked_here": f"MOCK: rank {rank}; stronger uniformity evidence "
                f"than the candidate below",
                "gaps": ["MOCK: low-temperature behaviour undocumented"],
            }
        )
    not_shortlisted += [
        {"patent_id": p, "scores": {}, "reason": "MOCK: weaker mechanism fit"}
        for p in ids[config.MAX_SHORTLIST :]
    ]
    return {
        "shortlist": shortlist,
        "not_shortlisted": not_shortlisted,
        "pool_note": "MOCK: the leaders separate on computability, not on how "
        "familiar they look.",
    }


MOCK_ANALYSIS_SCRIPT = """\
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# MOCK analysis. Real enough to execute, because stage7b runs whatever it is
# given and a mock that cannot run would not exercise the execution path.
standoff = np.linspace(2.0, 8.0, 25)      # mm
viscosity = 1.8                            # Pa.s
thickness = 0.42 * np.sqrt(viscosity) * standoff / 4.0

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(standoff, thickness)
ax.set_xlabel("nozzle standoff (mm)")
ax.set_ylabel("film thickness (mm)")
fig.tight_layout()
fig.savefig("sensitivity.png", dpi=110)

mid = float(thickness[len(thickness) // 2])
print("MOCK sensitivity sweep complete")
print(json.dumps({"headline": round(mid, 3), "units": "mm",
                  "low": round(float(thickness.min()), 3),
                  "high": round(float(thickness.max()), 3),
                  "basis": "MOCK drag-out relation over the standoff range"}))
"""


def mock_stage7b_analysis(*, candidate_id: str, **_) -> dict:
    return {
        "computed": True,
        "why_not": None,
        "quantity": "MOCK: film thickness on the coated surface (mm)",
        "model_used": "MOCK: Landau-Levich drag-out relation",
        "model_justification": "MOCK: viscous entrainment governs both cases",
        "assumptions": [
            {
                "parameter": "nozzle standoff",
                "value": 4.0,
                "units": "mm",
                "source_kind": "PATENT",
                "source": "MOCK QUOTE: the applicator is held 4 mm from the surface",
                "range_low": 2.0,
                "range_high": 8.0,
            },
            {
                "parameter": "batter viscosity",
                "value": 1.8,
                "units": "Pa.s",
                "source_kind": "PUBLISHED",
                "source": "MOCK: published tempura batter rheology",
                "range_low": 1.2,
                "range_high": 2.6,
            },
            {
                "parameter": "line speed",
                "value": 0.35,
                "units": "m/s",
                "source_kind": "ASSUMED",
                "source": "MOCK: typical for this class of line; not stated",
                "range_low": 0.2,
                "range_high": 0.6,
            },
        ],
        "script": MOCK_ANALYSIS_SCRIPT,
        "expected_headline": "MOCK: around 0.70 mm",
        # The mock script prints 0.704, so this brackets it and the prediction
        # check passes. Narrow it to exercise the blocking path.
        #
        # The prose here used to say 0.28, which was simply wrong about the
        # script sitting beside it and went unnoticed for exactly the reason
        # this check now exists: nothing compared the two.
        "expected_low": 0.60,
        "expected_high": 0.85,
        "what_would_falsify_this": "MOCK: a single coated-weight measurement",
    }


def mock_literature_screen(*, user_prompt: str, **_) -> dict:
    """
    Two sources, chosen to exercise both post-checks rather than to look good.

    The first is a plain METHOD hit. The second claims VALUE with a quote that
    is not in any abstract, so it must come back demoted, the check that stops
    a number being attributed to a paper that does not state it. The third names
    a record that was never offered, which must be dropped outright.
    """
    ids = re.findall(r"^\[([^\]]+)\]", user_prompt, re.MULTILINE)
    if not ids:
        return {"sources": []}
    sources = [
        {
            "record_id": ids[0],
            "support": "METHOD",
            "why": "MOCK: studies this quantity directly",
            "quote": None,
            "confidence": "HIGH",
        }
    ]
    if len(ids) > 1:
        sources.append(
            {
                "record_id": ids[1],
                "support": "VALUE",
                "why": "MOCK: claims to state the value",
                "quote": "MOCK QUOTE THAT IS NOT IN THE ABSTRACT",
                "confidence": "MEDIUM",
            }
        )
    sources.append(
        {
            "record_id": "doi:10.9999/mock-not-offered",
            "support": "METHOD",
            "why": "MOCK: hallucinated record",
            "quote": None,
            "confidence": "LOW",
        }
    )
    return {"sources": sources}


def mock_web_literature(*, user_prompt: str, **_) -> dict:
    """
    One usable source and one invented URL.

    The invented URL is what this tests. A model can compose a plausible URL exactly
    as easily as it can report one it read, and the only thing separating them
    is the list of pages the search actually returned. _web_results is empty
    under DRY_RUN, so both are dropped here and the wiring is exercised without
    pretending a search happened.
    """
    return {
        "sources": [
            {
                "url": "https://www.astm.org/d1238-23.html",
                "publisher": "ASTM",
                "kind": "STANDARD",
                "value": "MOCK: 0.25 W/(m K)",
                "locator": "ASTM D1238-23",
                "conditions": "MOCK: at 200 C",
                "confidence": "HIGH",
            },
            {
                "url": "https://example.invalid/mock-not-in-results",
                "publisher": "MOCK",
                "kind": "DATASHEET",
                "value": "MOCK",
                "locator": "",
                "conditions": "",
                "confidence": "LOW",
            },
        ]
    }


def mock_interpretation(*, user_prompt: str, **_) -> dict:
    """
    Not ambiguous by default.

    The end-to-end test must exercise the ordinary single-branch path, and a
    mock that always forked would double every analysis in the suite while
    testing the rarer case. The fork paths are covered by unit tests that build
    the interpretation dict directly.
    """
    return {
        "ambiguous": False,
        "fork": None,
        "readings": [],
        "resolution": None,
        "resolution_basis": "MOCK: the claim admits one reading",
        "distinguishing_test": None,
    }


def mock_stage6c(*, candidate_id: str, **_) -> dict:
    return {
        "patent_id": candidate_id,
        "verdict": "VIABLE_WITH_ADAPTATION",
        "mechanism_analysis": {
            "patent_mechanism": "MOCK: closed-loop control of deposition rate "
            "using a profile sensor upstream of the applicator",
            "challenge_mechanism_needed": "MOCK: uniform film on varied geometry",
            "transfer_argument": "MOCK: the control problem is identical once "
            "framed as thickness regulation over a varying "
            "substrate profile",
            "transfer_confidence": "MEDIUM",
            "physical_basis": "MOCK: both regimes are shear-thinning flow onto a "
            "moving irregular surface",
        },
        "requirement_mapping": [
            {
                "requirement_id": "MH1",
                "requirement_text": "MOCK: uniform coverage on irregular geometry",
                "status": "MET",
                "source_quote": "MOCK QUOTE: deposition rate is modulated in "
                "proportion to the measured substrate profile",
                "claim_number": 1,
                "reasoning": "MOCK: claim 1 recites profile-proportional modulation",
                "adaptation_required": None,
            },
            {
                "requirement_id": "MH2",
                "requirement_text": "MOCK: continuous operation at line speed",
                "status": "PARTIAL",
                "source_quote": "MOCK QUOTE: the conveyor advances continuously "
                "beneath the applicator head",
                "claim_number": 4,
                "reasoning": "MOCK: continuous, but no rate is stated",
                "adaptation_required": "MOCK: validate at the sponsor's line speed",
            },
            {
                "requirement_id": "C1",
                "requirement_text": "MOCK: process temperature 4 to 8 C",
                "status": "UNKNOWN",
                "source_quote": None,
                "claim_number": None,
                "reasoning": "MOCK: the patent is silent on temperature",
                "adaptation_required": None,
            },
        ],
        "fto_analysis": {
            "public_domain_status": "LIKELY_EXPIRED",
            "basis": "MOCK: filing date over 20 years before today, US",
            "residual_risk": "MOCK: continuations not checked",
            "confidence": "MEDIUM",
        },
        "gap_analysis": [
            {
                "gap": "MOCK: behaviour at 4-8 C is undocumented",
                "severity": "SIGNIFICANT",
                "validation_path": "MOCK: one bench trial at 6 C at target line speed",
                "evidence_in_corpus": False,
            },
        ],
        "viability_case": "MOCK: the control mechanism transfers; the open "
        "question is cold-temperature rheology.",
        "risks": ["MOCK: viscosity shift at low temperature may defeat the sensor"],
        "adaptation_plan": [
            {
                "step": "MOCK: retrofit profile sensor upstream",
                "effort": "MEDIUM",
                "precedent": "MOCK: standard in automotive finishing lines",
            },
        ],
        "unsupported_claims_avoided": [
            "MOCK: that the system holds tolerance at 4 C (patent does not say)",
        ],
    }


def mock_stage8(*, user_prompt: str, **_) -> dict:
    return {
        "text": (
            "# Proposal: adapting closed-loop deposition control to batter application\n\n"
            "MOCK PROPOSAL BODY. This text stands in for an Opus draft so the "
            "pipeline can be exercised without an API key. It deliberately contains "
            "no AI markers so the linter reports zero on a clean run.\n\n"
            "## Mechanism\n\n"
            "The patent regulates deposition against a measured substrate profile. "
            "That is the same control problem the challenge describes.\n\n"
            "## What would need validating\n\n"
            "Behaviour in the 4 to 8 C band is not addressed by the patent text. A "
            "single bench trial at 6 C would settle it.\n"
        )
    }


def register_all() -> None:
    llm_client.register_mock("stage1_intake", mock_stage1)
    llm_client.register_mock("stage2_structuring", mock_stage2)
    llm_client.register_mock("stage3_query_generation", mock_stage3)
    llm_client.register_mock("stage6a_criteria", mock_stage6a_criteria)
    llm_client.register_mock("stage6a_tier_a", mock_stage6a_screen)
    llm_client.register_mock("stage2b_annotate", mock_stage2b_annotate)
    llm_client.register_mock("stage6b_tier_b", mock_stage6b)
    llm_client.register_mock("stage7b_analysis", mock_stage7b_analysis)
    llm_client.register_mock("literature_screen", mock_literature_screen)
    llm_client.register_mock("literature_web", mock_web_literature)
    llm_client.register_mock("interpretation", mock_interpretation)
    llm_client.register_mock("stage6c_tier_c", mock_stage6c)
    llm_client.register_mock("stage8_proposal", mock_stage8)
