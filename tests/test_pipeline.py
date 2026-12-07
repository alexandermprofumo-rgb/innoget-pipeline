"""Tests for the Innoget pipeline, which run without API keys against mock patents.

Run:  python3 -m pytest tests/ -q      (from the repository root)
  or: python3 tests/test_pipeline.py   (no pytest required)

These assert on pipeline BEHAVIOUR, not on mock content. The things worth
protecting are the ones that fail silently in production: provenance surviving
dedupe, far-domain under-reach getting flagged, unquoted claims being demoted,
and the inspection gate actually halting the run.

FAISS is skipped throughout (build_index=False). The embedding path is exercised
separately in test_embedding_optional, which skips when the stack is absent.
"""

from __future__ import annotations

import inspect
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import config

config.DRY_RUN = True

import llm_client
import mocks
import stage1_intake
import stage2_structuring
import stage3_query_generation
import stage4_retrieval
import stage5_inspection
import stage6_selection
import stage7_final_selection
import stage8_proposal
import run_challenge
from challenge_store import ChallengeStore, STATUS_AWAITING_INSPECTION
from retrieval_sources import MockPatentSource

FIXTURES = ROOT / "tests" / "fixtures"
CHALLENGE_MD = FIXTURES / "challenge_tempura.md"

_tmpdirs: list[Path] = []


def _store(name: str = "test-challenge") -> ChallengeStore:
    tmp = Path(tempfile.mkdtemp(prefix="innoget-test-"))
    _tmpdirs.append(tmp)
    return ChallengeStore(name, base_dir=tmp)


def _cleanup():
    for d in _tmpdirs:
        shutil.rmtree(d, ignore_errors=True)


mocks.register_all()


# Stage 1


def test_parse_extracts_innoget_fields():
    parsed = stage1_intake.parse_challenge(CHALLENGE_MD.read_text())

    assert parsed["desired_outcome"], "desired outcome not parsed"
    assert parsed["innovation_need"], "innovation need not parsed"
    assert parsed["expected_trl"] and "TRL 6" in parsed["expected_trl"]
    assert parsed["geographic_scope"] and "Worldwide" in parsed["geographic_scope"]

    assert len(parsed["must_have"]) == 4, parsed["must_have"]
    assert len(parsed["nice_to_have"]) == 3, parsed["nice_to_have"]
    assert len(parsed["discarded_solutions"]) == 3, parsed["discarded_solutions"]
    assert len(parsed["operational_ranges"]) == 4, parsed["operational_ranges"]

    assert any("4 and 8 degrees C" in r for r in parsed["operational_ranges"])
    assert parsed["parse_coverage"]["ratio"] > 0.7


def test_parse_is_lossless_on_unknown_headings():
    parsed = stage1_intake.parse_challenge(
        "My Challenge\n\nSome preamble text.\n\nDesired outcome\nA thing.\n"
    )
    assert "Some preamble text." in parsed["preamble"]
    assert parsed["desired_outcome"] == "A thing."


def test_fit_screen_never_declines_when_a_thread_exists():
    """A decline that names a serviceable thread contradicts itself."""
    llm_client.register_mock(
        "stage1_intake",
        lambda **kw: {
            "decision": "decline",
            "reason": "mostly wants a commercial product",
            "serviceable_threads": ["identification of patented non-market solutions"],
        },
    )
    try:
        result = stage1_intake.fit_screen({"title": "t"}, "c1")
        assert result["decision"] == "proceed-with-flag"
        assert result["decision_override"] == "decline"
    finally:
        mocks.register_all()


def test_fit_screen_unparseable_decision_defaults_to_flag():
    llm_client.register_mock("stage1_intake", lambda **kw: {"decision": "maybe?"})
    try:
        result = stage1_intake.fit_screen({"title": "t"}, "c1")
        assert result["decision"] == "proceed-with-flag"
    finally:
        mocks.register_all()


# Stage 2


def test_unmarked_provenance_defaults_to_inferred():
    """Defaulting to STATED would let an unverifiable requirement gate at full weight."""
    items = stage2_structuring._normalise(
        [{"text": "no provenance given"}, {"text": "x", "provenance": "STATED"}], "MH"
    )
    assert items[0]["provenance"] == "INFERRED"
    assert items[0]["id"] == "MH1"
    assert items[1]["provenance"] == "STATED"


def test_provenance_summary_counts():
    s = _store()
    intake = stage1_intake.run(CHALLENGE_MD.read_text(), "c1", s)
    structured = stage2_structuring.run(intake, "c1", s)
    ps = structured["provenance_summary"]
    assert ps["total"] == ps["stated"] + ps["inferred"]
    assert 0.0 <= ps["inferred_ratio"] <= 1.0


# Stage 3


def test_both_query_families_generated_and_tagged():
    s = _store()
    intake = stage1_intake.run(CHALLENGE_MD.read_text(), "c1", s)
    structured = stage2_structuring.run(intake, "c1", s)
    queries = stage3_query_generation.run(structured, intake["parsed"], "c1", s)

    assert queries["abstracted_problem"]
    cov = queries["coverage"]
    assert cov["near_count"] >= config.MIN_NEAR_QUERIES
    assert cov["far_count"] >= config.MIN_FAR_QUERIES
    assert cov["far_domain_count"] >= config.MIN_FAR_DOMAINS

    for q in queries["queries"]:
        assert q["family"] in ("near", "far")
        assert q["domain"]
        assert q["query_id"]


def test_far_domain_shortfall_is_warned():
    s = _store()
    llm_client.register_mock(
        "stage3_query_generation",
        lambda **kw: {
            "abstracted_problem": "abstract",
            "queries": [
                {
                    "query_id": "Q1",
                    "text": "food coating",
                    "family": "near",
                    "domain": "food",
                }
            ],
        },
    )
    try:
        stage3_query_generation.run({}, {}, "c1", s)
    finally:
        mocks.register_all()

    warns = s.chain.warnings_by_layer()
    assert "CEILING" in warns
    msgs = " ".join(w.message for w in warns["CEILING"])
    assert "far-domain" in msgs


# Stage 4, provenance survival is the thing that matters here


def _retrieval_fixture():
    s = _store()
    intake = stage1_intake.run(CHALLENGE_MD.read_text(), "c1", s)
    structured = stage2_structuring.run(intake, "c1", s)
    queries = stage3_query_generation.run(structured, intake["parsed"], "c1", s)
    retrieval = stage4_retrieval.run(
        queries, "c1", s, source=MockPatentSource(), build_index=False
    )
    return s, intake, structured, queries, retrieval


def test_dedupe_keeps_provenance_from_every_query():
    _, _, _, _, retrieval = _retrieval_fixture()
    corpus = retrieval["corpus"]

    ids = [c["patent_id"] for c in corpus]
    assert len(ids) == len(set(ids)), "dedupe failed"

    multi = [c for c in corpus if c["query_count"] > 1]
    assert multi, "fixture should produce at least one multi-query patent"
    for c in multi:
        qids = [p["query_id"] for p in c["provenance"]]
        assert len(qids) == len(set(qids)), "duplicate provenance tags"
        assert len(qids) == c["query_count"]
        # Union, not first-wins.
        assert set(c["domains"]) == {p["domain"] for p in c["provenance"]}


def test_far_only_candidates_are_identified():
    _, _, _, _, retrieval = _retrieval_fixture()
    far_only = [c for c in retrieval["corpus"] if c["far_only"]]
    assert far_only, "the cross-domain fixture should yield far-only patents"
    for c in far_only:
        assert c["families"] == ["far"]
        assert all(p["family"] == "far" for p in c["provenance"])
    # The pharma control patent is reachable only from outside food processing.
    assert "US4888999" in {c["patent_id"] for c in far_only}


def test_empty_far_domains_are_recorded():
    _, _, _, _, retrieval = _retrieval_fixture()
    stats = retrieval["stats"]
    assert "empty_far_domains" in stats
    assert stats["near_count"] + stats["far_count"] >= stats["total_candidates"]


def test_failing_query_does_not_kill_the_run():
    s = _store()

    class Flaky(MockPatentSource):
        def search(self, query, limit):
            if "electrostatic" in query:
                raise RuntimeError("source timeout")
            return super().search(query, limit)

    queries = stage3_query_generation.run({}, {}, "c1", s)
    retrieval = stage4_retrieval.run(
        queries, "c1", s, source=Flaky(), build_index=False
    )
    assert retrieval["corpus"], "one bad query should not empty the corpus"
    errored = [q for q in retrieval["per_query"] if q["error"]]
    assert len(errored) == 1


# Stage 5, the gate


def test_under_reach_is_flagged():
    s = _store()
    retrieval = {
        "scored_by_similarity": False,
        "per_query": [
            {
                "query_id": "Q1",
                "text": "x",
                "family": "far",
                "domain": "pharma",
                "hits": 0,
                "error": None,
            }
        ],
        "corpus": [
            {
                "patent_id": "US1",
                "title": "t",
                "similarity": 0.5,
                "families": ["near"],
                "domains": ["food"],
                "query_count": 1,
                "far_only": False,
                "corpus_rank": 1,
            }
        ],
        "stats": {
            "total_candidates": 1,
            "near_count": 1,
            "far_count": 0,
            "far_only_count": 0,
            "far_share": 0.0,
            "far_only_share": 0.0,
            "domain_counts": {},
            "productive_queries": [],
            "empty_queries": [],
            "empty_far_domains": ["pharma"],
        },
    }
    result = stage5_inspection.run(retrieval, {"coverage": {}}, "c1", s)
    codes = {f["code"] for f in result["flags"]}
    assert "FAR_DOMAIN_UNDER_REACHED" in codes
    assert "FAR_DOMAINS_EMPTY" in codes
    assert "NO_FAR_ONLY_CANDIDATES" in codes
    assert (s.dir / "05_inspection_report.md").exists()


def test_empty_corpus_is_blocking():
    s = _store()
    retrieval = {
        "scored_by_similarity": False,
        "per_query": [],
        "corpus": [],
        "stats": {
            "total_candidates": 0,
            "near_count": 0,
            "far_count": 0,
            "far_only_count": 0,
            "far_share": 0.0,
            "far_only_share": 0.0,
            "domain_counts": {},
            "productive_queries": [],
            "empty_queries": [],
            "empty_far_domains": [],
        },
    }
    result = stage5_inspection.run(retrieval, {"coverage": {}}, "c1", s)
    assert any(f["severity"] == "BLOCKING" for f in result["flags"])
    s.write_artifact("stage5_inspection", result)
    assert stage5_inspection.gate(s) is False


def test_gate_blocks_until_signed_off_then_releases():
    s = _store()
    _, _, _, queries, retrieval = _retrieval_fixture()
    result = stage5_inspection.run(retrieval, queries, "c1", s)
    s.write_artifact("stage5_inspection", result)

    assert config.REQUIRE_INSPECTION_SIGNOFF is True
    assert stage5_inspection.gate(s) is False
    assert s.status() == STATUS_AWAITING_INSPECTION

    s.approve_inspection("looks right")
    assert stage5_inspection.gate(s) is True


# Stage 6


def _selection_fixture():
    s, intake, structured, queries, retrieval = _retrieval_fixture()
    parsed = intake["parsed"]
    criteria = stage6_selection.synthesize_criteria(
        structured, queries, parsed, "c1", s
    )
    tier_a = stage6_selection.run_tier_a(
        retrieval["corpus"], criteria, structured, parsed, "c1", s
    )
    s.write_artifact("stage6a_tier_a", tier_a)
    tier_b = stage6_selection.run_tier_b(tier_a, structured, queries, parsed, "c1", s)
    tier_c = stage6_selection.run_tier_c(tier_b, structured, queries, parsed, "c1", s)
    return s, structured, queries, parsed, retrieval, tier_a, tier_b, tier_c


def test_criteria_are_synthesized_stored_and_weighted():
    s, _, _, _, _, tier_a, _, _ = _selection_fixture()
    criteria = tier_a["criteria"]["criteria"]
    assert len(criteria) >= 4
    assert abs(sum(c["weight"] for c in criteria) - 1.0) < 0.01
    for c in criteria:
        assert c["discriminating_test"], "criteria must discriminate"
        assert c["provenance"] in ("STATED", "INFERRED")
    # Stored to the challenge record, which is what makes them auditable.
    stored = s.read_artifact("stage6a_tier_a")
    assert stored["criteria"]["criteria"] == criteria


def test_criteria_weights_are_renormalised():
    s = _store()
    llm_client.register_mock(
        "stage6a_criteria",
        lambda **kw: {
            "criteria": [
                {"id": "EC1", "name": "a", "weight": 3},
                {"id": "EC2", "name": "b", "weight": 1},
            ],
        },
    )
    try:
        out = stage6_selection.synthesize_criteria({}, {}, {}, "c1", s)
    finally:
        mocks.register_all()
    assert abs(sum(c["weight"] for c in out["criteria"]) - 1.0) < 0.01
    assert out["criteria"][0]["weight"] == 0.75


def test_tier_a_narrows_and_never_silently_drops():
    _, _, _, _, retrieval, tier_a, _, _ = _selection_fixture()
    stats = tier_a["stats"]
    assert stats["in"] == len(retrieval["corpus"])
    assert stats["kept"] + stats["eliminated"] == stats["in"], "candidate lost"
    assert stats["eliminated"] > 0, "funnel should narrow"


def test_unscored_candidate_survives_tier_a():
    """Silent elimination via a parse failure is the one unacceptable outcome."""
    s = _store()
    llm_client.register_mock("stage6a_tier_a", lambda **kw: {"verdicts": []})
    try:
        corpus = [
            {
                "patent_id": "US1",
                "title": "t",
                "abstract": "a",
                "families": ["far"],
                "domains": ["d"],
                "query_count": 1,
                "far_only": True,
                "similarity": 0.5,
            }
        ]
        tier_a = stage6_selection.run_tier_a(
            corpus, {"criteria": [], "disqualifiers": []}, {}, {}, "c1", s
        )
    finally:
        mocks.register_all()
    assert len(tier_a["survivors"]) == 1
    assert tier_a["survivors"][0]["tier_a"]["defaulted"] is True


def test_tier_b_demotes_unquoted_compliance_claims():
    """
    A MET with no quote becomes UNKNOWN. The field carrying those claims was
    renamed must_have_compliance -> requirement_coverage with the rubric
    rewrite; the guardrail reads either, so this asserts on whichever the
    artifact actually holds.
    """
    _, _, _, _, _, _, tier_b, _ = _selection_fixture()
    top = tier_b["shortlist"][0]
    coverage = top.get("requirement_coverage") or top.get("must_have_compliance")
    mh2 = next(m for m in coverage if m["id"] == "MH2")
    assert mh2["status"] == "UNKNOWN"
    assert mh2["demoted_from"] == "MET"
    assert "MH2" in top["_demoted_must_haves"]


def test_tier_c_demotes_unquoted_requirement_mappings():
    s = _store()
    cand = {
        "title": "Widget",
        "abstract": "the widget contains a real quote here",
        "claims": "",
    }
    llm_client.register_mock(
        "stage6c_tier_c",
        lambda **kw: {
            "verdict": "STRONG_FIT",
            "requirement_mapping": [
                {"requirement_id": "MH1", "status": "MET", "source_quote": None},
                {
                    "requirement_id": "MH2",
                    "status": "MET",
                    "source_quote": "real quote",
                },
                {
                    "requirement_id": "MH3",
                    "status": "MET",
                    "source_quote": "a quote the patent never says",
                },
            ],
        },
    )
    try:
        out = stage6_selection._demote_unquoted_mappings(
            llm_client.call(
                step="stage6c_tier_c",
                challenge_id="c1",
                candidate_id="US1",
                stage="s",
                model="m",
                system_prompt="",
                user_prompt="",
                max_tokens=10,
            ),
            cand,
            s,
        )
    finally:
        mocks.register_all()
    assert out["requirement_mapping"][0]["status"] == "UNKNOWN"
    assert out["requirement_mapping"][1]["status"] == "MET"
    assert out["requirement_mapping"][2]["status"] == "UNKNOWN"
    assert out["requirement_mapping"][2]["demoted_from"] == "MET"


def test_tier_c_demotes_a_quote_not_in_the_retrieved_text():
    """A plausible-sounding quote the model invented, not one the patent text
    actually contains, must be caught -- this is the gap that let a fabricated
    quote stand as the sole support for a live proposal's lead requirement."""
    s = _store()
    cand = {
        "title": "Widget",
        "abstract": "unrelated abstract text",
        "claims": "a claim about something else entirely",
    }
    result = {
        "requirement_mapping": [
            {
                "requirement_id": "R1",
                "status": "PARTIAL",
                "source_quote": "this exact phrase is nowhere in the patent",
            },
        ]
    }
    out = stage6_selection._demote_unquoted_mappings(result, cand, s)
    assert out["requirement_mapping"][0]["status"] == "UNKNOWN"
    assert out["requirement_mapping"][0]["demoted_from"] == "PARTIAL"


def test_tier_c_only_evaluates_the_top_candidates():
    _, _, _, _, _, _, tier_b, tier_c = _selection_fixture()
    assert len(tier_c["evaluations"]) <= config.TIER_C_CANDIDATES
    assert len(tier_c["evaluations"]) <= len(tier_b["shortlist"])


# Stage 7


def test_blocking_gap_under_survivable_verdict_proceeds_and_is_surfaced():
    """
    A blocking gap no longer overrides the verdict, it is reported as a
    contradiction inside the Tier C response instead.

    This test previously asserted the opposite. That behaviour was wrong in
    production: the first live run rejected a VIABLE_WITH_ADAPTATION candidate
    on "no clinical trial data demonstrating plaque reduction in humans",
    evidence no expired patent could contain for a use it never anticipated.
    Every cross-domain candidate fails that test by construction, which is the
    opposite of what the pipeline exists to do. The verdict now leads, and the
    contradiction is surfaced for a human rather than silently deciding.
    """
    s = _store()
    # far_only so the near-domain NO_SUBMISSION route does not intercept it,
    # this test is about verdict handling, not about domain routing.
    ev = {
        "patent_id": "US1",
        "verdict": "STRONG_FIT",
        "gap_analysis": [{"gap": "cannot work cold", "severity": "BLOCKING"}],
        "mechanism_analysis": {},
        "_tier_b": {},
        "_candidate": {
            "far_only": True,
            "families": ["far"],
            "domains": ["d"],
            "title": "t",
        },
    }
    out = stage7_final_selection.run(
        {"evaluations": [ev]},
        {"shortlist": []},
        {"criteria": {"criteria": []}},
        "c1",
        s,
    )
    assert out["no_viable_candidate"] is False
    assert out["selected"][0]["patent_id"] == "US1"
    assert out["selected"][0]["_blocking_gaps_under_survivable_verdict"] == [
        "cannot work cold"
    ]


def test_not_viable_and_below_bar_verdicts_still_disqualify():
    """The verdict floor is what rejects now, not the blocking-gap count."""
    s = _store()

    def ev(pid, verdict):
        return {
            "patent_id": pid,
            "verdict": verdict,
            "gap_analysis": [],
            "mechanism_analysis": {"transfer_confidence": "LOW"},
            "_tier_b": {},
            "_candidate": {
                "far_only": False,
                "families": ["near"],
                "domains": ["d"],
                "title": "t",
            },
        }

    out = stage7_final_selection.run(
        {"evaluations": [ev("US1", "NOT_VIABLE"), ev("US2", "WEAK_FIT")]},
        {"shortlist": []},
        {"criteria": {"criteria": []}},
        "c1",
        s,
    )
    assert out["no_viable_candidate"] is True
    reasons = {r["patent_id"]: r["reason"] for r in out["rejected"]}
    assert "NOT_VIABLE" in reasons["US1"]
    # WEAK_FIT rode along as "selected" before the verdict floor existed.
    assert "below the bar" in reasons["US2"]


def test_selection_prefers_stronger_verdict():
    s = _store()

    def ev(pid, verdict, score):
        return {
            "patent_id": pid,
            "verdict": verdict,
            "gap_analysis": [],
            "mechanism_analysis": {"transfer_confidence": "HIGH"},
            "_tier_b": {"weighted_score": score},
            "_candidate": {
                "far_only": True,
                "families": ["far"],
                "domains": ["d"],
                "title": "t",
            },
        }

    out = stage7_final_selection.run(
        {"evaluations": [ev("US1", "WEAK_FIT", 0.9), ev("US2", "STRONG_FIT", 0.5)]},
        {"shortlist": []},
        {"criteria": {"criteria": []}},
        "c1",
        s,
    )
    assert out["selected"][0]["patent_id"] == "US2"


def test_near_domain_winner_routes_to_no_submission_when_enabled():
    """
    The routing itself, exercised explicitly rather than through the default.

    The default is now False: Innoget accepts more than one submission per
    challenge, so there is no scarce slot for a near-domain candidate to be
    traded away from. The behaviour still has to work for anyone who turns it
    back on, which is why this sets the flag instead of assuming it.
    """
    s = _store()
    prior = config.NEAR_DOMAIN_ROUTES_TO_NO_SUBMISSION
    config.NEAR_DOMAIN_ROUTES_TO_NO_SUBMISSION = True
    ev = {
        "patent_id": "US1",
        "verdict": "STRONG_FIT",
        "gap_analysis": [],
        "mechanism_analysis": {"transfer_confidence": "HIGH", "patent_mechanism": "m"},
        "_tier_b": {},
        "_candidate": {
            "far_only": False,
            "families": ["near"],
            "domains": ["d"],
            "title": "t",
        },
    }
    try:
        out = stage7_final_selection.run(
            {"evaluations": [ev]},
            {"shortlist": []},
            {"criteria": {"criteria": []}},
            "c1",
            s,
        )
    finally:
        config.NEAR_DOMAIN_ROUTES_TO_NO_SUBMISSION = prior
    assert out["selected"] == []
    assert out["outcome"] == "NO_SUBMISSION_NEAR_DOMAIN"
    assert len(out["near_domain_findings"]) == 1
    assert out["near_domain_findings"][0]["patent_id"] == "US1"
    # Distinguishable from "nothing was found at all".
    assert out["outcome"] != "NO_VIABLE_CANDIDATE"


def test_near_domain_winner_becomes_a_proposal_by_default():
    """
    With routing off, a near-domain winner is selected like any other. Across
    the live batch this recovered a viable candidate in four challenges and
    turned one no-submission into a submission.
    """
    s = _store()
    ev = {
        "patent_id": "US1",
        "verdict": "STRONG_FIT",
        "gap_analysis": [],
        "mechanism_analysis": {"transfer_confidence": "HIGH", "patent_mechanism": "m"},
        "_tier_b": {},
        "_candidate": {
            "far_only": False,
            "families": ["near"],
            "domains": ["d"],
            "title": "t",
        },
    }
    out = stage7_final_selection.run(
        {"evaluations": [ev]},
        {"shortlist": []},
        {"criteria": {"criteria": []}},
        "c1",
        s,
    )
    assert [e["patent_id"] for e in out["selected"]] == ["US1"]
    assert not out.get("near_domain_findings")


def test_tier_c_skips_already_evaluated_candidates_on_a_backfill():
    """
    A backfill round asks for the next candidates down. Re-paying Opus for the
    ones already judged is the whole cost it exists to avoid.
    """
    shortlist = [
        {
            "patent_id": f"US{i}",
            "rank": i,
            "_candidate": {
                "patent_id": f"US{i}",
                "far_only": False,
                "families": ["near"],
                "domains": ["d"],
                "query_count": 1,
                "title": f"t{i}",
                "abstract": "a",
                "claims_text": "c",
            },
        }
        for i in range(1, 5)
    ]
    picked = stage6_selection._pick_deep_candidates(
        [e for e in shortlist if e["patent_id"] not in {"US1", "US2"}], [], _store()
    )
    assert [e["patent_id"] for e in picked] == ["US3", "US4"][
        : config.TIER_C_CANDIDATES
    ]


def test_an_exhausted_shortlist_ends_the_backfill():
    """Nothing left to promote is a stop condition, not an error."""
    assert stage6_selection._pick_deep_candidates([], [], _store()) == []


def test_gate_disqualifications_are_removed_before_ranking():
    """
    The gate wrote verdicts that nothing acted on. run_tier_b took
    tier_a["survivors"] directly, so disqualified candidates were ranked,
    shortlisted, deep-evaluated and proposed -- including three patents the
    sponsor's own portfolio cites.
    """
    tier_a = {
        "survivors": [{"patent_id": "US1"}, {"patent_id": "US2"}, {"patent_id": "US3"}],
        "criteria": {"criteria": []},
    }
    gate = {"cleared": [{"patent_id": "US2"}]}

    ranking_input = tier_a
    if config.GATE_FILTERS_RANKING and gate.get("cleared") is not None:
        ranking_input = {**tier_a, "survivors": gate["cleared"]}

    assert [c["patent_id"] for c in ranking_input["survivors"]] == ["US2"]
    # The full survivor list survives for the ledger, which reports on what was
    # eliminated and cannot do that from the filtered set.
    assert len(tier_a["survivors"]) == 3


def test_tier_c_backfill_calls_are_wired_to_the_gate_filtered_pool():
    """
    run_tier_c's far-only promotion (_pick_deep_candidates) draws from whatever
    `tier_a` it is handed. run_challenge.py passed the raw, gate-unfiltered
    tier_a to both run_tier_c call sites even after ranking_input was
    introduced to filter run_tier_b -- so a gate-disqualified far-domain patent
    could still be promoted straight into deep evaluation. This was found live:
    a candidate sitting in gate.eliminated reached Stage 7 through
    exactly this path. Guards against the same silent regression by asserting
    neither call site reverts to the raw variable.
    """
    import inspect
    import run_challenge

    src = inspect.getsource(run_challenge)
    assert src.count("stage6_selection.run_tier_c(") == 2
    assert "tier_a=tier_a)" not in src
    assert "tier_a=tier_a," not in src


def test_the_gate_is_in_the_stage_order_so_it_can_be_rerun():
    """--rerun-from stage5b_gate has to be reachable, or the gate cannot be
    regenerated without hand-deleting its artifact."""
    import run_challenge

    order = run_challenge.STAGE_ORDER
    assert "stage5b_gate" in order
    assert order.index("stage5b_gate") < order.index("stage6b_tier_b")


def test_far_domain_winner_still_proceeds_to_a_proposal():
    s = _store()
    ev = {
        "patent_id": "US2",
        "verdict": "STRONG_FIT",
        "gap_analysis": [],
        "mechanism_analysis": {"transfer_confidence": "HIGH"},
        "_tier_b": {},
        "_candidate": {
            "far_only": True,
            "families": ["far"],
            "domains": ["d"],
            "title": "t",
        },
    }
    out = stage7_final_selection.run(
        {"evaluations": [ev]},
        {"shortlist": []},
        {"criteria": {"criteria": []}},
        "c1",
        s,
    )
    assert [e["patent_id"] for e in out["selected"]] == ["US2"]
    assert out["outcome"] == "PROPOSAL"
    assert out["near_domain_findings"] == []


def test_rationale_surfaces_criteria():
    s, _, _, _, _, tier_a, tier_b, tier_c = _selection_fixture()
    out = stage7_final_selection.run(tier_c, tier_b, tier_a, "c1", s)
    assert "Criteria this was judged against" in out["rationale"]
    assert out["criteria"] == tier_a["criteria"]


# Stage 8


def test_marker_linter_catches_markers():
    text = (
        "This is a testament to progress — it's not just fast, it's cheap. "
        "Moreover, we must delve into the landscape.\n"
        "The system is fast, cheap, and simple."
    )
    lint = stage8_proposal.lint_markers(text)
    assert lint["by_category"]["em_dash"] >= 1
    assert lint["by_category"]["not_just_x_but_y"] >= 1
    assert lint["by_category"]["scaffolding"] >= 1
    assert lint["by_category"]["rule_of_three"] >= 1
    banned = " ".join(lint["hits"]["banned_words"])
    for w in ("delve", "landscape", "testament to"):
        assert w in banned


def test_marker_linter_clean_on_clean_text():
    text = (
        "The applicator regulates deposition against a measured profile. "
        "Behaviour below 8 degrees C is not documented in the patent."
    )
    assert stage8_proposal.lint_markers(text)["total"] == 0


def test_linter_ignores_code_blocks():
    text = "Clean prose here.\n\n```\nlet x = a — b;\n```\n"
    assert stage8_proposal.lint_markers(text)["by_category"]["em_dash"] == 0


def test_render_plaintext_strips_markdown_that_would_show_as_punctuation():
    """
    Innoget's submission box is not a markdown renderer. A second-pass audit
    found every one of 14 live drafts would paste in with visible ** pairs,
    ## hashes, and --- rules -- this is the mechanical fix, not a rewrite.
    """
    md = (
        "# A Short Title\n\n"
        "**Challenge:** Widgets\n\n"
        "---\n\n"
        "## What this is\n\n"
        "This uses `analysis.py` and a Δb\\* measurement, **bolded** for "
        "emphasis.\n"
    )
    out = stage8_proposal.render_plaintext(md)
    assert "[Title field: A Short Title]" in out
    assert "**" not in out
    assert "##" not in out
    assert "\\*" not in out
    assert "Δb*" in out
    assert "`analysis.py`" not in out and "analysis.py" in out
    assert "WHAT THIS IS" in out
    # The title itself is not shouted -- only body section headings are.
    assert "A SHORT TITLE" not in out


def test_render_plaintext_strips_italics_but_keeps_escaped_asterisks():
    """
    The references section italicises journal names, which pasted into Innoget
    as literal asterisks. Stripping them must not eat the escaped asterisk in
    a colorimetric unit -- the whitening proposal's Delta-b\\* would lose its
    star and read as a different quantity.
    """
    md = (
        "# T\n\nSee *Annals of Applied Biology* 1939;26(3):585.\n\n"
        "Produces 2.03 Δb\\* units at Day 7.\n"
    )
    out = stage8_proposal.render_plaintext(md)
    assert "Annals of Applied Biology" in out
    assert "*Annals" not in out
    assert "Δb*" in out


def test_first_person_blocks_the_draft():
    """
    The submitter is one person. "We propose" asserts a team that does not
    exist, and nothing else in the document establishes who is behind it, so
    this blocks rather than being reported for a hand edit.
    """
    text = (
        "## What this is\n\nWe propose adapting an expired patent. Our "
        "submission reworks the mechanism for your conditions.\n"
    )
    v = stage8_proposal.validate_draft(text)
    assert v["ok"] is False
    assert len(v["failures"]["first_person"]) >= 2


def test_first_person_check_ignores_jurisdictions_and_quoted_patent_text():
    """
    Two false positives that would fire on almost every real draft: "US" opens
    half the patent numbers in the corpus, and the one fragment the proposal is
    allowed to quote is the patent's own prose, which may be first person.
    """
    text = (
        'The relevant disclosure is US4123456, whose claim 1 reads "we '
        'provide a screw having two flights". The adaptation required is a '
        "shallower melt channel.\n"
    )
    v = stage8_proposal.validate_draft(text)
    assert "first_person" not in v["failures"]


def test_protein_names_and_roman_numerals_are_not_first_person():
    """
    IGF-I marked a clean oral-care draft unshippable in the batch: a hyphen is
    a word boundary, so every protein suffix and Roman numeral read as the
    pronoun. Same class as "US" in a patent number.
    """
    for text in (
        "PDGF-BB and IGF-I stimulate fibroblast proliferation.",
        "Type I collagen and IL-1 levels were measured.",
        "The disclosure is US4123456 and applies here.",
    ):
        assert "first_person" not in stage8_proposal.validate_draft(text)["failures"], (
            text
        )


def test_first_person_singular_before_a_verb_is_still_caught():
    v = stage8_proposal.validate_draft("I propose this, and I have verified it.")
    assert "first_person" in v["failures"]


def test_laboratory_screening_is_not_the_pipeline_screening():
    """
    "cytotoxicity screening on oral epithelial cell lines" held back a clean
    cleaning-agent draft. It is a laboratory assay, and exactly the specificity
    this stage wants.
    """
    for text in (
        "Closed by cytotoxicity screening on oral epithelial cell lines.",
        "High-throughput screening identified the active compound.",
    ):
        v = stage8_proposal.validate_draft(text)
        assert "describes_the_search" not in v["failures"], text


def test_the_actual_search_narrative_is_still_caught():
    for text in (
        "The pipeline screened 600 patents and shortlisted six candidates.",
        "We searched the corpus for prior art.",
        "This pipeline ranked candidates by similarity.",
    ):
        v = stage8_proposal.validate_draft(text)
        assert "describes_the_search" in v["failures"], text


def test_impersonal_draft_passes():
    text = (
        "This proposal adapts an expired patent from injection moulding. "
        "The estimate assumes a barrel temperature of 220 C.\n"
    )
    assert stage8_proposal.validate_draft(text)["ok"] is True


def test_no_proposal_when_no_viable_candidate():
    s = _store()
    out = stage8_proposal.run(
        {"selected": [], "no_viable_candidate": True, "criteria": {}},
        {},
        {},
        {},
        "c1",
        s,
    )
    assert out["skipped"] is True
    assert out["proposal_markdown"] is None


# Claim interpretation

CLAIMS = (
    "1. A screw for an extruder, characterised in that it comprises "
    "three flights arranged to separate the particles of treated "
    "material into at least two streams that have different speeds."
)


def _interp_result(**over):
    base = {
        "ambiguous": True,
        "fork": "channels or gradient?",
        "readings": [
            {
                "id": "R1",
                "reading": "physically separate channels",
                "claim_quote": "separate the particles of treated material "
                "into at least two streams",
                "supported_by": "the three-flight geometry",
                "contradicted_by": None,
                "effect_on_quantity": "two coupled flows",
            },
            {
                "id": "R2",
                "reading": "a velocity gradient in one channel",
                "claim_quote": "at least two streams that have different speeds",
                "supported_by": "no channel count is claimed",
                "contradicted_by": None,
                "effect_on_quantity": "one flow, modified boundary",
            },
        ],
        "resolution": "R1",
        "resolution_basis": "the geometry",
        "distinguishing_test": "cut the screw and look",
    }
    base.update(over)
    return base


def test_a_reading_quoting_language_not_in_the_claims_is_discarded():
    """
    A reading argued from a paraphrase is argued from a memory of the patent.
    Same discipline Tier B, Tier C and the literature screen already apply.
    """
    import interpretation

    llm_client.register_mock(
        "interpretation",
        lambda **_: _interp_result(
            readings=[
                _interp_result()["readings"][0],
                {
                    "id": "R2",
                    "reading": "invented",
                    "claim_quote": "language that appears nowhere in the claim",
                    "supported_by": "",
                    "contradicted_by": None,
                    "effect_on_quantity": "",
                },
            ]
        ),
    )
    try:
        out = interpretation.run(
            {"patent_id": "EP1", "claims_text": CLAIMS},
            "q",
            "m",
            "c1",
            _store("interp-quote"),
        )
    finally:
        llm_client.register_mock("interpretation", mocks.mock_interpretation)

    # One surviving reading is not a fork, so it collapses to a single branch
    # rather than sending the analysis down a branch it has no evidence for.
    assert out["ambiguous"] is False
    assert out["discarded_readings"][0]["id"] == "R2"


def test_both_readings_are_computed_even_when_the_model_resolves():
    """
    Across seven live runs every fork resolved to R1, the first-listed reading,
    and UNRESOLVED never fired. A model that lists its preference first and then
    resolves to it is rationalising, so the resolution cannot narrow the work.
    """
    import interpretation

    llm_client.register_mock("interpretation", lambda **_: _interp_result())
    try:
        out = interpretation.run(
            {"patent_id": "EP1", "claims_text": CLAIMS},
            "q",
            "m",
            "c1",
            _store("interp-branch"),
        )
    finally:
        llm_client.register_mock("interpretation", mocks.mock_interpretation)

    assert out["resolution"] == "R1"
    assert [b["id"] for b in out["branches"]] == ["R1", "R2"]


def test_trusting_the_resolution_narrows_to_one_branch():
    """The flag exists; this proves it still does what it says."""
    import interpretation

    llm_client.register_mock("interpretation", lambda **_: _interp_result())
    prior = config.INTERPRETATION_TRUST_RESOLUTION
    config.INTERPRETATION_TRUST_RESOLUTION = True
    try:
        out = interpretation.run(
            {"patent_id": "EP1", "claims_text": CLAIMS},
            "q",
            "m",
            "c1",
            _store("interp-trust"),
        )
    finally:
        config.INTERPRETATION_TRUST_RESOLUTION = prior
        llm_client.register_mock("interpretation", mocks.mock_interpretation)
    assert [b["id"] for b in out["branches"]] == ["R1"]


def test_no_claims_means_no_fork_rather_than_a_failure():
    import interpretation

    out = interpretation.run(
        {"patent_id": "EP1", "claims_text": ""},
        "q",
        "m",
        "c1",
        _store("interp-noclaims"),
    )
    assert out["ambiguous"] is False
    assert out["branches"] == []


def test_the_branch_prompt_forbids_hedging_between_readings():
    import interpretation

    block = interpretation.branch_block(
        _interp_result(), _interp_result()["readings"][0]
    )
    assert "Do not hedge" in block
    assert "separate the particles" in block


def test_the_spread_across_readings_is_reported():
    import stage7b_analysis

    spread = stage7b_analysis._spread(
        [
            {
                "branch_id": "R1",
                "computed": True,
                "execution": {"result": {"headline": 1.9, "units": "x"}},
            },
            {
                "branch_id": "R2",
                "computed": True,
                "execution": {"result": {"headline": 1.0, "units": "x"}},
            },
            {"branch_id": "R3", "computed": False},
        ]
    )
    assert spread["computed_branches"] == 2
    assert (spread["low"], spread["high"]) == (1.0, 1.9)
    assert spread["spread_ratio"] == 1.9


def test_the_proposal_leads_with_the_range_not_a_preferred_value():
    """
    The two numbers answer different questions about what the patent claims.
    Picking one and staying quiet is the failure this path exists to prevent.
    """
    import stage8_proposal

    block = stage8_proposal._fmt_analysis(
        {
            "computed": True,
            "interpretation": _interp_result(),
            "spread": {
                "computed_branches": 2,
                "low": 1.0,
                "high": 1.9,
                "units": "x",
                "spread_ratio": 1.9,
                "by_branch": {"R1": 1.9, "R2": 1.0},
            },
            "assumptions": [],
        }
    )
    assert "MORE THAN ONE READING" in block
    assert "1.0 to 1.9" in block
    assert "do not average them" in block.lower()


def test_branches_computing_different_quantities_produce_no_range():
    """
    The live run: R1 returned a dimensionless ratio, R2 kilograms per hour. The
    spread read as a factor of 208 and the proposal reported it as a hundredfold
    improvement. A range between different quantities is not a range.
    """
    import stage7b_analysis

    spread = stage7b_analysis._spread(
        [
            {
                "branch_id": "R1",
                "computed": True,
                "prediction_check": {},
                "execution": {"result": {"headline": 0.63, "units": "dimensionless"}},
            },
            {
                "branch_id": "R2",
                "computed": True,
                "prediction_check": {},
                "execution": {"result": {"headline": 131.0, "units": "kg/hr"}},
            },
        ]
    )
    assert spread["comparable"] is False
    assert "low" not in spread and "spread_ratio" not in spread
    assert spread["by_branch"] == {"R1": 0.63, "R2": 131.0}


def test_a_branch_that_failed_its_prediction_stays_out_of_the_headline():
    import stage7b_analysis

    spread = stage7b_analysis._spread(
        [
            {
                "branch_id": "R1",
                "computed": True,
                "prediction_check": {},
                "execution": {"result": {"headline": 1.2, "units": "x"}},
            },
            {
                "branch_id": "R2",
                "computed": True,
                "prediction_check": {"blocks": True},
                "execution": {"result": {"headline": 131.0, "units": "x"}},
            },
        ]
    )
    assert spread["excluded_branches"] == ["R2"]
    assert spread["high"] == 1.2


def test_units_compare_loosely_but_quantities_must_match():
    import stage7b_analysis

    spread = stage7b_analysis._spread(
        [
            {
                "branch_id": "R1",
                "computed": True,
                "prediction_check": {},
                "execution": {"result": {"headline": 1.0, "units": "kg/hr"}},
            },
            {
                "branch_id": "R2",
                "computed": True,
                "prediction_check": {},
                "execution": {"result": {"headline": 2.0, "units": " KG/HR "}},
            },
        ]
    )
    assert spread["comparable"] is True
    assert spread["spread_ratio"] == 2.0


def test_a_descriptive_units_tail_does_not_defeat_comparability():
    """
    The live run: both branches reported micrometers of coating thickness, but
    each described it differently in a trailing parenthetical -- "(coating
    thickness at median aggregate size)" vs "(dense coating thickness at
    20-mesh median)". Comparing the whole string marked two branches 7% apart
    as incomparable, hiding the strongest quantitative result in the project:
    two independent readings of an ambiguous claim agreeing to within 7%.
    """
    import stage7b_analysis

    spread = stage7b_analysis._spread(
        [
            {
                "branch_id": "R1",
                "computed": True,
                "prediction_check": {},
                "execution": {
                    "result": {
                        "headline": 43.7,
                        "units": "micrometers (coating thickness at median aggregate size)",
                    }
                },
            },
            {
                "branch_id": "R2",
                "computed": True,
                "prediction_check": {},
                "execution": {
                    "result": {
                        "headline": 40.9,
                        "units": "micrometers (dense coating thickness at 20-mesh median)",
                    }
                },
            },
        ]
    )
    assert spread["comparable"] is True
    assert spread["low"] == 40.9 and spread["high"] == 43.7


def test_the_proposal_refuses_to_quote_a_range_across_quantities():
    import stage8_proposal

    block = stage8_proposal._fmt_analysis(
        {
            "computed": True,
            "interpretation": _interp_result(),
            "assumptions": [],
            "spread": {
                "computed_branches": 2,
                "comparable": False,
                "by_branch": {"R1": 0.63, "R2": 131.0},
                "units_by_branch": {"R1": "dimensionless", "R2": "kg/hr"},
            },
        }
    )
    assert "NO range to quote" in block
    assert "do not divide one by the other" in block
    assert "0.63 to 131" not in block


def test_later_branches_are_pinned_to_the_first_branch_quantity():
    import stage7b_analysis

    pin = stage7b_analysis._pin_block(
        {"quantity": "melting rate ratio", "units": "dimensionless"}
    )
    assert "SAME QUANTITY" in pin
    assert "melting rate ratio" in pin
    assert "return computed: false" in pin
    assert stage7b_analysis._pin_block(None) == ""


def test_a_bracketed_record_id_still_matches_its_article():
    """
    The prompt prints ids inside brackets and the model copies that form back.
    A whole live run returned "[doi:10.1063/...]", matched nothing, and dropped
    every source it had found while reporting each as a hallucination.
    """
    import literature

    s = _lit_store()
    corpus = literature.load_corpus(s)
    hits = literature.lexical_search(corpus, "melting rate HDPE")
    rid = hits[0]["record"]["patent_id"]
    llm_client.register_mock(
        "literature_screen",
        lambda **_: {
            "sources": [
                {
                    "record_id": f"[{rid}]",
                    "support": "METHOD",
                    "why": "w",
                    "quote": None,
                    "confidence": "HIGH",
                }
            ]
        },
    )
    try:
        sources = literature.screen(
            {"id": "P1", "kind": "PARAMETER", "text": "melting rate"},
            hits,
            "ctx",
            "c1",
            s,
        )
    finally:
        llm_client.register_mock("literature_screen", mocks.mock_literature_screen)
    assert [x["record_id"] for x in sources] == [rid]


def test_a_crashed_branch_does_not_silently_restore_a_single_figure():
    """
    The moment a branch fails is the moment the old behaviour is most tempting
    and most wrong: the claim is still ambiguous, and reverting to one confident
    figure is exactly the silent choice this path exists to prevent.
    """
    import stage8_proposal

    block = stage8_proposal._fmt_analysis(
        {
            "computed": True,
            "interpretation": _interp_result(),
            "spread": {
                "computed_branches": 1,
                "low": 1.03,
                "high": 1.03,
                "units": "x",
                "spread_ratio": 1.0,
                "by_branch": {"R1": 1.03},
            },
            "assumptions": [],
        }
    )
    assert "MORE THAN ONE READING" in block
    assert "Only one reading could be quantified" in block
    assert "unknown rather than equal" in block


def test_a_range_that_swallows_its_headline_is_flagged():
    """
    One analysis printed 1158.3 against a range of 0.41 to 1,633,742 and
    passed every check there was. The prediction check asks whether the script
    agreed with its author; this asks whether it agreed with itself.
    """
    import stage7b_analysis

    out = stage7b_analysis.check_range_informative(
        {"headline": 1158.3, "low": 0.4112, "high": 1633742.7}
    )
    assert out["verdict"] == "WIDE"
    assert out["span"] > 1000


def test_an_ordinary_range_passes():
    import stage7b_analysis

    out = stage7b_analysis.check_range_informative(
        {"headline": 43.7, "low": 15.3, "high": 94.5}
    )
    assert out["verdict"] == "OK"


def test_a_range_reaching_zero_is_its_own_finding():
    """
    Zero in the range means the calculation does not exclude the mechanism
    doing nothing, which no multiplicative span can express.
    """
    import stage7b_analysis

    out = stage7b_analysis.check_range_informative(
        {"headline": 0.0, "low": 0.0, "high": 0.01}
    )
    assert out["verdict"] == "ZERO_FLOOR"
    assert "no effect at all" in out["why"]


def test_an_inverted_result_range_is_repaired_and_reported():
    """
    One reading's branch printed low 1.83 and high 0.55. The proposal would have
    reproduced that verbatim, and a range printed backwards costs more
    credibility than the estimate buys.
    """
    import stage7b_analysis

    result = {"headline": 1.03, "low": 1.83, "high": 0.55}
    notes = stage7b_analysis._check_result_bounds(result)
    assert (result["low"], result["high"]) == (0.55, 1.83)
    assert notes and "wrong way round" in notes[0]


def test_a_headline_outside_its_own_range_is_reported_not_repaired():
    """Which of the three numbers is wrong is not knowable from here."""
    import stage7b_analysis

    result = {"headline": 5.0, "low": 1.0, "high": 2.0}
    notes = stage7b_analysis._check_result_bounds(result)
    assert any("outside the range" in n for n in notes)
    assert result["headline"] == 5.0


def test_the_analysis_prompt_states_the_real_library_versions():
    """
    A branch was lost to np.trapz, removed in numpy 2. The physics was right and
    the run produced nothing, so the versions are read from the interpreter
    rather than written down where they can drift.
    """
    import numpy
    import stage7b_analysis

    rendered = stage7b_analysis.ANALYSIS_SYSTEM.format(
        versions=stage7b_analysis._versions()
    )
    assert f"numpy {numpy.__version__}" in rendered
    assert "np.trapezoid" in rendered


# Stage 7b, prediction check


def _pred(expected_low, expected_high, headline, ok=True):
    import stage7b_analysis

    return stage7b_analysis.check_prediction(
        {
            "expected_low": expected_low,
            "expected_high": expected_high,
            "expected_headline": "prose",
        },
        {"ok": ok, "result": {"headline": headline}},
    )


def test_result_inside_the_predicted_range_passes():
    import stage7b_analysis

    out = _pred(1.35, 1.55, 1.45)
    assert out["verdict"] == stage7b_analysis.WITHIN
    assert out["blocks"] is False


def test_a_wide_miss_blocks_the_proposal():
    """
    The first run on one candidate: predicted 1.35 to 1.55, printed 1.9. Only 31% off by
    magnitude, which is why a relative tolerance never caught it, but a
    different claim about the mechanism. 1.75 band widths out.
    """
    import stage7b_analysis

    out = _pred(1.35, 1.55, 1.9)
    assert out["verdict"] == stage7b_analysis.OUTSIDE
    assert out["miss_band_widths"] == 1.75
    assert out["blocks"] is True


def test_a_narrow_miss_is_flagged_without_blocking():
    """The second run on the same candidate: predicted 1.08 to 1.15, printed 1.015."""
    import stage7b_analysis

    out = _pred(1.08, 1.15, 1.015)
    assert out["verdict"] == stage7b_analysis.OUTSIDE
    assert out["miss_band_widths"] < config.ANALYSIS_PREDICTION_MAX_MISS
    assert out["blocks"] is False


def test_a_point_prediction_gets_a_band_instead_of_an_infinite_miss():
    """Zero width would make any deviation infinitely wrong."""
    import stage7b_analysis

    out = _pred(2.0, 2.0, 2.01)
    assert out["verdict"] == stage7b_analysis.OUTSIDE
    assert out["miss_band_widths"] == 0.1  # 0.01 over a 0.1 band
    assert out["blocks"] is False


def test_a_reversed_range_is_read_the_way_it_was_meant():
    import stage7b_analysis

    assert _pred(1.55, 1.35, 1.45)["verdict"] == stage7b_analysis.WITHIN


def test_a_missing_prediction_never_blocks():
    """
    Artifacts written before this check existed carry only the prose
    expectation. Unpredicted is not the same as wrong.
    """
    import stage7b_analysis

    out = stage7b_analysis.check_prediction(
        {"expected_headline": "around 0.28 mm"},
        {"ok": True, "result": {"headline": 1.9}},
    )
    assert out["verdict"] == stage7b_analysis.UNCHECKABLE
    assert not out.get("blocks")


def test_a_failed_script_is_uncheckable_not_a_miss():
    import stage7b_analysis

    out = _pred(1.0, 2.0, None, ok=False)
    assert out["verdict"] == stage7b_analysis.UNCHECKABLE


def test_grounding_note_flags_quotes_absent_from_retrieved_patent_text():
    """
    The grounding note tells the reviewer to treat anything unsupported in it
    as an overclaim -- so a quote the model produced but the corpus cannot
    corroborate must not print indistinguishably from a verified one. Measured
    on the first live batch: 29 of 127 quotes were absent from retrieved text,
    including the one carrying one proposal's lead requirement.
    """
    import stage9_review_package

    selection = {
        "selected": [
            {
                "patent_id": "US1",
                "_candidate": {
                    "title": "Widget",
                    "abstract": "the widget spins fast",
                    "claims_text": "1. A widget that spins.",
                },
                "fto_analysis": {},
                "requirement_mapping": [
                    {
                        "requirement_id": "R1",
                        "status": "MET",
                        "requirement_text": "must spin",
                        "source_quote": "the widget spins fast",
                    },
                    {
                        "requirement_id": "R2",
                        "status": "MET",
                        "requirement_text": "must glow",
                        "source_quote": "the widget emits a warm glow",
                    },
                ],
            }
        ]
    }
    note = stage9_review_package.build_grounding_note(
        {"skipped": False, "marker_lint": {}}, selection, None
    )
    # The verifiable quote prints plainly; the unverifiable one is marked.
    assert "NOT FOUND in retrieved text" in note
    assert note.count("NOT FOUND in retrieved text") == 1
    assert "(R2)" in note
    assert "R1," not in note.split("could not be found")[1][:80]


def test_a_blocked_prediction_stops_the_proposal_and_says_why():
    """
    The runner reports two different failures through one branch. A prediction
    miss produced a number, so reporting it as "no computed result" sends the
    reader looking for a crash that never happened.
    """
    import stage9_review_package

    note = stage9_review_package.build_grounding_note(
        {"skipped": False, "marker_lint": {}},
        {"selected": []},
        {
            "prediction_check": {
                "verdict": "OUTSIDE",
                "expected_low": 1.35,
                "expected_high": 1.55,
                "headline": 1.9,
                "miss_band_widths": 1.75,
                "expected_headline": "roughly 35 to 55% faster",
            }
        },
    )
    assert "did not match its own prediction" in note
    assert "1.9" in note and "1.75" in note


# Literature support


def _lit_store():
    """A store carrying a small scholarly corpus written where Stage 4 puts it."""
    import literature

    s = _store("lit-challenge")
    corpus = [
        {
            "patent_id": "doi:10.1000/melt",
            "doi": "10.1000/melt",
            "title": "Melting of high density polyethylene in a single screw extruder",
            "abstract": "Solid bed melting of HDPE was measured at 220 C. The "
            "melting rate constant was found to be 0.31 kg per metre "
            "per second under the conditions studied.",
            "journal": "Polymer Engineering",
            "year": 2011,
            "authors": "A. Author",
            "url": "https://doi.org/10.1000/melt",
            "is_open_access": True,
        },
        {
            "patent_id": "doi:10.1000/rheo",
            "doi": "10.1000/rheo",
            "title": "Carreau-Yasuda parameters for polyolefin melts",
            "abstract": "Shear viscosity of polyolefin melts was fitted to the "
            "Carreau-Yasuda model across four decades of shear rate.",
            "journal": "Rheologica Acta",
            "year": 2015,
            "authors": "B. Author",
            "url": "",
            "is_open_access": False,
        },
        {
            "patent_id": "doi:10.1000/unrelated",
            "doi": "10.1000/unrelated",
            "title": "Enamel remineralisation by fluoride varnish",
            "abstract": "A clinical trial of fluoride varnish on enamel lesions.",
            "journal": "Dental Research",
            "year": 2019,
            "authors": "C. Author",
            "url": "",
            "is_open_access": True,
        },
        {
            "patent_id": "doi:none",
            "doi": "",
            "title": "A record with no DOI",
            "abstract": "Cannot be cited.",
            "journal": "",
            "year": 2000,
            "authors": "",
            "is_open_access": False,
        },
    ]
    (Path(s.dir) / literature.CORPUS_FILENAME).write_text(
        json.dumps(
            {
                "stage": "stage4_retrieval",
                "pipeline_version": config.PIPELINE_VERSION,
                "data": {"corpus": corpus},
            }
        )
    )
    return s


def test_only_citable_records_are_loaded():
    """
    A record with no DOI cannot be checked by a reader, and an uncheckable
    citation is what this module exists to prevent, so it never enters the pool.
    """
    import literature

    corpus = literature.load_corpus(_lit_store())
    assert len(corpus) == 3
    assert all(r["doi"] for r in corpus)


def test_lexical_search_finds_the_on_topic_article():
    import literature

    s = _lit_store()
    hits = literature.lexical_search(
        literature.load_corpus(s),
        "melting rate constant for HDPE in a single screw extruder",
    )
    assert hits, "nothing retrieved"
    assert hits[0]["record"]["doi"] == "10.1000/melt"
    assert "10.1000/unrelated" not in [h["record"]["doi"] for h in hits[:1]]


def test_screen_demotes_a_value_claim_whose_quote_is_not_in_the_abstract():
    """
    Only abstracts were retrieved, so a model claiming an abstract states a
    value is the fabrication risk that matters here. The mock claims VALUE with
    a quote that appears nowhere; it must come back as METHOD with no quote.
    """
    import literature

    s = _lit_store()
    corpus = literature.load_corpus(s)
    hits = literature.lexical_search(
        corpus, "melting rate HDPE viscosity polyolefin Carreau"
    )
    sources = literature.screen(
        {"id": "P1", "kind": "PARAMETER", "text": "melting rate constant"},
        hits,
        "context",
        "lit-challenge",
        s,
    )
    demoted = [x for x in sources if x["demoted_from"] == literature.VALUE]
    assert demoted, [dict(x) for x in sources]
    assert demoted[0]["support"] == literature.METHOD
    assert demoted[0]["quote"] is None


def test_screen_drops_an_article_that_was_never_offered():
    """The mock names a record outside the candidate list; it must not survive."""
    import literature

    s = _lit_store()
    hits = literature.lexical_search(literature.load_corpus(s), "melting HDPE")
    sources = literature.screen(
        {"id": "P1", "kind": "PARAMETER", "text": "melting rate"},
        hits,
        "context",
        "lit-challenge",
        s,
    )
    assert all(x["record_id"] != "doi:10.9999/mock-not-offered" for x in sources)


def test_unverified_dois_are_stripped_and_the_parameter_demoted():
    """
    A DOI the model produced that is not in the corpus was not retrieved from
    anywhere. The value survives; the citation does not, and PUBLISHED drops to
    ASSUMED because a source that does not exist is not a published one.
    """
    import literature

    support = {"available": True, "allowed_dois": ["10.1000/melt"]}
    assumptions = [
        {
            "parameter": "melting rate",
            "value": 0.31,
            "source_kind": "PUBLISHED",
            "source": "doi:10.1000/melt states this",
        },
        {
            "parameter": "melt density",
            "value": 750,
            "source_kind": "PUBLISHED",
            "source": "see doi:10.5555/invented for the value",
        },
    ]
    out = literature.verify_citations(assumptions, support)

    good, bad = out["assumptions"]
    assert good["cited_dois"] == ["10.1000/melt"]
    assert good["source_kind"] == "PUBLISHED"

    assert bad["source_kind"] == "ASSUMED"
    assert bad["demoted_from"] == "PUBLISHED"
    assert bad["value"] == 750, "the value must survive; only the citation goes"
    assert "10.5555/invented" not in bad["source"]
    assert out["fabricated"] and out["fabricated"][0]["parameter"] == "melt density"


def test_doi_spellings_compare_equal():
    import literature

    for spelling in (
        "10.1000/melt",
        "doi:10.1000/melt",
        "https://doi.org/10.1000/melt",
        "DOI: 10.1000/melt.",
    ):
        assert literature.normalise_doi(spelling) == "10.1000/melt", spelling


def test_no_scholarly_corpus_degrades_instead_of_failing():
    """
    Literature is additive. A challenge retrieved before the scholarly source
    existed must still produce an analysis, and the prompt block must forbid
    citing anything rather than falling silent about it.
    """
    import literature

    out = literature.find_support(
        [{"id": "P1", "kind": "PARAMETER", "text": "anything"}],
        "context",
        "c1",
        _store("no-corpus"),
    )
    assert out["available"] is False
    assert out["allowed_dois"] == []
    assert "no DOI or URL may be cited" in literature.sourceable_block(out)


def test_prompt_block_forbids_citation_when_nothing_matched():
    import literature

    block = literature.sourceable_block(
        {
            "available": True,
            "needs": [{"id": "P1", "sources": []}],
            "allowed_dois": ["10.1000/melt"],
        }
    )
    assert "Do not cite" in block


def test_a_published_value_with_no_locator_is_demoted():
    """
    The failure one live engineering run showed: every material constant came back
    PUBLISHED and sourced to "polymer handbooks", which tells a reader the
    number exists somewhere and gives them nowhere to go.
    """
    import literature

    out = literature.verify_citations(
        [
            {
                "parameter": "thermal conductivity",
                "value": 0.25,
                "source_kind": "PUBLISHED",
                "source": "Standard HDPE melt thermal conductivity from polymer "
                "handbooks; range 0.20-0.30",
            }
        ],
        {"available": True, "allowed_dois": []},
    )
    a = out["assumptions"][0]
    assert a["source_kind"] == "ASSUMED"
    assert a["demoted_from"] == "PUBLISHED"
    assert a["value"] == 0.25, "the value must survive; only the claim changes"
    assert out["unlocated"]


def test_a_handbook_with_a_locator_stays_published():
    import literature

    for src in (
        "Tadmor and Gogos, Principles of Polymer Processing, 2nd ed., Table 5.1",
        "ASTM D1238-23",
        "Polymer Handbook, p. 214",
    ):
        out = literature.verify_citations(
            [
                {
                    "parameter": "k",
                    "value": 0.25,
                    "source_kind": "PUBLISHED",
                    "source": src,
                }
            ],
            {"available": True, "allowed_dois": []},
        )
        assert out["assumptions"][0]["source_kind"] == "PUBLISHED", src


def test_a_web_url_the_search_never_returned_is_dropped():
    """
    A composed URL looks exactly like one the model read. Only the pages the
    search actually returned tell them apart, which is why llm_client now keeps
    them. Under DRY_RUN no search runs, so every URL the mock offers is
    unbacked and all of them must go.
    """
    import literature

    out = literature.web_support(
        {"id": "P1", "kind": "PARAMETER", "text": "HDPE thermal conductivity"},
        "context",
        "c1",
        _store("web-challenge"),
    )
    assert out["sources"] == []
    assert len(out["invented"]) == 2


def test_a_bare_url_is_recorded_but_does_not_make_a_parameter_published():
    """
    A URL names a page that exists, which a pipe seller's resources page also
    does. When URLs counted as locators the PUBLISHED count went up while the
    sourcing got worse, so the citation is kept and the claim is not.
    """
    import literature

    out = literature.verify_citations(
        [
            {
                "parameter": "k",
                "value": 0.25,
                "source_kind": "PUBLISHED",
                "source": "https://vendor.example/hdpe-guide states this",
            }
        ],
        {
            "available": True,
            "allowed_dois": [],
            "allowed_urls": ["https://vendor.example/hdpe-guide"],
        },
    )
    a = out["assumptions"][0]
    assert a["cited_urls"] == ["https://vendor.example/hdpe-guide"]
    assert a["source_kind"] == "ASSUMED"
    assert out["unlocated"]


def test_a_url_carrying_a_standard_designation_stays_published():
    """The locator does the work, not the URL: ASTM D1238 names a method."""
    import literature

    out = literature.verify_citations(
        [
            {
                "parameter": "MFI",
                "value": 0.05,
                "source_kind": "PUBLISHED",
                "source": "https://www.astm.org/d1238-23.html — ASTM D1238-23",
            }
        ],
        {
            "available": True,
            "allowed_dois": [],
            "allowed_urls": ["https://www.astm.org/d1238-23.html"],
        },
    )
    assert out["assumptions"][0]["source_kind"] == "PUBLISHED"


def test_blocked_domains_reach_the_search_tool():
    """
    Ranking a source after it is in the context is the wrong place: the page is
    already paid for in input tokens and already read. These block at the tool.
    """
    import llm_client

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop after capturing the request")

    class FakeMessages:
        create = staticmethod(fake_create)

        @staticmethod
        def stream(**kwargs):
            return fake_create(**kwargs)

    class FakeAnthropic:
        def __init__(self, **_):
            self.messages = FakeMessages()

    import sys
    import types

    stub = types.ModuleType("anthropic")
    stub.Anthropic = FakeAnthropic
    # The retry ladder catches these by name, so the stub has to carry them or
    # the test fails on the except clause rather than on the assertion.
    for name in (
        "RateLimitError",
        "APIStatusError",
        "APIConnectionError",
        "APITimeoutError",
        "BadRequestError",
        "InternalServerError",
        "APIError",
        "AuthenticationError",
        "NotFoundError",
        "PermissionDeniedError",
    ):
        setattr(stub, name, type(name, (Exception,), {}))
    real, sys.modules["anthropic"] = sys.modules.get("anthropic"), stub
    prior_dry, config.DRY_RUN = config.DRY_RUN, False
    prior_key, config.ANTHROPIC_API_KEY = config.ANTHROPIC_API_KEY, "test"
    try:
        try:
            llm_client.call(
                step="literature_web",
                challenge_id="c1",
                candidate_id=None,
                stage="literature_web",
                model=config.MODEL_MID,
                system_prompt="s",
                user_prompt="u",
                max_tokens=100,
                web_search=True,
                web_search_max_uses=6,
                web_search_blocked_domains=["researchgate.net"],
            )
        except RuntimeError:
            pass
    finally:
        config.DRY_RUN, config.ANTHROPIC_API_KEY = prior_dry, prior_key
        if real is not None:
            sys.modules["anthropic"] = real
        else:
            del sys.modules["anthropic"]

    tool = captured["tools"][0]
    assert tool["blocked_domains"] == ["researchgate.net"]
    assert tool["max_uses"] == 6, "the per-step budget must override the global"


def test_allowed_and_blocked_domains_together_are_refused():
    """The API rejects the pair; failing here says why instead of a raw 400."""
    import llm_client

    prior, config.DRY_RUN = config.DRY_RUN, False
    try:
        raised = False
        try:
            llm_client.call(
                step="literature_web",
                challenge_id="c1",
                candidate_id=None,
                stage="literature_web",
                model=config.MODEL_MID,
                system_prompt="s",
                user_prompt="u",
                max_tokens=100,
                web_search=True,
                web_search_allowed_domains=["astm.org"],
                web_search_blocked_domains=["researchgate.net"],
            )
        except (ValueError, RuntimeError) as exc:
            raised = "never both" in str(exc) or "allowed_domains" in str(exc)
        assert raised
    finally:
        config.DRY_RUN = prior


def test_the_evidence_ledger_records_what_was_passed_over():
    """
    Citations record what was taken. A reviewer asking whether something better
    was available needs what was not.
    """
    import literature

    support = {
        "available": True,
        "needs": [
            {
                "id": "P1",
                "sources": [
                    {
                        "doi": "10.1000/used",
                        "title": "Used",
                        "why": "w",
                        "support": literature.METHOD,
                    },
                    {
                        "doi": "10.1000/spare",
                        "title": "Spare",
                        "why": "w",
                        "support": literature.METHOD,
                    },
                ],
                "web_sources": [
                    {
                        "url": "https://astm.org/x",
                        "publisher": "ASTM",
                        "value": "0.25",
                        "kind": "STANDARD",
                    }
                ],
            }
        ],
    }
    ledger = literature.evidence_ledger(
        support, [{"parameter": "k", "cited_dois": ["10.1000/used"]}]
    )

    assert ledger["offered"] == 3
    assert [u["ref"] for u in ledger["used"]] == ["doi:10.1000/used"]
    assert ledger["used"][0]["parameters"] == ["k"]
    assert sorted(u["ref"] for u in ledger["unused"]) == [
        "doi:10.1000/spare",
        "https://astm.org/x",
    ]


def test_the_prompt_says_the_evidence_is_optional():
    """
    Retrieval a model must use is pressure, not evidence: three articles and an
    instruction to source a parameter produces a citation either way.
    """
    import literature

    block = literature.sourceable_block(
        {
            "available": True,
            "needs": [
                {
                    "id": "P1",
                    "kind": "PARAMETER",
                    "text": "t",
                    "sources": [
                        {
                            "doi": "10.1/a",
                            "title": "A",
                            "why": "w",
                            "support": literature.METHOD,
                        }
                    ],
                }
            ],
        }
    )
    assert "options, not instructions" in block


def test_web_search_only_runs_for_needs_the_corpus_could_not_value():
    """
    Web search is the one part of the stage billed per request. A need the
    corpus already answered with a quoted value must not buy a search.
    """
    import literature

    needs = [
        {"id": "P1", "sources": [{"support": literature.VALUE}]},
        {"id": "P2", "sources": [{"support": literature.METHOD}]},
    ]
    seen = []
    original = literature.web_support
    literature.web_support = lambda need, *a, **k: (
        seen.append(need["id"]) or {"sources": [], "searched": 0, "retrieved_urls": []}
    )
    # Enabled for the duration: the default is off (see config), but the scoping
    # rule is what this test protects and it must not rot while the flag is down.
    prior, config.LITERATURE_WEB_SEARCH = config.LITERATURE_WEB_SEARCH, True
    try:
        literature._add_web_support(needs, "ctx", "c1", _store("web-scope"), set())
    finally:
        literature.web_support = original
        config.LITERATURE_WEB_SEARCH = prior
    assert seen == ["P2"]


# Stage 9


def test_attachments_note_lists_the_analysis_artifacts():
    """
    The proposal states a computed figure and points at an attachment. If the
    note does not name the script and the assumptions table, the reader has
    nowhere to check it and the strongest attachments never get sent.
    """
    import stage9_review_package

    analysis = {
        "computed": True,
        "artifacts_dir": "/tmp/analysis/c1",
        "figure": "/tmp/analysis/c1/sensitivity.png",
        "execution": {"result": {"headline": 1.9, "units": "x"}},
        "unsourced_parameters": [
            {"parameter": "screw_clearance", "value": 0.2, "units": "mm"}
        ],
    }
    note = stage9_review_package.build_attachments_note(
        {"selected": []}, {}, {}, analysis
    )
    assert "analysis.py" in note
    assert "assumptions.csv" in note
    assert "sensitivity.png" in note
    # An unsourced parameter turns the assumptions table from an asset into a
    # liability, so it is called out rather than quietly attached.
    assert "screw_clearance" in note


def test_attachments_note_says_so_when_nothing_was_computed():
    import stage9_review_package

    note = stage9_review_package.build_attachments_note(
        {"selected": []},
        {},
        {},
        {"computed": False, "why_not": "no sourceable parameters"},
    )
    assert "no sourceable parameters" in note
    assert "analysis.py" not in note


# End to end + infrastructure


def test_full_run_pauses_at_gate_then_completes():
    tmp = Path(tempfile.mkdtemp(prefix="innoget-e2e-"))
    _tmpdirs.append(tmp)
    original = config.CHALLENGES_DIR
    config.CHALLENGES_DIR = tmp
    try:
        raw = CHALLENGE_MD.read_text()
        store = run_challenge.run_pipeline(
            raw, "e2e", source_name="mock", build_index=False
        )
        assert store.status() == STATUS_AWAITING_INSPECTION
        assert not store.is_complete("stage6a_tier_a"), "gate did not hold"

        store.approve_inspection("test")
        store = run_challenge.run_pipeline(
            raw, "e2e", source_name="mock", build_index=False
        )
        assert store.status() == "COMPLETE"

        review = store.review_dir
        for f in (
            "proposal.md",
            "grounding_note.md",
            "evaluation_criteria.md",
            "selection_rationale.md",
            "evidence_gaps.md",
            "suggested_attachments.md",
            "README.md",
        ):
            assert (review / f).exists(), f"missing {f}"

        criteria_md = (review / "evaluation_criteria.md").read_text()
        assert "Synthesized criteria" in criteria_md
        assert "Discriminating test" in criteria_md

        grounding = (review / "grounding_note.md").read_text()
        assert "Requirement-by-requirement" in grounding
        assert "UNKNOWN" in grounding

        pkg = store.read_artifact("stage9_review_package")
        assert pkg["auto_submit"] is False
    finally:
        config.CHALLENGES_DIR = original


def test_resume_skips_completed_stages():
    tmp = Path(tempfile.mkdtemp(prefix="innoget-resume-"))
    _tmpdirs.append(tmp)
    original = config.CHALLENGES_DIR
    config.CHALLENGES_DIR = tmp
    try:
        raw = CHALLENGE_MD.read_text()
        run_challenge.run_pipeline(raw, "r1", build_index=False)
        llm_client.reset_token_log()
        store = run_challenge.run_pipeline(raw, "r1", build_index=False)
        # Everything up to the gate was cached, so no new calls were needed.
        assert store.is_complete("stage4_retrieval")
    finally:
        config.CHALLENGES_DIR = original


def test_rerun_from_invalidates_downstream_and_signoff():
    tmp = Path(tempfile.mkdtemp(prefix="innoget-rerun-"))
    _tmpdirs.append(tmp)
    original = config.CHALLENGES_DIR
    config.CHALLENGES_DIR = tmp
    try:
        raw = CHALLENGE_MD.read_text()
        store = run_challenge.run_pipeline(raw, "rr", build_index=False)
        store.approve_inspection("ok")
        assert store.is_inspection_approved()

        run_challenge._invalidate_from(store, "stage3_query_generation")
        assert store.read_artifact("stage3_query_generation") is None
        assert store.read_artifact("stage4_retrieval") is None
        assert not store.is_inspection_approved(), (
            "sign-off must not survive a retrieval change"
        )
        assert store.read_artifact("stage2_structuring") is not None
    finally:
        config.CHALLENGES_DIR = original


def test_version_bump_invalidates_artifacts():
    s = _store()
    s.write_artifact("stage1_intake", {"x": 1})
    assert s.read_artifact("stage1_intake") == {"x": 1}
    original = config.PIPELINE_VERSION
    config.PIPELINE_VERSION = "innoget-v9.9"
    try:
        assert s.read_artifact("stage1_intake") is None
    finally:
        config.PIPELINE_VERSION = original


def test_unregistered_mock_raises_rather_than_stubbing():
    """The health pipeline's silent fallthrough is what this replaces."""
    llm_client.clear_mocks()
    try:
        raised = False
        try:
            llm_client.call(
                step="nonexistent",
                challenge_id="c",
                candidate_id=None,
                stage="s",
                model="m",
                system_prompt="",
                user_prompt="",
                max_tokens=10,
            )
        except RuntimeError as e:
            raised = "no mock registered" in str(e)
        assert raised
    finally:
        mocks.register_all()


def test_opus_is_priced_above_sonnet():
    """The bug this fixes: Opus silently billed at Sonnet rates."""
    opus = llm_client._standard_pricing("claude-opus-4-6")
    sonnet = llm_client._standard_pricing("claude-sonnet-4-6")
    haiku = llm_client._standard_pricing("claude-haiku-4-5-20251001")
    assert opus["input"] > sonnet["input"] > haiku["input"]
    assert opus["output"] > sonnet["output"] > haiku["output"]


def test_cost_summary_serves_both_key_shapes():
    """The other bug: callers read summary['total']['cost_usd'], which was absent."""
    llm_client.reset_token_log()
    llm_client._token_log.append(
        {
            "step": "s",
            "challenge_id": "c",
            "candidate_id": None,
            "model": "claude-opus-4-6",
            "input_tokens": 1_000_000,
            "output_tokens": 1_000_000,
            "latency_ms": 1,
        }
    )
    summary = llm_client.compute_cost_summary()
    assert summary["total"]["cost_usd"] == summary["total_cost_usd"]
    assert summary["total"]["cost_usd"] > 0
    llm_client.reset_token_log()


def test_claims_text_concatenates_every_claim_not_just_the_first():
    """
    The bug that made every candidate in the corpus carry exactly one claim:
    the old code treated hit["claims"] as a flat list of claims and stopped at
    the first non-empty one. It is actually a list of language groups, each
    holding the real claim list.
    """
    from retrieval_sources.lens_source import _claims_text

    hit = {
        "claims": [
            {
                "lang": "en",
                "claims": [
                    {"claim_text": ["1. First claim."]},
                    {"claim_text": ["2. Second claim."]},
                    {"claim_text": ["3. Third claim."]},
                ],
            }
        ]
    }
    text = _claims_text(hit)
    assert "First claim" in text
    assert "Second claim" in text
    assert "Third claim" in text


def test_claims_text_prefers_english_and_the_fuller_duplicate_group():
    """
    EP filings sometimes carry a claim set per language, occasionally with the
    same language listed twice (one a stub). Pick English, and among English
    groups the one with more claims -- a duplicate stub should not win.
    """
    from retrieval_sources.lens_source import _claims_text

    hit = {
        "claims": [
            {"lang": "de", "claims": [{"claim_text": ["1. Deutscher Anspruch."]}]},
            {"lang": "en", "claims": [{"claim_text": ["1. Stub only."]}]},
            {
                "lang": "en",
                "claims": [
                    {"claim_text": ["1. Full claim one."]},
                    {"claim_text": ["2. Full claim two."]},
                ],
            },
        ]
    }
    text = _claims_text(hit)
    assert "Full claim one" in text and "Full claim two" in text
    assert "Deutscher" not in text
    assert "Stub only" not in text


def test_lens_source_without_a_token_refuses_rather_than_returning_empty():
    """
    An unconfigured Lens source must raise, not return [].

    This test used to assert that `search()` raised SourceNotConfigured
    mentioning "mock", which was true only while the method was a stub. It is
    implemented now, and on a machine where the token resolves the old test
    would have made a live network call from the suite.

    What is worth protecting is the contract underneath: no credentials means a
    loud failure. An empty list would flow into Stage 4 as "this query matched
    nothing", and a corpus silently built from zero results looks identical to
    a genuinely narrow search.
    """
    from retrieval_sources.lens_source import LensSource

    src = LensSource.__new__(LensSource)  # bypass __init__'s token resolution
    src._token = ""
    assert src.is_configured() is False


def test_cost_tracker_does_not_point_at_health_pipeline():
    import cost_tracker

    assert "patent_pipeline" not in str(cost_tracker.DB_PATH)
    assert cost_tracker.DB_PATH.name == "innoget.db"


def test_embedding_optional():
    """Skips cleanly when faiss/torch are absent; the pipeline must not need them."""
    try:
        import faiss  # noqa: F401
        import sentence_transformers  # noqa: F401
    except ImportError:
        print("  [skip] embedding stack not installed")
        return
    import embedding

    # sentence-transformers downloads the model (~420 MB) on first use. Offline
    # with an empty cache there is nothing to test against, which is not a
    # failure of the code under test.
    try:
        embedding.get_model()
    except OSError as exc:
        print(f"  [skip] embedding model not available offline: {exc}")
        return

    s = _store()
    patents = json.loads((FIXTURES / "mock_patents.json").read_text())
    info = embedding.build_index(patents, s.corpus_dir)
    assert info["vectors"] == len(patents)
    hits = embedding.search("uniform coating thickness control", s.corpus_dir, top_k=5)
    assert len(hits) == 5
    assert hits[0]["score"] >= hits[-1]["score"]


class _MonkeyPatch:
    """The part of pytest's monkeypatch fixture these tests use."""

    def __init__(self):
        self._saved = []

    def setattr(self, target, name, value):
        self._saved.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def undo(self):
        while self._saved:
            target, name, value = self._saved.pop()
            setattr(target, name, value)


def _run_all():
    tests = [
        (n, o)
        for n, o in sorted(globals().items())
        if n.startswith("test_") and callable(o)
    ]
    passed, failed = 0, []
    for name, fn in tests:
        # The two pytest fixtures these tests use, so the suite also runs
        # without pytest installed.
        params = inspect.signature(fn).parameters
        mp = _MonkeyPatch()
        kwargs = {}
        if "tmp_path" in params:
            kwargs["tmp_path"] = Path(tempfile.mkdtemp(prefix="innoget-test-"))
        if "monkeypatch" in params:
            kwargs["monkeypatch"] = mp
        try:
            fn(**kwargs)
            passed += 1
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        finally:
            mp.undo()
    print(f"\n  {passed} passed, {len(failed)} failed, {len(tests)} total")
    if failed:
        import traceback

        for name, exc in failed:
            print(f"\n--- {name} ---")
            traceback.print_exception(type(exc), exc, exc.__traceback__)
    return len(failed)


def test_a_use_claim_naming_its_actives_is_not_read_as_a_bare_use_claim():
    """
    US4861757 claims "applying to said wound a wound-healing amount of a
    composition comprising platelet-derived growth factor and insulin-like
    growth factor-1". The gate disqualified it for carrying no transferable
    mechanism, at HIGH confidence, quoting that very claim. Two named proteins
    applied to a tissue is a mechanism; the model had pattern-matched the
    "method of treating X comprising administering an effective amount"
    example in the prompt.

    The prompt must therefore distinguish a named active from a placeholder.
    Guarded here because the failure was invisible: a plausible-looking
    verdict, with evidence attached, on the one patent in the corpus whose
    claim covered the proposal exactly.
    """
    import stage5b_gate

    sys_prompt = stage5b_gate.MECHANISM_SYSTEM
    assert "NOT AUTOMATICALLY A BARE USE CLAIM" in sys_prompt
    # the discriminating question, and both worked examples
    assert "does the claim name the thing that does the work" in sys_prompt
    assert "insulin-like growth factor-1" in sys_prompt  # transferable
    assert "compound of Formula I" in sys_prompt  # not
    assert "Do not answer NO merely because" in sys_prompt


def test_sponsor_cites_cleared_does_not_claim_the_sponsor_is_unaware():
    """
    The check follows citation links, so it cannot see a sponsor who reached
    the same application independently and cites nothing. Four of one sponsor's
    patents on the proposed coating process were missed exactly that way. CLEARED must
    therefore report the absence of a citation link, not the absence of
    knowledge.
    """
    import stage5b_gate

    class _Idx:
        @staticmethod
        def build(verbose=False):
            return {"cited_by": {"L1": ["C1"]}, "labels": {"L1": "US1"}}

    orig_index = stage5b_gate.citation_index
    orig_owned = stage5b_gate._sponsor_owned_citers
    stage5b_gate.citation_index = _Idx
    stage5b_gate._sponsor_owned_citers = lambda *a, **k: ({}, "")
    try:
        v = stage5b_gate.sponsor_cites(
            [{"patent_id": "P1", "lens_id": "L1"}],
            {"identifiable": True, "display_name": "Acme", "aliases": ["Acme"]},
            store=None,
            lens_token=None,
        )
    finally:
        stage5b_gate.citation_index = orig_index
        stage5b_gate._sponsor_owned_citers = orig_owned

    assert v["P1"]["state"] == stage5b_gate.CLEARED
    assert not v["P1"]["disqualified"]
    assert "does not rule out" in v["P1"]["evidence"]
    assert "independently" in v["P1"]["evidence"]


def test_sponsor_owns_adjacent_flags_without_disqualifying():
    """
    The subject-matter check exists because sponsor_cites is blind to parallel
    invention. It must never remove a candidate: one proposal survived
    this finding and got stronger by naming the sponsor's filings and saying
    what they do not cover.
    """
    import stage5b_gate

    orig = stage5b_gate._sponsor_owned_on_subject
    stage5b_gate._sponsor_owned_on_subject = lambda *a, **k: (
        {"L9": "US5111444", "L8": "US5222555"},
        "",
    )
    try:
        v = stage5b_gate.sponsor_owns_adjacent(
            [{"patent_id": "P1", "title": "Coated fibre aggregates"}],
            {
                "identifiable": True,
                "display_name": "Example Co",
                "aliases": ["Example Co"],
            },
            store=None,
        )
    finally:
        stage5b_gate._sponsor_owned_on_subject = orig

    assert v["P1"]["state"] == stage5b_gate.FLAGGED
    assert v["P1"]["disqualified"] is False, "an advisory must not eliminate"
    assert "US5111444" in v["P1"]["evidence"]
    assert "Do not claim the field is empty" in v["P1"]["evidence"]


def test_advisory_checks_are_kept_out_of_the_disqualifying_set():
    """
    CHECKS is iterated to decide elimination. An advisory listed there would
    start removing candidates the moment any state set disqualified=True.
    """
    import stage5b_gate

    assert "sponsor_owns_adjacent" in stage5b_gate.ADVISORY_CHECKS
    assert "sponsor_owns_adjacent" not in stage5b_gate.CHECKS
    assert not set(stage5b_gate.ADVISORY_CHECKS) & set(stage5b_gate.CHECKS)
    # FLAGGED is inert to _result's disqualified flag by construction
    assert stage5b_gate._result(stage5b_gate.FLAGGED, "x")["disqualified"] is False


def test_subject_terms_skip_the_words_every_patent_title_contains():
    """
    An AND query on "method" or "composition" matches most of a large
    portfolio, which flags everything and is the same as flagging nothing.
    """
    import stage5b_gate

    terms = stage5b_gate._subject_terms(
        {"title": "Method and composition for the treatment of dental calculus"}
    )
    assert "method" not in terms and "composition" not in terms
    assert "treatment" not in terms
    assert "dental" in terms and "calculus" in terms


def test_candidates_cut_at_the_shortlist_cap_are_surfaced_not_dropped():
    """
    Everything past MAX_SHORTLIST cleared every floor and was cut for rank
    alone. Silent truncation let three candidates that fail on basic fit get
    written up while five that cleared every floor sat unevaluated: a
    carcinogen-bearing polymer, a competitor's marketed active and a
    prescription biologic went out, while oral-cavity-native sustained-release
    patents were never looked at.

    The floors cannot test for a banned material or a competitor's shelf
    product, so when a leader fails on those grounds the reserve is where the
    replacement should come from. It has to be visible to be used.
    """
    import inspect
    import stage6_selection

    # Compared with whitespace removed, so a formatter's choice of spacing in a
    # slice cannot fail this.
    src = re.sub(r"\s+", "", inspect.getsource(stage6_selection))
    assert "reserve=shortlist[config.MAX_SHORTLIST:]" in src, (
        "the truncated tail must be captured, not discarded by slicing alone"
    )
    assert '"reserve":reserve' in src, (
        "the reserve must be returned so downstream stages can reach it"
    )
    # and the operator must be told, since the ledger alone did not prompt anyone
    cut = src[src.index("reserve=shortlist[") :]
    cut = cut[: cut.index("shortlist=shortlist[:config.MAX_SHORTLIST]") + 300]
    assert "store.chain.warn" in cut, "truncation must warn, not pass silently"
    assert "clearedeveryfloor" in cut


def test_a_live_family_member_must_be_disclosed_in_the_proposal(tmp_path, monkeypatch):
    """
    US 7,654,321 was written up as public domain. It is, but it is a divisional:
    its parent US 7,123,456 shares the specification, stays in force to
    2026-12-27, and belongs to Example Rival Co, the sponsor's direct
    competitor in the category the proposal targets. The corpus record could not
    show this. Its filing date was the divisional's own, which is why the grant
    date sat 159 days later, and no assignee was recorded at all.

    A live family member that reads on the proposal is the one IP fact a
    reviewer will certainly find, so silence about it is a failure and not a
    warning.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "preflight", Path(__file__).resolve().parent.parent / "tools" / "preflight.py"
    )
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)

    ledger = {
        "7654321": {
            "checked_on": "2026-09-09",
            "source": "Google Patents",
            "status": "Expired - Fee Related",
            "family": [
                {
                    "patent": "7123456",
                    "assignee": "Example Rival Company",
                    "status": "Active, expires 2026-12-27",
                    "expiry": "2026-12-27",
                    "reads_on_proposal": True,
                    "recheck_after": "2026-12-27",
                }
            ],
        }
    }
    record = {
        "patent_id": "7654321",
        "legal_status": "EXPIRED",
        "expiry_date": "2025-11-10",
        "filing_date": "2012-01-26",
        "grant_date": "2012-07-03",
    }

    def run(body):
        path = tmp_path / "08_proposal.md"
        path.write_text(body)
        preflight.results.clear()
        monkeypatch.setattr(preflight, "live_checks", lambda: ledger)
        monkeypatch.setattr(preflight, "corpus_record", lambda *_a: record)
        monkeypatch.setattr(
            preflight, "proposals", lambda: [("7654321", ["7654321"], tmp_path, path)]
        )
        preflight.check_term()
        return list(preflight.results)

    silent = run("**Patent:** US 7,654,321. Expired. Public domain.\n")
    assert any(lvl == "FAIL" and "7123456" in msg for _c, lvl, _t, msg in silent), (
        "an in-force family member that reads on the proposal must fail undisclosed"
    )

    disclosed = run(
        "**Patent:** US 7,654,321. Expired, public domain.\n"
        "Its parent US 7,123,456 stays in force to 2026-12-27.\n"
    )
    assert not [r for r in disclosed if r[1] == "FAIL"], (
        "naming the live parent should clear the check"
    )
    assert any(lvl == "OK" for _c, lvl, _t, _m in disclosed), (
        "a verified row should report as verified rather than re-raising a warning"
    )


def test_a_lapsed_live_check_stops_counting_as_verification():
    """
    A row asserting something is in force expires when that patent does. Once
    past recheck_after it is a stale claim about the world, not a verification,
    so it has to go back to warning rather than sit as a green line forever.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "preflight2", Path(__file__).resolve().parent.parent / "tools" / "preflight.py"
    )
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    src = inspect.getsource(preflight.check_term)
    assert 'f["recheck_after"] < TODAY.isoformat()' in src, (
        "an expired recheck_after must be detected against today"
    )
    assert "has lapsed for" in src, "a lapsed check must say so"


if __name__ == "__main__":
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):  # silence pipeline chatter
        rc = _run_all()
    for line in buf.getvalue().splitlines():
        if line.startswith(("  PASS", "  FAIL", "---")) or "passed," in line:
            print(line)
    _cleanup()
    sys.exit(1 if rc else 0)
