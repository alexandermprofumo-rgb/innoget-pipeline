"""Runs stages 1 to 9 for one challenge, checkpointing after each so a run can stop at
the Stage 5 gate and resume after a person signs off.

Usage:
    python3 run_challenge.py --challenge tests/fixtures/challenge_tempura.md --dry-run
    python3 run_challenge.py --approve-inspection tempura-batter-uniformity
    python3 run_challenge.py --resume tempura-batter-uniformity
    python3 run_challenge.py --resume <challenge_id> --rerun-from stage3_query_generation
    python3 run_challenge.py --list
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
import cost_tracker
import llm_client
import step9_logger
import challenge_store
from challenge_store import (
    ChallengeStore,
    STATUS_AWAITING_INSPECTION,
    STATUS_BLOCKED,
    STATUS_COMPLETE,
    STATUS_DECLINED,
    slugify,
)

import stage1_intake
import stage2_structuring
import stage3_query_generation
import stage4_retrieval
import stage5_inspection
import stage5b_gate
import stage6_selection
import near_miss_ledger
import stage7_final_selection
import stage7b_analysis
import stage8_proposal
import stage9_review_package

STAGE_ORDER = [
    "stage1_intake",
    "stage2_structuring",
    "stage2b_requirements",
    "stage3_query_generation",
    "stage4_retrieval",
    "stage5_inspection",
    "stage5b_gate",
    "stage6a_tier_a",
    "stage6b_tier_b",
    "stage6c_tier_c",
    "stage7_final_selection",
    "stage7b_analysis",
    "near_miss_ledger",
    "stage8_proposal",
    "stage9_review_package",
]


def run_pipeline(
    raw_text: str,
    challenge_id: str,
    source_name: str = "mock",
    source=None,
    rerun_from: str | None = None,
    build_index: bool = True,
) -> ChallengeStore:
    store = ChallengeStore(challenge_id)

    if rerun_from:
        _invalidate_from(store, rerun_from)

    print(f"\n{'=' * 74}")
    print(f"  {challenge_id}")
    print(
        f"  source={source_name}  mode={'DRY RUN' if config.DRY_RUN else 'LIVE'}  "
        f"version={config.PIPELINE_VERSION}"
    )
    print(f"{'=' * 74}\n")

    # Stage 1
    intake = store.read_artifact("stage1_intake")
    if intake is None:
        intake = stage1_intake.run(raw_text, challenge_id, store)
        store.write_artifact("stage1_intake", intake)
    else:
        print("  [skip] stage1_intake (cached)")

    if intake["fit_screen"]["decision"] == stage1_intake.DECISION_DECLINE:
        store.set_status(STATUS_DECLINED, decline_reason=intake["fit_screen"]["reason"])
        print(f"\n  DECLINED: {intake['fit_screen']['reason']}\n")
        return store

    # Stage 2
    structured = store.read_artifact("stage2_structuring")
    if structured is None:
        structured = stage2_structuring.run(intake, challenge_id, store)
        store.write_artifact("stage2_structuring", structured)
    else:
        print("  [skip] stage2_structuring (cached)")

    parsed = intake["parsed"]

    # Stage 2b: requirement annotation
    # Merged into `structured` in memory so every downstream stage sees the
    # binding constraint and the DELIVERABLE tags without knowing this stage
    # exists. Kept as a separate artifact so it can be regenerated without
    # touching Stage 2's ids, which Stage 3's queries already refer to.
    annotations = store.read_artifact("stage2b_requirements")
    if annotations is None:
        annotations = stage2_structuring.annotate_requirements(
            structured, parsed, challenge_id, store
        )
        store.write_artifact("stage2b_requirements", annotations)
    else:
        print("  [skip] stage2b_requirements (cached)")
    structured = stage2_structuring.merge_annotations(structured, annotations)

    # Stage 3
    queries = store.read_artifact("stage3_query_generation")
    if queries is None:
        queries = stage3_query_generation.run(structured, parsed, challenge_id, store)
        store.write_artifact("stage3_query_generation", queries)
    else:
        print("  [skip] stage3_query_generation (cached)")

    # Stage 4
    retrieval = store.read_artifact("stage4_retrieval")
    if retrieval is None:
        retrieval = stage4_retrieval.run(
            queries,
            challenge_id,
            store,
            source_name=source_name,
            source=source,
            build_index=build_index,
        )
        store.write_artifact("stage4_retrieval", retrieval)
    else:
        print("  [skip] stage4_retrieval (cached)")

    # Stage 5
    inspection = store.read_artifact("stage5_inspection")
    if inspection is None:
        inspection = stage5_inspection.run(retrieval, queries, challenge_id, store)
        store.write_artifact("stage5_inspection", inspection)
    else:
        print("  [skip] stage5_inspection (cached)")

    if not stage5_inspection.gate(store):
        print("\n  PAUSED at the inspection gate.")
        print(f"  Read:    {store.dir / '05_inspection_report.md'}")
        print(
            f"  Approve: python3 run_challenge.py --approve-inspection {challenge_id}"
        )
        print(f"  Resume:  python3 run_challenge.py --resume {challenge_id}\n")
        print(store.chain.summary())
        return store

    # Stage 6
    tier_a = store.read_artifact("stage6a_tier_a")
    if tier_a is None:
        criteria = stage6_selection.synthesize_criteria(
            structured, queries, parsed, challenge_id, store
        )
        tier_a = stage6_selection.run_tier_a(
            retrieval["corpus"], criteria, structured, parsed, challenge_id, store
        )
        store.write_artifact("stage6a_tier_a", tier_a)
    else:
        print("  [skip] stage6a_tier_a (cached)")

    # Stage 5b: hard disqualification gate
    # Runs here rather than before Tier A because it only needs to judge the
    # survivors, and its per-candidate checks are the expensive ones.
    gate = store.read_artifact("stage5b_gate")
    if gate is None:
        gate = stage5b_gate.run(
            tier_a, challenge_id, store, lens_token=config.LENS_API_KEY
        )
        store.write_artifact("stage5b_gate", gate)
    else:
        print("  [skip] stage5b_gate (cached)")

    # The gate's whole purpose: what it disqualifies must not be ranked. Until
    # this line existed the verdicts were written, read by the ledger, and
    # ignored by the ranking, so disqualified candidates were shortlisted,
    # deep-evaluated and proposed -- including patents the sponsor already cites.
    ranking_input = tier_a
    if config.GATE_FILTERS_RANKING and gate.get("cleared") is not None:
        cleared = gate["cleared"]
        dropped = len(tier_a.get("survivors") or []) - len(cleared)
        if not cleared:
            store.chain.warn(
                "stage5b_gate",
                "every Tier A survivor was disqualified; nothing reaches "
                "ranking. That is a finding about the corpus, not an error",
            )
        elif dropped:
            store.chain.log(
                "stage5b_gate",
                f"{dropped} disqualified candidate(s) removed from "
                f"ranking; {len(cleared)} go forward",
            )
        ranking_input = {**tier_a, "survivors": cleared}

    tier_b = store.read_artifact("stage6b_tier_b")
    if tier_b is None:
        tier_b = stage6_selection.run_tier_b(
            ranking_input, structured, queries, parsed, challenge_id, store
        )
        store.write_artifact("stage6b_tier_b", tier_b)
    else:
        print("  [skip] stage6b_tier_b (cached)")

    tier_c = store.read_artifact("stage6c_tier_c")
    if tier_c is None:
        tier_c = stage6_selection.run_tier_c(
            tier_b,
            structured,
            queries,
            parsed,
            challenge_id,
            store,
            tier_a=ranking_input,
        )
        store.write_artifact("stage6c_tier_c", tier_c)
    else:
        print("  [skip] stage6c_tier_c (cached)")

    # Stage 7
    selection = store.read_artifact("stage7_final_selection")
    if selection is None:
        selection = stage7_final_selection.run(
            tier_c, tier_b, tier_a, challenge_id, store
        )

        # Backfill: the deep-evaluation cap should not decide the outcome on its
        # own. When everything evaluated is disqualified, the next candidates
        # down get a look before the challenge is written off, one challenge
        # ended with no submission while the patent that had previously carried
        # its proposal sat one rank below the cut, unevaluated.
        rounds = 0
        while (
            selection.get("no_viable_candidate")
            and rounds < config.TIER_C_BACKFILL_ROUNDS
        ):
            done = {e.get("patent_id") for e in tier_c.get("evaluations") or []}
            store.chain.log(
                "stage6c_tier_c",
                f"every one of {len(done)} deep-evaluated candidate(s) was "
                f"disqualified; backfilling round {rounds + 1}",
            )
            more = stage6_selection.run_tier_c(
                tier_b,
                structured,
                queries,
                parsed,
                challenge_id,
                store,
                tier_a=ranking_input,
                exclude_ids=done,
            )
            if not more.get("evaluations"):
                store.chain.log(
                    "stage6c_tier_c",
                    "nothing left to evaluate; the shortlist is exhausted",
                )
                break
            tier_c["evaluations"] = (tier_c.get("evaluations") or []) + more[
                "evaluations"
            ]
            store.write_artifact("stage6c_tier_c", tier_c)
            selection = stage7_final_selection.run(
                tier_c, tier_b, tier_a, challenge_id, store
            )
            rounds += 1

        store.write_artifact("stage7_final_selection", selection)
    else:
        print("  [skip] stage7_final_selection (cached)")

    # Near-miss ledger
    # Built whatever the outcome. On a challenge where the gate and the
    # computability floor leave nothing to submit, this is the run's only
    # result, so it must not be conditional on a proposal existing.
    ledger = store.read_artifact("near_miss_ledger")
    if ledger is None:
        ledger = near_miss_ledger.build(
            store.read_artifact("stage5b_gate"),
            tier_b,
            selection,
            survivors=tier_a.get("survivors"),
            store=store,
        )
        store.write_artifact("near_miss_ledger", ledger)
        store.write_text("07c_near_misses.md", near_miss_ledger.render(ledger))
    else:
        print("  [skip] near_miss_ledger (cached)")

    # Stage 7b: original analysis
    analysis = store.read_artifact("stage7b_analysis")
    if analysis is None:
        analysis = stage7b_analysis.run(
            selection, structured, parsed, challenge_id, store
        )
        store.write_artifact("stage7b_analysis", analysis)
    else:
        print("  [skip] stage7b_analysis (cached)")

    # A proposal whose evaluation section is a list of unknowns asks the sponsor
    # to fund the work that would have made it a proposal. If no number survived,
    # stop here rather than letting Stage 8 fall back to prose.
    if config.ANALYSIS_BLOCKS_PROPOSAL and analysis.get("blocks_proposal"):
        # Two different failures reach here and the reason has to say which.
        # A prediction miss produced a number; it is just a number the analysis
        # itself contradicts, and reporting that as "no computed result" sends
        # the reader looking for a crash that never happened.
        pred = analysis.get("prediction_check") or {}
        if pred.get("blocks"):
            outcome = "NO_SUBMISSION_PREDICTION_MISS"
            why = (
                f"the script printed {pred.get('headline')} but the analysis "
                f"predicted {pred.get('expected_low')} to "
                f"{pred.get('expected_high')}"
            )
            headline = "NO SUBMISSION — the result contradicts its own prediction."
        else:
            outcome = "NO_SUBMISSION_NO_ANALYSIS"
            why = analysis.get("why_not") or "analysis failed"
            headline = "NO SUBMISSION — no computed result."

        store.chain.warn(
            "run_challenge",
            f"{why}; Stage 8 skipped. The near-miss ledger records what was found",
        )
        print(f"\n  {headline} {why}")
        print(f"  Near misses: {store.dir / '07c_near_misses.md'}\n")
        print(store.chain.summary())
        store.set_status(STATUS_COMPLETE, outcome=outcome)
        return store

    # Stage 8
    proposal = store.read_artifact("stage8_proposal")
    if proposal is None:
        # Novelty for the selected candidate. Passed explicitly because
        # _fmt_novelty falls back to "not measurable" when it is absent, which
        # reads in the draft as a decision about the data rather than as a
        # missing argument, the first live run declined a non-obviousness
        # claim it in fact had the numbers to make.
        sel_novelty = None
        if selection.get("selected"):
            import novelty as novelty_mod

            sel_id = selection["selected"][0].get("patent_id")
            gate_art = store.read_artifact("stage5b_gate") or {}
            pool = gate_art.get("cleared") or tier_a.get("survivors") or []
            sel_novelty = novelty_mod.annotate(
                pool, sponsor_cites=gate_art.get("sponsor_cites")
            )["candidates"].get(sel_id)

        proposal = stage8_proposal.run(
            selection,
            structured,
            queries,
            parsed,
            challenge_id,
            store,
            analysis=analysis,
            novelty=sel_novelty,
        )
        store.write_artifact("stage8_proposal", proposal)
    else:
        print("  [skip] stage8_proposal (cached)")

    # Stage 9
    package = store.read_artifact("stage9_review_package")
    if package is None:
        package = stage9_review_package.run(
            proposal,
            selection,
            tier_a,
            tier_b,
            retrieval,
            queries,
            structured,
            parsed,
            intake,
            challenge_id,
            store,
            ledger=ledger,
            analysis=analysis,
        )
        store.write_artifact("stage9_review_package", package)
    else:
        print("  [skip] stage9_review_package (cached)")

    store.set_status(STATUS_COMPLETE)

    print(f"\n{store.chain.summary()}\n")
    print(f"  Review package: {store.review_dir}")
    print("  Nothing was submitted. Review, edit, submit by hand.\n")
    return store


def _invalidate_from(store: ChallengeStore, stage: str) -> None:
    """Delete this stage's artifact and every stage after it."""
    if stage not in STAGE_ORDER:
        raise SystemExit(f"Unknown stage {stage!r}. One of: {STAGE_ORDER}")
    idx = STAGE_ORDER.index(stage)
    state = store.load_state()
    for s in STAGE_ORDER[idx:]:
        path = store.artifact_path(s)
        if path.exists():
            path.unlink()
            print(f"  [invalidated] {s}")
        if s in state.get("completed_stages", []):
            state["completed_stages"].remove(s)
    # Re-running retrieval or earlier means the inspection sign-off no longer
    # applies to what a human actually looked at.
    if idx <= STAGE_ORDER.index("stage5_inspection") and store.signoff_path.exists():
        store.signoff_path.unlink()
        print("  [invalidated] inspection sign-off (retrieval changed)")
    store.save_state(state)


def main() -> None:
    ap = argparse.ArgumentParser(description="Innoget proposal pipeline")
    ap.add_argument(
        "--challenge", type=Path, help="Path to a challenge text/markdown file"
    )
    ap.add_argument("--challenge-id", help="Override the derived challenge id")
    ap.add_argument(
        "--source",
        default="mock",
        help="Patent source: mock, lens or lens-scholarly (default: mock)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Use registered mock LLM responses, no API cost",
    )
    ap.add_argument(
        "--no-index",
        action="store_true",
        help="Skip FAISS build (rank fusion ordering instead)",
    )
    ap.add_argument(
        "--resume", metavar="CHALLENGE_ID", help="Resume a paused or partial run"
    )
    ap.add_argument(
        "--approve-inspection",
        metavar="CHALLENGE_ID",
        help="Record human sign-off on the Stage 5 gate",
    )
    ap.add_argument("--note", default="", help="Note to store with the sign-off")
    ap.add_argument(
        "--rerun-from",
        metavar="STAGE",
        help="Invalidate this stage and everything after it",
    )
    ap.add_argument("--list", action="store_true", help="List known challenges")
    args = ap.parse_args()

    if args.list:
        for c in challenge_store.list_challenges():
            print(
                f"  {c['challenge_id']:<45} {c.get('status', '?'):<22} "
                f"{len(c.get('completed_stages', []))}/{len(STAGE_ORDER)} stages"
            )
        return

    if args.approve_inspection:
        store = ChallengeStore(args.approve_inspection)
        store.approve_inspection(args.note)
        print(f"  Inspection approved for {args.approve_inspection}.")
        print(f"  Resume: python3 run_challenge.py --resume {args.approve_inspection}")
        return

    if args.dry_run:
        config.DRY_RUN = True
    if config.DRY_RUN:
        import mocks

        mocks.register_all()

    cost_tracker.ensure_schema()
    step9_logger.init_logger(config.PIPELINE_LOG_JSONL)
    llm_client.reset_token_log()

    if args.resume:
        challenge_id = args.resume
        store = ChallengeStore(challenge_id)
        src = store.load_state().get("source_text_path")
        if not src or not Path(src).exists():
            raise SystemExit(
                f"Cannot resume {challenge_id}: original challenge text not found. "
                f"Re-run with --challenge <file> --challenge-id {challenge_id}."
            )
        raw_text = Path(src).read_text()
    elif args.challenge:
        if not args.challenge.exists():
            raise SystemExit(f"Challenge file not found: {args.challenge}")
        raw_text = args.challenge.read_text()
        challenge_id = args.challenge_id or slugify(
            stage1_intake.parse_challenge(raw_text).get("title", "")
        )
        store = ChallengeStore(challenge_id)
        state = store.load_state()
        state["source_text_path"] = str(args.challenge.resolve())
        store.save_state(state)
    else:
        ap.error(
            "one of --challenge, --resume, --approve-inspection, --list is required"
        )

    store = run_pipeline(
        raw_text,
        challenge_id,
        source_name=args.source,
        rerun_from=args.rerun_from,
        build_index=not args.no_index,
    )

    cost = llm_client.compute_cost_summary()
    if cost["total"]["calls"]:
        print(
            f"  LLM calls: {cost['total']['calls']}  "
            f"cost: ${cost['total']['cost_usd']:.4f}  "
            f"({cost['total']['input_tokens']:,} in / "
            f"{cost['total']['output_tokens']:,} out)"
        )
        for step, s in cost["by_step"].items():
            print(
                f"    {step:<28} {s['calls']:>3} calls  ${s['cost_usd']:.4f}  "
                f"({s['model']})"
            )

    # Distinct exit codes so an unattended caller can tell these apart:
    #   0 = ran to completion   2 = parked for sign-off   3 = blocked, needs a fix
    if store.status() == STATUS_BLOCKED:
        state = store.load_state()
        print(
            f"\n  BLOCKED: {state.get('blocking_flags', 'see 05_inspection_report.md')}\n"
        )
        sys.exit(3)
    if store.status() == STATUS_AWAITING_INSPECTION:
        sys.exit(2)


if __name__ == "__main__":
    main()
