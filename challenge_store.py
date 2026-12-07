"""Stores each challenge's artifacts in its own folder and records completed stages so a
run can stop and resume.

The health pipeline checkpointed at need level into a shared outputs/ directory
and cached LLM verdicts in a global evaluated_pairs table. This fork keeps each
challenge fully self-contained under challenges/{challenge_id}/ so a corpus and
its downstream artifacts can be re-inspected as a unit, which is what Stage 5's
human gate needs.

Resume semantics: each stage writes one artifact and records itself in
state.json. Re-running skips stages whose artifact exists and whose
pipeline_version still matches. Stage 5 can park the run in AWAITING_INSPECTION,
and a later run picks up from there once a human signs off.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from quality_chain import QualityChainLog

STAGE_ARTIFACTS = {
    "stage1_intake": "01_intake.json",
    "stage2_structuring": "02_structured.json",
    "stage2b_requirements": "02b_requirements.json",
    "stage3_query_generation": "03_queries.json",
    "stage4_retrieval": "04_corpus.json",
    "stage5_inspection": "05_inspection.json",
    "stage5b_gate": "05b_gate.json",
    "stage6a_tier_a": "06a_tier_a.json",
    "stage6b_tier_b": "06b_tier_b.json",
    "stage6c_tier_c": "06c_tier_c.json",
    "stage7_final_selection": "07_selection.json",
    "near_miss_ledger": "07c_near_misses.json",
    "stage7b_analysis": "07b_analysis.json",
    "stage8_proposal": "08_proposal.json",
    "stage9_review_package": "09_review_package.json",
}

# Per-stage schema versions.
#
# Artifacts used to be keyed on the global PIPELINE_VERSION alone, so bumping it
# to reflect a Stage 6 prompt change also invalidated Stage 4, and Stage 4 is
# 16,210 patents retrieved against a monthly Lens quota with a few hundred
# requests left. Re-running it to pick up a selection change would have been
# both wasteful and, once the key expires, unrepeatable.
#
# An artifact is stale when EITHER the global version or its own stage version
# has moved, so selection stages can be invalidated without touching retrieval.
# Bump a stage's entry when its output SHAPE or the prompt that produced it
# changes in a way that makes the cached artifact wrong to reuse.
#
# Getting this wrong is silent, not loud. The first full run after the Tier B,
# Stage 7 and Stage 8 rewrites reported "[skip] (cached)" for all three and
# reused pre-rewrite output, so the new selection routing and the new proposal
# prompt never executed and the run looked like a success. Bump the version in
# the same commit that changes the stage.
STAGE_VERSIONS = {
    "stage1_intake": 1,
    "stage2_structuring": 1,
    "stage2b_requirements": 1,
    "stage3_query_generation": 1,
    "stage4_retrieval": 1,
    "stage5_inspection": 1,
    "stage5b_gate": 2,
    "stage6a_tier_a": 1,
    "stage6b_tier_b": 3,
    "stage6c_tier_c": 3,
    "stage7_final_selection": 3,
    "near_miss_ledger": 2,
    "stage7b_analysis": 12,
    "stage8_proposal": 12,
    "stage9_review_package": 9,
}

STATUS_RUNNING = "RUNNING"
STATUS_AWAITING_INSPECTION = "AWAITING_INSPECTION"
STATUS_DECLINED = "DECLINED"
STATUS_COMPLETE = "COMPLETE"
# A blocking Stage 5 flag is not the same as "parked for a human to look".
# Without a status of its own, a run whose corpus came back empty stayed
# RUNNING, exited 0, and was indistinguishable from success to a batch driver.
STATUS_BLOCKED = "BLOCKED"


def slugify(text: str, max_len: int = 60) -> str:
    """
    Stable directory id for a challenge title.

    Plain truncation is not safe: two challenges from one sponsor shared their first
    60 characters, collapsed to one id, and the second silently reused the
    first's cached stages and corpus. Titles longer than the limit therefore
    carry a short digest of the full string so distinct titles stay distinct.
    """
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    if not s:
        return "challenge"
    if len(s) <= max_len:
        return s
    digest = hashlib.sha1(s.encode()).hexdigest()[:6]
    return f"{s[: max_len - 7].rstrip('-')}-{digest}"


class ChallengeStore:
    def __init__(self, challenge_id: str, base_dir: Path | None = None):
        self.challenge_id = challenge_id
        base = base_dir or config.CHALLENGES_DIR
        self.dir = Path(base) / challenge_id
        self.corpus_dir = self.dir / "corpus"
        self.review_dir = self.dir / "review"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chain = QualityChainLog(self.dir / "quality_chain.jsonl")

    @property
    def state_path(self) -> Path:
        return self.dir / "state.json"

    def artifact_path(self, stage: str) -> Path:
        if stage not in STAGE_ARTIFACTS:
            raise KeyError(f"Unknown stage: {stage}")
        return self.dir / STAGE_ARTIFACTS[stage]

    # state
    def load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {
            "challenge_id": self.challenge_id,
            "pipeline_version": config.PIPELINE_VERSION,
            "status": STATUS_RUNNING,
            "completed_stages": [],
            "created_at": _now(),
        }

    def save_state(self, state: dict) -> None:
        state["updated_at"] = _now()
        self.state_path.write_text(json.dumps(state, indent=2))

    def set_status(self, status: str, **extra) -> None:
        state = self.load_state()
        state["status"] = status
        state.update(extra)
        self.save_state(state)

    def status(self) -> str:
        return self.load_state().get("status", STATUS_RUNNING)

    # artifacts
    def write_artifact(self, stage: str, data: Any) -> Path:
        path = self.artifact_path(stage)
        payload = {
            "stage": stage,
            "pipeline_version": config.PIPELINE_VERSION,
            "stage_version": STAGE_VERSIONS.get(stage, 1),
            "written_at": _now(),
            "data": data,
        }
        path.write_text(json.dumps(payload, indent=2))

        state = self.load_state()
        if stage not in state["completed_stages"]:
            state["completed_stages"].append(stage)
        self.save_state(state)
        return path

    def read_artifact(self, stage: str) -> Any | None:
        """
        Return the stage's data, or None if absent or version-stale.

        Stale means either version moved. Artifacts written before per-stage
        versioning existed carry no `stage_version`; they are treated as v1,
        which is correct, v1 is what they were.
        """
        path = self.artifact_path(stage)
        if not path.exists():
            return None
        payload = json.loads(path.read_text())
        if payload.get("pipeline_version") != config.PIPELINE_VERSION:
            return None
        if payload.get("stage_version", 1) != STAGE_VERSIONS.get(stage, 1):
            return None
        return payload.get("data")

    def is_complete(self, stage: str) -> bool:
        return self.read_artifact(stage) is not None

    def require(self, stage: str) -> Any:
        data = self.read_artifact(stage)
        if data is None:
            raise RuntimeError(
                f"{self.challenge_id}: stage {stage} has not run (or its artifact "
                f"predates {config.PIPELINE_VERSION}). Run it first."
            )
        return data

    def write_text(self, relpath: str, text: str) -> Path:
        path = self.dir / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    # inspection sign-off
    @property
    def signoff_path(self) -> Path:
        return self.dir / "INSPECTION_APPROVED"

    def is_inspection_approved(self) -> bool:
        return self.signoff_path.exists()

    def approve_inspection(self, note: str = "") -> None:
        self.signoff_path.write_text(f"approved_at: {_now()}\nnote: {note}\n")
        self.set_status(STATUS_RUNNING, inspection_approved_at=_now())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_challenges(base_dir: Path | None = None) -> list[dict]:
    base = Path(base_dir or config.CHALLENGES_DIR)
    out = []
    for d in sorted(base.iterdir()) if base.exists() else []:
        state_file = d / "state.json"
        if state_file.is_file():
            out.append(json.loads(state_file.read_text()))
    return out
