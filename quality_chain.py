"""Defines the three quality-chain layers, ceiling, selection and presentation, that
every log event is tagged with.

The pipeline fails in a fixed order:

    1. CEILING      — query generation sets the ceiling of what is available
    2. SELECTION    — how well we pick from what retrieval returned
    3. PRESENTATION, how well we present the pick

Bad queries cannot be fixed by good selection; good selection cannot be fixed
by good proposal writing. Every stage declares which layer it belongs to, every
log line carries it, and the run summary reports per-layer health. When a
proposal comes out weak, this is what tells you which layer to go fix.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

CEILING = "CEILING"
SELECTION = "SELECTION"
PRESENTATION = "PRESENTATION"

# Ordered worst-first: a problem at an earlier layer dominates later ones.
LAYER_ORDER = [CEILING, SELECTION, PRESENTATION]

# Which layer each stage belongs to. Stages 1 and 2 are INTAKE, they gate and
# structure but do not themselves set the ceiling.
INTAKE = "INTAKE"

STAGE_LAYER = {
    "stage1_intake": INTAKE,
    "stage2_structuring": INTAKE,
    "stage3_query_generation": CEILING,
    "stage4_retrieval": CEILING,
    "stage5_inspection": CEILING,
    "stage6a_tier_a": SELECTION,
    "stage6b_tier_b": SELECTION,
    "stage6c_tier_c": SELECTION,
    "stage7_final_selection": SELECTION,
    "stage8_proposal": PRESENTATION,
    "stage9_review_package": PRESENTATION,
}


def layer_for(stage: str) -> str:
    return STAGE_LAYER.get(stage, INTAKE)


@dataclass
class ChainEvent:
    stage: str
    layer: str
    level: str  # INFO | WARN
    message: str
    detail: dict = field(default_factory=dict)
    at: str = ""


class QualityChainLog:
    """Append-only per-challenge log, grouped by layer for the run summary."""

    def __init__(self, path: Path):
        self.path = path
        self.events: list[ChainEvent] = []

    def log(self, stage: str, message: str, level: str = "INFO", **detail) -> None:
        ev = ChainEvent(
            stage=stage,
            layer=layer_for(stage),
            level=level,
            message=message,
            detail=detail,
            at=datetime.now(timezone.utc).isoformat(),
        )
        self.events.append(ev)
        prefix = f"[{ev.layer:<12}] [{stage}]"
        marker = "WARN " if level == "WARN" else ""
        print(f"  {prefix} {marker}{message}")
        self._append(ev)

    def warn(self, stage: str, message: str, **detail) -> None:
        self.log(stage, message, level="WARN", **detail)

    def _append(self, ev: ChainEvent) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(ev)) + "\n")

    def warnings_by_layer(self) -> dict[str, list[ChainEvent]]:
        out: dict[str, list[ChainEvent]] = {}
        for ev in self.events:
            if ev.level == "WARN":
                out.setdefault(ev.layer, []).append(ev)
        return out

    def summary(self) -> str:
        """Per-layer health, worst-first. Read top-down: fix the first thing."""
        warns = self.warnings_by_layer()
        lines = ["Quality chain (fix in this order — earlier layers dominate):"]
        for layer in LAYER_ORDER:
            layer_warns = warns.get(layer, [])
            if layer_warns:
                lines.append(f"  {layer:<12} {len(layer_warns)} warning(s)")
                for w in layer_warns:
                    lines.append(f"               - [{w.stage}] {w.message}")
            else:
                lines.append(f"  {layer:<12} clean")
        return "\n".join(lines)
