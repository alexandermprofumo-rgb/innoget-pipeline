"""Deterministic, fixture-driven patent source so the whole pipeline can run and be
tested without a patent API.

Lets the whole pipeline run and be asserted on without any patent API. It is
fixture-driven rather than random, so tests can make real claims about
behaviour: which queries hit, which far-domain reaches come back empty, whether
dedupe kept provenance from every query that found a patent.

Matching is a simple token overlap between the query and each fixture patent's
text plus its declared `match_terms`. Crude on purpose, the point is exercising
the pipeline's logic, not simulating a search engine.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .base import PatentSource, PatentRecord

FIXTURE_DIR = Path(__file__).parent.parent / "tests" / "fixtures"
DEFAULT_FIXTURE = FIXTURE_DIR / "mock_patents.json"

_STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "for",
    "and",
    "or",
    "to",
    "in",
    "at",
    "on",
    "with",
    "by",
    "from",
    "as",
    "is",
    "are",
    "be",
    "that",
    "this",
    "it",
    "its",
    "into",
}


def _tokens(text: str) -> set[str]:
    return {
        t
        for t in re.sub(r"[^a-z0-9\s]", " ", (text or "").lower()).split()
        if t not in _STOPWORDS and len(t) > 2
    }


class MockPatentSource(PatentSource):
    name = "mock"

    def __init__(
        self,
        fixture_path: Path | None = None,
        patents: list[dict] | None = None,
        min_overlap: int = 2,
    ):
        if patents is not None:
            self.patents = patents
        else:
            path = Path(fixture_path or DEFAULT_FIXTURE)
            if not path.exists():
                raise FileNotFoundError(f"Mock fixture not found: {path}")
            self.patents = json.loads(path.read_text())

        for p in self.patents:
            PatentRecord.validate(p)

        self.min_overlap = min_overlap
        self.query_log: list[str] = []

    def search(self, query: str, limit: int) -> list[dict]:
        self.query_log.append(query)
        q = _tokens(query)

        scored = []
        for p in self.patents:
            hay = _tokens(
                f"{p.get('title', '')} {p.get('abstract', '')} "
                f"{' '.join(p.get('match_terms', []))}"
            )
            overlap = len(q & hay)
            if overlap >= self.min_overlap:
                scored.append((overlap, p))

        scored.sort(key=lambda x: (-x[0], x[1]["patent_id"]))
        return [dict(p) for _, p in scored[:limit]]
