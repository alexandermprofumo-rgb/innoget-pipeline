"""Interface every patent source implements.

A new source implements `search` and registers in retrieval_sources/__init__.py,
with no change to stage code.

A source returns raw patent records. Relevance filtering, dedupe and provenance
tracking all happen in Stage 4, not here, so sources stay thin.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class PatentRecord(dict):
    """
    Minimal shape every source must return:
        patent_id   str   — stable identifier
        title       str
        abstract    str
        Optional: assignee, filing_date, grant_date, expiry_date,
                  jurisdiction, cpc_codes (list[str]), claims (list[dict]),
                  legal_status, url
    """

    REQUIRED = ("patent_id", "title", "abstract")

    @classmethod
    def validate(cls, rec: dict) -> None:
        missing = [k for k in cls.REQUIRED if not rec.get(k)]
        if missing:
            raise ValueError(
                f"Patent record missing required field(s) {missing}: "
                f"{ {k: rec.get(k) for k in cls.REQUIRED} }"
            )


class PatentSource(ABC):
    name: str = "base"

    @abstractmethod
    def search(self, query: str, limit: int) -> list[dict]:
        """Return up to `limit` patent records matching `query`."""

    def is_configured(self) -> bool:
        return True


class SourceNotConfigured(RuntimeError):
    """Raised when a real source is selected but its credentials are absent."""
