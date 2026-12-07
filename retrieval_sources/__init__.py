"""Registry of patent and scholarly sources by name."""

from __future__ import annotations

from .base import PatentSource, PatentRecord, SourceNotConfigured
from .mock_source import MockPatentSource
from .lens_source import LensSource, LensError, LensAuthError, LensRateLimitError
from .lens_scholarly_source import LensScholarlySource

__all__ = [
    "PatentSource",
    "PatentRecord",
    "SourceNotConfigured",
    "MockPatentSource",
    "LensSource",
    "LensScholarlySource",
    "LensError",
    "LensAuthError",
    "LensRateLimitError",
    "get_source",
    "available_sources",
]


_SOURCES = {
    "mock": MockPatentSource,
    "lens": LensSource,
    "lens-scholarly": LensScholarlySource,
}


def available_sources() -> list[str]:
    return sorted(_SOURCES)


def get_source(name: str, **kwargs) -> PatentSource:
    if name not in _SOURCES:
        raise KeyError(f"Unknown source {name!r}. Available: {available_sources()}")
    return _SOURCES[name](**kwargs)
