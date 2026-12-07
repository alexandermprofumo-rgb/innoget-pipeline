"""Lens.org scholarly-works source, with the same transport, auth and paging as the
patent source.

Only the endpoint, the record mapping and one filter differ from lens_source.py.

Two differences from the patent source that matter downstream:

1. No EXPIRED filter. Scholarly works have no legal status, so the
   public-domain screen the patent path relies on simply does not exist here.
   Every record carries record_type="scholarly_article" so nothing downstream
   can mistake these for patents or read a public-domain claim into them.

2. No patent families. Dedupe therefore falls back to identity (DOI, else
   lens_id), not family collapse.

Raw API responses are cached to disk per query, keyed by a hash of the query
text and limit. Once these files exist the corpus can be rebuilt, re-parsed and
re-embedded without the API, which matters because the Lens trial key is
time-limited.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import config

from .base import PatentSource, PatentRecord, SourceNotConfigured
from .lens_source import (
    LensAuthError,
    LensError,
    LensRateLimitError,
    MAX_PAGE_SIZE,
    MAX_RETRIES,
    REQUEST_DELAY,
    TIMEOUT,
    resolve_token,
)

SCHOLARLY_URL = "https://api.lens.org/scholarly/search"
MAX_OFFSET = 10_000

DEFAULT_CACHE_DIR = Path(config.OUTPUTS_DIR) / "scholarly_raw_cache"

_TAG_RE = re.compile(r"<[^>]+>")


def strip_jats(text: str) -> str:
    """Lens returns abstracts wrapped in JATS XML (<jats:p>…). Embeddings want prose."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", text)).strip()


def _first_doi(hit: dict) -> str:
    for ext in hit.get("external_ids") or []:
        if isinstance(ext, dict) and ext.get("type") == "doi" and ext.get("value"):
            return str(ext["value"])
    return ""


def parse_scholarly_hit(hit: dict) -> dict | None:
    """Map a Lens scholarly work onto the PatentRecord-shaped contract."""
    lens_id = hit.get("lens_id", "")
    title = (hit.get("title") or "").strip()
    abstract = strip_jats(hit.get("abstract") or "")
    if not lens_id or not title or not abstract:
        return None

    doi = _first_doi(hit)
    source = hit.get("source") if isinstance(hit.get("source"), dict) else {}

    authors = []
    for a in (hit.get("authors") or [])[:12]:
        if isinstance(a, dict):
            name = " ".join(p for p in (a.get("first_name"), a.get("last_name")) if p)
            if name:
                authors.append(name)

    oa = hit.get("open_access") if isinstance(hit.get("open_access"), dict) else {}
    pdf_urls = ((oa.get("locations") or {}).get("pdf_urls") or []) if oa else []

    return {
        # `patent_id` is the interface's required identity field; for scholarly
        # works it holds a DOI (or lens id). record_type keeps that honest.
        "patent_id": f"doi:{doi}" if doi else f"lens:{lens_id}",
        "record_type": "scholarly_article",
        "title": title,
        "abstract": abstract,
        "doi": doi,
        "lens_id": lens_id,
        "year": hit.get("year_published", ""),
        "date_published": hit.get("date_published", ""),
        "publication_type": hit.get("publication_type", ""),
        "journal": source.get("title", ""),
        "publisher": source.get("publisher", ""),
        "authors": "; ".join(authors),
        "author_count": hit.get("author_count", 0),
        "fields_of_study": hit.get("fields_of_study") or [],
        "keywords": (hit.get("keywords") or [])[:20],
        "is_open_access": bool(hit.get("is_open_access")),
        "oa_pdf_url": pdf_urls[0] if pdf_urls else "",
        "url": f"https://doi.org/{doi}"
        if doi
        else f"https://www.lens.org/lens/scholar/article/{lens_id}",
        # Deliberately absent: legal_status, grant_date, jurisdiction, claims.
        # A scholarly work has none of these and inventing them would let a
        # downstream stage assert public-domain status it cannot support.
    }


class LensScholarlySource(PatentSource):
    """Lens scholarly search with a durable on-disk raw cache."""

    name = "lens-scholarly"

    def __init__(
        self,
        token: str | None = None,
        cache_dir: Path | None = None,
        request_delay: float = REQUEST_DELAY,
        use_cache: bool = True,
    ):
        self._token = (token or "").strip() or resolve_token()
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.request_delay = request_delay
        self.use_cache = use_cache
        self.query_log: list[str] = []
        self.stats = {
            "requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "hits_raw": 0,
            "dropped_incomplete": 0,
            "deduped": 0,
            "empty_queries": 0,
        }
        self._fatal: LensError | None = None

    def is_configured(self) -> bool:
        return bool(self._token)

    # cache
    def _cache_path(self, query: str, limit: int) -> Path:
        key = hashlib.sha1(f"{query}||{limit}".encode()).hexdigest()[:20]
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, path: Path) -> list[dict] | None:
        if not (self.use_cache and path.exists()):
            return None
        try:
            return json.loads(path.read_text())["hits"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _write_cache(
        self, path: Path, query: str, limit: int, hits: list[dict], total: int | None
    ) -> None:
        path.write_text(
            json.dumps(
                {
                    "query": query,
                    "limit": limit,
                    "total_reported": total,
                    "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "endpoint": SCHOLARLY_URL,
                    "hits": hits,
                },
                indent=1,
            )
        )

    # HTTP
    def _post(self, payload: dict) -> dict:
        import requests

        last = ""
        for attempt in range(MAX_RETRIES):
            self.stats["requests"] += 1
            try:
                resp = requests.post(
                    SCHOLARLY_URL,
                    headers={
                        "Authorization": f"Bearer {self._token}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=TIMEOUT,
                )
            except requests.RequestException as exc:
                last = f"{type(exc).__name__}: {exc}"
                print(
                    f"  [scholarly] request error "
                    f"({attempt + 1}/{MAX_RETRIES}): {last}",
                    file=sys.stderr,
                )
                time.sleep(5 * (attempt + 1))
                continue

            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise LensError(f"HTTP 200 with unparseable JSON: {exc}") from exc

            if resp.status_code in (401, 403):
                self._fatal = LensAuthError(
                    f"Lens scholarly auth failed (HTTP {resp.status_code}): "
                    f"{resp.text[:200]}"
                )
                raise self._fatal

            if resp.status_code == 429:
                wait = 60 * (attempt + 1)
                last = "HTTP 429 rate limit"
                print(
                    f"  [scholarly] 429 — waiting {wait}s "
                    f"({attempt + 1}/{MAX_RETRIES})",
                    file=sys.stderr,
                )
                time.sleep(wait)
                continue

            last = f"HTTP {resp.status_code}: {resp.text[:200]}"
            print(f"  [scholarly] {last}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))

        if "429" in last:
            raise LensRateLimitError(
                f"Rate limit not cleared after {MAX_RETRIES} attempts: {last}"
            )
        raise LensError(f"Request failed after {MAX_RETRIES} attempts: {last}")

    # search
    def search(self, query: str, limit: int) -> list[dict]:
        if self._fatal is not None:
            raise self._fatal
        if not self._token:
            raise SourceNotConfigured(
                "Lens token not found. Set LENS_API_KEY (or LENS_API_TOKEN)."
            )

        self.query_log.append(query)
        cache_path = self._cache_path(query, limit)

        raw = self._read_cache(cache_path)
        if raw is not None:
            self.stats["cache_hits"] += 1
        else:
            self.stats["cache_misses"] += 1
            raw = []
            total = None
            offset = 0
            while len(raw) < limit and offset < MAX_OFFSET:
                size = min(limit - len(raw), MAX_PAGE_SIZE)
                time.sleep(self.request_delay)
                data = self._post(
                    {
                        "query": {"bool": {"must": [{"match": {"abstract": query}}]}},
                        "size": size,
                        "from": offset,
                    }
                )
                hits = data.get("data")
                if hits is None:
                    raise LensError(
                        f"Scholarly response has no 'data' key "
                        f"(keys: {sorted(data)[:8]}). Failure, not zero results."
                    )
                if total is None:
                    total = data.get("total", 0)
                if not hits:
                    break
                raw.extend(hits)
                offset += len(hits)
                if total is not None and offset >= total:
                    break
            self._write_cache(cache_path, query, limit, raw, total)

        self.stats["hits_raw"] += len(raw)

        records, seen = [], set()
        for hit in raw:
            rec = parse_scholarly_hit(hit)
            if rec is None:
                self.stats["dropped_incomplete"] += 1
                continue
            if rec["patent_id"] in seen:
                self.stats["deduped"] += 1
                continue
            seen.add(rec["patent_id"])
            records.append(rec)

        records = records[:limit]
        for rec in records:
            PatentRecord.validate(rec)

        if not records:
            self.stats["empty_queries"] += 1
            print(
                f"  [scholarly] 0 usable works for {query!r} — empty result, "
                f"not a request failure.",
                file=sys.stderr,
            )
        return records
