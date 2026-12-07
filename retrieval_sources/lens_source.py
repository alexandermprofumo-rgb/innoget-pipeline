"""Lens.org patent source, with the request shape, auth and paging of the health
pipeline's Lens corpus builder.

Request shape, auth, paging and hit parsing are ported from the health
pipeline's lens_corpus_builder.py, which has run this same
trial key at scale. Nothing about the request format is invented here:

  - POST https://api.lens.org/patent/search  with Bearer auth
  - keyword mode query: {"match": {"abstract": <term>}}
  - every query carries the EXPIRED legal-status filter, because this pipeline
    proposes expired / public-domain patents (see README) exactly as the health
    pipeline does
  - from/size offset pagination, not scroll, so a 429 wait can never invalidate
    pagination state, after any wait we retry the same offset

Stage 3 emits free-text keyword strings ("no boolean operators"), so this is
the reference's *keyword* mode rather than its structured-bool mode.

Failure policy: this source never returns [] to mean "something broke". Auth
failure, exhausted rate-limit retries and malformed responses all raise. A
genuinely empty result set returns [] and logs loudly. Stage 4 catches per-query
exceptions and records them in per_query[].error, so a raise stays visible in
04_corpus.json instead of masquerading as "no patents found".
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import config

from .base import PatentSource, PatentRecord, SourceNotConfigured

LENS_URL = "https://api.lens.org/patent/search"

# Raw responses are cached to disk keyed on (query, limit). The Lens trial is
# capped per month on BOTH requests and records, and a spent quota does not come
# back, so every response is kept verbatim: corpora can be re-parsed, re-embedded
# and rebuilt forever without another API call.
DEFAULT_CACHE_DIR = Path(config.OUTPUTS_DIR) / "patent_raw_cache"

# Ported verbatim from lens_corpus_builder.py
LENS_FIELDS = [
    "lens_id",
    "doc_number",
    "doc_key",
    "kind",
    "jurisdiction",
    "date_published",
    "biblio",
    "abstract",
    "claims",
    "families",
    "legal_status",
]

MAX_PAGE_SIZE = 100  # Lens caps a single page at 100
MAX_OFFSET = 10_000  # Lens caps offset pagination at 10k results
REQUEST_DELAY = 1.0  # seconds between calls (polite; matches reference)
MAX_RETRIES = 4
TIMEOUT = 30

JURISDICTION_PREF = {"US": 0, "EP": 1, "WO": 2}


class LensError(RuntimeError):
    """Base for Lens retrieval failures. Never swallowed into an empty result."""


class LensAuthError(LensError):
    """401/403, token missing, invalid, or expired."""


class LensRateLimitError(LensError):
    """429 that survived every retry."""


def _load_dotenv_token() -> str:
    """
    Fall back to the repository's .env file for the token.

    config.py reads the environment at import time, so a key kept only in .env
    would otherwise be missed. Both variable names are accepted.
    """
    for env_path in (Path(config.BASE_DIR) / ".env",):
        if not env_path.exists():
            continue
        try:
            lines = env_path.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            if key.strip() in ("LENS_API_KEY", "LENS_API_TOKEN"):
                val = val.strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def resolve_token() -> str:
    """First hit wins: config, then either env var name, then the .env file."""
    return (
        (config.LENS_API_KEY or "").strip()
        or os.environ.get("LENS_API_KEY", "").strip()
        or os.environ.get("LENS_API_TOKEN", "").strip()
        or _load_dotenv_token()
    )


def _extract_en(items: list, key: str = "text") -> str:
    """Lens returns [{text, lang}] lists; prefer English, else first non-empty."""
    if not isinstance(items, list):
        return ""
    for it in items:
        if isinstance(it, dict) and it.get("lang") == "en" and it.get(key):
            return it[key]
    for it in items:
        if isinstance(it, dict) and it.get(key):
            return it[key]
    return ""


def _claims_text(hit: dict) -> str:
    """
    Concatenate every claim in the best available language group.

    `hit["claims"]` is a list of language groups ({"lang": ..., "claims": [...]}),
    sometimes with the same language repeated (one group a stub, one complete) or
    multiple languages for older EP filings. The previous version treated the
    outer list as if each entry were itself one claim, took the first non-empty
    claim_text it found, and stopped there -- discarding every claim after the
    first regardless of how many the patent actually had. Measured across the
    corpus: 260 of 260 candidates held exactly one numbered claim as a result.

    English groups are preferred; among those (or among all groups if none is
    tagged English), the one with the most individual claims wins, since a
    duplicate stub group is otherwise indistinguishable from the real one.
    """
    groups = [g for g in (hit.get("claims") or []) if isinstance(g, dict)]
    if not groups:
        return ""
    en_groups = [g for g in groups if str(g.get("lang", "")).lower() == "en"]
    pool = en_groups or groups
    best = max(pool, key=lambda g: len(g.get("claims") or []))
    parts = []
    for c in best.get("claims") or []:
        if not isinstance(c, dict):
            continue
        ct = c.get("claim_text", [])
        text = " ".join(ct) if isinstance(ct, list) else str(ct or "")
        if text:
            parts.append(text)
    return " ".join(parts)


def parse_lens_hit(hit: dict) -> dict | None:
    """
    Convert a Lens hit to a PatentRecord-shaped dict.

    Field layout is the one verified in lens_corpus_builder.parse_lens_hit:
    doc_number/kind/jurisdiction at top level, title under biblio.invention_title,
    abstract and claims at top level, grant date under legal_status.
    """
    doc_number = hit.get("doc_number", "")
    if not doc_number:
        return None

    jurisdiction = hit.get("jurisdiction", "")
    kind = hit.get("kind", "")
    lens_id = hit.get("lens_id", "")

    # Bare doc_number for US, prefixed elsewhere, same rule as the reference,
    # so ids stay comparable with the health corpus.
    patent_id = doc_number if jurisdiction == "US" else f"{jurisdiction}{doc_number}"

    biblio = hit.get("biblio") if isinstance(hit.get("biblio"), dict) else {}
    parties = biblio.get("parties") if isinstance(biblio.get("parties"), dict) else {}

    title = _extract_en(biblio.get("invention_title", []))
    abstract = _extract_en(hit.get("abstract", []))

    claims_text = _claims_text(hit)

    legal = hit.get("legal_status") if isinstance(hit.get("legal_status"), dict) else {}
    app_ref = (
        biblio.get("application_reference")
        if isinstance(biblio.get("application_reference"), dict)
        else {}
    )

    # Classifications drive downstream technology-field matching. IPC is present
    # on ~99.8% of hits, CPC on ~53%, so both are kept rather than one.
    def _symbols(node: dict | None) -> list[str]:
        out = []
        for c in (node or {}).get("classifications") or []:
            s = c.get("symbol")
            if s:
                out.append(s)
        return out

    ipc_codes = _symbols(biblio.get("classifications_ipcr"))
    cpc_codes = _symbols(biblio.get("classifications_cpc"))

    assignee = ""
    for owner in parties.get("owners_all", []) or []:
        if isinstance(owner, dict):
            name = (owner.get("extracted_name") or {}).get("value", "")
            if name:
                assignee = name
                break

    family_id = ""
    families = hit.get("families")
    if isinstance(families, dict):
        sf = families.get("simple_family")
        if isinstance(sf, dict):
            members = sf.get("members") or []
            if members and isinstance(members[0], dict):
                family_id = members[0].get("lens_id", "")

    return {
        "patent_id": patent_id,
        # Explicit so no downstream stage has to infer the kind of record it
        # holds; the scholarly source tags its records the same way.
        "record_type": "patent",
        "title": title,
        "abstract": abstract,
        "assignee": assignee,
        "filing_date": app_ref.get("date", ""),
        "grant_date": legal.get("grant_date", "") or hit.get("date_published", ""),
        "jurisdiction": jurisdiction,
        "publication_number": f"{jurisdiction}{doc_number}{kind}",
        "legal_status": legal.get("patent_status", ""),
        # anticipated_term_date is the public-domain date the FTO note needs.
        "expiry_date": legal.get("anticipated_term_date", ""),
        "discontinuation_date": legal.get("discontinuation_date", ""),
        "granted": legal.get("granted"),
        "ipc_codes": ipc_codes,
        "cpc_codes": cpc_codes,
        "claims_text": claims_text,
        "has_claims": bool(claims_text),
        "family_id": family_id,
        "lens_id": lens_id,
        "url": f"https://www.lens.org/lens/patent/{lens_id}" if lens_id else "",
    }


def dedup_by_family(records: list[dict]) -> list[dict]:
    """
    One record per simple family, preferring US > EP > WO > other.

    Order is preserved by first appearance, unlike the reference's dict-values
    rebuild: Stage 4 turns list position into a provenance rank, so reordering
    here would silently corrupt rank fusion and best_query_rank.
    """
    best: dict[str, int] = {}  # family_id -> index into out
    out: list[dict] = []
    for rec in records:
        fid = rec.get("family_id") or ""
        if not fid:
            out.append(rec)
            continue
        if fid not in best:
            best[fid] = len(out)
            out.append(rec)
            continue
        incumbent = out[best[fid]]
        if JURISDICTION_PREF.get(
            rec.get("jurisdiction", ""), 99
        ) < JURISDICTION_PREF.get(incumbent.get("jurisdiction", ""), 99):
            out[best[fid]] = rec  # better jurisdiction, same slot/rank
    return out


class LensSource(PatentSource):
    """Live Lens.org retrieval. Raises on failure; never fakes an empty result."""

    name = "lens"

    def __init__(
        self,
        token: str | None = None,
        request_delay: float = REQUEST_DELAY,
        cache_dir: Path | None = None,
        use_cache: bool = True,
        jurisdictions: list[str] | None = None,
    ):
        self._token = (token or "").strip() or resolve_token()
        self.request_delay = request_delay
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        # Restricting jurisdiction changes which patents come back, so it is part
        # of the cache identity, see _cache_path.
        self.jurisdictions = list(jurisdictions) if jurisdictions else None
        self.query_log: list[str] = []
        self.stats: dict[str, int] = {
            "requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "hits_raw": 0,
            "dropped_no_abstract": 0,
            "dropped_no_title": 0,
            "deduped_family": 0,
            "empty_queries": 0,
        }
        # Once auth is known bad, every later query fails immediately rather
        # than re-running the retry ladder 28 more times against a dead key.
        self._fatal: LensError | None = None

    def is_configured(self) -> bool:
        return bool(self._token)

    # cache
    def _cache_path(self, query: str, limit: int) -> Path:
        """
        Key on the FULL request, not just (query, limit).

        The earlier key hashed only query+limit, so two requests differing only
        in their filters, an unrestricted search and a US/EP-restricted one,
        collided. A filtered refetch would have silently returned the older
        unfiltered results and reported success. Hashing the whole payload
        (minus the paging offset) makes the filters part of the cache identity.
        """
        payload = self._payload(query, limit, 0)
        payload.pop("from", None)
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        key = hashlib.sha1(blob.encode()).hexdigest()[:20]
        return self.cache_dir / f"{key}.json"

    def _legacy_cache_path(self, query: str, limit: int) -> Path:
        """Pre-migration key. Kept so old entries can be located and renamed."""
        key = hashlib.sha1(f"{query}||{limit}".encode()).hexdigest()[:20]
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, path: Path) -> list[dict] | None:
        if not (self.use_cache and path.exists()):
            return None
        try:
            return json.loads(path.read_text())["hits"]
        except (OSError, ValueError, KeyError, TypeError):
            return None  # corrupt entry: treat as a miss, refetch

    def _write_cache(
        self, path: Path, query: str, limit: int, hits: list[dict], total: int | None
    ) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "query": query,
                    "limit": limit,
                    "total_reported": total,
                    "jurisdictions": self.jurisdictions,  # part of the cache identity
                    "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "endpoint": LENS_URL,
                    "hits": hits,
                }
            )
        )
        tmp.replace(path)  # atomic: a killed run never leaves a partial entry

    # HTTP
    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

    def _payload(self, term: str, size: int, from_offset: int) -> dict:
        """Keyword-mode query + EXPIRED filter, exactly as the reference builds it."""
        must: list[dict] = [
            {"match": {"abstract": term}},
            {"term": {"legal_status.patent_status": "EXPIRED"}},
        ]
        if self.jurisdictions:
            # Claims text is only carried for US (97%) and EP (72%) at Lens;
            # restricting here is the only way to raise claims coverage.
            must.append({"terms": {"jurisdiction": self.jurisdictions}})
        return {
            "query": {"bool": {"must": must}},
            "fields": LENS_FIELDS,
            "size": size,
            "from": from_offset,
        }

    def _post(self, payload: dict) -> dict:
        import requests  # deferred so the module imports without requests present

        last_detail = ""
        for attempt in range(MAX_RETRIES):
            self.stats["requests"] += 1
            try:
                resp = requests.post(
                    LENS_URL, headers=self._headers(), json=payload, timeout=TIMEOUT
                )
            except requests.RequestException as exc:
                last_detail = f"{type(exc).__name__}: {exc}"
                print(
                    f"  [lens] request error (attempt {attempt + 1}/{MAX_RETRIES}): "
                    f"{last_detail}",
                    file=sys.stderr,
                )
                time.sleep(5 * (attempt + 1))
                continue

            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise LensError(
                        f"Lens returned HTTP 200 with unparseable JSON: {exc}"
                    ) from exc

            if resp.status_code in (401, 403):
                self._fatal = LensAuthError(
                    f"Lens auth failed (HTTP {resp.status_code}). The token is "
                    f"missing, invalid, or expired: {resp.text[:200]}"
                )
                raise self._fatal

            if resp.status_code == 429:
                wait = 60 * (attempt + 1)
                last_detail = "HTTP 429 rate limit"
                print(
                    f"  [lens] 429 rate limit — waiting {wait}s "
                    f"(attempt {attempt + 1}/{MAX_RETRIES})",
                    file=sys.stderr,
                )
                time.sleep(wait)
                continue

            last_detail = f"HTTP {resp.status_code}: {resp.text[:200]}"
            print(f"  [lens] {last_detail}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))

        if "429" in last_detail:
            raise LensRateLimitError(
                f"Lens rate limit not cleared after {MAX_RETRIES} attempts. "
                f"Last: {last_detail}"
            )
        raise LensError(
            f"Lens request failed after {MAX_RETRIES} attempts. Last: {last_detail}"
        )

    # search
    def search(self, query: str, limit: int) -> list[dict]:
        if self._fatal is not None:
            raise self._fatal
        if not self._token:
            raise SourceNotConfigured(
                "Lens token not found. Set LENS_API_KEY (or LENS_API_TOKEN) in "
                "the environment, or put it in .env."
            )

        self.query_log.append(query)
        cache_path = self._cache_path(query, limit)
        total_available: int | None = None

        # Raw hits are cached, not parsed records: a parser fix can be replayed
        # over the originals without spending quota again.
        raw = self._read_cache(cache_path)
        if raw is not None:
            self.stats["cache_hits"] += 1
        else:
            self.stats["cache_misses"] += 1
            raw = []
            from_offset = 0
            while len(raw) < limit and from_offset < MAX_OFFSET:
                size = min(limit - len(raw), MAX_PAGE_SIZE)
                time.sleep(self.request_delay)
                data = self._post(self._payload(query, size, from_offset))

                hits = data.get("data")
                if hits is None:
                    raise LensError(
                        f"Lens response has no 'data' key (keys: {sorted(data)[:8]}). "
                        f"Treating as a failure, not as zero results."
                    )
                if total_available is None:
                    total_available = data.get("total", 0)
                if not hits:
                    break

                raw.extend(hits)
                from_offset += len(hits)
                if total_available is not None and from_offset >= total_available:
                    break

            # Written only after the fetch loop completes without raising, so a
            # partial page-set is never mistaken for a complete cached answer.
            self._write_cache(cache_path, query, limit, raw, total_available)

        self.stats["hits_raw"] += len(raw)
        records: list[dict] = []
        for hit in raw:
            rec = parse_lens_hit(hit)
            if rec is None:
                continue
            if not rec["abstract"]:
                self.stats["dropped_no_abstract"] += 1
                continue
            if not rec["title"]:
                self.stats["dropped_no_title"] += 1
                continue
            records.append(rec)

        before = len(records)
        records = dedup_by_family(records)[:limit]
        self.stats["deduped_family"] += before - len(records)

        for rec in records:
            PatentRecord.validate(rec)

        if not records:
            # A real zero, the API answered, it just has nothing. Say so loudly
            # so it is never confused with a swallowed error.
            self.stats["empty_queries"] += 1
            print(
                f"  [lens] 0 usable patents for query {query!r} "
                f"(total reported by Lens: {total_available}). "
                f"This is an empty result, not a request failure.",
                file=sys.stderr,
            )

        return records
