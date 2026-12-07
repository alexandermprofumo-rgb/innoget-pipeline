"""Reads forward citations of retrieved patents back out of the raw Lens cache, for the
sponsor check in the disqualification gate.

The gate needs to know who cites a candidate patent. That data was never
extracted into the corpus records, `parse_lens_hit` builds twenty fields and
`cited_by` is not among them, because nothing needed it until the sponsor check.

It is on disk anyway. `LENS_FIELDS` asks Lens for a projection, but the API
ignores the `fields` parameter and returns the whole record regardless, and the
raw responses were cached verbatim. Roughly three quarters of the 16,210 cached
records therefore carry `biblio.cited_by.patents` already. Rebuilding that index
costs one pass over the cache and no API requests, against ~40 requests per
challenge to re-fetch what we are already holding.

The index maps lens_id -> [citing lens_ids]. A patent absent from the index is
absent because Lens returned no citations for it, which is not the same as
having none, see `coverage()` and the UNKNOWN handling in stage5b_gate.
"""

from __future__ import annotations

import json
from pathlib import Path

import config

CACHE_DIR = Path(config.OUTPUTS_DIR) / "patent_raw_cache"
INDEX_PATH = Path(config.OUTPUTS_DIR) / "citation_index.json"


def _records(payload) -> list[dict]:
    """Raw cache files wrap the Lens response; tolerate either shape."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("data", "hits", "results", "records"):
            got = payload.get(key)
            if isinstance(got, list):
                return [r for r in got if isinstance(r, dict)]
    return []


def _symbols(node) -> list[str]:
    """Classification symbols out of a Lens classification node."""
    if not isinstance(node, dict):
        return []
    out = []
    for entry in node.get("classifications") or []:
        if isinstance(entry, dict) and entry.get("symbol"):
            out.append(entry["symbol"])
    return out


def subclass_of_symbol(symbol: str) -> str:
    """
    The CPC/IPC subclass prefix of a symbol: "B29C48/65" -> "B29C".

    Subclass is the level the novelty measure works at. Section alone (one
    letter) lumps all of chemistry together; full subgroup is so specific that
    almost no two patents share one, which would report every candidate as
    equally distant.
    """
    s = (symbol or "").strip().upper().replace(" ", "")
    return s[:4] if len(s) >= 4 and s[0].isalpha() and s[1:3].isdigit() else ""


def _subclass_of(rec: dict) -> str:
    """
    A patent's primary subclass, preferring CPC and falling back to IPC.

    The fallback is load-bearing: CPC is present on 75% of the corpus but IPC on
    99%, so a CPC-only measure would silently skip a quarter of all candidates
    and report them as unmeasurable rather than distant.
    """
    biblio = rec.get("biblio") or {}
    for key in ("classifications_cpc", "classifications_ipcr"):
        for sym in _symbols(biblio.get(key)):
            sc = subclass_of_symbol(sym)
            if sc:
                return sc
    return ""


def build(force: bool = False, verbose: bool = True) -> dict:
    """
    Build (or load) the lens_id -> citing-lens_ids index.

    Also records, per patent, the doc_number/jurisdiction of each citer, because
    a lens_id alone is not something a human reviewing the ledger can look up.
    """
    if INDEX_PATH.exists() and not force:
        return json.loads(INDEX_PATH.read_text())

    cited_by: dict[str, list[str]] = {}
    labels: dict[str, str] = {}
    # Subclass per patent (e.g. "B29C"), for the novelty-distance calculation.
    # Recorded here rather than re-derived from each challenge's corpus because
    # cross-citation counts are only meaningful against a large universe: one
    # 600-patent corpus is mostly near-domain and would report near-zero
    # cross-citation for everything.
    subclass: dict[str, str] = {}
    seen = 0
    files = sorted(CACHE_DIR.glob("*.json"))
    for i, f in enumerate(files, 1):
        try:
            payload = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for rec in _records(payload):
            lid = rec.get("lens_id")
            if not lid:
                continue
            seen += 1
            labels.setdefault(
                lid, f"{rec.get('jurisdiction', '')}{rec.get('doc_number', '')}"
            )
            if lid not in subclass:
                sc = _subclass_of(rec)
                if sc:
                    subclass[lid] = sc
            cites = ((rec.get("biblio") or {}).get("cited_by") or {}).get("patents")
            if not cites:
                continue
            ids = [
                c.get("lens_id")
                for c in cites
                if isinstance(c, dict) and c.get("lens_id")
            ]
            if ids:
                # Same patent can appear in several cached queries; union them.
                cited_by[lid] = sorted(set(cited_by.get(lid, [])) | set(ids))
        if verbose and i % 100 == 0:
            print(
                f"  [citation_index] {i}/{len(files)} cache files, "
                f"{len(cited_by):,} patents with citations"
            )

    index = {
        "cited_by": cited_by,
        "labels": labels,
        "subclass": subclass,
        "stats": {
            "cache_files": len(files),
            "records_seen": seen,
            "patents_with_citations": len(cited_by),
            "patents_with_subclass": len(subclass),
            "distinct_patents": len(labels),
        },
    }
    INDEX_PATH.write_text(json.dumps(index))
    if verbose:
        s = index["stats"]
        print(
            f"  [citation_index] {s['distinct_patents']:,} distinct patents, "
            f"{s['patents_with_citations']:,} with forward citations "
            f"({s['patents_with_citations'] / max(s['distinct_patents'], 1):.0%}), "
            f"{s['patents_with_subclass']:,} classified "
            f"({s['patents_with_subclass'] / max(s['distinct_patents'], 1):.0%})"
        )
    return index


def coverage(index: dict, corpus: list[dict]) -> dict:
    """
    How much of a corpus the index can actually speak to.

    Reported so a clean sponsor-citation result is not mistaken for a checked
    one: a candidate the index has never heard of yields UNKNOWN, not "no
    citations".
    """
    have = index.get("cited_by", {})
    known = index.get("labels", {})
    with_cites = sum(1 for c in corpus if c.get("lens_id") in have)
    in_index = sum(1 for c in corpus if c.get("lens_id") in known)
    return {"corpus": len(corpus), "in_index": in_index, "with_citations": with_cites}


if __name__ == "__main__":
    import sys

    build(force="--force" in sys.argv)
