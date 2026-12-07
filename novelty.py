"""Computes a deterministic citation distance between a candidate's field and the
challenge's field.

Deterministic by design. This number is the single most persuasive fact a
proposal can carry: "in 44,000 patents, these two fields cite each other four
times" is checkable, and it is the honest form of the claim the proposal wants
to make anyway, that the sponsor's own searches would not have found this.

An LLM must never estimate it. A model asked "are these fields related?" will
produce a confident, plausible, unfalsifiable answer, and a fabricated
non-obviousness claim in a document a company reads is worse than no claim.

Two measures, both computed:

  cpc_distance, how far up the classification tree you climb before the
candidate's field and the challenge's field meet. Structural, cheap, and says
nothing about whether anyone has actually made the connection.

  cross_citations, how often patents in the candidate's subclass and patents
in the challenge's subclass cite each other anywhere in the indexed universe.
This is the empirical measure: two fields can sit far apart in the taxonomy and
still cite each other constantly, and that is exactly the case where a
"nobody has connected these" claim would be false.
"""

from __future__ import annotations

from collections import Counter

import citation_index

# CPC/IPC symbols are Section(1 alpha) Class(2 digits) Subclass(1 alpha), e.g.
# B29C. Distance counts how many of those levels differ.
SAME_SUBCLASS = 0
SAME_CLASS = 1
SAME_SECTION = 2
DIFFERENT_SECTION = 3
UNMEASURABLE = None


def cpc_distance(source: str, domain: str) -> int | None:
    """
    Tree distance between two subclasses. None when either is missing.

    None is not zero. A candidate we cannot classify is unmeasured, and
    reporting it as distance 0 would quietly assert it sits in the sponsor's own
    field, the opposite of what an unclassified patent tells us.
    """
    if not source or not domain:
        return UNMEASURABLE
    if source == domain:
        return SAME_SUBCLASS
    if source[:3] == domain[:3]:
        return SAME_CLASS
    if source[:1] == domain[:1]:
        return SAME_SECTION
    return DIFFERENT_SECTION


def domain_subclasses(corpus: list[dict], index: dict, top_n: int = 3) -> list[str]:
    """
    The subclasses that characterise this challenge's own field.

    Taken from the near-domain half of the corpus: those are the patents the
    sponsor's own vocabulary surfaced, which is the definition of their field
    that matters here. Far-only patents are excluded on purpose, including them
    would define the domain to contain the very candidates being measured
    against it, and every distance would collapse toward zero.
    """
    sub = index.get("subclass", {})
    counts = Counter()
    for c in corpus:
        if c.get("far_only"):
            continue
        sc = sub.get(c.get("lens_id")) or _subclass_from_record(c)
        if sc:
            counts[sc] += 1
    return [sc for sc, _ in counts.most_common(top_n)]


def _subclass_from_record(rec: dict) -> str:
    """Subclass straight off a corpus record, for patents not in the index."""
    for key in ("cpc_codes", "ipc_codes"):
        for sym in rec.get(key) or []:
            sc = citation_index.subclass_of_symbol(sym)
            if sc:
                return sc
    return ""


def _build_subclass_citation_map(index: dict) -> dict:
    """
    Citation counts between subclass pairs across the whole indexed universe.

    Built once and reused for every candidate: 33,679 patents with citations is
    a big enough base for the counts to mean something, and rebuilding it per
    candidate would be the difference between a second and an hour.
    """
    sub = index.get("subclass", {})
    cited_by = index.get("cited_by", {})
    pair_counts: Counter = Counter()
    per_subclass: Counter = Counter()

    for lid, citers in cited_by.items():
        src = sub.get(lid)
        if not src:
            continue
        per_subclass[src] += len(citers)
        for citer in citers:
            dst = sub.get(citer)
            if dst:
                # Unordered: "these two fields cite each other" is the claim,
                # and which way round a particular citation ran is not part of it.
                pair_counts[tuple(sorted((src, dst)))] += 1
    return {
        "pairs": pair_counts,
        "totals": per_subclass,
        "population": Counter(sub.values()),
    }


_CITATION_MAP: dict | None = None


def _citation_map(index: dict) -> dict:
    global _CITATION_MAP
    if _CITATION_MAP is None:
        _CITATION_MAP = _build_subclass_citation_map(index)
    return _CITATION_MAP


def compute(
    candidate: dict,
    domain_cpc: list[str],
    index: dict,
    sponsor_cites: dict | None = None,
) -> dict:
    """
    The novelty record for one candidate.

    `cross_citation_denominator` is the number of citation links observed from
    the candidate's own subclass in total. The ratio to `cross_citations` is
    what carries meaning: 4 links out of 30,000 is a strong non-obviousness
    claim, while 4 out of 12 is noise in a field nobody has patented much in.
    """
    sub = index.get("subclass", {})
    source = sub.get(candidate.get("lens_id")) or _subclass_from_record(candidate)
    cmap = _citation_map(index)

    distances = [
        d for d in (cpc_distance(source, dc) for dc in domain_cpc) if d is not None
    ]
    # Nearest domain subclass: a candidate sitting inside any part of the
    # sponsor's field is near-domain, however far it is from the rest of it.
    distance = min(distances) if distances else UNMEASURABLE

    cross = (
        sum(cmap["pairs"].get(tuple(sorted((source, dc))), 0) for dc in domain_cpc)
        if source
        else 0
    )
    denom = cmap["totals"].get(source, 0) if source else 0

    return {
        "source_cpc": [source] if source else [],
        "domain_cpc": list(domain_cpc),
        "cpc_distance": distance,
        "cross_citations": cross,
        "cross_citation_denominator": denom,
        "cross_citation_rate": round(cross / denom, 6) if denom else None,
        "sponsor_cites_family": bool(
            (sponsor_cites or {})
            .get(candidate.get("patent_id"), {})
            .get("disqualified")
        ),
        # The gate distinguishes "checked, sponsor doesn't cite it" (CLEARED)
        # from "the check never ran" (UNKNOWN) -- both come back False for
        # sponsor_cites_family above, so a failed lookup would print as a
        # confident negative finding unless the state itself is kept too.
        "sponsor_cites_state": (sponsor_cites or {})
        .get(candidate.get("patent_id"), {})
        .get("state"),
        "measurable": source != "",
    }


def annotate(
    corpus: list[dict],
    index: dict | None = None,
    sponsor_cites: dict | None = None,
    store=None,
) -> dict:
    """Compute novelty for every candidate and return it keyed by patent id."""
    index = index or citation_index.build(verbose=False)
    domain = domain_subclasses(corpus, index)
    out = {c["patent_id"]: compute(c, domain, index, sponsor_cites) for c in corpus}

    if store:
        unmeasurable = sum(1 for v in out.values() if not v["measurable"])
        far = [
            v
            for c, v in out.items()
            if v["cpc_distance"] in (SAME_SECTION, DIFFERENT_SECTION)
        ]
        store.chain.log(
            "novelty",
            f"domain subclasses {domain}; {len(far)} of {len(out)} candidates sit "
            f"outside the domain class"
            + (
                f"; {unmeasurable} unclassified and unmeasurable"
                if unmeasurable
                else ""
            ),
        )
    return {"domain_cpc": domain, "candidates": out}
