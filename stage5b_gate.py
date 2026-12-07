"""Stage 5b (Haiku, then Sonnet) disqualifies candidates on objective grounds before
ranking.

Runs between Tier A and Tier B, on the ~40 survivors Tier A passes forward.

The problem it exists to fix: elimination happened too late and on the wrong
axis. Tier B ranked 40 candidates on a composite score that included adaptation
burden, so cross-domain candidates, definitionally worse on that axis, were
eliminated there almost every time, while candidates that should have been cut
on cheap objective grounds survived all the way to Opus. Across five oral-care
challenges Tier B shortlisted zero far-domain candidates out of 3, 10, 16, 18
and 22 available.

So the checks here are boolean and disqualifying, not scored. A TRUE result
removes the candidate from ranking entirely and writes it to the near-miss
ledger with the reason. Nothing here weighs anything against anything else.

Three principles the implementations follow:

  A check that cannot run reports UNKNOWN, never False. "No citations found"
and "could not look for citations" are the same value downstream and mean
opposite things; conflating them fails open, passing exactly the candidates the
sponsor already knows.

  Disqualification needs evidence a human can check. Every result carries the
quote, count, or identifier it was decided on.

  Cheap and objective first. The two checks that need no model run before the
one that does, so an LLM is never asked about a candidate already eliminated.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import citation_index
import config
import llm_client
import sponsor as sponsor_mod

STAGE = "stage5b_gate"
STEP_MECHANISM = "stage5b_mechanism"
STEP_COMMERCIALISED = "stage5b_commercialised"

CACHE_DIR = Path(config.OUTPUTS_DIR) / "gate_cache"

# Result states. UNKNOWN is load-bearing: it is what keeps an unrunnable check
# from reading as a passed one.
DISQUALIFIED = "DISQUALIFIED"
CLEARED = "CLEARED"
UNKNOWN = "UNKNOWN"
NOT_APPLICABLE = "NOT_APPLICABLE"
# Advisory. Surfaces evidence the drafter must write around; never removes a
# candidate. _result() keys "disqualified" off DISQUALIFIED alone, so a FLAGGED
# verdict is inert to the runner's filtering by construction.
FLAGGED = "FLAGGED"


def _result(state: str, evidence: str, confidence: str = "HIGH") -> dict:
    return {
        "disqualified": state == DISQUALIFIED,
        "state": state,
        "evidence": evidence,
        "confidence": confidence,
    }


# 1. sponsor_cites, does the sponsor's own portfolio cite this patent?


def sponsor_cites(
    candidates: list[dict], sponsor: dict, store, lens_token: str | None = None
) -> dict[str, dict]:
    """
    Patent-by-patent verdicts on whether the sponsor cites the candidate.

    If they cite it, they know about it and the proposal is dead on arrival,
    the strongest and cheapest disqualifier available.

    Done as a batch per challenge rather than a lookup per candidate. Forward
    citations come from the local index (free, the raw Lens cache already held
    them), which yields the set of every patent citing any candidate. Resolving
    which of those belong to the sponsor is the only part needing the network,
    and it batches: one query per chunk of citing ids filtered by assignee,
    rather than one per candidate. On one oral-care challenge that is ~4 requests
    instead of 40.
    """
    verdicts: dict[str, dict] = {}

    if not sponsor.get("identifiable"):
        why = (
            f"sponsor {sponsor.get('display_name') or '(unknown)'} has no "
            f"assignee portfolio to search"
        )
        return {c["patent_id"]: _result(NOT_APPLICABLE, why) for c in candidates}

    index = citation_index.build(verbose=False)
    cited_by = index.get("cited_by", {})
    labels = index.get("labels", {})

    # candidate -> its citers; and the inverse, so a sponsor hit maps back.
    per_candidate: dict[str, list[str]] = {}
    citer_to_candidates: dict[str, list[str]] = {}
    for c in candidates:
        lid = c.get("lens_id")
        citers = cited_by.get(lid) if lid else None
        if lid and lid in labels and citers is None:
            citers = []  # in the index, genuinely uncited
        if citers is None:
            verdicts[c["patent_id"]] = _result(
                UNKNOWN,
                "no citation record for this patent in the local index; "
                "not checked, which is not the same as not cited",
                confidence="LOW",
            )
            continue
        per_candidate[c["patent_id"]] = citers
        for cid in citers:
            citer_to_candidates.setdefault(cid, []).append(c["patent_id"])

    if not citer_to_candidates:
        for pid in per_candidate:
            verdicts[pid] = _result(CLEARED, "no patent cites this one at all")
        return verdicts

    owned, failed = _sponsor_owned_citers(
        sorted(citer_to_candidates), sponsor["aliases"], store, lens_token
    )

    if failed:
        # Network or auth failure. Everything unresolved is UNKNOWN, reporting
        # CLEARED here would silently pass candidates the sponsor may well cite.
        for pid in per_candidate:
            verdicts[pid] = _result(
                UNKNOWN, f"sponsor-citation lookup failed: {failed}", "LOW"
            )
        return verdicts

    for pid, citers in per_candidate.items():
        hits = [cid for cid in citers if cid in owned]
        if hits:
            names = ", ".join(owned.get(h) or labels.get(h, h) for h in hits[:3])
            verdicts[pid] = _result(
                DISQUALIFIED,
                f"{sponsor['display_name']} holds {len(hits)} patent(s) citing "
                f"this one ({names}{'…' if len(hits) > 3 else ''}); they already "
                f"know it",
            )
        else:
            # Deliberately worded as the absence of a citation link rather than
            # as the sponsor not knowing the art. The two are not the same: a
            # sponsor who arrived at the same application independently cites
            # nothing, and this check cannot see them. Four of one sponsor's
            # patents on the proposed coating process went unnoticed here for exactly that
            # reason, and were found only by a manual portfolio search. See
            # sponsor_owns_adjacent below.
            verdicts[pid] = _result(
                CLEARED,
                f"{len(citers)} patent(s) cite this one, none held by "
                f"{sponsor['display_name']}; no citation link, which does not "
                f"rule out their having reached the same application "
                f"independently",
            )
    return verdicts


def _sponsor_owned_citers(
    citer_ids: list[str], aliases: list[str], store, lens_token: str | None
) -> tuple[dict[str, str], str]:
    """
    Which of these lens_ids are the sponsor's.

    Returns ({lens_id: publication number}, failure_reason).

    Cached on the (citer set, aliases) pair so re-running the gate is free and
    idempotent, which matters because this is the only networked check.
    """
    import requests
    from retrieval_sources.lens_source import resolve_token

    key = hashlib.sha1(
        json.dumps(
            {"ids": citer_ids, "aliases": sorted(aliases)}, sort_keys=True
        ).encode()
    ).hexdigest()[:20]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"sponsor_cites_{key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())["owned"], ""

    token = (lens_token or resolve_token() or "").strip()
    if not token:
        return {}, "no Lens token available"

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    owned: dict[str, str] = {}
    alias_clause = [{"match_phrase": {"applicant.name": a}} for a in aliases]

    query = lambda chunk, offset: {  # noqa: E731
        "query": {
            "bool": {
                "must": [{"terms": {"lens_id": chunk}}],
                # Any alias counts; Lens files one company under several.
                "should": alias_clause,
                "minimum_should_match": 1,
            }
        },
        "size": config.GATE_PAGE_SIZE,
        "from": offset,
    }

    for i in range(0, len(citer_ids), config.GATE_CITER_CHUNK):
        chunk = citer_ids[i : i + config.GATE_CITER_CHUNK]
        offset, total = 0, None
        # Lens caps `size` at 100 regardless of how many ids the chunk carries,
        # so a chunk whose sponsor-owned matches exceed one page must be paged
        # through. Truncating here would look exactly like "the sponsor does not
        # cite these", which is the failure this whole check exists to prevent.
        while total is None or offset < total:
            try:
                r = requests.post(
                    "https://api.lens.org/patent/search",
                    headers=headers,
                    data=json.dumps(query(chunk, offset)),
                    timeout=30,
                )
            except Exception as exc:  # noqa: BLE001
                return {}, f"{type(exc).__name__}: {exc}"
            if r.status_code != 200:
                return {}, f"HTTP {r.status_code}: {r.text[:120]}"
            body = r.json()
            total = body.get("total") or 0
            page = body.get("data") or []
            for hit in page:
                if hit.get("lens_id"):
                    # Keep the publication number, not just the lens_id: the
                    # ledger has to be checkable by a human, and "the sponsor's
                    # US6111444 cites this" can be looked up where
                    # "002-511-521-037-173" cannot.
                    owned[hit["lens_id"]] = (
                        f"{hit.get('jurisdiction', '')}{hit.get('doc_number', '')}"
                        or hit["lens_id"]
                    )
            offset += config.GATE_PAGE_SIZE
            time.sleep(config.GATE_REQUEST_DELAY)
            if not page:
                break

    cache_path.write_text(
        json.dumps(
            {"owned": owned, "citers_checked": len(citer_ids), "aliases": aliases}
        )
    )
    return owned, ""


def sponsor_owns_adjacent(
    candidates: list[dict], sponsor: dict, store, lens_token: str | None = None
) -> dict[str, dict]:
    """
    Does the sponsor hold patents on the candidate's subject matter, whether or
    not they cite it?

    ADVISORY, never disqualifying. `sponsor_cites` follows citation links, so it
    is blind to a sponsor who reached the same application independently and
    therefore cites nothing. That blindness is not hypothetical: one proposal
    claimed nobody had applied a particular coating process to an ingredient
    while the sponsor held four patents doing exactly that, none of which cite
    the candidate. It surfaced in manual review, one proposal at a time.

    It does not disqualify, because that proposal survived the finding
    and improved on it. Naming the sponsor's own filings and then identifying
    the narrower thing they do not cover is a stronger argument than claiming
    novelty in ignorance. What the drafter must not do is claim the field is
    empty when it is not, so this returns evidence for Stage 8 to write around.

    Cheap by construction: one assignee-filtered query per candidate against the
    candidate's own title terms, cached like the citation check.
    """
    verdicts: dict[str, dict] = {}
    if not sponsor.get("identifiable"):
        why = (
            f"sponsor {sponsor.get('display_name') or '(unknown)'} has no "
            f"assignee portfolio to search"
        )
        return {c["patent_id"]: _result(NOT_APPLICABLE, why) for c in candidates}

    for c in candidates:
        terms = _subject_terms(c)
        if not terms:
            verdicts[c["patent_id"]] = _result(
                UNKNOWN, "no usable subject terms from title or claims", "LOW"
            )
            continue
        hits, failed = _sponsor_owned_on_subject(terms, sponsor["aliases"], lens_token)
        if failed:
            verdicts[c["patent_id"]] = _result(
                UNKNOWN, f"sponsor subject-matter lookup failed: {failed}", "LOW"
            )
        elif hits:
            names = ", ".join(list(hits.values())[:4])
            verdicts[c["patent_id"]] = _result(
                FLAGGED,
                f"{sponsor['display_name']} holds {len(hits)} patent(s) on this "
                f"subject matter without citing this one ({names}"
                f"{'…' if len(hits) > 4 else ''}). Terms searched: "
                f"{', '.join(terms)}. Do not claim the field is empty; name "
                f"these and identify what they do not cover",
                confidence="MEDIUM",
            )
        else:
            verdicts[c["patent_id"]] = _result(
                CLEARED,
                f"no {sponsor['display_name']} patent matched "
                f"{', '.join(terms)}; a keyword search, so it is weaker "
                f"evidence than the citation check",
            )
    return verdicts


_SUBJECT_STOPWORDS = {
    "method",
    "methods",
    "composition",
    "compositions",
    "apparatus",
    "device",
    "system",
    "systems",
    "process",
    "processes",
    "use",
    "uses",
    "product",
    "products",
    "improved",
    "novel",
    "thereof",
    "same",
    "using",
    "producing",
    "production",
    "preparation",
    "treating",
    "treatment",
    "and",
    "for",
    "the",
    "of",
    "with",
    "from",
    "containing",
    "comprising",
}


def _subject_terms(candidate: dict, limit: int = 3) -> list[str]:
    """
    The few words that say what a patent is about, taken from its title.

    Titles are used rather than claims because a claim's distinctive language is
    often legal scaffolding, and because the search is meant to find the
    sponsor's work on the same *subject*, not on the same claim wording.
    """
    title = (candidate.get("title") or "").lower()
    words = re.findall(r"[a-z][a-z0-9-]{3,}", title)
    seen, out = set(), []
    for w in words:
        if w in _SUBJECT_STOPWORDS or w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= limit:
            break
    return out


def _sponsor_owned_on_subject(
    terms: list[str], aliases: list[str], lens_token: str | None
) -> tuple[dict[str, str], str]:
    """Sponsor-assigned patents whose title or abstract carries every term."""
    import requests
    from retrieval_sources.lens_source import resolve_token

    key = hashlib.sha1(
        json.dumps(
            {"terms": sorted(terms), "aliases": sorted(aliases)}, sort_keys=True
        ).encode()
    ).hexdigest()[:20]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"sponsor_subject_{key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())["owned"], ""

    token = (lens_token or resolve_token() or "").strip()
    if not token:
        return {}, "no Lens token available"

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    # Every term must appear, in the title or the abstract. AND rather than OR:
    # a single shared word ("oral", "acid") matches most of a large portfolio and
    # would flag everything, which is the same as flagging nothing.
    must = [
        {
            "multi_match": {
                "query": t,
                "fields": ["title", "abstract"],
                "operator": "and",
            }
        }
        for t in terms
    ]
    body = {
        "query": {
            "bool": {
                "must": must,
                "should": [{"match_phrase": {"applicant.name": a}} for a in aliases],
                "minimum_should_match": 1,
            }
        },
        "size": config.GATE_PAGE_SIZE,
    }
    try:
        r = requests.post(
            "https://api.lens.org/patent/search",
            headers=headers,
            data=json.dumps(body),
            timeout=30,
        )
    except requests.RequestException as exc:
        return {}, f"{type(exc).__name__}: {exc}"
    if r.status_code != 200:
        return {}, f"HTTP {r.status_code}: {r.text[:120]}"

    owned = {}
    for hit in r.json().get("data") or []:
        if hit.get("lens_id"):
            owned[hit["lens_id"]] = (
                f"{hit.get('jurisdiction', '')}{hit.get('doc_number', '')}"
                or hit["lens_id"]
            )
    time.sleep(config.GATE_REQUEST_DELAY)
    cache_path.write_text(
        json.dumps({"owned": owned, "terms": terms, "aliases": aliases})
    )
    return owned, ""


# 2. no_transferable_mechanism, is there anything mechanistic to transfer?

MECHANISM_SYSTEM = """\
You are deciding one narrow question about each patent: does it claim something \
mechanistic that could be transferred to another application, or is there \
nothing to transfer?

TRANSFERABLE means the independent claims recite a structure, a geometry, a \
process step, an ordered sequence, or a specific physical or chemical \
interaction. Something a person could point at and say "this is the thing that \
does the work".

NOT TRANSFERABLE means the claims are a composition laundry list (a broad \
Markush group or a long menu of interchangeable ingredients with no stated \
mechanism), a bare use claim, or a claim so broad it recites an outcome rather \
than a means of reaching it.

A METHOD-OF-TREATMENT CLAIM IS NOT AUTOMATICALLY A BARE USE CLAIM. Claims of \
the shape "a method of treating X comprising applying/administering Y" are \
common, and whether they transfer depends entirely on what Y is. Ask one \
question: does the claim name the thing that does the work?

  TRANSFERABLE — "a method for healing a wound comprising applying platelet- \
derived growth factor and insulin-like growth factor-1, each being pure so as \
to yield a single major band on a polyacrylamide gel". Two named agents and a \
purity criterion. A person can point at the actives and the standard they must \
meet. The "applying to a wound" wrapper does not make this a bare use claim.

  NOT TRANSFERABLE — "a method of treating inflammation comprising \
administering a therapeutically effective amount of a compound of Formula I". \
The active is a placeholder. There is nothing to point at.

So: a specific, named agent or combination of agents recited in a use claim IS \
a transferable mechanism, even when the claim recites no structure, geometry or \
process step. Do not answer NO merely because the claim opens with "a method of \
treating" or "a method for healing" and states an amount.

The distinction is not how good the patent is, how relevant it is, or how hard \
adapting it would be. A brilliant patent with nothing but a laundry list is NOT \
TRANSFERABLE. A mediocre patent claiming one specific geometry IS transferable. \
A patent naming two specific proteins applied to a tissue IS transferable.

Judge only the claim text you are given. If claims were not retrieved, answer \
UNKNOWN rather than guessing from the title or abstract — an abstract almost \
always sounds mechanistic even when the claims are a list.

Respond ONLY with valid JSON. No prose, no markdown fences."""

MECHANISM_USER = """\
For each patent, decide whether its claims contain a transferable mechanism.

{candidates}

---
Respond with this JSON object and nothing else:
{{
  "verdicts": [
    {{"patent_id": "<id>",
      "transferable": "<YES|NO|UNKNOWN>",
      "mechanism": "<the specific structure/step/interaction, or null if NO>",
      "evidence_quote": "<short verbatim fragment from the claims, or null>",
      "confidence": "<HIGH|MEDIUM|LOW>"}}
  ]
}}"""


def no_transferable_mechanism(
    candidates: list[dict], challenge_id: str, store
) -> dict[str, dict]:
    """
    Disqualify patents whose claims carry no mechanism to transfer.

    Batched Haiku, same shape as Tier A. A patent whose claims never arrived is
    UNKNOWN and survives: eliminating on absent evidence would cut candidates
    for a retrieval gap rather than for anything about the patent.
    """
    verdicts: dict[str, dict] = {}
    judgeable = []
    for c in candidates:
        claims = (c.get("claims_text") or "").strip()
        if not claims:
            verdicts[c["patent_id"]] = _result(
                UNKNOWN,
                "claims were not retrieved for this patent; not judged",
                confidence="LOW",
            )
        else:
            judgeable.append(c)

    for i in range(0, len(judgeable), config.GATE_BATCH_SIZE):
        batch = judgeable[i : i + config.GATE_BATCH_SIZE]
        blocks = "\n\n".join(
            f"[{c['patent_id']}] {c.get('title', '')}\n"
            f"CLAIMS:\n{(c.get('claims_text') or '')[:4000]}"
            for c in batch
        )
        result = llm_client.call(
            step=STEP_MECHANISM,
            challenge_id=challenge_id,
            candidate_id=None,
            stage="stage5b_mechanism",
            model=config.MODEL_CHEAP,
            system_prompt=MECHANISM_SYSTEM,
            user_prompt=MECHANISM_USER.format(candidates=blocks),
            max_tokens=config.GATE_MAX_TOKENS,
            temperature=0.0,
        )

        if result.get("_parse_error"):
            store.chain.warn(
                STAGE,
                f"mechanism batch {i // config.GATE_BATCH_SIZE + 1} returned "
                f"unparseable JSON; its {len(batch)} candidates are unjudged",
            )
            for c in batch:
                verdicts[c["patent_id"]] = _result(
                    UNKNOWN, "mechanism screen response was unparseable", "LOW"
                )
            continue

        got = {v.get("patent_id"): v for v in result.get("verdicts") or []}
        for c in batch:
            v = got.get(c["patent_id"])
            if v is None:
                verdicts[c["patent_id"]] = _result(
                    UNKNOWN, "no verdict returned for this patent", "LOW"
                )
                continue
            answer = str(v.get("transferable", "")).upper()
            quote = (v.get("evidence_quote") or "").strip()
            if answer == "NO":
                verdicts[c["patent_id"]] = _result(
                    DISQUALIFIED,
                    "claims carry no transferable mechanism"
                    + (f": {quote}" if quote else ""),
                    confidence=str(v.get("confidence", "MEDIUM")).upper(),
                )
            elif answer == "YES":
                verdicts[c["patent_id"]] = _result(
                    CLEARED,
                    v.get("mechanism") or "mechanism present",
                    confidence=str(v.get("confidence", "MEDIUM")).upper(),
                )
            else:
                verdicts[c["patent_id"]] = _result(
                    UNKNOWN, "screen could not decide from the claim text", "LOW"
                )
    return verdicts


# 3. already_commercialised, is this mechanism sold as a named product?

COMMERCIALISED_SYSTEM = """\
You are checking one thing: is this patent's mechanism already sold as a named \
commercial product in the sponsor's own market?

Search before answering. Your training data cannot tell you what is on shelves \
now, and a product you half-remember is worse than no answer — naming a product \
that does not exist would disqualify a candidate for a fabricated reason.

Answer FOUND only when you can name a specific product or brand AND cite the \
page you found it on. "Several companies make something like this" is NOT_FOUND. \
"This chemistry is well known" is NOT_FOUND. A patent being widely cited, or its \
chemistry appearing in review articles, is NOT commercialisation.

What counts as FOUND: the mechanism this patent claims is being sold, under a \
name, to the sponsor's market, today or recently. The product need not use this \
exact patent — an expired patent's mechanism sold by anyone is the thing that \
makes proposing it pointless, because the sponsor can already buy it.

What does not count:
  A product that merely shares a broad category. Toothpaste containing fluoride \
does not commercialise every fluoride patent.
  A product in an unrelated market. This check is about the SPONSOR's market.
  Research, trials, or announced-but-unlaunched products.
  Your own inference that something "must exist by now".

Being unable to find a product is a legitimate answer and the expected one for \
most patents. Say NOT_FOUND and move on. Do not strain to find something.

Respond ONLY with valid JSON. No prose, no markdown fences."""

COMMERCIALISED_USER = """\
SPONSOR'S MARKET: {market}

PATENT: [{patent_id}] {title}
Assignee: {assignee}
Mechanism claimed:
{mechanism}

---
Search for whether this mechanism is sold as a named product in the sponsor's \
market, then answer.

Respond with this JSON object and nothing else:
{{
  "verdict": "<FOUND|NOT_FOUND>",
  "product_name": "<the specific product or brand, or null>",
  "vendor": "<who sells it, or null>",
  "source_url": "<the page you found it on, or null>",
  "why_it_matches": "<how this product embodies the patent's mechanism, or null>",
  "confidence": "<HIGH|MEDIUM|LOW>"
}}"""


def _market_for(store) -> str:
    """
    The sponsor's market, in the words the challenge itself used.

    The search needs a market to scope to, and "is this sold anywhere at all"
    is the wrong question, a bioactive glass sold for bone grafts does not
    make it commercialised in oral care. Stage 2's desired_outcome is the
    closest thing to a market description the pipeline holds, so it is used
    verbatim rather than paraphrased into something vaguer.
    """
    structured = store.read_artifact("stage2_structuring") or {}
    intake = store.read_artifact("stage1_intake") or {}
    title = (intake.get("parsed") or {}).get("title") or ""
    outcome = (structured.get("desired_outcome") or "").strip()
    who = sponsor_mod.resolve(store).get("display_name") or "the sponsor"
    return (
        f"{who}. Challenge: {title}. What they are trying to achieve: {outcome[:600]}"
    ).strip()


def already_commercialised(
    candidates: list[dict], market: str, challenge_id: str, store
) -> dict[str, dict]:
    """
    Disqualify mechanisms the sponsor can already buy.

    Tier B currently scores commercial maturity as a POSITIVE, "proven in
    commercial products", "already commercially formulated", which is backwards
    here. If the sponsor can buy it, proposing it tells them nothing. On one
    oral-care challenge four of six shortlisted patents covered remineralisation
    technologies already on the shelf: expired patents whose technology
    competitors sell at scale, which is precisely why those products exist.

    One search-enabled call per candidate, so this runs last and only on what
    survived the free checks. A failed search reports UNKNOWN, never NOT_FOUND.
    """
    verdicts: dict[str, dict] = {}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for c in candidates:
        # Cached per (patent, market). Whether a mechanism is on sale is a fact
        # about the patent, not about the run, so re-running the gate, which
        # happens constantly while tuning the other checks, must not re-buy
        # searches at $0.2 a candidate.
        # The search budget is part of the cache identity: the same patent and
        # market answered DISQUALIFIED at 4 searches and CLEARED at 2, so a
        # verdict cached under one budget is not a verdict under another.
        ckey = hashlib.sha1(
            f"{c['patent_id']}|{market}|{config.WEB_SEARCH_MAX_USES}".encode()
        ).hexdigest()[:20]
        cpath = CACHE_DIR / f"commercialised_{ckey}.json"
        if cpath.exists():
            verdicts[c["patent_id"]] = json.loads(cpath.read_text())
            continue

        mech = (
            c.get("gate", {}).get("no_transferable_mechanism", {}).get("evidence")
            or c.get("abstract", "")[:600]
        )
        result = llm_client.call(
            step=STEP_COMMERCIALISED,
            challenge_id=challenge_id,
            candidate_id=c["patent_id"],
            stage="stage5b_commercialised",
            model=config.MODEL_MID,
            system_prompt=COMMERCIALISED_SYSTEM,
            user_prompt=COMMERCIALISED_USER.format(
                market=market,
                patent_id=c["patent_id"],
                title=c.get("title", ""),
                assignee=c.get("assignee", "(unknown)"),
                mechanism=mech,
            ),
            max_tokens=config.COMMERCIALISED_MAX_TOKENS,
            temperature=0.0,
            web_search=True,
        )

        errors = result.get("_search_errors") or []
        searched = result.get("_web_searches", 0)
        if result.get("_parse_error"):
            verdicts[c["patent_id"]] = _result(
                UNKNOWN, "commercialisation screen response was unparseable", "LOW"
            )
            continue
        if errors:
            verdicts[c["patent_id"]] = _result(
                UNKNOWN,
                f"web search failed ({', '.join(sorted(set(errors)))}); not checked",
                "LOW",
            )
            continue

        verdict = str(result.get("verdict", "")).upper()
        product = (result.get("product_name") or "").strip()
        url = (result.get("source_url") or "").strip()
        if verdict == "FOUND" and product:
            # A product name with no source is an unverifiable claim, which is
            # exactly what the prompt forbids. Demote rather than disqualify.
            if not url:
                verdicts[c["patent_id"]] = _result(
                    UNKNOWN,
                    f"named {product!r} but cited no source; not treated as evidence",
                    "LOW",
                )
                continue
            vendor = (result.get("vendor") or "").strip()
            verdicts[c["patent_id"]] = _result(
                DISQUALIFIED,
                f"sold as {product}"
                + (f" by {vendor}" if vendor else "")
                + f" — {url}",
                confidence=str(result.get("confidence", "MEDIUM")).upper(),
            )
        elif not searched:
            verdicts[c["patent_id"]] = _result(
                UNKNOWN, "the model answered without running a search", "LOW"
            )
        else:
            verdicts[c["patent_id"]] = _result(
                CLEARED, f"no commercial product found in {searched} search(es)"
            )

        # UNKNOWN is not cached: it means the check did not run, and a transient
        # search failure must not become a permanent "not checked" on disk.
        if verdicts[c["patent_id"]]["state"] != UNKNOWN:
            cpath.write_text(json.dumps(verdicts[c["patent_id"]]))
    return verdicts


# 4. domain_saturated, is this a field where cross-domain has nothing to offer?


def domain_saturation(cites: dict[str, dict], sponsor: dict) -> dict:
    """
    Per challenge, not per candidate: how much of the field the sponsor already
    holds. Computed from the sponsor_cites verdicts, so it costs nothing extra.

    Measured as the share of ranked candidates the sponsor's own portfolio
    already cites. Above the threshold, a cross-domain candidate is competing
    against a field the sponsor has demonstrably already read, and the pipeline
    has little to offer that their own back catalogue does not.

    An earlier version of this counted expired, on-point near-domain patents in
    the corpus, using cosine similarity as the "on-point" proxy. Measured across
    all 27 corpora it separated nothing: an oral-care challenge scored lower
    than a food-packaging one at every similarity floor from 0.3 to 0.6. Similarity says how
    close a patent is to the problem statement, not whether the sponsor already
    knows it, and those turn out to be different questions. Citation share
    answers the second one directly.
    """
    considered = {
        p: r for p, r in cites.items() if r["state"] in (DISQUALIFIED, CLEARED)
    }
    n_cited = sum(1 for r in considered.values() if r["state"] == DISQUALIFIED)
    rate = n_cited / len(considered) if considered else 0.0
    return {
        "sponsor": sponsor.get("display_name"),
        "candidates_checked": len(considered),
        "already_cited": n_cited,
        "citation_rate": round(rate, 3),
        "threshold": config.DOMAIN_SATURATION_RATE,
        "saturated": bool(considered) and rate >= config.DOMAIN_SATURATION_RATE,
        "measurable": bool(considered),
    }


def _saturation_flag(sat: dict) -> dict | None:
    """SKIP_CHALLENGE as a recommendation, never a silent halt."""
    if not sat["saturated"]:
        return None
    return {
        "code": "SKIP_CHALLENGE",
        # ADVISORY, not BLOCKING: whether a challenge is worth entering is the
        # human's call. The pipeline's job is to make the case visible.
        "severity": "ADVISORY",
        "message": (
            f"{sat['sponsor']} already cites {sat['already_cited']} of "
            f"{sat['candidates_checked']} ranked candidates "
            f"({sat['citation_rate']:.0%}, threshold "
            f"{sat['threshold']:.0%}). In a field this saturated the sponsor has "
            f"demonstrably read the prior art this pipeline searches, and a "
            f"cross-domain candidate competes against expired patents their own "
            f"industry already holds. Consider skipping rather than spending Opus."
        ),
        "detail": {
            k: sat[k] for k in ("already_cited", "candidates_checked", "citation_rate")
        },
    }


# Runner

CHECKS = ("sponsor_cites", "no_transferable_mechanism", "already_commercialised")
# Advisory checks. Recorded per candidate and surfaced to Stage 8, never used
# to remove anything. Kept out of CHECKS so that any future code filtering on
# CHECKS cannot start disqualifying on them by accident.
ADVISORY_CHECKS = ("sponsor_owns_adjacent",)


def run(
    tier_a: dict,
    challenge_id: str,
    store,
    lens_token: str | None = None,
    market: str | None = None,
    check_commercialised: bool = True,
) -> dict:
    """
    Apply every disqualifier to the Tier A survivors.

    Returns the survivors that cleared, plus a per-candidate record of every
    check for the ledger. A candidate is removed if ANY check disqualifies it.
    """
    candidates = tier_a["survivors"]
    who = sponsor_mod.resolve(store)
    store.chain.log(
        STAGE,
        f"sponsor: {who.get('display_name')} "
        f"({len(who.get('aliases') or [])} alias(es))",
    )
    if not who.get("identifiable"):
        store.chain.warn(
            STAGE,
            f"sponsor has no portfolio to search; the "
            f"citation check cannot run ({who.get('source')})",
        )
    elif "NOT in the alias table" in (who.get("source") or ""):
        store.chain.warn(
            STAGE,
            f"sponsor {who['display_name']!r} is not in SPONSOR_ALIASES, so "
            f"assignee matching uses the display name alone and will miss "
            f"patents filed under a variant spelling",
        )

    cites = sponsor_cites(candidates, who, store, lens_token)
    saturation = domain_saturation(cites, who)
    sat_flag = _saturation_flag(saturation)
    if sat_flag:
        store.chain.warn(STAGE, sat_flag["message"], **sat_flag["detail"])
    elif saturation["measurable"]:
        store.chain.log(
            STAGE,
            f"domain saturation {saturation['citation_rate']:.0%} "
            f"(threshold {saturation['threshold']:.0%}); not saturated",
        )

    # Advisory, and run on everything rather than on survivors: a candidate the
    # gate removes still teaches something about how saturated the sponsor's
    # portfolio is, and the ledger is more useful with the record than without.
    adjacent = sponsor_owns_adjacent(candidates, who, store, lens_token)
    n_flagged = sum(1 for v in adjacent.values() if v["state"] == FLAGGED)
    if n_flagged:
        store.chain.warn(
            STAGE,
            f"{n_flagged} candidate(s) sit on subject matter "
            f"{who.get('display_name')} already holds patents on without "
            f"citing them. Not disqualifying, but a proposal that claims "
            f"the field is empty will be wrong on its face",
            flagged=n_flagged,
        )

    results = {
        "sponsor_cites": cites,
        "no_transferable_mechanism": no_transferable_mechanism(
            candidates, challenge_id, store
        ),
        "already_commercialised": {},
        "sponsor_owns_adjacent": adjacent,
    }

    # Gated on saturation as well as on the free checks. At ~$0.25 a candidate
    # this is the only part of the gate that costs real money, and a sponsor who
    # cites none of the retrieved art is not working in it, a competing product
    # in their market is the less likely case, so the check rarely earns its fee.
    rate = saturation.get("citation_rate", 0.0)
    if check_commercialised and not saturation.get("measurable"):
        store.chain.log(
            STAGE,
            "skipping the commercialisation check: saturation "
            "is not measurable for this sponsor",
        )
        check_commercialised = False
    elif check_commercialised and rate < config.GATE_COMMERCIALISED_MIN_SATURATION:
        store.chain.log(
            STAGE,
            f"skipping the commercialisation check: sponsor cites "
            f"{rate:.0%} of candidates, below the "
            f"{config.GATE_COMMERCIALISED_MIN_SATURATION:.0%} floor. Those "
            f"candidates are unchecked for commercialisation, not cleared",
        )
        check_commercialised = False

    # Runs last and only on what the free checks left standing: there is no
    # sense paying to ask whether a patent the sponsor already cites is on sale.
    if check_commercialised:
        still_standing = [
            c
            for c in candidates
            if not any(
                results[n].get(c["patent_id"], {}).get("disqualified")
                for n in ("sponsor_cites", "no_transferable_mechanism")
            )
        ]
        cap = config.GATE_COMMERCIALISED_TOP_N
        if cap and len(still_standing) > cap:
            # Bounded because this is the only check billed per candidate. The
            # ones kept are the highest-similarity survivors, which are the ones
            # Tier B is most likely to shortlist and Tier C to spend Opus on.
            still_standing = sorted(
                still_standing, key=lambda x: -float(x.get("similarity") or 0.0)
            )[:cap]
            store.chain.warn(
                STAGE,
                f"commercialisation check capped at {cap} candidates by "
                f"similarity; the rest are unchecked, not cleared",
            )
        store.chain.log(
            STAGE,
            f"commercialisation check on {len(still_standing)} "
            f"of {len(candidates)} (skipping those already "
            f"disqualified)",
        )
        results["already_commercialised"] = already_commercialised(
            still_standing, market or _market_for(store), challenge_id, store
        )

    cleared, eliminated = [], []
    for c in candidates:
        pid = c["patent_id"]
        checks = {
            name: results[name].get(pid, _result(UNKNOWN, "check did not run", "LOW"))
            for name in CHECKS
        }
        # Elimination is decided on CHECKS alone, before the advisory verdicts
        # are merged in, so an advisory can never remove a candidate even if a
        # future state were to set disqualified=True by mistake.
        failing = [n for n, r in checks.items() if r["disqualified"]]
        advisories = {
            name: results[name].get(pid, _result(UNKNOWN, "check did not run", "LOW"))
            for name in ADVISORY_CHECKS
            if name in results
        }
        checks = {**checks, **advisories}
        record = {
            "patent_id": pid,
            "title": c.get("title", ""),
            "far_only": c.get("far_only", False),
            "checks": checks,
        }
        if failing:
            record["reason_code"] = failing[0].upper()
            record["evidence"] = checks[failing[0]]["evidence"]
            eliminated.append(record)
        else:
            rec = dict(c)
            rec["gate"] = checks
            cleared.append(rec)

    by_reason: dict[str, int] = {}
    for e in eliminated:
        by_reason[e["reason_code"]] = by_reason.get(e["reason_code"], 0) + 1
    far_in = sum(1 for c in candidates if c.get("far_only"))
    far_out = sum(1 for c in cleared if c.get("far_only"))

    store.chain.log(
        STAGE,
        f"{len(candidates)} survivors -> {len(cleared)} cleared, "
        f"{len(eliminated)} disqualified {by_reason or ''}",
    )
    store.chain.log(STAGE, f"far-domain-only: {far_in} in, {far_out} out")
    unknowns = sum(
        1 for c in cleared for r in c["gate"].values() if r["state"] == UNKNOWN
    )
    if unknowns:
        store.chain.warn(
            STAGE,
            f"{unknowns} check(s) across the cleared set "
            f"returned UNKNOWN; those candidates were not "
            f"actually verified, only not disqualified",
        )
    if not cleared:
        store.chain.warn(
            STAGE, "every candidate was disqualified; nothing reaches ranking"
        )

    return {
        "cleared": cleared,
        "eliminated": eliminated,
        "sponsor": who,
        "saturation": saturation,
        "commercialisation_checked": check_commercialised,
        "flags": [sat_flag] if sat_flag else [],
        "stats": {
            "in": len(candidates),
            "cleared": len(cleared),
            "eliminated": len(eliminated),
            "by_reason": by_reason,
            "far_only_in": far_in,
            "far_only_out": far_out,
            "unknown_checks": unknowns,
        },
    }
