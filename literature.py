"""Checks PUBLISHED parameters in the Stage 7b analysis against the challenge's own
scholarly corpus.

Stage 4 retrieved a scholarly corpus per challenge alongside the patent one:
14,162 articles across the 27 live challenges, 83% carrying a DOI, all with
abstracts.

What they are for is narrow. The analysis in Stage 7b types every parameter
PATENT, PUBLISHED or ASSUMED, and a PUBLISHED one names its source in free text
recalled by the model. That is the most attackable thing in a submission: an
engineer who doubts one constant discards the whole estimate, and a source that
turns out not to exist discards the whole submission. This module supplies real
records so a citation can be checked, and Stage 7b refuses DOIs that did not
come from here.

Three constraints the implementation enforces rather than requests:

  Only abstracts exist. Full text was never retrieved, and an abstract almost
never states the numeric value of a material constant. So the screen returns two
different answers, the abstract states the quantity, or the article is where a
reader would go to find it, and a claimed verbatim quote is checked against the
abstract it supposedly came from before it is believed.

  Every offered record has a DOI. That drops 17% of the corpus and buys the
guarantee that makes the rest work: a DOI appearing in an analysis either exists
in the corpus that produced it or is a fabrication, and telling those apart is a
set membership test.

  Nothing here blocks. A missing corpus, an absent embedding stack or a failed
screen degrades the analysis to what it does today, which is what it did before
this module existed. Evidence that strengthens a proposal must not be able to
stop one.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import config
import llm_client

STAGE = "literature"
STEP_SCREEN = "literature_screen"
STEP_WEB = "literature_web"

# The scholarly corpus is written beside the patent corpus by Stage 4 but is not
# a registered stage artifact, so it is read by path.
CORPUS_FILENAME = "04_corpus.scholarly.json"

# Support strengths, strongest first. VALUE means the abstract itself carries the
# quantity; METHOD means the article is where the quantity is established and
# citing it is honest even though the number is not in the abstract.
VALUE = "VALUE"
METHOD = "METHOD"
NONE = "NONE"

_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "are",
    "was",
    "were",
    "has",
    "have",
    "had",
    "its",
    "their",
    "which",
    "into",
    "than",
    "then",
    "when",
    "where",
    "what",
    "how",
    "why",
    "can",
    "could",
    "would",
    "should",
    "will",
    "may",
    "might",
    "must",
    "not",
    "but",
    "any",
    "all",
    "each",
    "such",
    "using",
    "used",
    "use",
    "based",
    "study",
    "studies",
    "paper",
    "article",
    "result",
    "results",
    "value",
    "values",
    "between",
    "during",
    "under",
    "over",
    "more",
    "most",
    "less",
    "least",
    "other",
    "also",
    "well",
}


# Corpus


def corpus_path(store) -> Path:
    return Path(store.dir) / CORPUS_FILENAME


def load_corpus(store) -> list[dict]:
    """
    The challenge's scholarly records, filtered to what can honestly be cited.

    Returns [] rather than raising when the corpus is absent: a challenge
    retrieved before the scholarly source existed is a normal state, not an
    error, and the caller degrades to no literature support.
    """
    path = corpus_path(store)
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return []

    records = ((payload.get("data") or {}).get("corpus")) or []
    if config.LITERATURE_REQUIRE_DOI:
        records = [r for r in records if (r.get("doi") or "").strip()]
    return [r for r in records if (r.get("abstract") or "").strip()]


def known_dois(corpus: list[dict]) -> set[str]:
    """Every DOI a citation is allowed to name, normalised for comparison."""
    return {normalise_doi(r.get("doi")) for r in corpus if r.get("doi")}


def normalise_doi(doi: str | None) -> str:
    """
    Strip the prefixes a DOI arrives with so two spellings of one identifier
    compare equal. Models write "doi:10.1/x", "https://doi.org/10.1/x" and
    "10.1/x" interchangeably.
    """
    s = (doi or "").strip().lower()
    s = re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", s)
    s = re.sub(r"^doi:\s*", "", s)
    return s.rstrip(" .,;)")


DOI_PATTERN = re.compile(r"10\.\d{4,9}/[^\s\"'<>,;)\]]+", re.IGNORECASE)
URL_PATTERN = re.compile(r"https?://[^\s\"'<>,;)\]]+", re.IGNORECASE)


def dois_in(text: str) -> list[str]:
    """Every DOI-shaped string in a block of text."""
    return [normalise_doi(m.group(0)) for m in DOI_PATTERN.finditer(text or "")]


def urls_in(text: str) -> list[str]:
    """Every http(s) URL in a block of text, trailing punctuation trimmed."""
    return [m.group(0).rstrip(".,;)") for m in URL_PATTERN.finditer(text or "")]


# Retrieval


def _tokens(text: str) -> list[str]:
    return [
        t
        for t in re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        if t not in _STOPWORDS
    ]


def _record_text(rec: dict) -> str:
    return f"{rec.get('title') or ''}. {rec.get('abstract') or ''}"


def lexical_search(
    corpus: list[dict], query: str, top_k: int | None = None
) -> list[dict]:
    """
    IDF-weighted token overlap.

    The fallback when the embedding stack is absent, and better than it sounds
    for this job: a need reads "Carreau-Yasuda parameters for HMWHDPE", and the
    terms that identify the right article are exactly the rare ones IDF favours.
    Dense retrieval beats it on paraphrase, which is why it is the fallback.
    """
    q = set(_tokens(query))
    if not q or not corpus:
        return []

    docs = [set(_tokens(_record_text(r))) for r in corpus]
    n = len(docs)
    idf = {}
    for term in q:
        df = sum(1 for d in docs if term in d)
        idf[term] = math.log((n + 1) / (df + 1)) + 1.0

    ceiling = sum(idf.values()) or 1.0
    scored = []
    for rec, doc in zip(corpus, docs):
        hit = sum(idf[t] for t in q if t in doc)
        if hit > 0:
            scored.append({"record": rec, "score": hit / ceiling})
    scored.sort(key=lambda x: -x["score"])
    return scored[: top_k or config.LITERATURE_TOP_K]


def _index_dir(store) -> Path:
    return Path(store.corpus_dir) / config.LITERATURE_INDEX_SUBDIR


def ensure_index(corpus: list[dict], store) -> dict:
    """
    Build the scholarly FAISS index if it is not already there.

    Built into its own subdirectory. The previous attempt wrote it next to the
    patent index, and since embedding.build_index writes a fixed corpus.faiss
    name, one silently overwrote the other, every challenge's recorded
    scholarly index block currently points at a file holding patent vectors.

    Returns {} when the embedding stack is unavailable, which is a fallback
    signal rather than an error.
    """
    out_dir = _index_dir(store)
    if (out_dir / "corpus.faiss").exists():
        return {"index_path": str(out_dir / "corpus.faiss"), "built": False}
    try:
        import embedding

        summary = embedding.build_index(corpus, out_dir)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    summary["built"] = True
    return summary


def dense_search(
    corpus: list[dict], query: str, store, top_k: int | None = None
) -> list[dict] | None:
    """
    Cosine search over the scholarly index, or None if it cannot run.

    None and [] mean different things here: None is "dense retrieval is
    unavailable, fall back", [] is "it ran and matched nothing".
    """
    try:
        import embedding

        hits = embedding.search(
            query, _index_dir(store), top_k=top_k or config.LITERATURE_TOP_K
        )
    except Exception:  # noqa: BLE001
        return None

    by_id = {r.get("patent_id"): r for r in corpus}
    out = []
    for h in hits:
        rec = by_id.get(h.get("patent_id"))
        if rec is not None:
            out.append({"record": rec, "score": float(h.get("score", 0.0))})
    return out


def search(
    corpus: list[dict], query: str, store, top_k: int | None = None
) -> tuple[list[dict], str]:
    """Ranked records for one need, plus which retriever produced them."""
    k = top_k or config.LITERATURE_TOP_K
    if config.LITERATURE_USE_EMBEDDINGS:
        hits = dense_search(corpus, query, store, top_k=k)
        if hits is not None:
            return _above_floor(hits), "dense"
    return _above_floor(lexical_search(corpus, query, top_k=k)), "lexical"


def _above_floor(hits: list[dict]) -> list[dict]:
    return [h for h in hits if h["score"] >= config.LITERATURE_MIN_SCORE]


# Relevance screen

SCREEN_SYSTEM = """\
You are deciding whether scientific articles can support one specific factual \
need in an engineering estimate.

WHAT YOU HAVE, AND WHAT YOU DO NOT

Titles and abstracts. Not full text. An abstract almost never states the \
numeric value of a material constant or a model parameter, so "this article \
reports the value" is usually the wrong answer, and inventing a value that is \
not in the text in front of you is worse than returning nothing.

THE TWO USEFUL ANSWERS

VALUE  — the abstract itself states or bounds the quantity. Choose this only \
when you can quote the figure verbatim from the abstract you were given. The \
quote is checked against the abstract; a paraphrase fails the check and the \
article is downgraded.

METHOD — the article investigates this quantity, this material, or this model \
directly, so it is where a reader would go to find or check the number. The \
value is not in the abstract and you must not claim it is. This is the honest \
answer for most genuinely relevant articles.

Everything else is NONE. An article on the same broad topic that does not bear \
on this specific need is NONE. Being interesting is not being relevant.

WHAT MATTERS IN THE JUDGEMENT

The material and the conditions, not the vocabulary. An article measuring the \
quantity on a different polymer at a different temperature may still be METHOD, \
and you should say so in the reason. An article using the same words about a \
different physical question is NONE.

Prefer the article that studied the thing over the article that mentions it. A \
review is METHOD when it tabulates the quantity, and NONE when it merely \
surveys the field.

Respond ONLY with valid JSON. No prose, no markdown fences."""

SCREEN_USER = """\
THE NEED

{need_kind}: {need_text}

This is for an estimate concerning: {context}

CANDIDATE ARTICLES

{articles}

---
Return only the articles that genuinely support the need, best first, at most \
{max_sources}. Returning an empty list is a valid and common answer.

Respond with this JSON object and nothing else:
{{
  "sources": [
    {{"record_id": "<the id in brackets, exactly as given>",
      "support": "<VALUE|METHOD>",
      "why": "<one sentence: what this article supplies for this need>",
      "quote": "<verbatim fragment from THIS article's abstract if support is \
VALUE, otherwise null>",
      "confidence": "<HIGH|MEDIUM|LOW>"}}
  ]
}}"""


def _fmt_articles(hits: list[dict]) -> str:
    out = []
    for h in hits:
        r = h["record"]
        out.append(
            f"[{r.get('patent_id')}] {r.get('title', '')}\n"
            f"  {r.get('journal', '')} ({r.get('year', '')})"
            f"{'  [open access]' if r.get('is_open_access') else ''}\n"
            f"  {(r.get('abstract') or '')[: config.LITERATURE_ABSTRACT_CHARS]}"
        )
    return "\n\n".join(out)


def _normalise_for_quote(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _quote_is_verbatim(quote: str, abstract: str) -> bool:
    """
    Whether a claimed quote actually appears in the abstract it came from.

    Short fragments match almost any text by accident, so anything under the
    configured length fails the check rather than passing it trivially.
    """
    q = _normalise_for_quote(quote)
    if len(q) < config.LITERATURE_QUOTE_MIN_CHARS:
        return False
    return q in _normalise_for_quote(abstract)


def screen(
    need: dict, hits: list[dict], context: str, challenge_id: str, store
) -> list[dict]:
    """
    Haiku decides which retrieved articles bear on this need.

    A VALUE claim whose quote is not in the abstract is demoted to METHOD and
    the quote dropped, on the same principle Tier B and Tier C already apply to
    unquoted compliance claims: the model is trusted for judgement and checked
    on evidence.
    """
    if not hits:
        return []

    # Ids are matched loosely because the prompt prints them inside brackets and
    # the model copies that form back. A whole live run returned "[doi:10.1063/
    # 5.0168264]", matched nothing, and dropped every source it had found while
    # reporting each as a hallucinated record. Earlier runs passed by luck.
    def _key(value: str) -> str:
        return (value or "").strip().strip("[]").strip().lower()

    by_id = {_key(h["record"].get("patent_id")): h for h in hits}
    result = llm_client.call(
        step=STEP_SCREEN,
        challenge_id=challenge_id,
        candidate_id=None,
        stage="literature",
        model=config.MODEL_CHEAP,
        system_prompt=SCREEN_SYSTEM,
        user_prompt=SCREEN_USER.format(
            need_kind=need.get("kind", "NEED"),
            need_text=need.get("text", ""),
            context=context,
            articles=_fmt_articles(hits),
            max_sources=config.LITERATURE_MAX_SOURCES,
        ),
        max_tokens=config.LITERATURE_MAX_TOKENS,
        temperature=0.0,
    )

    if result.get("_parse_error"):
        store.chain.warn(
            STAGE,
            f"relevance screen returned unparseable JSON for "
            f"need {need.get('id')}; it gets no sources",
        )
        return []

    sources = []
    for s in (result.get("sources") or [])[: config.LITERATURE_MAX_SOURCES]:
        hit = by_id.get(_key(s.get("record_id")))
        if hit is None:
            # An id that was not in the candidate list is a hallucinated record,
            # which is the exact failure this module exists to prevent.
            store.chain.warn(
                STAGE,
                f"screen named an article that was not among "
                f"the candidates ({s.get('record_id')}); "
                f"dropped",
            )
            continue
        rec = hit["record"]
        support = str(s.get("support", "")).upper()
        if support not in (VALUE, METHOD):
            continue

        quote = (s.get("quote") or "").strip()
        demoted_from = None
        if support == VALUE and not _quote_is_verbatim(quote, rec.get("abstract")):
            support, demoted_from, quote = METHOD, VALUE, ""

        sources.append(
            {
                "record_id": rec.get("patent_id"),
                "doi": normalise_doi(rec.get("doi")),
                "title": rec.get("title", ""),
                "journal": rec.get("journal", ""),
                "year": rec.get("year"),
                "authors": rec.get("authors", ""),
                "url": rec.get("url", ""),
                "is_open_access": bool(rec.get("is_open_access")),
                "support": support,
                "demoted_from": demoted_from,
                "why": s.get("why", ""),
                "quote": quote or None,
                "confidence": str(s.get("confidence", "MEDIUM")).upper(),
                "retrieval_score": round(hit["score"], 4),
            }
        )
    return sources


# Web search, for the values the corpus structurally cannot hold

WEB_SYSTEM = """\
You are finding a citable reference value for one engineering parameter.

WHY THIS IS SEPARATE FROM THE LITERATURE ALREADY SEARCHED

A corpus of journal abstracts was searched first and found articles ON the \
topic but not the number. That is the normal outcome: material constants live \
in handbooks, standards and datasheets, and almost never appear in an abstract. \
You are looking for the number itself and for something a reader can open.

WHAT COUNTS AS A GOOD SOURCE, IN ORDER

  A standard or its published data: ASTM, ISO, DIN, and the test method behind \
the value.
  A reference handbook or a materials database, cited to an edition and a \
table.
  A manufacturer's technical datasheet for a named grade. Weaker, because it \
describes one product, but honest and checkable when you say which grade.
  A peer-reviewed paper that reports a measurement.

WHAT DOES NOT COUNT

Course notes, encyclopaedia entries, question-and-answer sites, blog posts, \
vendor marketing, and any page that states a number without saying where it \
came from. A value with no method behind it is not evidence, it is a rumour \
with a URL.

HONESTY

Report only what the pages you actually retrieved say. Give the URL exactly as \
it appeared in your search results; every URL you return is checked against \
those results and one that was not there is discarded. If the searches did not \
turn up a usable value, return an empty list. That is a normal answer and it \
costs nothing: the parameter simply stays ASSUMED, which is honest.

Never widen a value's authority. A single datasheet for one grade is not "the \
published value for HDPE".

Respond ONLY with valid JSON. No prose, no markdown fences."""

WEB_USER = """\
PARAMETER NEEDED: {need_text}

For an estimate concerning: {context}

Search for a reference value. Then respond with this JSON object and nothing \
else:
{{
  "sources": [
    {{"url": "<exactly as it appeared in your search results>",
      "publisher": "<who publishes this: the standards body, handbook, or firm>",
      "kind": "<STANDARD|HANDBOOK|DATASHEET|PAPER>",
      "value": "<the value and units as the page states them>",
      "locator": "<edition and table, standard designation, or grade name>",
      "conditions": "<temperature, grade, or test method the value applies at>",
      "confidence": "<HIGH|MEDIUM|LOW>"}}
  ]
}}"""

WEB_SOURCE_KINDS = {"STANDARD", "HANDBOOK", "DATASHEET", "PAPER"}


def web_support(need: dict, context: str, challenge_id: str, store) -> dict:
    """
    Search the open web for a parameter's reference value.

    The corpus cannot supply material constants and no amount of tuning makes
    it: it holds journal abstracts retrieved to match a challenge, and constants
    live in handbooks and standards. This is the retriever for that gap.

    Every returned URL is checked against the pages the search actually
    returned. That check is the whole reason this is safe to cite: a URL the
    model composed looks exactly like one it read, and only the search results
    tell them apart.
    """
    result = llm_client.call(
        step=STEP_WEB,
        challenge_id=challenge_id,
        candidate_id=None,
        stage="literature_web",
        model=config.MODEL_MID,
        system_prompt=WEB_SYSTEM,
        user_prompt=WEB_USER.format(need_text=need.get("text", ""), context=context),
        max_tokens=config.LITERATURE_WEB_MAX_TOKENS,
        temperature=0.0,
        web_search=True,
        web_search_max_uses=config.LITERATURE_WEB_MAX_USES,
        web_search_blocked_domains=config.LITERATURE_WEB_BLOCKED_DOMAINS,
    )

    retrieved = {r["url"].lower(): r for r in result.get("_web_results") or []}
    errors = result.get("_search_errors") or []

    if result.get("_parse_error"):
        return {
            "sources": [],
            "searched": result.get("_web_searches", 0),
            "error": "response was unparseable",
        }
    if errors:
        # A failed search and a search that found nothing are the same shape in
        # the response and mean opposite things.
        return {
            "sources": [],
            "searched": result.get("_web_searches", 0),
            "error": f"search failed ({', '.join(sorted(set(errors)))})",
        }

    sources, invented = [], []
    for s in (result.get("sources") or [])[: config.LITERATURE_MAX_SOURCES]:
        url = str(s.get("url") or "").strip()
        if url.lower().rstrip("/") not in retrieved and url.lower() not in retrieved:
            invented.append(url)
            continue
        kind = str(s.get("kind", "")).upper()
        sources.append(
            {
                "url": url,
                "title": retrieved.get(url.lower(), {}).get("title", ""),
                "publisher": s.get("publisher", ""),
                "kind": kind if kind in WEB_SOURCE_KINDS else "PAPER",
                "value": s.get("value", ""),
                "locator": s.get("locator", ""),
                "conditions": s.get("conditions", ""),
                "confidence": str(s.get("confidence", "MEDIUM")).upper(),
                "retriever": "web",
            }
        )

    if invented:
        store.chain.warn(
            STAGE,
            f"web screen returned {len(invented)} URL(s) that "
            f"were not in its own search results; dropped",
            urls=invented[:3],
        )

    return {
        "sources": sources,
        "searched": result.get("_web_searches", 0),
        "retrieved_urls": sorted(retrieved),
        "invented": invented,
    }


def find_support(needs: list[dict], context: str, challenge_id: str, store) -> dict:
    """
    Retrieve and screen literature for each need.

    `needs` are {"id", "kind", "text"}. The return carries one entry per need
    plus the DOI allowlist a downstream stage checks citations against.
    """
    empty = {
        "available": False,
        "needs": [],
        "allowed_dois": [],
        "corpus_size": 0,
        "retriever": None,
    }
    if not config.LITERATURE_ENABLED:
        return {**empty, "why_not": "literature support is disabled in config"}
    if not needs:
        # Building the index costs about 75 seconds of CPU on a 500-article
        # corpus. Doing that to search for nothing is the kind of waste that
        # only shows up as an unexplained pause.
        return {
            **empty,
            "why_not": "nothing to look for: Tier B named no inputs for this candidate",
        }

    corpus = load_corpus(store)
    if not corpus:
        store.chain.log(
            STAGE,
            "no scholarly corpus for this challenge; the "
            "analysis runs without literature support",
        )
        return {**empty, "why_not": "no scholarly corpus on disk"}

    index_info = {}
    if config.LITERATURE_USE_EMBEDDINGS:
        index_info = ensure_index(corpus, store)
        if index_info.get("error"):
            store.chain.log(
                STAGE,
                f"dense retrieval unavailable "
                f"({index_info['error']}); using lexical "
                f"matching, which the screen still filters",
            )

    out_needs, retrievers = [], set()
    for need in needs[: config.LITERATURE_MAX_NEEDS]:
        hits, retriever = search(corpus, need.get("text", ""), store)
        retrievers.add(retriever)
        sources = screen(need, hits, context, challenge_id, store)
        out_needs.append({**need, "considered": len(hits), "sources": sources})

    with_sources = [n for n in out_needs if n["sources"]]
    valued = sum(1 for n in out_needs for s in n["sources"] if s["support"] == VALUE)
    store.chain.log(
        STAGE,
        f"{len(with_sources)} of {len(out_needs)} needs matched "
        f"literature ({valued} with a value quoted from an abstract) "
        f"across {len(corpus)} articles",
    )

    allowed_urls = _add_web_support(out_needs, context, challenge_id, store, retrievers)

    return {
        "available": True,
        "needs": out_needs,
        "allowed_dois": sorted(known_dois(corpus)),
        "allowed_urls": allowed_urls,
        "corpus_size": len(corpus),
        "retriever": "/".join(sorted(retrievers)) or None,
        "index": index_info,
    }


def _add_web_support(
    out_needs: list[dict], context: str, challenge_id: str, store, retrievers: set
) -> list[str]:
    """
    Send the needs the corpus could not value out to web search.

    Only those. A need the corpus already answered with a quoted value does not
    need a paid search, and searching every need regardless is how a cheap
    addition becomes the most expensive step in the run.

    Returns the URL allowlist: every page the searches actually returned.
    """
    if not config.LITERATURE_WEB_SEARCH:
        return []

    unvalued = [
        n for n in out_needs if not any(s.get("support") == VALUE for s in n["sources"])
    ]
    if not unvalued:
        return []

    allowed: set[str] = set()
    searched = found = 0
    for need in unvalued[: config.LITERATURE_WEB_MAX_NEEDS]:
        web = web_support(need, context, challenge_id, store)
        searched += web.get("searched", 0)
        allowed.update(web.get("retrieved_urls") or [])
        if web.get("error"):
            need["web_error"] = web["error"]
            continue
        if web["sources"]:
            retrievers.add("web")
            found += len(web["sources"])
            need["web_sources"] = web["sources"]

    store.chain.log(
        STAGE,
        f"web search ran {searched} search(es) across "
        f"{min(len(unvalued), config.LITERATURE_WEB_MAX_NEEDS)} parameter(s) "
        f"the corpus could not value, and found {found} citable source(s)",
    )
    return sorted(allowed)


def sourceable_block(support: dict) -> str:
    """
    The literature, formatted for a prompt that may cite it.

    Only what a citation needs. The abstract is deliberately not repeated here:
    the screen has already read it, and pasting it back invites the model to
    quote a number out of prose that does not contain one.
    """
    if not support.get("available"):
        return (
            "No scholarly corpus was available for this challenge and no "
            "search was run. Every PUBLISHED parameter must therefore be "
            "sourced to a named work with a locator, and no DOI or URL may "
            "be cited: one you wrote here would be one you invented."
        )

    matched = [
        n
        for n in support.get("needs") or []
        if n.get("sources") or n.get("web_sources")
    ]
    if not matched:
        return (
            "The scholarly corpus and the open web were both searched and "
            "nothing citable was found for these parameters. Do not cite a "
            "DOI or a URL: either would be one you invented. Source what you "
            "can to a named work with a locator, and mark the rest ASSUMED."
        )

    L = []
    for need in matched:
        L.append(f"{need.get('kind', 'NEED')}: {need.get('text', '')}")
        for s in need.get("sources") or []:
            tag = (
                "states the value in its abstract"
                if s["support"] == VALUE
                else "where this is established; the value is NOT in the abstract"
            )
            L.append(f"  - doi:{s['doi']}")
            L.append(f"    {s['title']} ({s.get('journal', '')}, {s.get('year')})")
            L.append(f"    {tag}. {s.get('why', '')}")
            if s.get("quote"):
                L.append(f'    verbatim from the abstract: "{s["quote"]}"')
        for s in need.get("web_sources") or []:
            L.append(f"  - {s['url']}")
            L.append(
                f"    {s.get('kind')} from {s.get('publisher') or 'unstated'}"
                f"{': ' + s['locator'] if s.get('locator') else ''}"
            )
            L.append(
                f"    states: {s.get('value', '')}"
                f"{' at ' + s['conditions'] if s.get('conditions') else ''}"
            )
        L.append("")
    L.append(
        "These are options, not instructions. Use the ones that genuinely "
        "support a parameter and ignore the rest: citing a source because "
        "it was offered is worse than leaving the parameter ASSUMED, and "
        "what you pass over is recorded alongside what you take."
    )
    L.append(
        "Cite a web source by its URL exactly as given above, and carry its "
        "locator and conditions into the source field. A datasheet value "
        "applies to the grade it describes, not to the material in general."
    )
    return "\n".join(L)


def offered_evidence(support: dict) -> list[dict]:
    """
    Every source the analysis was shown, flattened, as a menu.

    The point of naming it a menu is that choosing none of it is a legitimate
    answer. Retrieval that must be used is not evidence, it is pressure, and a
    model handed three articles and asked to source a parameter will find a way
    to cite one of them.
    """
    out = []
    for need in support.get("needs") or []:
        for s in need.get("sources") or []:
            out.append(
                {
                    "need_id": need.get("id"),
                    "retriever": "corpus",
                    "ref": f"doi:{s['doi']}",
                    "key": s["doi"],
                    "label": s.get("title", ""),
                    "detail": s.get("why", ""),
                    "support": s.get("support"),
                }
            )
        for s in need.get("web_sources") or []:
            out.append(
                {
                    "need_id": need.get("id"),
                    "retriever": "web",
                    "ref": s["url"],
                    "key": s["url"].lower(),
                    "label": s.get("publisher") or s.get("title", ""),
                    "detail": s.get("value", ""),
                    "support": s.get("kind"),
                }
            )
    return out


def evidence_ledger(support: dict, assumptions: list[dict]) -> dict:
    """
    Which of the offered options the analysis actually took up.

    Recorded because the choice is otherwise invisible: the artifact shows what
    was cited but never what was passed over, and a reviewer asking "was there
    anything better available" has no way to answer it.
    """
    offered = offered_evidence(support)
    taken: dict[str, list[str]] = {}
    for a in assumptions or []:
        for key in [d for d in a.get("cited_dois") or []] + [
            u.lower() for u in a.get("cited_urls") or []
        ]:
            taken.setdefault(key, []).append(a.get("parameter"))

    used, unused = [], []
    for opt in offered:
        params = taken.get(opt["key"])
        (used if params else unused).append(
            {
                **{k: v for k, v in opt.items() if k != "key"},
                **({"parameters": params} if params else {}),
            }
        )

    return {
        "offered": len(offered),
        "used": used,
        "unused": unused,
        "uptake": round(len(used) / len(offered), 2) if offered else None,
    }


_LOCATOR_RE = re.compile("|".join(config.PUBLISHED_LOCATOR_PATTERNS), re.IGNORECASE)


def has_locator(source: str) -> bool:
    """
    Whether a source tells a reader where in it to look.

    "Standard HDPE thermal conductivity from polymer handbooks" does not: it
    asserts the number exists somewhere and gives nowhere to go. An edition and
    a table number does, and so does a standard's designation.
    """
    return bool(_LOCATOR_RE.search(source or ""))


def verify_citations(assumptions: list[dict], support: dict) -> dict:
    """
    Check every DOI an analysis cites against the corpus it was offered.

    A DOI the model produced that is not in the allowlist was not retrieved from
    anywhere; it was recalled or constructed. The parameter keeps its value and
    loses the citation, and is demoted to ASSUMED, because a value whose stated
    source does not exist is not a published one.

    A PUBLISHED parameter with no verified citation and no locator is demoted
    too. On one live engineering run every material constant was typed PUBLISHED and
    sourced to "polymer handbooks" with no edition or table, which a reader
    cannot follow to a number. The value survives; what changes is whether the
    submission calls it published.

    Returns the (mutated) assumptions plus what was found, so the caller can
    warn rather than this function deciding how loud to be.
    """
    allowed = set(support.get("allowed_dois") or [])
    allowed_urls = {u.lower() for u in support.get("allowed_urls") or []}
    fabricated, cited, unlocated = [], [], []

    def demote(a, reason):
        if str(a.get("source_kind", "")).upper() == "PUBLISHED":
            a["source_kind"] = "ASSUMED"
            a["demoted_from"] = "PUBLISHED"
            a["demotion_reason"] = reason

    for a in assumptions or []:
        source = str(a.get("source") or "")
        found = dois_in(source)
        bad = [d for d in found if d not in allowed]
        if bad:
            fabricated.append(
                {"parameter": a.get("parameter"), "dois": bad, "source": source[:200]}
            )
            for d in bad:
                source = re.sub(
                    re.escape(d),
                    "[UNVERIFIED CITATION REMOVED]",
                    source,
                    flags=re.IGNORECASE,
                )
            a["source"] = source
            a["citation_rejected"] = True
            demote(a, "the DOI it cited is not in the retrieved literature")

        good = [d for d in found if d in allowed]
        if good:
            a["cited_dois"] = good
            cited.extend(good)

        urls = [u for u in urls_in(source) if u.lower() in allowed_urls]
        if urls:
            a["cited_urls"] = urls

        # A parameter that survived the citation checks still has to be
        # followable to a number. A DOI names one work and a locator names a
        # place inside one; a URL names only a page that exists, which a pipe
        # seller's resources page also does. Counting URLs here raised the
        # PUBLISHED count while the sourcing behind it got worse.
        if (
            config.PUBLISHED_REQUIRES_LOCATOR
            and str(a.get("source_kind", "")).upper() == "PUBLISHED"
            and not good
            and not has_locator(source)
        ):
            unlocated.append({"parameter": a.get("parameter"), "source": source[:200]})
            demote(a, "no DOI, no URL and no locator into a named work")

    return {
        "assumptions": assumptions,
        "fabricated": fabricated,
        "unlocated": unlocated,
        "verified_dois": sorted(set(cited)),
        "checked": bool(support.get("available")),
    }
