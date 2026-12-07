"""Model tiers, embedding settings, retry policy and paths for the Innoget proposal
pipeline.

Forked from the health pipeline's config.py. All TPP/WHO-specific constants were
dropped; what remains is the model tiering, embedding settings and retry policy,
which carry over unchanged.

Key architectural difference from the health pipeline: there is no global corpus.
Each challenge builds its own corpus under CHALLENGES_DIR/{challenge_id}/, so
there is no DB_PATH / FAISS_PATH / NEEDS_PATH here.
"""

import os
from pathlib import Path

# Paths, everything is per-challenge and self-contained
BASE_DIR = Path(__file__).parent
CHALLENGES_DIR = BASE_DIR / "challenges"
OUTPUTS_DIR = BASE_DIR / "outputs"
DB_PATH = BASE_DIR / "innoget.db"  # cost tracking only

CHALLENGES_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

PIPELINE_LOG_JSONL = OUTPUTS_DIR / "pipeline_log.jsonl"

# API keys
ANTHROPIC_API_KEY: str | None = os.getenv("ANTHROPIC_API_KEY")
# The health pipeline's .env names this LENS_API_TOKEN; accept either so a key
# that works there does not silently fail here. The retrieval sources resolve
# the same pair plus the .env files themselves.
LENS_API_KEY: str | None = os.getenv("LENS_API_KEY") or os.getenv("LENS_API_TOKEN")
USPTO_API_KEY: str | None = os.getenv("USPTO_API_KEY")

# DRY_RUN: LLM calls return registered mocks instead of hitting the API.
DRY_RUN: bool = ANTHROPIC_API_KEY is None

# Pipeline version, bump when a change affects EVERY stage's output.
# Cached per-challenge stage artifacts are keyed on this AND on the per-stage
# versions in challenge_store.STAGE_VERSIONS. Prefer bumping a single stage
# there: bumping this invalidates Stage 4 too, and re-retrieving 16,210 patents
# costs Lens quota that may not exist by the time it is needed.
PIPELINE_VERSION: str = "innoget-v0.1"

# Sponsor identity, who posted each challenge
# Assignee-name variants, for matching a sponsor against a Lens patent portfolio.
# Innoget prints one display name; patent offices record several. Getting these
# wrong fails open, the citation check finds nothing and passes a candidate the
# sponsor already knows, so add variants generously.
# Keys are the display names as Innoget prints them (see sponsor.parse_posted_by).
# Example shape only; fill in the sponsors of the challenges you run. Include
# subsidiaries and acquired brands, which patent offices record separately.
SPONSOR_ALIASES: dict[str, list[str]] = {
    "Example Consumer Goods Inc.": [
        "Example Consumer Goods",
        "Example Consumer Goods Co",
        "EXAMPLE CONSUMER GOODS INC",
        "Example Brand Subsidiary Ltd",
    ],
    "Example Engineering S.A.": ["Example Engineering", "Example Engineering SA"],
}

# Sponsors with no assignee portfolio to search. The citation check must report
# NOT_APPLICABLE for these rather than "no citations found", downstream those
# look identical and mean opposite things.
UNIDENTIFIABLE_SPONSORS: set[str] = {
    "anonymous organization",
    "amnon michael cohen",  # a named individual, not a filing entity
}

# Models, same tiering discipline as the health pipeline
MODEL_CHEAP = "claude-haiku-4-5-20251001"  # Stage 1 fit-screen, Stage 6A
MODEL_MID = "claude-sonnet-4-6"  # Stage 2 structuring, Stage 6B
MODEL_DEEP = "claude-opus-4-6"  # Stage 3 queries, Stage 6C, Stage 8

# Embedding / FAISS, reused verbatim from the health pipeline
EMBEDDING_MODEL = "all-mpnet-base-v2"
EMBEDDING_BATCH_SIZE: int = 16

# Stage 2b, requirement annotation
ANNOTATE_MAX_TOKENS: int = 4000

# Stage 3, query generation
# Both families are always generated. Far-domain is the pipeline's entire
# differentiator, so it is never skipped even when near-domain looks sufficient.
MIN_NEAR_QUERIES: int = 5
MIN_FAR_QUERIES: int = 8
MIN_FAR_DOMAINS: int = 4  # distinct industries far queries must reach
QUERY_GEN_MAX_TOKENS: int = 8000
QUERY_GEN_TEMPERATURE: float = 0.6  # deliberate breadth; this is a search step

# Stage 4, retrieval
RESULTS_PER_QUERY: int = 25
CORPUS_MAX_SIZE: int = 600  # hard cap on the per-challenge corpus

# Stage 5, inspection gate
INSPECTION_TOP_N: int = 20
# If far-domain yields at or below this share of the corpus, the queries
# probably under-reached and the cross-domain edge is lost.
FAR_DOMAIN_MIN_SHARE: float = 0.15
FAR_DOMAIN_MIN_COUNT: int = 5
# Until the pipeline is trusted, Stage 5 halts the run for human sign-off.
REQUIRE_INSPECTION_SIGNOFF: bool = True

# Stage 5b, hard disqualification gate
GATE_BATCH_SIZE: int = 10  # candidates per mechanism-screen call
GATE_MAX_TOKENS: int = 8000
# How many citing patent ids to test per request. Lens accepts a large terms[]
# clause, so this only bounds how much one failed request costs.
GATE_CITER_CHUNK: int = 400
# Lens rejects size > 100 outright ("Parameter 'size' shouldn't be greater than
# 100"), independent of the terms[] length, so results are paged.
GATE_PAGE_SIZE: int = 100
GATE_REQUEST_DELAY: float = 7.0  # Lens allows 10 req/min; stay under it

# Share of ranked candidates the sponsor already cites, above which the gate
# recommends skipping the challenge. Calibrated on nine live challenges, where
# the measured rates were 0%, 0% and 2% (three food and engineering challenges),
# 2%, 12% and 18% (three oral-care challenges), then 32%, 40% and 42% (three
# more oral-care challenges). 0.25 separates the three challenges where the
# sponsor has demonstrably read the field from everything else.
#
# Note this cuts across sponsors rather than along them: two of the six
# oral-care challenges from one sponsor score like the engineering ones. Saturation is a property
# of the challenge, not of the company that posted it.
DOMAIN_SATURATION_RATE: float = 0.25

# Web search, for the commercialisation check. Searches are billed per request
# ($10/1,000), so the cap is a cost control as much as a latency one.
# Measured, not guessed. At 4 the check found the product for one patent in 68k
# input tokens; at 2 it missed it and burned 303k, because hitting the cap
# early makes the server-side loop pause and each resume re-bills the whole
# accumulated context. Fewer searches here is both wronger and dearer.
WEB_SEARCH_MAX_USES: int = 4
# A server-tool loop that hits its iteration cap returns stop_reason="pause_turn".
# How many times to resume it before giving up and reporting UNKNOWN.
WEB_SEARCH_MAX_RESUMES: int = 2
COMMERCIALISED_MAX_TOKENS: int = 4000
# How many surviving candidates get the commercialisation check, highest
# similarity first. This is the only check billed per candidate rather than per
# batch: measured at 4 searches it cost $0.216 each (search results are injected
# into context and billed as input tokens), which is $58 across nine challenges
# -- more than the rest of the pipeline put together. The cap plus a per-patent
# cache and 2 searches instead of 4 brings a full run to roughly $2.
# Set to 0 to check every survivor.
GATE_COMMERCIALISED_TOP_N: int = 12

# Only run the paid check where the sponsor's field looks worked-over enough for
# a competing product to plausibly exist, measured by the same citation rate
# domain saturation uses. A sponsor who cites none of the candidates is not
# active in this art, so a product of theirs (or a rival's) in that market is
# the less likely case, and the check is unlikely to earn its cost.
#
# At 0.05 this skips four of the nine live challenges: three food and
# engineering challenges (0%, 0%, 2%) and one oral-care challenge (2%). The
# oral-care one is the debatable skip -- commercial products plainly exist in
# that market, and the sponsor simply does not cite this particular art. Lower the threshold to ~0.01 to include it, at roughly
# \$3 more per full run.
GATE_COMMERCIALISED_MIN_SATURATION: float = 0.05

# Whether the gate's verdicts actually remove candidates from ranking.
#
# They did not, for the whole life of the gate. Stage 5b wrote its artifact, the
# near-miss ledger read it, novelty read it, and run_tier_b went on taking
# tier_a["survivors"] directly -- so every disqualified candidate stayed in the
# ranking and could be shortlisted, deep-evaluated and proposed. The point of
# the gate was to eliminate on cheap objective grounds BEFORE ranking, and it
# eliminated nothing.
#
# What it cost, measured on the ten proposals drafted before this was found:
# six were for gate-disqualified patents, and three of those were disqualified
# because the sponsor's own portfolio cites the patent -- in one case the
# sponsor held seven patents citing the candidate. Sending those is the exact failure the
# gate exists to prevent.
#
# False restores the old behaviour of ranking every Tier A survivor.
GATE_FILTERS_RANKING: bool = True

# Stage 6, selection funnel
TIER_A_BATCH_SIZE: int = 20  # candidates per Haiku call
TIER_A_MAX_TOKENS: int = 8000
TIER_A_SURVIVORS: int = 40  # cap passed to Sonnet
# Share of the Tier A survivor slots held for the far-only pool when enough
# far-only candidates exist. Ranking within pools at Tier B cannot recover
# candidates the Tier A cap already discarded, and that cap sorts on cosine
# similarity, which far-domain patents score lower on by construction: one
# challenge held 34 far-only candidates and passed 3 of them forward.
# 0.0 restores a straight similarity cap across the combined set.
TIER_A_POOL_SPLIT: float = 0.5
# Measured usage: 8.7k-9.6k on a 40-candidate oral-care shortlist, and exactly
# 12000 (i.e. truncated) on an engineering challenge, whose comparative
# reasoning runs longer. Tier B writes a note per ranked candidate, so the output
# scales with TIER_A_SURVIVORS, headroom here is cheap next to a lost run.
TIER_B_MAX_TOKENS: int = 32000

# Tier B scores four axes, 0-5 each. Adaptation burden is deliberately NOT one of
# them: a cross-domain candidate is worse on that axis by definition, so scoring
# it eliminated precisely what the pipeline exists to find. It survives as a
# reported attribute for the review package, never as a number that ranks.
#
# The shortlist is no longer a fixed size. Told "return at most 6", Sonnet
# returned exactly 6 on nine of ten live challenges regardless of how many were
# any good, so the count carried no information about quality. A candidate now
# has to clear both floors, and returning nothing is a valid, expected outcome.
TIER_B_MIN_BOTTLENECK_FIT: int = 3
TIER_B_MIN_COMPUTABILITY: int = 2
MAX_SHORTLIST: int = 8  # a ceiling, not a target

# Rank far-only against far-only and near against near, never head-to-head.
# Comparing them directly is what produced zero far-domain shortlistings across
# five consecutive oral-care challenges.
TIER_B_RANK_IN_POOLS: bool = True

TIER_C_MAX_TOKENS: int = 16000
TIER_C_CANDIDATES: int = 2  # only the top 1-2 reach Opus
# Hold one of those slots for the best far-domain-only candidate on the shortlist.
# Tier B ranked every far-only candidate out of the top 6 in both live runs, so
# without this no cross-domain candidate is ever deep-evaluated and the pipeline's
# differentiator goes untested. False restores plain top-N by Tier B rank.
TIER_C_FAR_ONLY_SLOT: bool = True

# When every deep-evaluated candidate is disqualified, evaluate the next ones
# down rather than reporting no submission.
#
# Deep evaluation is capped at TIER_C_CANDIDATES because Tier B's ranking is
# supposed to mean something, and it usually does. But the cap decides the
# outcome outright when the top candidates fail: on one challenge both came
# back WEAK_FIT and the challenge produced nothing, while the patent that had
# previously carried a proposal sat at rank 3, one place below the cut, never
# evaluated. Three more challenges in the batch ended the same way.
#
# Backfilling only on total failure keeps the cost where it belongs: a challenge
# whose top candidate is viable pays nothing extra, and one that would otherwise
# yield nothing spends another round rather than ending empty.
# Three rounds, measured across every challenge that would otherwise have ended
# empty. Two of the four were recovered, both at rank 3, both below candidates
# Tier C judged WEAK_FIT with LOW confidence:
#
#   challenge A -> rank-3 candidate, STRONG_FIT / HIGH  (round 1)
#   challenge B -> rank-3 candidate, VIABLE_WITH_ADAPTATION / MEDIUM (round 1)
#
# The other two exhausted their shortlists and found nothing, one at 12
# candidates evaluated and one at 6. That half of the result matters
# as much -- their emptiness is a property of the corpus rather than of the cap,
# and no further spend there is warranted.
#
# Both recoveries landing at rank 3 is the uncomfortable part. It says Tier B's
# ordering is not reliable near the cut, and backfilling treats that symptom
# rather than the cause.
#
# Caveat added after a second-pass audit: the challenge A recovery cited above
# is itself gate-disqualified (the sponsor's own
# portfolio cites it) -- the mechanism still worked as designed (it surfaced a
# real Tier C evaluation one round down), but that specific recovery did not
# turn into a submittable proposal, so the measured payoff is smaller than the
# two-recoveries framing above suggests.
TIER_C_BACKFILL_ROUNDS: int = 3

# A near-domain winner does not proceed to a proposal. The sponsor has already
# searched their own field, so a near-domain patent is one they plausibly know:
# the pipeline's contribution there is the finding itself, not a submission.
#
# OFF, because the premise it rested on turned out to be false. The rule traded
# a near-domain candidate away to protect a scarce submission slot, and Innoget
# accepts more than one submission per challenge, so there is no slot to protect.
# That reasoning alone is enough to justify OFF and does not depend on any
# specific patent.
#
# The measurement originally cited alongside it does not hold up: a second-pass
# audit found the "only STRONG_FIT verdict anywhere in the run" this comment
# named does not appear in any current Tier C artifact, and the actual only
# STRONG_FIT/HIGH verdict in the project is in Arm A, gate-cleared, unaffected
# by this setting either way. The near-domain candidate this comment also
# cited is a patent the
# now-working gate eliminates on its own merits. Re-measure before citing a
# specific recovered patent here again.
#
# The caution behind it still holds and now lives where it belongs: the review
# package records that a candidate came from the sponsor's own field, so a human
# weighs "they may already know this" against a proposal that costs nothing to
# send. True restores routing near-domain winners to NO_SUBMISSION.
NEAR_DOMAIN_ROUTES_TO_NO_SUBMISSION: bool = False

# Literature support, evidence from the per-challenge scholarly corpus
# Stage 4 retrieved 14,162 scholarly articles across the 27 challenges and no
# stage read them. These constants govern the module that does.
LITERATURE_ENABLED: bool = True

# Records shown to the relevance screen per need, and kept afterwards. Top-K is
# generous because the screen is the filter; keeping three is because a fourth
# citation for the same parameter adds length rather than support.
LITERATURE_TOP_K: int = 12
LITERATURE_MAX_SOURCES: int = 3

# Screening is one Haiku call per need, so this caps the calls per challenge.
LITERATURE_MAX_NEEDS: int = 10
LITERATURE_MAX_TOKENS: int = 4000
LITERATURE_ABSTRACT_CHARS: int = 900

# Retrieval floor. Below this the article is off-topic enough that showing it to
# the screen mostly invites a charitable reading of an unrelated abstract.
# Applies to the dense score when embeddings are available, and to the lexical
# score otherwise, which is why it is deliberately low.
LITERATURE_MIN_SCORE: float = 0.20

# The scholarly index lives in its own subdirectory. It used to be built into
# corpus/ alongside the patent index, and since embedding.build_index writes a
# fixed corpus.faiss filename, whichever ran second silently overwrote the
# other: every challenge's recorded scholarly index block points at a file that
# now holds patent vectors.
LITERATURE_INDEX_SUBDIR: str = "scholarly"
# Dense retrieval needs faiss + sentence-transformers. When they are absent the
# module falls back to IDF-weighted lexical overlap rather than failing, because
# the screen catches what weaker retrieval lets through. Set False to force the
# lexical path.
LITERATURE_USE_EMBEDDINGS: bool = True

# A cited article must be checkable, so only records carrying a DOI are offered
# to the model. That drops 17% of the corpus and buys a hard guarantee: every
# DOI in an analysis can be verified against the corpus it came from.
LITERATURE_REQUIRE_DOI: bool = True

# A "verbatim quote" shorter than this verifies against almost any abstract by
# accident, which makes the substring check that demotes unquoted claims
# meaningless.
LITERATURE_QUOTE_MIN_CHARS: int = 25

# What counts as a locator for a PUBLISHED parameter that carries no DOI.
#
# Measured on a live engineering run: all twelve sources the corpus supplied came back
# as METHOD, none as VALUE, so not one material constant was actually sourced
# from a retrieved article. Every PUBLISHED parameter still described its value
# as "standard HDPE ... from polymer handbooks", which a reader cannot check.
#
# Handbooks are the right source for standard constants, a polymer engineer
# accepts Tadmor & Gogos over a journal DOI for thermal conductivity, but only
# when the citation says where in it to look. These patterns are the accepted
# forms, and the prompt states the same list so the model is told the bar it is
# being held to.
PUBLISHED_LOCATOR_PATTERNS: list[str] = [
    r"\btable\s*\.?\s*[0-9IVXA-Z]",  # Table 5.1, Table A-2
    r"\bpp?\.\s*[0-9]",  # p. 214, pp. 88-91
    r"\bpages?\s+[0-9]",
    r"\b(?:section|sec\.|chapter|ch\.)\s*[0-9IVX]",
    r"\b(?:fig(?:ure)?|eq(?:uation)?)\s*\.?\s*[0-9]",
    r"\b\d+(?:st|nd|rd|th)\s+ed(?:\.|ition)\b",  # 2nd ed.
    r"\bISBN\b",
    r"\bASTM\s*[A-Z]?\d",  # a standard is its own locator
    r"\bISO\s*\d",
    r"\bDIN\s*\d",
]

# Whether a PUBLISHED parameter with neither a verified DOI nor a locator is
# demoted to ASSUMED. The value survives either way; what changes is whether the
# submission calls it published when a reader cannot go and look.
#
# A bare URL does not satisfy this. When it did, the
# count of PUBLISHED parameters went UP while the evidence behind them got
# worse: a vendor page is followable, so the check passed, so nothing was
# demoted, and the labelling grew more confident than the sourcing deserved. A
# rule that makes weak parameters look strong is worse than no rule. A DOI names
# one work; a locator names a place inside one; a URL only names a page that
# exists.
PUBLISHED_REQUIRES_LOCATOR: bool = True

# Web search, for the values the corpus structurally cannot hold. Material
# constants live in handbooks, standards and datasheets, none of which are
# journal articles and none of which would put the number in an abstract, so no
# amount of tuning the corpus retriever reaches them.
#
# Only needs the corpus could not answer with a quoted value are searched, and
# only this many, because this is the one part of the stage billed per request.
#
# MEASURED, and far worse than the estimate. Extrapolating the commercialisation
# check's $0.216 per call suggested about $0.90 on top of a $0.48 stage. The
# measured run cost $3.82: 16 searches, and input tokens went from 17,648 to 974,875.
# Search results are injected into context and billed as input, and every need
# hit WEB_SEARCH_MAX_USES, which pauses the server-side loop so each resume
# re-bills the whole accumulated context. That is the same pathology recorded
# above for the gate, and it is worse here because four needs each run the loop.
#
# At this price Stage 7b alone is roughly $38 across a ten-challenge batch. Set
# LITERATURE_WEB_SEARCH False to fall back to corpus-only at $0.48.
#
# OFF, on the measurement rather than the theory. Blocking the junk domains
# moved the junk rather than removing it: the second run cited a pipe seller's
# resources page for four of six PUBLISHED parameters, plus a trade-site
# processing guide and a machining vendor's PDF, while passing over the two real
# papers it retrieved. The good sources for a standard material constant are
# handbooks and standards, which are not on the open web at all, so the search
# reliably finds the wrong kind of page and reliably makes a weak parameter look
# firm. $3.22 per challenge against $0.48 without it.
#
# The machinery stays wired and tested. Turn it on for a challenge whose
# parameters are genuinely web-findable, a regulatory limit, a published
# standard, a market figure, rather than for material constants.
LITERATURE_WEB_SEARCH: bool = False
LITERATURE_WEB_MAX_NEEDS: int = 4
LITERATURE_WEB_MAX_TOKENS: int = 4000

# Domains the search must not return.
#
# The screen prompt ranks source types, but `kind` is whatever the model says it
# is, and on the first live run a vendor equipment guide declared itself a
# datasheet and was cited for barrel temperature. Ranking a source after it is
# already in the context is the wrong place to do it: the page has been paid for
# in input tokens and the model has already read it.
#
# Blocking is done at the tool instead, so these are never retrieved. A blocklist
# rather than an allowlist because the good domains are challenge-specific, the
# right sources for polymer rheology and for oral care share nothing, while the
# bad ones are the same everywhere. The API caps each list at 64 hostnames and
# covers subdomains automatically; web search (unlike web fetch) also accepts a
# path suffix, which is how the ScienceDirect entry blocks aggregated topic
# pages without losing the actual articles.
LITERATURE_WEB_BLOCKED_DOMAINS: list[str] = [
    "researchgate.net",  # figure and preprint stubs, not the paper
    "academia.edu",
    "sciencedirect.com/topics",  # aggregated snippets; real articles stay
    "patents.google.com",  # patents are the input here, not evidence
    "wikipedia.org",
    "quora.com",
    "reddit.com",
    "stackexchange.com",
    "stackoverflow.com",
    "chegg.com",
    "coursehero.com",
    "studocu.com",
    "scribd.com",
    "slideshare.net",
    "answers.com",
    "youtube.com",
    "pinterest.com",
]

# Search budget for the literature call specifically.
#
# The gate's note records that LOWERING its cap cost more, because hitting the
# cap pauses the server-side loop and every resume re-bills the accumulated
# context. One engineering run hit the cap of 4 on all four needs and spent 244k input
# tokens each, so this raises the ceiling to let the loop finish in one turn.
# That is the untested direction, and it is the cheap one to try.
LITERATURE_WEB_MAX_USES: int = 6

# Claim interpretation, the fork before the arithmetic
# Four Stage 7b runs on the same candidate printed 1.9, 1.446, 1.015 and
# 1.008, and every one of them read the patent's velocity sentence differently
# without saying so. The variance was never in the arithmetic.
INTERPRETATION_ENABLED: bool = True
INTERPRETATION_MAX_TOKENS: int = 8000
INTERPRETATION_CLAIMS_CHARS: int = 12000
INTERPRETATION_DESCRIPTION_CHARS: int = 8000
# A quote shorter than this matches almost any claim text by accident, which
# would make the check that discards paraphrased readings meaningless.
INTERPRETATION_QUOTE_MIN_CHARS: int = 30
# Each unresolved branch is a separate Opus analysis. A claim reported as
# admitting more than this many readings is a model enumerating possibilities
# rather than finding an ambiguity.
INTERPRETATION_MAX_BRANCHES: int = 2

# Whether the model's stated resolution may narrow the analysis to one branch.
#
# False, on measurement. Across seven live runs on five patents, every fork it
# found resolved to R1, and R1 is always the first reading it listed. UNRESOLVED
# never fired once, for a step whose premise is that some claims do not resolve.
# A model that lists its preferred reading first and then resolves to it is
# rationalising a choice already made, not adjudicating one, so the resolution is
# recorded as an argument a human can weigh and is not allowed to act as a
# filter. Both readings get computed and the proposal reports the range.
#
# The fork itself is trustworthy on the same evidence: three runs named the
# same question with the same claim quotes, and one of five patents came back
# unambiguous, so it is not simply reporting that old claims read vaguely.
INTERPRETATION_TRUST_RESOLUTION: bool = False

# Stage 7b, original analysis
ANALYSIS_DIR = BASE_DIR / "analysis"
ANALYSIS_MAX_TOKENS: int = 16000
# Generated scripts run in a subprocess. The timeout is the only thing stopping
# a script that loops forever from hanging the run.
ANALYSIS_TIMEOUT_SEC: int = 120
# A proposal with no computed number is the document this stage exists to
# prevent, so a failed analysis blocks Stage 8 rather than letting it fall back
# to prose. Set False to allow prose-only proposals again.
ANALYSIS_BLOCKS_PROPOSAL: bool = True

# The analysis predicts the range it expects its own script to print, before the
# script runs. A result outside that range means the arithmetic and the physical
# reasoning disagree, and one of them is wrong.
#
# The miss is measured in widths of the model's own predicted band rather than as
# a percentage, because these quantities are often ratios near 1.0 where every
# relative tolerance reads as generous: the first such run printed 1.9 against a
# predicted 1.35-1.55, which is 31% off by magnitude and a different claim about
# the mechanism. In band widths it is a 1.75 miss. The second run printed 1.015
# against a predicted 1.08-1.15, a 0.93 miss.
#
# 1.0 therefore blocks the first and flags the second, which is the intended
# split: a full band width outside your own prediction is a contradiction, less
# than that is a warning for the reviewer.
ANALYSIS_PREDICTION_BLOCKS_PROPOSAL: bool = True
ANALYSIS_PREDICTION_MAX_MISS: float = 1.0
# A model that predicts a single point gives its band zero width, which would
# make any deviation an infinite miss. Such a band is treated as this fraction
# of its own midpoint instead.
ANALYSIS_PREDICTION_MIN_BAND: float = 0.05

# How much wider than its own low end a result's high end may be before the
# headline stops meaning anything.
#
# Nothing checked this until it was looked for. The prediction check catches a
# script that disagrees with its author; it says nothing about a script whose
# own uncertainty swallows its answer. Measured across all fifteen analyses run:
#
#   challenge B   1158.3, range 0.41 to 1,633,742       3,973,110x
#   challenge A   0.59 hours, range 0.02 to 637.8          31,890x
#
# Both had passed every existing check, and the first was already packaged for
# submission with its parameter table attached. A sponsor's engineer reading a
# headline of 1158 beside a range covering six orders of magnitude learns only
# that the number was not worth printing.
#
# 100 is a judgement, not a measurement: two orders of magnitude still supports
# an order-of-magnitude claim, and beyond that the figure is decoration. It
# reports rather than blocks, because a wide range on an honest model is a real
# result and the reviewer should decide.
ANALYSIS_MAX_RANGE_SPAN: float = 100.0

# Near-miss ledger
# How many complementary pairings to record per candidate. The pairing signal
# degrades fast past the first few: a candidate that "pairs with" a dozen others
# is really just one that covers very little on its own.
LEDGER_MAX_PAIRS: int = 3

# Stage 7 / 8, selection and proposal
FINAL_SELECTION_MAX: int = 2
PROPOSAL_MAX_TOKENS: int = 16000
PROPOSAL_TEMPERATURE: float = 0.7  # cadence variation is a requirement here

# LLM client retry policy, carried over unchanged
LLM_MAX_RETRIES: int = 3
LLM_RETRY_BASE_SEC: float = 2.0

# HTTP / scraper, carried over unchanged
SCRAPER_TIMEOUT: int = 15
SCRAPER_DELAY_SEC: float = 2.0
SCRAPER_MAX_RETRIES: int = 3
