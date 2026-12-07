# Patent Pipeline: Open Innovation Challenges

Companies publish technical challenges on [Innoget](https://www.innoget.com) seeking solutions from outside their organizations. Potential solutions may exist in expired patents from unrelated industries, where similar physical problems are described using different terminology. I developed a pipeline to identify these patents, evaluate them against the challenge requirements, estimate their potential performance through computational analysis and draft proposals for human review.

This repository contains the pipeline implementation, including its prompts, evaluation rubrics, screening criteria and a 118-test suite using mock patents. Challenge texts, retrieved corpora, proposals and analyses from live runs are not included.

Developed August–October 2026, extending my earlier patent-screening pipeline for global health technologies. Some modules retain references to the health pipeline.

```mermaid
flowchart TB
    subgraph find ["Find candidates"]
        direction LR
        A[Challenge text] --> B["1-2b  Intake and<br/>requirements"]
        B --> C["3  Cross-domain<br/>queries"]
        C --> D["4  Retrieval<br/>(patents + papers)"]
        D --> E{"5  Human<br/>inspection"}
    end
    subgraph choose ["Choose, compute, write"]
        direction LR
        F["6A  Tier A screen"] --> G["5b  Disqualification<br/>gate"]
        G --> H["6B / 6C  Ranking and<br/>deep evaluation"]
        H --> I["7 / 7b  Selection and<br/>computed analysis"]
        I --> J["8  Proposal"]
        J --> K["9  Review package<br/>for a human"]
        G -. eliminated .-> L[Near-miss ledger]
        H -. eliminated .-> L
    end
    find --> choose
```

## Results from live challenges

| Metric | Result |
|---|---:|
| Challenges evaluated | 27 |
| Patents retrieved | 16,200 |
| Proposals generated | 11 |
| Challenges for which proposals were generated | 9 |
| Candidates analyzed using quantitative physical models | 9 |

The quantitative analyses include models of polymer melting in screw extruders (Tadmor) and diffusion-controlled release (Higuchi). The estimates are model-based predictions, not experimentally validated performance measurements. Proposals have been submitted to industrial challenges, including those sponsored by Procter & Gamble and DCR S.A.; submissions are made manually rather than by the pipeline.

## Retrieval and selection

Unlike my earlier pipeline, which screened a shared corpus against multiple product needs, this pipeline builds a separate corpus for each challenge. It reformulates the challenge in terms of its underlying physical problem and generates two types of queries: near-domain queries within the sponsor's field and far-domain queries targeting other industries that encounter similar problems.

Because retrieval is already tailored to the challenge, initial relevance screening plays a smaller role. The main design problems are generating effective cross-domain queries and selecting the most suitable candidate from the retrieved documents.

## Quality tracking

The pipeline separates evaluation into three layers:

| Log label | Scope |
|---|---|
| `CEILING` | Query generation and retrieval coverage |
| `SELECTION` | Candidate screening, ranking and evaluation |
| `PRESENTATION` | Analysis and presentation of the selected candidate |

A candidate missed during retrieval cannot be recovered by subsequent evaluation. Log events are tagged by layer, and each run produces a summary to help identify where problems occurred.

## Stages

| Stage | File | Model | Function |
|---|---|---|---|
| 1 | `stage1_intake.py` | Haiku | Extracts structured fields and determines whether a patent could address the challenge: proceed, proceed-with-flag or decline. |
| 2 | `stage2_structuring.py` | Sonnet | Extracts requirements, constraints, exclusions and bonuses, tagged `STATED` or `INFERRED`. |
| 2b | `stage2_structuring.py` | Sonnet | Identifies binding requirements and separates technical requirements from submission deliverables. |
| 3 | `stage3_query_generation.py` | Opus | Reformulates the physical problem and generates near-domain and far-domain queries. |
| 4 | `stage4_retrieval.py` | None | Searches patents and scholarly works, deduplicates results while retaining query provenance, and builds a per-challenge FAISS index. |
| 5 | `stage5_inspection.py` | None | Reports near- and far-domain retrieval results and pauses for human approval. |
| 6A | `stage6_selection.py` | Haiku | Establishes challenge-specific evaluation criteria and screens candidates against them. |
| 5b | `stage5b_gate.py` | Haiku, then Sonnet | Excludes patents cited by the sponsor's portfolio, patents without a transferable mechanism, and mechanisms already sold as identified products. |
| 6B | `stage6_selection.py` | Sonnet | Ranks surviving candidates. |
| 6C | `stage6_selection.py` | Opus | Evaluates the highest-ranked candidates in detail and proceeds to lower-ranked candidates if none qualifies. |
| 7 | `stage7_final_selection.py` | None | Selects a candidate using predefined rules and records the rationale. |
| 7b | `stage7b_analysis.py` | Opus, then code execution | Generates and executes a quantitative analysis script. Parameters are tagged `PATENT`, `PUBLISHED` or `ASSUMED`; alternative interpretations of ambiguous claims are evaluated separately. |
| — | `near_miss_ledger.py` | None | Records eliminated candidates, reasons for exclusion and conditions under which they could have been retained. |
| 8 | `stage8_proposal.py` | Opus | Drafts a proposal and checks it against style and content rules, including restrictions on first-person language and descriptions of the search process. |
| 9 | `stage9_review_package.py` | None | Compiles supporting patent excerpts, evaluation criteria and evidence gaps for human review. |

Supporting modules:

- `novelty.py`: measures citation-based distance between the candidate's technical field and the challenge's field.
- `literature.py`: checks `PUBLISHED` parameters against the challenge's scholarly corpus.
- `interpretation.py`: identifies alternative readings of patent claims before calculation.
- `sponsor.py` and `citation_index.py`: check whether the sponsor's patent portfolio cites a candidate.

## Running the pipeline

Python 3.11 or newer.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Full run against mock retrieval; no API key needed
python3 run_challenge.py --challenge tests/fixtures/challenge_tempura.md --dry-run

# Stage 5 pauses for inspection (exit code 2). Review the report, then:
python3 run_challenge.py --approve-inspection <challenge_id>
python3 run_challenge.py --resume <challenge_id>

# Revise the search queries and rerun from Stage 3; prior approval is revoked.
python3 run_challenge.py --resume <challenge_id> --rerun-from stage3_query_generation

python3 run_challenge.py --list
python3 run_challenge.py --challenge my_challenge.md --source lens   # live run
python3 tests/test_pipeline.py          # 118 tests, no API keys, no pytest required
```

Live runs require `ANTHROPIC_API_KEY` and a [Lens.org](https://www.lens.org) API key (`LENS_API_KEY`), supplied through the environment or, for Lens, `.env`. Without the Anthropic key, the pipeline runs in mock mode.

`sentence-transformers` and `faiss-cpu` provide similarity ranking. If they are unavailable, the pipeline uses reciprocal rank fusion and logs a `CEILING` warning. The first run that builds an index, including the mock run and test suite, downloads the embedding model (approximately 420 MB) from Hugging Face. Use `--no-index` to skip index construction. When the embedding model is unavailable offline, the pipeline uses rank fusion and skips the embedding test.

**Generated code execution:** Stage 7b executes model-generated Python locally as a separate process with a timeout, in the challenge's analysis directory and without API keys in its environment. It is not sandboxed. Inspect `analysis/<challenge_id>/analysis.py` before relying on its results, and run live challenges in an isolated environment with access restricted to necessary files and resources.

Set `SPONSOR_ALIASES` in `config.py` for each challenge sponsor. The disqualification gate uses these aliases to match patent assignees.

## Patent sources

`retrieval_sources/` defines the retrieval interface. The `mock` source uses deterministic fixtures; `lens` and `lens-scholarly` query the Lens.org patent and scholarly APIs with caching and rate-limit handling. Additional sources can implement `search(query, limit)` and register in `retrieval_sources/__init__.py` without changing the stage implementations.

## Per-challenge layout

```text
challenges/{challenge_id}/
  state.json                  status and completed stages (resume checkpoint)
  quality_chain.jsonl         log events tagged by evaluation layer
  01_intake.json ... 09_review_package.json
  05_inspection_report.md     retrieval inspection report
  08_proposal.md
  INSPECTION_APPROVED         present after human approval
  review/                     supporting evidence, criteria, rationale, gaps
```

Artifacts are keyed on `PIPELINE_VERSION`; changing it in `config.py` invalidates existing artifacts.

## Evaluation and execution safeguards

- A `MET` or `PARTIAL` compliance assessment without a verbatim quotation is downgraded to `UNKNOWN`.
- Candidates without a Tier A verdict are retained to prevent accidental exclusion through parsing failures.
- An initial `decline` verdict identifying a technical component a patent could address is changed to `proceed-with-flag`.
- Requirements with unreadable provenance default to `INFERRED` rather than `STATED`.
- Stage 8 runs only if Stage 7 identifies a viable candidate.
- The pipeline does not submit proposals or store submission credentials.

`tools/` contains manually executed submission checks; see `tools/README.md`.

## Materials not included

- Challenge texts published by the sponsoring companies.
- Retrieved corpora and caches.
- Proposals, computational analyses and submission packages.
- Scripts developed for individual challenges.

## Authorship and AI contributions

### AI as a research instrument

The pipeline uses Anthropic language models for challenge intake and structuring, cross-domain query generation, candidate screening, disqualification checks, detailed evaluation and proposal drafting, as described in the stage table above. Haiku 4.5 handles bulk screening, Sonnet evaluates requirement coverage, and Opus performs detailed analyses of the remaining candidates. Across 12 challenges covered by the recorded usage figures, the pipeline made 853 model calls, using 5.90 million input tokens and 1.91 million output tokens.

Proposal drafts are generated from the structured evidence assembled by the pipeline and edited by hand against a style guide and a proposal-specific fact-checking note. No proposal is submitted as generated.

### AI development assistance

Anthropic's Claude (Opus) contributed to the following during development sessions between September and December 2026:

- Implementing and reconstructing validation and build tools, including preflight checks, PDF generation, derived-file synchronization and submission-page generation.
- Proposing the four-tier parameter provenance framework, physical plausibility checks for mass-balance violations, and retention of candidates outside the capped shortlist as a named reserve.
- Identifying technical, legal and citation errors, including incorrectly calculated uncertainty bands (up to 166-fold rather than 3-fold), disqualification gate errors, an active parent patent assigned to a direct competitor, and inaccurate quotations and literature citations.
- Writing tooling and review documentation, assisting with proposal revisions and auditing its contributions for this disclosure.

Outside the AI contributions documented here, I carried out the research independently. I formulated the research question, developed the pipeline architecture and cross-industry retrieval methodology, designed the evaluation criteria and screening stages, reviewed candidate technologies, selected physical models for quantitative analysis, investigated inconsistencies in the results, and prepared proposals for submission. I directed the implementation and evaluated the resulting proposals against the challenge requirements.

### Files substantially written or modified by AI

| File | Contribution |
|---|---|
| `tools/preflight.py` | Entire file; pre-submission checks and live-status ledger logic. |
| `tools/build_submission_page.py` | Entire file; review page generation with fidelity assertions. |
| `tools/sync_derived.py`, `tools/save_round.sh` | Entire files; derived-file synchronization and gated commits. |
| `tools/rebuild_pdfs.py` | Entire file; attachment rebuild and staleness checks. |
| `tools/build_attachment_pdf.py` | Reconstructed from bytecode, with a change to provenance bucketing. |
| `tools/live_status_checks.json` | Register verifications for six patents. |
| `stage5b_gate.py` | Advisory-check mechanism and method-of-treatment prompt correction. |
| `stage6_selection.py` | Reserve capture replacing silent truncation. |
| `tests/test_pipeline.py` | Six appended regression tests. |
| `tools/README.md`, `tools/RANGE_AUDIT.md`, `PROPOSAL_PREP_PROMPT.md`, `SPONSOR_REVIEW_PROMPT.md` | Entire files. |
| `challenges/*/08_proposal.md` | Drafted by the pipeline and substantially rewritten with AI assistance under my direction. |
| `analysis/*/analysis*.py` | Range corrections and the selectivity model added to the cleaning-agents script. |

The file list includes contributions to private run artifacts that are not distributed in this repository.

## License

Code: MIT (`LICENSE`). Documentation and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
