# tools

Checks and attachments for the submission stage. Not part of the pipeline; run
by hand against a workspace of finished proposals.

Two pieces of that workspace are run-specific and not in this repository: the
submission pack (`SUBMISSION_PACK.md`, read by the `pack` check and
`sync_derived.py`) and `rebuild_pdfs.py`, the job list that calls
`build_attachment_pdf.py` for each proposal (the `attachments` check delegates to
its `--check` mode). Without them, `pack` reports the pack as missing and
`attachments` has nothing to check.

## build_attachment_pdf.py

The generator itself. `build_pdf(out_path, patent_id, challenge_title,
proposal_title, branches)`, where `branches` is a list of
`{label, script, csv, png}` — `label=None` for a single-branch proposal, or a
reading name for a two-branch (ambiguous-claim) one.

Output per branch: a provenance summary ("what the numbers rest on"), the
named-but-unverifiable citation list, the full parameter table with ASSUMED
rows shaded, the sensitivity figure, then the script with syntax highlighting
on its own page.

Requires `reportlab` and `pygments`.

### This file is a reconstruction

The original source lived in a session scratchpad that was cleaned up on
2026-09-01, leaving only `__pycache__` bytecode. Every string, colour, font
size, column width and table style in this file was read back out of those
compiled constants. Output was verified against a PDF built by the recovered
bytecode: identical page count, byte sizes within 0.03% (embedded title and
timestamp). Comments and variable names are new; the line-for-line structure
is not what was originally written.

One deliberate change: `_provenance` buckets an explicit `REQUIREMENT`
`source_kind` separately, instead of counting it as a chosen value. A
sponsor's stated operating condition is neither an assumption the proposal
made nor evidence the patent supplies, and one proposal's table had a row
mislabelled `PATENT` for exactly this reason.

### Provenance tiers

`_provenance` splits parameters five ways, and the distinction is the point:

| Tier | Meaning |
|---|---|
| `doi` | Cites published literature by DOI, mechanically checkable |
| `named` | Names a work in prose with no DOI — **not verified**, listed for manual checking |
| `patent` | Taken from the patent's own claims |
| `requirement` | Restates the sponsor's stated operating condition |
| `assumed` | Chosen, no external source |

Collapsing these overstates the evidence base. Across the live set when this
block was added: 14% carried a DOI, 43% named a work only in prose, 43% had no
external source. The old two-value `PUBLISHED / ASSUMED` column could not
express that, since a DOI-backed value and a value merely *informed* by a
paper both landed in `PUBLISHED`.

## `preflight.py`

Every pre-submission check that can be made mechanically, in one command.

```bash
python3 tools/preflight.py            # all checks, exits 1 on any failure
python3 tools/preflight.py term       # one check
python3 tools/preflight.py --quiet    # failures only
```

Each check exists because it failed once by hand. Three levels: `FAIL` blocks
a submission, `WARN` marks something only a live source can settle, and `OK`
reports a live verification already on file.

| Check | Guards against |
|---|---|
| `style` | Real em dash characters, banned markers, `validate_draft` failures. Compares the em-dash count against the number of markdown horizontal rules, because `lint_markers` counts a `---` rule as an em dash and always will |
| `plaintext` | The `_plaintext.txt` a reviewer is pasted diverging from the markdown. Judged by re-rendering and comparing content, never by mtime, which gave the wrong answer once |
| `claims` | A quoted claim that is not verbatim in the retrieved claim text |
| `figures` | A computed headline appearing nowhere in the proposal that reports it. Tolerates rounding, and accepts one branch where a claim admits two readings |
| `term` | A proposal asserting public domain against a record that does not say so, and an undisclosed family member still in force |
| `pack` | `SUBMISSION_PACK.md` word counts drifting from the proposals, and broken relative links |
| `voice` | First person, and any offer of resources the submitter does not have |
| `attachments` | A stale `analysis.pdf`, by delegating to `rebuild_pdfs.py --check` |

### `live_status_checks.json`

A cached corpus field is a snapshot; this file records that someone opened a
register and what they saw. `term` reads it, and a row turns that patent's
heuristic warnings into a verified line.

Two heuristics fire when no row exists. A recorded expiry inside the last three
years is warned on, because the date may be a projection and a recently expired
patent is likelier to have live relatives. A grant date less than a year after
the recorded filing date is warned on harder: the filing date cannot be the
earliest priority, so neither the term nor the family can be read off that
record.

That second heuristic is why the file exists. One candidate was written up as
public domain, which it is, but it is a divisional whose recorded filing date
was its own rather than its earlier priority, its assignee field was empty, and
its parent shares the specification, was still in force, and belongs to the
sponsor's direct competitor. Nothing in the corpus could show any of that.
A live member that reads on the proposal and is not named in the proposal's
own text is a `FAIL`, not a warning: it is the one IP fact a sponsor's counsel
is certain to find.

Rows carry `recheck_after` when they assert something is still in force, since
that assertion expires with the patent. Past that date the row stops counting
as verification and goes back to a warning. Rows about a patent that expired at
full term need no expiry; those do not come back.

## `sync_derived.py` and `save_round.sh`

A round of hand edits to a proposal invalidates two things that have to follow
it: the `_plaintext.txt` paste file a sponsor actually reads, and the word
count beside that patent in `SUBMISSION_PACK.md`. Both were updated by hand
after every round.

```bash
python3 tools/sync_derived.py           # rewrite what drifted
python3 tools/sync_derived.py --check   # report drift, exit 1, change nothing
tools/save_round.sh "what changed"      # sync, preflight, commit
```

`save_round.sh` will not commit anything `preflight.py` rejects, so a broken
paste file or a stale attachment stops the round rather than entering history.

### Why the proposals are tracked at all

Until 2026-09-22 `challenges/` and `analysis/` were ignored wholesale, because
between them they hold about 3 GB of regenerable pipeline data. That also meant
no proposal edit had ever been version controlled. Recovering an earlier draft
meant reconstructing it from a session transcript, and a reconstruction done
that way came out 81 words off the original. Two scratch backups were cleared
by the OS mid-session in the same week.

The working repository's ignore rules then carved out what is written by hand
and left the rest: 52 files of prose, paste files, drop notes, analysis scripts
and parameter tables. The corpus JSON, the caches, the built PDFs and the figures
stayed out, since `rebuild_pdfs.py` regenerates the last two and `preflight.py`
fails when they go stale. This published copy contains no proposals, so its
`.gitignore` ignores `challenges/` and `analysis/` entirely; restore the
carve-outs in a working copy that holds real proposals.
