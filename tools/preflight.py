"""Runs pre-submission checks on every proposal in the submission pack.

These are the checks that caught real defects by hand, turned into code so the
next batch does not depend on somebody remembering to look. Each one exists
because it failed once:

  style       An em dash survived a bullet-compression pass into ten drafts.
  plaintext   Freshness was judged from mtimes and got the wrong answer; the
              only reliable test is re-rendering and comparing content.
  claims      A quoted claim is the one sentence a reviewer checks first.
  figures     A stale paragraph left a proposal quoting two different ranges
              for the same number, in one document.
  term        One expired patent was described as public domain while its parent
              patent stayed in force, held by the sponsor's direct competitor.
              A grant date within a year of the filing date is the tell: the
              recorded filing date is not the earliest priority, so neither the
              term nor the family can be read off this record alone.
  pack        Word counts in the pack drifted 655 words from the proposals.
  voice       Nothing may read as "we", and nothing may offer resources the
              submitter does not have.

    python3 tools/preflight.py           # run everything
    python3 tools/preflight.py term      # run one check
    python3 tools/preflight.py --quiet   # failures only

Exits 1 if any check fails. A WARN is not a failure: it marks something a
person has to confirm against a live source, which this script cannot do.
"""

import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import stage8_proposal as s8  # noqa: E402

PACK = ROOT / "SUBMISSION_PACK.md"
TODAY = datetime.date.today()

# A patent expiring within this window needs its status confirmed against a
# live register: the recorded date may be a projection, and a recently expired
# patent is likelier to have family members still in force.
RECENT_EXPIRY_YEARS = 3

# Below this, the recorded filing date cannot be the earliest priority date, so
# the term arithmetic and the family picture both need checking by hand.
MIN_PROSECUTION_DAYS = 365

results = []


def record(check, level, target, message):
    results.append((check, level, target, message))


def proposals():
    """
    Every proposal in the pack, as (patent_id, aliases, challenge_dir, path).

    A header may cite the granted patent while the corpus was built from the
    application publication, so every patent-like number on the header line is
    kept as an alias. The first is the identity used in reports.
    """
    out = []
    for path in sorted(ROOT.glob("challenges/*/08_proposal.md")) + sorted(
        ROOT.glob("challenges/*/superseded/proposal_*.md")
    ):
        text = path.read_text()
        header = next(
            (ln for ln in text.splitlines() if ln.startswith("**Patent:**")), ""
        )
        aliases = [
            n.replace(",", "").replace("/", "")
            for n in re.findall(r"(?:US\s*|EP)?([\d,/]{6,})", header)
        ]
        aliases = [a for a in aliases if len(a) >= 6]
        if header.strip().startswith("**Patent:** EP") or "EP1" in header:
            aliases += [m for m in re.findall(r"EP\d+", header)]
        pid = aliases[0] if aliases else ""
        cdir = path.parent if path.parent.name != "superseded" else path.parent.parent
        out.append((pid, aliases, cdir, path))
    return out


def corpus_record(cdir, aliases):
    corpus = cdir / "04_corpus.json"
    if not corpus.exists() or not aliases:
        return None
    found = []

    def walk(o):
        if isinstance(o, dict):
            got = str(o.get("patent_id", "")).replace(",", "")
            if got and any(a in got or got in a for a in aliases):
                found.append(o)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    with open(corpus) as f:
        walk(json.load(f))
    return found[0] if found else None


def check_style():
    for pid, _aliases, _cdir, path in proposals():
        text = path.read_text()
        lint = s8.lint_markers(text)
        valid = s8.validate_draft(text)
        rules = len(re.findall(r"^---$", text, re.M))
        # lint_markers counts a markdown horizontal rule as an em dash. Real em
        # dashes are what matter, so compare the character count directly and
        # use the rule count to explain the residue.
        real = text.count("—")
        extra = {k: len(v) for k, v in lint["hits"].items() if v and k != "em_dash"}
        if real:
            record("style", "FAIL", pid, f"{real} em dash character(s)")
        if extra:
            record("style", "FAIL", pid, f"markers: {extra}")
        if lint["total"] != rules and not real:
            record(
                "style",
                "WARN",
                pid,
                f"{lint['total']} em_dash hits against {rules} horizontal rules",
            )
        if not valid.get("ok", True):
            record("style", "FAIL", pid, f"validate_draft: {valid}")


def check_plaintext():
    for pid, _aliases, _cdir, path in proposals():
        paste = path.with_name(path.stem + "_plaintext.txt")
        want = s8.render_plaintext(path.read_text())
        if not paste.exists():
            record("plaintext", "FAIL", pid, "no _plaintext.txt to paste")
        elif paste.read_text() != want:
            record(
                "plaintext",
                "FAIL",
                pid,
                "_plaintext.txt does not match a fresh render of the markdown",
            )


def check_claims():
    for pid, aliases, cdir, path in proposals():
        rec = corpus_record(cdir, aliases)
        claims = (rec or {}).get("claims_text") or ""
        if not claims:
            record(
                "claims", "WARN", pid, "no retrieved claim text to check quotes against"
            )
            continue
        norm = re.sub(r"\s+", " ", claims)
        for span in re.findall(r'"([^"]{40,})"', path.read_text()):
            flat = re.sub(r"\s+", " ", span).strip()
            # Claim language only. A quoted brief requirement or a quoted paper
            # title is not expected to appear in the claims.
            if flat not in norm and re.search(
                r"\b(compris|consisting|applying|wherein|said|method of)\b", flat, re.I
            ):
                record(
                    "claims",
                    "FAIL",
                    pid,
                    f"quoted span is not verbatim in the retrieved claims: {flat[:70]}...",
                )


def _roundings(value):
    """Every spelling of a number a proposal might reasonably use."""
    out = {f"{value:g}"}
    for places in (0, 1, 2):
        out.add(f"{round(value, places):g}")
    return out


def check_figures():
    for pid, aliases, _cdir, path in proposals():
        text = path.read_text()
        for summary in list((ROOT / "analysis").glob("*/summary.json")) + list(
            (ROOT / "analysis_armB").glob("*/*/summary.json")
        ):
            with open(summary) as f:
                data = json.load(f)
            if str(data.get("patent_id", "")).replace(",", "") not in aliases:
                continue
            flat = text.replace(",", "")
            branches = {
                b: v
                for b, v in (data.get("spread", {}).get("by_branch") or {}).items()
                if v is not None
            }
            if not branches:
                continue
            # A proposal may round its headline, and where a claim admits two
            # readings it may quote one and say why the other does not apply.
            # The failure this guards against is a proposal whose figure appears
            # nowhere in its own text, so one branch landing is enough.
            missing = [
                f"{b}={v:g}"
                for b, v in branches.items()
                if not any(r in flat for r in _roundings(v))
            ]
            if len(missing) == len(branches):
                record(
                    "figures",
                    "WARN",
                    pid,
                    f"no computed headline appears in the proposal text ({', '.join(missing)})",
                )


def live_checks():
    path = ROOT / "tools" / "live_status_checks.json"
    return json.load(open(path)).get("checks", {}) if path.exists() else {}


def check_term():
    verified = live_checks()
    for pid, aliases, cdir, path in proposals():
        rec = corpus_record(cdir, aliases)
        if not rec:
            record("term", "WARN", pid, "no corpus record; term not checkable")
            continue
        text = path.read_text()
        claims_pd = re.search(r"public domain", text, re.I)
        status = (rec.get("legal_status") or "").upper()
        expiry = rec.get("expiry_date") or ""
        filed = rec.get("filing_date") or ""
        granted = rec.get("grant_date") or ""

        row = next((verified[a] for a in aliases if a in verified), None)

        if claims_pd and status != "EXPIRED":
            record(
                "term",
                "FAIL",
                pid,
                f"proposal says public domain, recorded status is {status or 'unset'}",
            )

        # A live-register row settles the questions below, but only while its
        # own assertions hold. A family member said to be in force stops being
        # a verification once it expires, and a live member that reads on the
        # proposal has to be named in the proposal's own text.
        if row:
            stale = [
                f["patent"]
                for f in row.get("family", [])
                if f.get("recheck_after") and f["recheck_after"] < TODAY.isoformat()
            ]
            live_on_point = [
                f
                for f in row.get("family", [])
                if f.get("reads_on_proposal")
                and f.get("recheck_after", "9999") >= TODAY.isoformat()
            ]
            undisclosed = [
                f for f in live_on_point if f["patent"] not in text.replace(",", "")
            ]
            for f in undisclosed:
                record(
                    "term",
                    "FAIL",
                    pid,
                    f"US {f['patent']} is in force, reads on this proposal, and is "
                    f"not disclosed in the proposal text",
                )
            if undisclosed:
                # The failure is the signal; a verified line beside it would
                # only suggest the row had been acted on.
                continue
            if stale:
                record(
                    "term",
                    "WARN",
                    pid,
                    f"live check of {row['checked_on']} has lapsed for "
                    f"{', '.join(stale)}; re-read the register",
                )
            else:
                names = ", ".join(
                    f"US {f['patent']} {f['status']}" for f in live_on_point
                )
                record(
                    "term",
                    "OK",
                    pid,
                    f"verified {row['checked_on']} against {row['source']}: "
                    f"{row['status']}" + (f"; family: {names}" if names else ""),
                )
            continue

        if filed and granted:
            days = (
                datetime.date.fromisoformat(granted)
                - datetime.date.fromisoformat(filed)
            ).days
            if days < MIN_PROSECUTION_DAYS:
                record(
                    "term",
                    "WARN",
                    pid,
                    f"granted {days} days after filing: recorded filing date is not the "
                    f"earliest priority, so confirm the term and the live family members",
                )

        if expiry:
            age = (TODAY - datetime.date.fromisoformat(expiry)).days / 365.25
            if age < 0:
                record(
                    "term",
                    "FAIL",
                    pid,
                    f"recorded expiry {expiry} is in the future; not public domain",
                )
            elif age < RECENT_EXPIRY_YEARS:
                record(
                    "term",
                    "WARN",
                    pid,
                    f"expired {age:.1f} years ago: confirm against a live register and "
                    f"check the family for members still in force",
                )


def check_pack():
    if not PACK.exists():
        record("pack", "FAIL", "SUBMISSION_PACK.md", "missing")
        return
    text = PACK.read_text()
    counts = {
        a: len(p.read_text().split()) for _pid, al, _c, p in proposals() for a in al
    }
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = line.split("|")
        pid = next(
            (
                c.strip().strip("`").replace(",", "")
                for c in cells
                if c.strip().strip("`").replace(",", "") in counts
            ),
            None,
        )
        if not pid:
            continue
        for cell in cells:
            if re.fullmatch(r"\s*\d{4}\s*", cell) and int(cell.strip()) != counts[pid]:
                record(
                    "pack",
                    "FAIL",
                    pid,
                    f"pack says {cell.strip()} words, proposal has {counts[pid]}",
                )
    for link in re.findall(r"\]\(([^)]+)\)", text):
        if link.startswith("http"):
            continue
        if not (ROOT / link.split("#")[0]).exists():
            record("pack", "FAIL", "links", f"broken: {link}")


def check_voice():
    first_person = re.compile(r"(?<![A-Za-z])(we|our|ours)(?![A-Za-z])")
    offers = re.compile(
        r"\b(we (can|will|would|have)|our (lab|team|facilit)|"
        r"(will|can) supply|will provide samples)\b",
        re.I,
    )
    for pid, _aliases, _cdir, path in proposals():
        text = path.read_text()
        for m in first_person.finditer(text):
            record("voice", "FAIL", pid, f"first person: '{m.group(0)}'")
        for m in offers.finditer(text):
            record("voice", "FAIL", pid, f"offers resources: '{m.group(0)}'")


def check_attachments():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "rebuild_pdfs.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    for line in proc.stdout.splitlines():
        if line.strip() and not line.startswith("OK"):
            record("attachments", "FAIL", "pdf", line.strip())


CHECKS = {
    "style": check_style,
    "plaintext": check_plaintext,
    "claims": check_claims,
    "figures": check_figures,
    "term": check_term,
    "pack": check_pack,
    "voice": check_voice,
    "attachments": check_attachments,
}


def main(argv):
    quiet = "--quiet" in argv
    names = [a for a in argv if not a.startswith("-")] or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        print(f"unknown check(s): {', '.join(unknown)}\navailable: {', '.join(CHECKS)}")
        return 2

    for name in names:
        CHECKS[name]()

    fails = [r for r in results if r[1] == "FAIL"]
    warns = [r for r in results if r[1] == "WARN"]
    oks = [r for r in results if r[1] == "OK"]
    order = {"FAIL": 0, "WARN": 1, "OK": 2}
    for check, level, target, message in sorted(
        results, key=lambda r: order.get(r[1], 3)
    ):
        if quiet and level != "FAIL":
            continue
        print(f"{level:<4} {check:<12} {target:<14} {message}")
    ran = ", ".join(names)
    if not fails and not warns:
        print(f"\nall clear: {ran}" + (f" ({len(oks)} verified)" if oks else ""))
    else:
        print(
            f"\n{len(fails)} failure(s), {len(warns)} warning(s), "
            f"{len(oks)} verified, across: {ran}"
        )
    if warns and not quiet:
        print(
            "A warning is something only a live source can settle. Confirm it by hand."
        )
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
