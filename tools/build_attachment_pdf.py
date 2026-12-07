"""Builds the analysis.pdf attachment with the assumption table, sensitivity figure and
analysis script for a proposal.

The PDF inlines three things a reviewer would otherwise have to open a code
file to see: the full assumption table with each value's provenance and the
range it was varied over, the sensitivity figure, and the analysis script
itself with syntax highlighting. A proposal's computed estimate is only worth
as much as the reader's ability to check it, and most readers will not open a
`.py` file.

PROVENANCE OF THIS FILE. The original source was written in a session
scratchpad that was cleaned up on 2026-09-01, leaving only `__pycache__`
bytecode. This file is a reconstruction from that bytecode: every string,
colour, font size, column width and table style was read back out of the
compiled constants, so the output should be materially identical, but the
comments and variable names are new and the line-for-line structure will not
match what was originally written.

One deliberate change from the recovered original: `_provenance` now buckets
an explicit REQUIREMENT source_kind separately instead of silently counting
it as a chosen value. A sponsor's own stated operating condition is not an
assumption the proposal made, and it is not evidence the patent supplies.

Not wired into the pipeline. Run by hand, see tools/README.md.
"""

import csv
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from pygments import lex
from pygments.lexers.python import PythonLexer
from pygments.token import Token

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Syntax highlighting palette. Deliberately close to a light IDE theme rather
# than a print-oriented one: the reader is looking at code, and code is a
# thing they recognise by colour.
PYGMENTS_COLORS = {
    Token.Keyword: "#0033b3",
    Token.Keyword.Constant: "#0033b3",
    Token.Name.Builtin: "#7a3e9d",
    Token.Name.Function: "#7a3e9d",
    Token.Literal.String: "#067d17",
    Token.Literal.String.Doc: "#5a5a5a",
    Token.Comment: "#8c8c8c",
    Token.Literal.Number: "#1750eb",
    Token.Operator: "#000000",
}

# Heuristic for "this justification names a published work but gives no DOI".
# Matches the shapes a citation takes when someone writes it into prose: an
# et al., a journal abbreviation, a bare year in parentheses, a handbook.
# It over-matches rather than under-matches on purpose, because the cost of a
# false positive is a value being listed for manual checking, and the cost of
# a false negative is a value silently counted as unsourced.
_NAMED_WORK = re.compile(
    r"(et al\.|Handbook|\bed\.\b|\bJ\.\s*[A-Z]|Journal|\bRev\b|\bVol\b|"
    r"\bvol\.|\(\d{4}\)|,\s*\d{4}[,.)]|CRC|Physiol|Biophar|Polym)"
)


def _color_for(ttype):
    """Nearest configured colour for a pygments token type, walking up."""
    while ttype is not None:
        if ttype in PYGMENTS_COLORS:
            return PYGMENTS_COLORS[ttype]
        ttype = ttype.parent
    return "#1a1a1a"


def _highlight_code(source: str) -> str:
    """Render Python source as reportlab markup, one <font> span per token."""
    out = []
    for ttype, value in lex(source, PythonLexer()):
        if not value:
            continue
        safe = escape(value).replace(" ", "&nbsp;").replace("\n", "<br/>")
        out.append(f'<font color="{_color_for(ttype)}">{safe}</font>')
    return "".join(out)


def _read_assumptions(csv_path: Path) -> list[dict]:
    with open(csv_path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _provenance(rows: list[dict]) -> dict:
    """
    Split the parameter table by how each value was actually obtained.

    Five categories, kept separate because collapsing them overstates the
    evidence base. Measured across the live set before this block existed:
    14% carried a DOI, 43% named a published work only in prose, and 43% had
    no external source at all -- a distinction the old "PUBLISHED / ASSUMED"
    column could not express, since a DOI-backed value and a value merely
    informed by a paper both landed in the same bucket.
    """
    out = {
        "doi": [],
        "named": [],
        "patent": [],
        "requirement": [],
        "assumed": [],
        "total": len(rows),
    }
    for r in rows:
        kind = (r.get("source_kind") or "").strip().upper()
        doi = (r.get("cited_doi") or "").strip()
        just = r.get("source") or ""
        name = r.get("parameter") or ""
        if kind == "PATENT":
            out["patent"].append(name)
        elif kind == "REQUIREMENT":
            out["requirement"].append(name)
        elif doi:
            out["doi"].append(name)
        elif _NAMED_WORK.search(just):
            out["named"].append((name, just))
        else:
            out["assumed"].append(name)
    return out


def _sources_block(prov: dict, styles, h2_style, body_style) -> list:
    """A visible statement of what the numbers rest on, before the table."""
    src = ParagraphStyle(
        "src", parent=styles["Normal"], fontSize=8.4, leading=11, fontName="Helvetica"
    )
    srch = ParagraphStyle(
        "srch",
        parent=src,
        fontName="Helvetica-Bold",
        textColor=colors.HexColor("#24425a"),
    )

    story = [Paragraph("What the numbers rest on", h2_style)]

    parts = []
    if prov["doi"]:
        parts.append(f"<b>{len(prov['doi'])}</b> cite published literature by DOI")
    if prov["named"]:
        parts.append(
            f"<b>{len(prov['named'])}</b> cite a named published "
            f"work in the justification column, without a DOI to "
            f"check it against"
        )
    if prov["patent"]:
        parts.append(f"<b>{len(prov['patent'])}</b> come from the patent itself")
    if prov["requirement"]:
        parts.append(
            f"<b>{len(prov['requirement'])}</b> restate the "
            f"sponsor's own stated operating condition"
        )
    if prov["assumed"]:
        parts.append(
            f"<b>{len(prov['assumed'])}</b> were chosen with no external source"
        )

    story.append(
        Paragraph(
            "Of "
            + str(prov["total"])
            + " parameters, "
            + "; ".join(parts)
            + ". Every value is listed below with the range it was varied over, so "
            "its influence on the result is visible in the sensitivity figure "
            "rather than hidden.",
            src,
        )
    )
    story.append(Spacer(1, 8))

    # The named-but-unverifiable list is broken out because it is the tier a
    # reader is most likely to mistake for a citation.
    if prov["named"]:
        story.append(
            Paragraph(
                "Named in the justification, without a DOI recorded — these "
                "have not been checked mechanically, so verify before relying on "
                "them:",
                src,
            )
        )
        story.append(Spacer(1, 5))
        data = [[Paragraph("Parameter", srch), Paragraph("Work named", srch)]]
        for name, just in prov["named"]:
            body = just if len(just) <= 300 else just[:300] + "…"
            data.append(
                [
                    Paragraph(escape(name), src),
                    Paragraph(f'<font color="#6b6350">{escape(body)}</font>', src),
                ]
            )
        tbl = Table(data, colWidths=[2.3 * inch, 4.3 * inch], repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#24425a")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c9c4b6")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 10))

    return story


def _assumptions_table(rows: list[dict], styles) -> Table:
    cell = ParagraphStyle(
        "cell", parent=styles["Normal"], fontSize=7.5, leading=9.5, fontName="Helvetica"
    )
    cellhead = ParagraphStyle(
        "cellhead", parent=cell, fontName="Helvetica-Bold", textColor=colors.white
    )

    header = ("Parameter", "Value", "Units", "Range", "Source", "Basis")
    data = [[Paragraph(h, cellhead) for h in header]]
    assumed_rows = []

    for i, r in enumerate(rows, start=1):
        kind = (r.get("source_kind") or "").strip().upper()
        lo = (r.get("range_low") or "").strip()
        hi = (r.get("range_high") or "").strip()
        rng = f"{lo} – {hi}" if lo and hi else ""

        basis = r.get("source") or ""
        # A value informed by a paper but still chosen is the single most
        # over-read row type, so it gets said in the cell rather than only in
        # the summary block above.
        if kind == "ASSUMED" and _NAMED_WORK.search(basis):
            basis += (
                ' <font size="7" color="#7a6a3a">— informs the '
                "choice; value still assumed</font>"
            )

        data.append(
            [
                Paragraph(escape(r.get("parameter") or ""), cell),
                Paragraph(escape(r.get("value") or ""), cell),
                Paragraph(escape(r.get("units") or ""), cell),
                Paragraph(escape(rng), cell),
                Paragraph(escape(kind), cell),
                Paragraph(basis, cell),
            ]
        )
        if kind == "ASSUMED":
            assumed_rows.append(i)

    tbl = Table(
        data,
        colWidths=[
            1.0 * inch,
            0.6 * inch,
            0.75 * inch,
            0.8 * inch,
            0.65 * inch,
            2.4 * inch,
        ],
        repeatRows=1,
    )
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#24425a")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c9c4b6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    # Shading the chosen values is the one piece of visual weight in the
    # document that carries an argument: it shows at a glance how much of the
    # table is judgement rather than evidence.
    for i in assumed_rows:
        style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f3e3ad")))
    tbl.setStyle(TableStyle(style))
    return tbl


def build_pdf(
    out_path: Path,
    patent_id: str,
    challenge_title: str,
    proposal_title: str,
    branches: list[dict],
) -> None:
    """
    branches: list of {"label": str|None, "script": Path, "csv": Path, "png": Path}
    label is None for a single-branch proposal, or "Reading R1"/"Reading R2"
    for a two-branch one.
    """
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "title",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=colors.HexColor("#201c16"),
        spaceAfter=4,
    )
    meta_style = ParagraphStyle(
        "meta",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#756c5e"),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "h2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=colors.HexColor("#24425a"),
        spaceBefore=16,
        spaceAfter=6,
    )
    body_style = ParagraphStyle("body", parent=styles["Normal"], fontSize=9, leading=12)
    code_style = ParagraphStyle(
        "code",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=7.3,
        leading=9.2,
        textColor=colors.HexColor("#1a1a1a"),
        backColor=colors.HexColor("#f6f4ef"),
        borderColor=colors.HexColor("#dfdace"),
        borderWidth=0.5,
        borderPadding=8,
    )

    story = []
    story.append(Paragraph(escape(proposal_title), title_style))
    story.append(
        Paragraph(
            f"Patent {escape(patent_id)} &middot; {escape(challenge_title)} "
            f"&middot; computed-estimate supporting material",
            meta_style,
        )
    )
    story.append(
        Paragraph(
            "This document inlines the analysis script, its full assumption "
            "table, and the sensitivity figure that produced the estimate quoted "
            "in the proposal, so the calculation can be read without opening a "
            "code file. Rows shaded in the assumptions table were ASSUMED rather "
            "than sourced; their ranges show how much the result depends on them. "
            'The script is also attached as <font face="Courier">analysis.py</font> '
            "for anyone who wants to re-run it.",
            body_style,
        )
    )
    story.append(Spacer(1, 6))

    for bi, br in enumerate(branches):
        if br.get("label"):
            story.append(Paragraph(escape(br["label"]), h2_style))

        rows = _read_assumptions(br["csv"])
        story.extend(_sources_block(_provenance(rows), styles, h2_style, body_style))

        story.append(Paragraph("Every parameter, with its source and range", h2_style))
        story.append(_assumptions_table(rows, styles))
        story.append(Spacer(1, 10))

        png = br.get("png")
        if png and Path(png).exists():
            story.append(Paragraph("Sensitivity", h2_style))
            story.append(
                Image(
                    str(png), width=6.6 * inch, height=4.2 * inch, kind="proportional"
                )
            )
            story.append(Spacer(1, 10))

        script = br.get("script")
        if script and Path(script).exists():
            story.append(PageBreak())
            name = Path(script).name
            story.append(Paragraph(escape(name), h2_style))
            story.append(
                Paragraph(
                    _highlight_code(Path(script).read_text(encoding="utf-8")),
                    code_style,
                )
            )

        if bi < len(branches) - 1:
            story.append(PageBreak())

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=proposal_title,
        author="",
    )
    doc.build(story)


if __name__ == "__main__":
    import json

    spec = json.loads(Path(sys.argv[1]).read_text())
    build_pdf(
        out_path=Path(spec["out"]),
        patent_id=spec["patent_id"],
        challenge_title=spec["challenge_title"],
        proposal_title=spec["proposal_title"],
        branches=[
            {
                k: (Path(v) if k in ("script", "csv", "png") and v else v)
                for k, v in b.items()
            }
            for b in spec["branches"]
        ],
    )
    print(f"wrote {spec['out']}")
