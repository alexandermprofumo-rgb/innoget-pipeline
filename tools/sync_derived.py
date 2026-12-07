"""Regenerates the paste files and pack counts after a proposal is edited by hand.

Two things drift the moment a proposal is edited by hand:

  the paste files  08_proposal_plaintext.txt is what gets pasted into Innoget,
                   and it is a mechanical render of the markdown. An edited
                   proposal with a stale paste file means the sponsor reads the
                   previous draft.
  the pack counts  SUBMISSION_PACK.md lists each proposal's word count, which
                   is the one figure in that document a reader can check in a
                   single step.

Both were re-done by hand after every edit round, which is exactly the kind of
step that gets skipped. Run this instead, then preflight.py to check the rest.

    python3 tools/sync_derived.py            # rewrite what has drifted
    python3 tools/sync_derived.py --check    # report drift, change nothing
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import stage8_proposal as s8  # noqa: E402

PACK = ROOT / "SUBMISSION_PACK.md"


def proposals():
    return sorted(ROOT.glob("challenges/*/08_proposal.md")) + sorted(
        ROOT.glob("challenges/*/superseded/proposal_*.md")
    )


def sync_paste_files(check):
    changed = []
    for path in proposals():
        paste = path.with_name(path.stem + "_plaintext.txt")
        want = s8.render_plaintext(path.read_text())
        have = paste.read_text() if paste.exists() else None
        if have == want:
            continue
        changed.append(paste.relative_to(ROOT))
        if not check:
            paste.write_text(want)
    return changed


def sync_pack_counts(check):
    """The pack tables carry a word count beside each patent id."""
    counts = {}
    for path in proposals():
        text = path.read_text()
        header = next(
            (ln for ln in text.splitlines() if ln.startswith("**Patent:**")), ""
        )
        for num in re.findall(r"([\d,]{6,})", header):
            counts[num.replace(",", "")] = len(text.split())

    if not PACK.exists():
        # The pack is written per submission round and is not part of the
        # repository; with no pack there are no counts to keep in step.
        print(f"no {PACK.name}; skipping word counts")
        return []
    lines = PACK.read_text().split("\n")
    changed = []
    for i, line in enumerate(lines):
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
        for j, cell in enumerate(cells):
            if re.fullmatch(r"\s*\d{4}\s*", cell) and int(cell.strip()) != counts[pid]:
                changed.append(f"{pid}: {cell.strip()} -> {counts[pid]}")
                cells[j] = f" {counts[pid]} "
                break
        lines[i] = "|".join(cells)
    if changed and not check:
        PACK.write_text("\n".join(lines))
    return changed


def main(argv):
    check = "--check" in argv
    paste = sync_paste_files(check)
    counts = sync_pack_counts(check)

    verb = "stale" if check else "rewritten"
    for p in paste:
        print(f"paste  {verb}: {p}")
    for c in counts:
        print(f"count  {verb}: {c}")
    if not paste and not counts:
        print("derived files are in sync")
        return 0
    if check:
        print(f"\n{len(paste) + len(counts)} file(s) out of date; run without --check")
        return 1
    print(f"\n{len(paste) + len(counts)} update(s) written; now run tools/preflight.py")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
