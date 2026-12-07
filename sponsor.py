"""Finds the challenge sponsor's assignee names as Lens records them, so the gate can
check whether the sponsor already cites a candidate.

The disqualification gate needs this: if the sponsor's own portfolio already
cites a candidate patent, they know about it and the proposal is dead on arrival.
Testing that requires the sponsor's name in the form Lens records assignees, which
is not the form Innoget prints.

Nothing upstream captured it. Stage 1's `parsed` object has fourteen fields and
none of them names the company, the sponsor was never needed until now. The name
is in the raw challenge text all along, on a "**Posted by:**" line that every one
of the 27 sources carries, so this reads it back from `source_text_path` rather
than re-running Stage 1's LLM parse. Deterministic, free, and it does not
invalidate an intake artifact to add a field the parse never produced.

Assignee matching is the reason for the alias table. Lens records one large
sponsor's patents under at least four spellings, and a sponsor whose aliases are wrong fails open:
the gate finds no citations and passes a candidate the sponsor wrote the book on.
"""

from __future__ import annotations

import re
from pathlib import Path

import config

# Innoget prints one line per challenge in a fixed shape:
#   **Posted by:** Example Consumer Goods Inc., From United States (Consumer Goods)
# Everything after the company name is location and sector garnish, plus one file
# where a human annotated '(inferred from "About" section)'. Strip both.
_POSTED_BY = re.compile(r"^\*\*Posted by:\*\*\s*(.+?)\s*$", re.MULTILINE)
_TRAILING = re.compile(r",\s*From\s+.*$|\s*\(.*?\)\s*$")


def parse_posted_by(text: str) -> str | None:
    """The sponsor's display name as printed on the challenge, or None."""
    m = _POSTED_BY.search(text or "")
    if not m:
        return None
    name = _TRAILING.sub("", m.group(1)).strip()
    return name or None


def aliases_for(display_name: str) -> list[str]:
    """
    Assignee-name variants to match a Lens portfolio against.

    Falls back to the display name alone when the sponsor is not in the table.
    That is a fail-open: an unlisted sponsor whose patents are filed under a
    different string yields no citation matches, and the gate lets candidates
    through that it should have caught. Callers should surface the fallback
    rather than treat an empty citation result as a clean bill of health.
    """
    for canonical, variants in config.SPONSOR_ALIASES.items():
        if display_name.lower() == canonical.lower() or any(
            display_name.lower() == v.lower() for v in variants
        ):
            return [canonical, *variants]
    return [display_name]


def is_identifiable(display_name: str | None) -> bool:
    """
    False when there is no portfolio to search.

    One challenge is posted by "Anonymous Organization" and one by a named
    individual. Neither has an assignee portfolio, so the sponsor-citation check
    cannot run and must report NOT_APPLICABLE instead of "no citations found",
    the two look identical downstream and mean opposite things.
    """
    if not display_name:
        return False
    return display_name.strip().lower() not in config.UNIDENTIFIABLE_SPONSORS


def resolve(store) -> dict:
    """
    Sponsor identity for one challenge.

    Returns {display_name, aliases, identifiable, source}. `source` records how
    the name was obtained so a reviewer can tell a parsed name from a fallback.
    """
    state = store.load_state()
    path = state.get("source_text_path")
    if not path or not Path(path).is_file():
        return {
            "display_name": None,
            "aliases": [],
            "identifiable": False,
            "source": f"source text unavailable ({path or 'no path recorded'})",
        }

    name = parse_posted_by(Path(path).read_text())
    if not name:
        return {
            "display_name": None,
            "aliases": [],
            "identifiable": False,
            "source": "no '**Posted by:**' line in the source text",
        }

    known = any(
        name.lower() == c.lower() or any(name.lower() == v.lower() for v in vs)
        for c, vs in config.SPONSOR_ALIASES.items()
    )
    return {
        "display_name": name,
        "aliases": aliases_for(name),
        "identifiable": is_identifiable(name),
        "source": (
            "parsed from source text; alias table hit"
            if known
            else "parsed from source text; NOT in the alias table, so "
            "assignee matching uses the display name alone and may "
            "miss patents filed under a variant spelling"
        ),
    }


if __name__ == "__main__":
    from challenge_store import ChallengeStore, list_challenges

    for c in list_challenges():
        s = resolve(ChallengeStore(c["challenge_id"]))
        flag = "" if s["identifiable"] else "  [no portfolio to search]"
        warn = (
            "  [NOT IN ALIAS TABLE]" if "NOT in the alias table" in s["source"] else ""
        )
        print(
            f"{str(s['display_name']):<32} {len(s['aliases'])} alias(es)"
            f"{flag}{warn}   {c['challenge_id'][:40]}"
        )
