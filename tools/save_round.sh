#!/usr/bin/env bash
# Save a round of proposal edits: sync what is derived, check it, commit it.
#
# A round of hand edits leaves three things behind that have to agree: the
# proposal, the paste file a sponsor actually reads, and the pack's word count.
# Doing that by hand worked until it didn't, so this does all three and refuses
# to commit anything preflight rejects.
#
#     tools/save_round.sh "Answer the saliva objection with the test arm"
#
# Rebuilding the reading page is separate, since it is only needed when someone
# is about to read it:  python3 tools/build_submission_page.py

set -euo pipefail

cd "$(dirname "$0")/.."

if [ $# -lt 1 ]; then
    echo "usage: tools/save_round.sh \"what changed this round\"" >&2
    exit 2
fi

echo "== syncing derived files =="
python3 tools/sync_derived.py

echo
echo "== preflight =="
if ! python3 tools/preflight.py; then
    echo
    echo "preflight failed: nothing committed. Fix the failures above and re-run." >&2
    exit 1
fi

echo
echo "== committing =="
if git diff --quiet && git diff --cached --quiet && [ -z "$(git status --porcelain)" ]; then
    echo "nothing changed; no commit made"
    exit 0
fi

git add -A
git commit -m "$1"

git --no-pager log --oneline -1
