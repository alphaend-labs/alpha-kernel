#!/usr/bin/env bash
# Check that every non-merge commit in <base>..<head> has a
# "Signed-off-by: <author name> <author email>" trailer (DCO, see CONTRIBUTING.md).
#
#   scripts/ci/check_dco.sh <base> <head>
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <base> <head>" >&2
  exit 2
fi

# Resolve both ends and list the commits up front, so an unreadable PR head or a
# failing rev-list stops the check instead of feeding an empty list to the loop.
base=$(git rev-parse --verify --quiet "$1^{commit}") || { echo "cannot resolve base '$1'" >&2; exit 2; }
head=$(git rev-parse --verify --quiet "$2^{commit}") || { echo "cannot resolve head '$2'" >&2; exit 2; }
commits=$(git rev-list --no-merges "$base..$head")

missing=0
while read -r sha; do
  [[ -z "$sha" ]] && continue
  author=$(git log -1 --format='%an <%ae>' "$sha")
  if ! git log -1 --format='%(trailers:key=Signed-off-by,valueonly)' "$sha" | grep -qxF "$author"; then
    echo "missing sign-off by '$author' on $(git log -1 --format='%h %s' "$sha")"
    missing=$((missing + 1))
  fi
done <<< "$commits"

if [[ $missing -gt 0 ]]; then
  echo "$missing commit(s) not signed off; run 'git rebase --signoff <base>' and force-push" >&2
  exit 1
fi
echo "all commits signed off"
