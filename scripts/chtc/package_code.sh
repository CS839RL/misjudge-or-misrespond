#!/bin/bash
# Run on the submit node from the repo root: packs the committed code that jobs run.
#   scripts/chtc/package_code.sh      -> drdiag_code.tar.gz (src, scripts, configs, COMMIT)
# Refuses a dirty tree, so every result is traceable to a commit.
set -euo pipefail

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted changes; commit (or stash) first so results are traceable" >&2
    exit 1
fi
commit="$(git rev-parse HEAD)"
tmp="$(mktemp -d)"
git archive --format=tar HEAD src scripts configs > "$tmp/code.tar"
echo "$commit" > "$tmp/COMMIT"
tar -rf "$tmp/code.tar" -C "$tmp" COMMIT
gzip -c "$tmp/code.tar" > drdiag_code.tar.gz
rm -rf "$tmp"
echo "drdiag_code.tar.gz @ $commit"
