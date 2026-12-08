#!/usr/bin/env bash
# Commit + push the cost ledger and any delivered brains to the branch $BRANCH (default main).
# Each path is added on its own: one missing or ignored file must never block the others
# (2026-12-08: a missing latest_exam.npy made `git add` fail and 5 passing brains were lost).
# Usage: bash runpod/deliver.sh "<commit message>"     (run from the repo root)
set -u
BR="${BRANCH:-main}"
B="${BRAIN_NAME:-latest}"
git config user.name "darwin-brains pod"
git config user.email "w74747@users.noreply.github.com"
shopt -s nullglob
for f in ledger/*.csv ledger/*.txt "brains/$B.npy" "brains/$B.json" "brains/${B}_exam.npy" \
         brains/candidate_*.npy brains/candidate_*.json; do
  [ -e "$f" ] && git add -f -- "$f"
done
git diff --cached --quiet && exit 0
git commit -q -m "${1:-[pod] $(date -u +%F) evolution session}"
for i in 1 2 3 4 5; do
  git pull -q --rebase origin "$BR" && git push -q origin "HEAD:$BR" && exit 0
  sleep 5
done
echo "deliver: push failed" >&2; exit 1
