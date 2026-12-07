#!/usr/bin/env bash
# One GPU evolution session on RunPod. The pod deletes itself when done (or after MAX_HOURS),
# so it never keeps billing.
#
# Start command (works on a fresh pod AND after a restart with a network volume on /workspace):
#   bash -c 'cd /workspace && { [ -d repo/.git ] || git clone -q https://x-access-token:${GITHUB_TOKEN}@github.com/w74747/darwin-brains repo; } && bash repo/runpod/run.sh; runpodctl remove pod $RUNPOD_POD_ID || runpodctl pod delete $RUNPOD_POD_ID'
# With a network volume, data downloads and checkpoints (STATE_DIR=/workspace/state) survive restarts.
#
# Pod environment variables (RunPod > Edit Template > Environment Variables):
#   GITHUB_TOKEN        {{ RUNPOD_SECRET_github_token }}    fine-grained, darwin-brains only, Contents: read/write
#   TELEGRAM_BOT_TOKEN  {{ RUNPOD_SECRET_telegram_token }}
#   TELEGRAM_CHAT_ID    your chat id (the bot tells you on /start, or send /id)
#   GPU_PRICE  0.34     $/hour you pay for this GPU
#   BUDGET     15       $ per month; no session starts once it is spent
#   RENT       2        $ each brain must earn back on its fake $1,000
#   INTERVAL   5m       candle size
#   FEE        0.001    fee per side
#   MAX_HOURS  6        hard stop
#   SEED_BRAINS brains/latest.npy  start from children of these brains instead of random ones
#   TARGET     4        with COLLECT: stop once this many brains passed
#   COLLECT    1        keep every brain that passes as brains/candidate_<n> (use --attempts 20)
#   BRAIN_NAME latest   "candidate" for a confirmation run (paper trading keeps its brain)
#   BRANCH     main     run (and deliver to) another branch, e.g. a fix waiting for review
#   EVO_ARGS            extra flags for evo.py pod, e.g. "--pop 200 --attempts 2"
set -uo pipefail

stop_pod() {
  echo "deleting pod ${RUNPOD_POD_ID:-?}"
  runpodctl remove pod "$RUNPOD_POD_ID" 2>/dev/null || runpodctl pod delete "$RUNPOD_POD_ID" 2>/dev/null \
    || runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null || runpodctl pod stop "$RUNPOD_POD_ID"
}
trap stop_pod EXIT                                        # always: success, failure or crash
( sleep "$(( ${MAX_HOURS:-6} * 3600 ))"; echo "MAX_HOURS reached"; stop_pod ) &

export POD_START="$(date +%s)" STATE_DIR=/workspace/state PYTHONUNBUFFERED=1
cd /workspace
REPO="https://x-access-token:${GITHUB_TOKEN}@github.com/w74747/darwin-brains"
BR="${BRANCH:-main}"                                      # BRANCH env: run a fix before it is merged
if [ -d repo/.git ]; then git -C repo remote set-url origin "$REPO"; git -C repo fetch -q --depth 1 origin "$BR" && git -C repo checkout -q -B "$BR" FETCH_HEAD; else git clone -q --depth 1 -b "$BR" "$REPO" repo; fi
cd repo
pip install -q numpy pandas

python -u evo.py pod ${EVO_ARGS:-}

# deliver: the cost ledger always, the brain only if one passed the exam
git config user.name "darwin-brains pod"
git config user.email "w74747@users.noreply.github.com"
B="${BRAIN_NAME:-latest}"
git add ledger/ "brains/$B.npy" "brains/$B.json" 2>/dev/null
git add brains/candidate_*.npy brains/candidate_*.json "brains/${B}_exam.npy" 2>/dev/null
if ! git diff --cached --quiet; then
  msg="ledger"; git diff --cached --quiet -- brains || msg="ledger + new brain ($B)"
  git commit -q -m "[pod] $(date -u +%F) evolution session: $msg"
  for i in 1 2 3; do git pull -q --rebase origin "$BR" && git push -q origin "HEAD:$BR" && break; sleep 5; done
fi
