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
if [ "${MARKET:-crypto}" = "forex" ]; then
  # Dukascopy stalls from RunPod (2026-12-08): use the candles GitHub Actions fetched into branch fx-data
  if git fetch -q --depth 1 origin fx-data 2>/dev/null; then
    mkdir -p "$STATE_DIR/data"
    git archive FETCH_HEAD fxdata | tar -x -C /tmp && for f in /tmp/fxdata/*.csv.gz; do
      gunzip -c "$f" > "$STATE_DIR/data/$(basename "$f" .gz)"; done
    export FX_OFFLINE=1
    echo "forex data from branch fx-data: $(ls /tmp/fxdata | wc -l) files"
  else
    echo "no fx-data branch: downloading from Dukascopy"
  fi
fi

# a second start on the same pod = the container restarted (memory, host): keep the old log and say so
[ -f /workspace/pod.log ] && echo "=== container restarted $(date -u '+%F %H:%M') UTC ===" >> /workspace/pod.log
python -u evo.py pod ${EVO_ARGS:-} 2>&1 | tee -a /workspace/pod.log
RC=${PIPESTATUS[0]}
TAG="${EXP:+_$EXP}"
if [ "$RC" != "0" ]; then
  # the session crashed: keep the last lines of its log (secrets masked) and its cost, so nothing is lost
  mkdir -p ledger
  tail -n 150 /workspace/pod.log | sed -E 's#x-access-token:[^@]*@#x-access-token:***@#g; s#(api_key|token|key)=[^& ]+#\1=***#gI' \
    > "ledger/crash${TAG}.txt"
  H=$(python3 -c "import time,os; print(round((time.time()-float(os.environ['POD_START']))/3600,2))")
  C=$(python3 -c "print(round($H*float('${GPU_PRICE:-0.34}'),2))")
  [ -f "ledger/spend${TAG}.csv" ] || echo "date,hours,cost,interval,result" > "ledger/spend${TAG}.csv"
  echo "$(date -u +%F),$H,$C,${INTERVAL:-5m},crashed:rc$RC" >> "ledger/spend${TAG}.csv"
fi

# deliver: the cost ledger always, the brain(s) only if one passed the exam
B="${BRAIN_NAME:-latest}"
msg="ledger"; ls brains/candidate_*.npy >/dev/null 2>&1 && msg="ledger + candidate brains"
[ -n "$(git status --porcelain -- "brains/$B.npy")" ] && msg="ledger + new brain ($B)"
BRANCH="$BR" bash runpod/deliver.sh "[pod] $(date -u +%F) evolution session: $msg"
