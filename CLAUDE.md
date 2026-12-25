# darwin-brains — CLAUDE.md

## What this is
Neural-network trading brains that evolve by natural selection. A brain that loses money or
draws down more than 35% on any coin DIES; survivors breed; children are pushed away from what
the dead did, so every death teaches the next generation. PAPER TRADING ONLY, fake $1,000.
Owner: Abdullah (Oman, Asia/Muscat). Always reply to him in Arabic. User-facing Telegram text
is Arabic.

Inspired by the "Brain Lab" video (@m_bloushie) but deliberately WITHOUT the monkey (random
luck) test. Protection instead: interleaved held-out months + a final exam on the last 6 months.
These are weaker than a monkey test: be honest, never hype a backtest number.

## Code
`evo.py` (Python 3.12, numpy + pandas, stdlib urllib; torch optional for GPU) + `runpod/run.sh`.
Commands: `download | evolve [--final] | test | paper | auto | pod`.
- Candles: `INTERVAL` env, default `5m` (fast scalping); feature windows are counted in candles and
  scaled by BAR_VOL; daily figures use BARS_PER_DAY. 1h data files keep the old name `SYM.csv`,
  others are `SYM_5m.csv`.
- Data: Binance public klines, no API key: full months from https://data.binance.vision monthly
  zips fetched 8 months in parallel with retries (timestamps in microseconds from 2025 are
  normalised), the rest from
  https://data-api.binance.vision. 12 USDT pairs, 2020-01-01 -> today, incremental refresh.
- Costs: `FEE` env per side (default 0.001 = spot 0.1%). `RENT` env ($): a brain survives only if
  its daily return beats the rent spread over the training days, and the exam needs average
  equity > $1,000 + RENT.
- Split (moves with today's date): train = 2020 -> 6 months ago, every 4th month held out
  (early stopping, patience 400 gens); test = last `TEST_MONTHS`=6 months, never seen.
- Brain: MLP 12 features -> 16 -> 8 -> 1 (tanh), 353 weights. Output > 0 = hold coin, else cash
  (spot, long-only). Fee 0.1% per side. Population evaluated vectorised in batches of 25 (np.matmul, in-place ops); coins scored in
  parallel processes (fork Pool, `WORKERS` env, default = CPU count) with BLAS pinned to 1 thread
  (multi-threaded BLAS made Railway ~2 min/gen instead of seconds). Progress lines show s/gen.
- Survival (`evolve_run`): alive = mean daily return > rent AND max drawdown < MAX_DD (0.35) AND
  activity >= MIN_TRADES_DAY (0.05 position changes/day/coin): idle 'always cash' brains die.
  Score = mean - std of daily return across coins. Top 10% survivors kept; children = uniform
  crossover of survivors + accumulated "lesson" (survivors mean - dead mean) + adaptive Gaussian
  mutation. All dead -> restart from best-ever, lesson kept. Best brain chosen on HELD-OUT score.
  Extinction: whole population dead `EXTINCTION` (150) gens in a row -> run ends early so the next
  run starts a new random lineage (seen 2026-12-07: a run stuck at 0 alive for 500+ gens).
- Seeding: SEED_BRAINS=brains/latest.npy[,..] -> first generation = the seeds + small mutations
  (sigma 0.05). CAUTION: latest.npy was re-trained on ALL data (saw the exam months), so exams of
  its children are optimistic; candidate json records exam_contaminated. The pod now also keeps
  brains/<name>_exam.npy (the brain that sat the exam, clean) for future clean seeding.
  Live paper trading is the real judge for seeded brains.
- Exam (`cmd_test`): pass = average equity > $1,000 + RENT AND profitable on > half the coins AND
  average trades per coin >= MIN_EXAM_TRADES (6). Finding 2026-12-07: with 0.1% spot fees on 5m
  candles evolution converged on brains that never trade (live paper brain: 0 trades in 6.5 h).
- GPU: `torch_backend()` is used automatically when CUDA exists (or BACKEND=torch); it must
  match the numpy scorer (tested). BACKEND=numpy forces CPU.
- `pod` (RunPod, via `runpod/run.sh`): monthly budget check from the committed ledger
  `ledger/spend.csv` (BUDGET env) -> download -> up to 3 attempts evolve+exam -> on pass
  `evolve --final` and write `brains/latest.npy|json` in the repo. run.sh commits ledger + brain
  to main and always deletes the pod (trap EXIT + MAX_HOURS timer). GPU_PRICE env = $/hour.
  Time guard: no new attempt / no final re-train if it would not finish 20 min before MAX_HOURS
  (then the passing brain is delivered as is, retrained_on_all_data=false). BRAIN_NAME=candidate
  delivers brains/candidate.* for confirmation runs without replacing the paper-trading brain.
  latest.json exam has per_coin {coin: [bot $, hold $, trades]}.
  COLLECT=1 (`pod_collect`): evolve attempt after attempt until the time guard/budget/--attempts,
  exam EVERY run's champion (brains/run<r>.npy), keep each pass as brains/candidate_<n>.npy|json
  (no final re-train; re-train only the brain we pick). Ledger result `collected:found/tested`.
  Resumable: every run checkpoints to $STATE/ckpt every 50 gens (atomic .npz incl. rng state);
  collect keeps session.json (seed_base, attempt, found, tested, hours) + candidates copy there.
  After a pod restart it resumes; on delivery $STATE/ckpt is deleted. Only useful when STATE_DIR
  (/workspace/state) is on a RunPod network volume; run.sh + start command are restart-safe.
- `paper` (Railway): uses repo `brains/latest.npy` first (delivered by the pod), else local
  final/best; waits if none. A new brain starts a fresh fake $1,000 account. Checks right after
  each candle closes. Only `paper`/`auto` poll Telegram (two pollers on one bot conflict).
- `auto` (old all-in-one mode): download -> evolve -> test; fail = brain dies, new seed; 5 failures ->
  sleep 24h. Pass -> `evolve --final` on all data -> `paper` forever (BTCUSDT, every 5 min).
- Profit levers (env, all off by default): MIN_RETURN (yearly hurdle for survival AND exam), INTERVAL
  2h/4h, SHORT=1 (+SHORT_DZ dead zone; long/cash/short, futures-style, paper only, funding not modelled;
  use FEE=0.0005), FEATURES=v2 (16 inputs: + 288-candle trend, sma400, BTC 24/288 trend). config() is
  saved in every brain json; a brain must trade with the settings it was born with.
- MIXED=1: the trading style is in the genes (2 extra genes): candle size from MIX_INTERVALS
  (default 15m,1h,4h) x market (spot long-only FEE, or futures long/short FUT_FEE=0.0005). Population is
  scored per style (score() takes {style: sets}); children inherit the style, 5% re-draw it; the exam
  and candidate json use the brain's own style (exam reports ~monthly return). RISK (default 1) weights
  the std penalty in the score (lower = chase profit harder). use_interval() switches candle globals.
- Experiments: EXP=<tag> -> ledger/spend_<tag>.csv, ledger/exams_<tag>.csv (EVERY exam, passed or not),
  brains/candidate_<tag>_<n>. month_spend sums all ledger/spend*.csv. Pods can run side by side.
- `tournament` (Railway, replaces `paper`): every passing brain (brains/candidate*.npy, json
  exam.passed) paper-trades all 12 coins with $1,000 ($1,000/12 per coin). Brains with the same settings
  share a `tournament-worker` subprocess started with their env. Death: 35% below its peak (TOUR_DD), and
  every TOUR_DAYS (7) the last living brain dies until one champion is left. State in
  $STATE/reports/tournament/ (group_*.json, dead.json, tournament.json). New brains in the repo join
  automatically with a fresh $1,000. Daily report 20:00 Muscat, /status = leaderboard.
- `brainbot.py` (Railway, subprocess of `tournament`, BRAINBOT=0 disables): paper-trades the learning brain's
  daily rule with fake $1,000: 00:00 UTC short the 5 lowest-predicted USDT perps (spot volume >= $500k/day),
  20% of the account, "hot" coins (up > 20% in 1d) a quarter stake, fixed stop +50%, fee+slippage 0.1%/side,
  funding. Model = brains/brain_1d.txt (LightGBM 1d, design 2022-01 -> 2025-06, the exact brain that sat the
  exam: 14 trees), predicted in pure numpy (`Trees`, tested equal to LightGBM). Features via scan/features.py
  from a 32-day 1-minute spot cache on the volume ($STATE/reports/brainbot/spot1m) + futures metrics/funding
  fetched 23:45 UTC + Binance announcements. State: $STATE/reports/brainbot/state.json; /status line.
- `risewatch.py` (Railway, subprocess of `tournament`, RISEWATCH=0 disables): RECORDS ONLY, no trading. Every hour,
  liquid spot coins that just jumped (>= 4% in 1h or >= 3% in 15m) are scored by the rise indicator
  (brains/rise_1d.txt, LightGBM on such jumps, train 2022-01 -> 2024-12, early stop 2025H1, threshold = top 5% of
  2025H1) with live factors (features.py + metrics/funding + 25 h of futures trades for whales/bursts). Rules A
  (indicator + whales buying + up >= 4%) and B (indicator + whales buying + futures takers > 55%) were picked on
  the exam (+2.1% / +2.7% per trade, 72 / 39 trades in 18 months) -> this live record is their honest test.
  $STATE/reports/risewatch/signals.csv, outcomes.csv (1h/4h/24h returns after 0.2% costs, high/low in 24h).
- `crashbot.py` (Railway, subprocess of `tournament`, CRASHBOT=0 disables): PAPER, spot, no leverage. One Binance
  websocket (!miniTicker@arr) -> 1-minute bars of every USDT pair. Market crash trigger = median of 42 index coins
  down >= 6% in 60 min (opens a 6 h window). In the window a liquid coin (>= $300k/24h) that fell >= 25% within 2 h
  and is >= 5% off its low (still <= 85% of its 2 h high) is bought: 10% of the account, max 5 open, sold after 1 h,
  0.3% costs. Research scan/crash.py: +6.4% median / 88% wins per trade 2022 -> 2025H1, +1.9% / 67% in the exam
  without 2025-10-10 (that crash: +26% median). Every signal logged: $STATE/reports/crashbot/signals.csv.
- `upbitbot.py` (Railway, subprocess of `tournament`, UPBITBOT=0 disables): PAPER, Binance spot. Polls Upbit's
  announcement feed every 3 s (backs off on 429); a new listing of a coin with a <TICKER>USDT Binance pair -> logs our
  delay + the move already made, paper-buys 10% of $1,000, TP +20% / SL -10% / sold after 1 h, 0.3% costs.
  Research (scan/news_snipe.py on branch claude/news, 131 clean Upbit listings 2022-2026): buy 1 s after the
  announcement +5.5% / +9.7% median after 1 min (design / exam); after 2 s most of the move is gone, after 5 s none.
  Speed decides everything: $STATE/reports/upbitbot/listings.csv records the delay we really get.
- Telegram (optional): `TELEGRAM_BOT_TOKEN`; first chat to send /start becomes owner (saved in
  reports/telegram_owner.json) or `TELEGRAM_CHAT_ID`. /status replies with the latest status.
- Outputs in `$STATE_DIR`: brains/*.npy, reports/evo/log.csv, reports/test_last_6m.txt,
  reports/paper5m.out, reports/paper_state.json.

## Deploy
Plan: evolution on RunPod GPU (RTX 4090 ~$0.34/h, on demand), Railway = paper trading + Telegram.
Railway project `darwin-brains` (9466a339-3be0-4fe6-bdef-3d77c6a880c3), env production,
service `evolution` (c396ab91-7f5b-4105-ad42-bc79f9fb9b3e), region europe-west4 (avoids
Binance US block), start `python -u evo.py auto`, restart ALWAYS, volume `/data`,
vars STATE_DIR=/data, PYTHONUNBUFFERED=1, TELEGRAM_BOT_TOKEN (set by Abdullah only).
Push to main auto-deploys and restarts `auto` (data on the volume is kept).

## Permissions (granted by Abdullah, 2026-12-07)
Full trust to do what is needed for the goal. Through the built-in browser (desktop app must be
open, RunPod signed in) Claude may start, stop, terminate and switch RunPod pods: cheapest
available GPU on the PyTorch template (CUDA 13.2 tag worked; 12.8 gave "no instances"), with
overrides = start command from README/run.sh and env GITHUB_TOKEN/TELEGRAM_BOT_TOKEN as
`{{ RUNPOD_SECRET_github_token|telegram_token }}`, TELEGRAM_CHAT_ID=1619407052, GPU_PRICE=<price>,
BUDGET=15, RENT=2, INTERVAL=5m, MAX_HOURS=8. Never add credit, exceed BUDGET, touch secret values
or trade real money. Report every start/stop with reason and cost.

## Rules (do not break)
- Paper trading only. Never add exchange API keys, order placement or real-money code
  unless Abdullah explicitly asks, and even then ask again before enabling it.
- Never print, log, commit or store any token or key. Tokens live only in Railway variables.
- Ask Abdullah before any Railway change (variables, volumes, regions, deletes, redeploys).
- Never evolve or tune on the test window; any change that lets test data leak into training
  invalidates results.
- Report results honestly, including failures and "no edge found".

## Workflow
- Tests (offline, synthetic data): `pip install pytest && python -m pytest -q`. They guard the
  train/exam split (no leakage), fees, the survival rule, batched scoring and an end-to-end run.
- Work on a branch, open a PR with an Arabic description; Abdullah reviews and merges.
- Project notes (Arabic) live in the Obsidian vault:
  C:\Users\abaom\OneDrive\Desktop\Abdullah's Brain\Projects\darwin-brains.md and
  ...\Projects\darwin-brains\ — update them in Arabic at the end of each work session.

## State (2026-12-08, afternoon)
- Railway still runs `python -u evo.py paper` with brains/latest.npy. Tournament (PR 14) waits for merge +
  Abdullah's OK to switch the start command to `python -u evo.py tournament`.
- Baseline 15m long-only: brains/candidate_1..4 (exam $1,012-$1,036 vs hold $810).
- Profit experiments (A40, branch claude/profit-levers, ledger/exams_<exp>.csv = every exam):
  4h 14/60 passed, mean $1,002, max $1,086 (~1.4%/mo), $0.25 | short(futures) 5/48, mean $848, max $1,137
  (~2.2%/mo) | v2 3/18, mean $910 | hurdle 15%/yr 0/57 (brains stop trading). Hold ~$771.
- MIXED (style in genes, FEATURES=v2, RISK=0.5): 13/90 passed in 1 h ($0.61). Evolution moved to 4h:
  4h spot 11/55 (mean $881), 4h futures 1/26 (mean $783, max $1,121), 1h spot 1/7 (mean $998), 15m 0/2.
- HONESTY: we pick the best of dozens of exams on the SAME 6 months -> selection bias inflates the best
  numbers (a monkey-test-like risk). Means matter more than maxima; the tournament is the judge.
- Month spend 2026-12: ~$8.03 of $15 (ledger/spend*.csv across branches until merged).
- Pods: a crash in run.sh deletes the pod at once (trap) -> logs vanish. Reproduce locally first.
  RunPod console log viewer is unreliable; delivered commits on GitHub are the reliable signal.
- Next: merge 13 -> 14 -> 15, run the tournament with all passing brains; consider MIX_INTERVALS=1h,2h,4h
  and a fresh exam window (walk-forward) to fight selection bias.
