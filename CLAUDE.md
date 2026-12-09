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
- FEATURES=v3 (24 inputs) = v2 + buy1/buy12 (taker-buy share = buy vs sell pressure), whale (z-score of
  average $ per trade), liq (z-score of $ volume), eth24, breadth (share of the coins rising over 24
  candles), vsbtc (r24 - btc24), fund (futures funding rate x1e4, monthly zips from data.binance.vision +
  fapi for the latest). Data CSVs now keep KCOLS (qv, n, tb); old files without tb are re-downloaded.
  Not available for free: historical order book, on-chain whale wallets, news.
- Brain size HIDDEN env (default 16,8; e.g. 64,32), random_brains() scales init per layer; REG env = penalty
  REG * mean(w^2) on train AND held-out fitness (against memorising). TEST_MONTHS env (default 6): train on
  2020 -> before the exam window. MONTH_RULE (default on): exam also needs > half of the exam months
  profitable (exam json has months{}). config()/json carry hidden; tournament groups and workers use it.
- MARKET=forex: instruments EURUSD GBPUSD USDJPY EURJPY GBPJPY XAUUSD (FX_FEE = cost per side from typical
  spread + commission, per pair; sets carry fee). Data from Dukascopy datafeed (free, no key): hour candles per
  month (>=1h) or minute candles per day (<1h), bi5 = LZMA '>5if' (secs from base, open, close, low, high as
  int / FX_POINT, volume); flat zero-volume candles dropped; fx_scale() sanity-checks the price scale.
  Files data/FX_<sym>_<interval>.csv. VOL_HOUR 0.1% (vs crypto 1%) scales inputs. REF=EURUSD as market input,
  GBPUSD as 2nd. v3 not allowed (no buy/sell split, no funding). config()["assets"]; forex brains are kept
  out of the tournament until a live forex feed exists (e.g. OANDA demo API key set by Abdullah).
- FEATURES=fx1 (forex only, 29 inputs) = v2 + dow sin/cos, asia + London/NY overlap flags (UTC), usd and jpy
  strength (24-candle moves of the pairs), gold trend, unusual activity (4 vs 480 candle mean |move|),
  distance to yesterday's high/low, FRED daily DGS2 change, 10y-2y curve, VIX (FRED value used from the next
  day). FRED_API_KEY env (Railway var / RunPod secret fred_key, set by Abdullah): read from env only, never
  printed (tested). fx_market() = all instrument closes on one axis + FRED.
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
- Telegram (optional): only FINAL results by default (tg(..., final=True): session result with the best brains, budget stops, paper/tournament reports); TG_VERBOSE=1 = every run/attempt. `TELEGRAM_BOT_TOKEN`; first chat to send /start becomes owner (saved in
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
BUDGET=25 (raised from 15 by Abdullah 2026-12-08; he tops up the RunPod balance himself), RENT=2, MAX_HOURS=2-4. Never add credit, exceed BUDGET, touch secret values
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

## State (2026-12-09, early morning)
- Railway runs `python -u evo.py tournament` with all passing brains (incl. main's candidate_5: 5m spot, $1,036 vs hold $767).
- Open PRs, merge in order: 16 (v3) -> 17 (bigger brain) -> 18 (forex) -> 19 (fx1, quiet Telegram, crash logs, progress)
  -> 20 (good days) -> 21 (fx-data via GitHub Actions).
- Good days (GOOD_DAY=0.01, MIXED 1h/2h/4h, v2): 1/90 passed, mean $772 vs control 3/90, mean $845; hold $766 (exam window
  fell ~23%). No help. Passing brains earn 0.4-1%/month by staying out of the falling market.
- First real forex run (fx-data, MIXED 1h/2h/4h, v2, TEST_MONTHS=3): 0/90 passed, mean $960 = hold $959 ($0.27).
- Why attempts end in 1-2 min (crypto and forex): NOT extinction. The best HELD-OUT score is reached by gen ~5-30 and
  never improves, so patience (400) stops the run; training keeps improving = overfitting, no edge that generalises
  to the held-out months. Next idea: walk-forward / simpler brains / stronger REG, not more inputs.
- Forex: Dukascopy stalls from RunPod. Workflow fx-data (GitHub Actions) fetches 1h (2h/4h resampled) with 3 threads + retries,
  ~15-25 min per pair, resumes and publishes branch fx-data; forex pods read it (FX_OFFLINE=1). First forex experiment pending.
- Month spend 2026-12: ~$12 of $25 (ledger/spend*.csv across branches; hand-stopped pods in ledger/spend_fx.csv).
- RunPod overrides: after pasting env in the Raw editor you MUST click "Update Variables" (else the template
  defaults run: 2026-12-08 two 'forex' pods actually ran crypto 5m on main). Verify the rows before Deploy.
  Pods push ledger/progress_<exp>.txt after the download and after every attempt.
- Pods: a crash in run.sh deletes the pod at once (trap) -> logs vanish. Reproduce locally first.
  RunPod console log viewer is unreliable; delivered commits on GitHub are the reliable signal.
- Next: merge 13 -> 14 -> 15, run the tournament with all passing brains; consider MIX_INTERVALS=1h,2h,4h
  and a fresh exam window (walk-forward) to fight selection bias.
