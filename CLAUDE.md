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
Single file `evo.py` (Python 3.12, numpy + pandas only, stdlib urllib for HTTP).
Commands: `download | evolve [--final] | test | paper | auto`.
- Data: Binance public hourly klines via https://data-api.binance.vision (no API key),
  12 USDT pairs, 2020-01-01 -> today. Incremental refresh into `$STATE_DIR/data/*.csv`.
- Split (moves with today's date): train = 2020 -> 6 months ago, every 4th month held out
  (early stopping, patience 400 gens); test = last `TEST_MONTHS`=6 months, never seen.
- Brain: MLP 12 features -> 16 -> 8 -> 1 (tanh), 353 weights. Output > 0 = hold coin, else cash
  (spot, long-only). Fee 0.1% per side. Population evaluated vectorised in batches of 25 (np.matmul, in-place ops); coins scored in
  parallel processes (fork Pool, `WORKERS` env, default = CPU count) with BLAS pinned to 1 thread
  (multi-threaded BLAS made Railway ~2 min/gen instead of seconds). Progress lines show s/gen.
- Survival (`evolve_run`): alive = mean daily return > 0 AND max drawdown < MAX_DD (0.35).
  Score = mean - std of daily return across coins. Top 10% survivors kept; children = uniform
  crossover of survivors + accumulated "lesson" (survivors mean - dead mean) + adaptive Gaussian
  mutation. All dead -> restart from best-ever, lesson kept. Best brain chosen on HELD-OUT score.
- Exam (`cmd_test`): pass = average equity > $1,000 AND profitable on > half the coins.
- `auto` (Railway): download -> evolve -> test; fail = brain dies, new seed; 5 failures ->
  sleep 24h. Pass -> `evolve --final` on all data -> `paper` forever (BTCUSDT, every 5 min).
- Telegram (optional): `TELEGRAM_BOT_TOKEN`; first chat to send /start becomes owner (saved in
  reports/telegram_owner.json) or `TELEGRAM_CHAT_ID`. /status replies with the latest status.
- Outputs in `$STATE_DIR`: brains/*.npy, reports/evo/log.csv, reports/test_last_6m.txt,
  reports/paper5m.out, reports/paper_state.json.

## Deploy
Railway project `darwin-brains` (9466a339-3be0-4fe6-bdef-3d77c6a880c3), env production,
service `evolution` (c396ab91-7f5b-4105-ad42-bc79f9fb9b3e), region europe-west4 (avoids
Binance US block), start `python -u evo.py auto`, restart ALWAYS, volume `/data`,
vars STATE_DIR=/data, PYTHONUNBUFFERED=1, TELEGRAM_BOT_TOKEN (set by Abdullah only).
Push to main auto-deploys and restarts `auto` (data on the volume is kept).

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

## State (2026-12-06)
- Deployed; first run downloading data, attempt 1 not yet evolving. No real results yet.
- TELEGRAM_BOT_TOKEN not set yet; the first token was exposed in chat and must be revoked.
- Repo contains a stray empty `test` file from repo creation (delete with Abdullah's OK).
- Ideas: monkey/luck test as optional flag, dashboard of the evolution log, multi-coin paper
  trading.
