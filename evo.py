#!/usr/bin/env python3
"""
Brain Lab: evolve neural-network trading brains (no monkey test).

  python evo.py download            # hourly candles from Binance (public, no API key)
  python evo.py evolve              # 3 runs x 100 brains, up to 4000 generations
  python evo.py test                # final exam: best brain on the last 6 months, $1,000 start
  python evo.py evolve --final      # only if the exam passed: re-evolve on ALL data 2020 -> today
  python evo.py paper               # live paper trading with fake $1,000, checks every 5 min
  python evo.py auto                # all of the above, non-stop (what Railway runs)

Requires: numpy, pandas   (pip install numpy pandas)
Simulation only. Not financial advice.
"""
import argparse, json, os, sys, threading, time, urllib.parse, urllib.request

# one math thread per process: many threads fighting over tiny matrices made Railway ~30x slower.
# Speed comes from evaluating coins in parallel processes instead (see score()).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import multiprocessing as mp
from datetime import datetime, timezone

import numpy as np
import pandas as pd

STATE = os.environ.get("STATE_DIR", ".")             # on Railway: the mounted volume, e.g. /data
DATA = os.path.join(STATE, "data")
BRAINS = os.path.join(STATE, "brains")
REPORTS = os.path.join(STATE, "reports")
API = "https://data-api.binance.vision/api/v3/klines"   # public market-data mirror of api.binance.com

COINS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT",
         "DOGEUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "TRXUSDT"]
TRAIN_START = "2020-01-01"
TEST_MONTHS = 6                                       # the last 6 months are the final exam
NOW = datetime.now(timezone.utc)
TEST_END = (NOW + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
TEST_START = (NOW - pd.DateOffset(months=TEST_MONTHS)).strftime("%Y-%m-%d")
TRAIN_END = TEST_START                                # evolution + held-out months: 2020 -> 6 months ago
FEE = 0.001                                           # 0.1% per side
HIDDEN = (16, 8)


# ---------------------------------------------------------------- telegram
# Set TELEGRAM_BOT_TOKEN (Railway variable, never in the code). Then send /start to the bot:
# the first chat that does becomes the owner (or set TELEGRAM_CHAT_ID yourself). Commands: /status
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
STATUS = {"text": "بدأ التشغيل"}


def _owner_file():
    return os.path.join(REPORTS, "telegram_owner.json")


def tg_owner():
    if os.environ.get("TELEGRAM_CHAT_ID"):
        return os.environ["TELEGRAM_CHAT_ID"]
    try:
        return json.load(open(_owner_file()))["chat_id"]
    except Exception:
        return None


def _tg_call(method, params, timeout=15):
    url = f"https://api.telegram.org/bot{TG_TOKEN}/{method}"
    data = urllib.parse.urlencode(params).encode()
    with urllib.request.urlopen(url, data=data, timeout=timeout) as r:
        return json.loads(r.read())


def tg(text, status=True):
    """send a message to the owner (silently skipped if Telegram is not set up)"""
    if status:
        STATUS["text"] = text
    if not TG_TOKEN or not tg_owner():
        return
    try:
        _tg_call("sendMessage", {"chat_id": tg_owner(), "text": text[:4000]})
    except Exception as e:
        print("telegram error:", e)


def _tg_poll():
    offset = 0
    while True:
        try:
            res = _tg_call("getUpdates", {"offset": offset, "timeout": 50}, timeout=60)
            for u in res.get("result", []):
                offset = u["update_id"] + 1
                m = u.get("message") or {}
                chat, text = str(m.get("chat", {}).get("id", "")), (m.get("text") or "").strip()
                if not chat:
                    continue
                if tg_owner() is None and text.startswith("/start"):
                    os.makedirs(REPORTS, exist_ok=True)
                    json.dump({"chat_id": chat}, open(_owner_file(), "w"))
                    tg("🧬 أهلًا! صرت مالك darwin-brains.\nبوصلك كل جديد: الأجيال، الموت، الاختبار، والتداول الورقي.\nاكتب /status في أي وقت.", status=False)
                elif chat == str(tg_owner()):
                    tg("📍 " + STATUS["text"], status=False)
        except Exception as e:
            print("telegram poll error:", e)
            time.sleep(10)


def tg_start():
    if TG_TOKEN:
        threading.Thread(target=_tg_poll, daemon=True).start()
        print("telegram: on" + ("" if tg_owner() else "  (send /start to the bot to claim it)"))


# ---------------------------------------------------------------- data
def ms(d):
    return int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def fetch_klines(symbol, start_ms, end_ms=None, limit=1000):
    rows, cur = [], start_ms
    while True:
        url = f"{API}?symbol={symbol}&interval=1h&startTime={cur}&limit={limit}"
        if end_ms:
            url += f"&endTime={end_ms}"
        with urllib.request.urlopen(url, timeout=30) as r:
            batch = json.loads(r.read())
        if not batch:
            break
        rows += batch
        cur = batch[-1][0] + 3600_000
        if len(batch) < limit or (end_ms and cur >= end_ms):
            break
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "ct", "qv", "n", "tb", "tq", "x"])
    df = df[["t", "o", "h", "l", "c", "v", "ct"]].astype(float)
    df["t"] = df["t"].astype("int64")
    df["ct"] = df["ct"].astype("int64")
    return df


def cmd_download(a):
    os.makedirs(DATA, exist_ok=True)
    for s in a.coins:
        path = f"{DATA}/{s}.csv"
        print(f"downloading {s} ...", end=" ", flush=True)
        if os.path.exists(path):                          # refresh: keep old candles, fetch only new ones
            old = pd.read_csv(path)
            try:
                new = fetch_klines(s, int(old.t.iloc[-1]) + 3600_000, ms(TEST_END))
                df = pd.concat([old, new]).drop_duplicates("t").sort_values("t")
                df = df[df.ct < time.time() * 1000]
                df.to_csv(path, index=False)
                print(f"{len(df)} candles (+{len(new)})")
            except Exception as e:
                print("refresh failed:", e)
            continue
        try:
            df = fetch_klines(s, ms(TRAIN_START), ms(TEST_END))
        except Exception as e:
            print("failed:", e)
            continue
        df = df[df.ct < time.time() * 1000]
        df.to_csv(path, index=False)
        print(f"{len(df)} candles")


def load(symbol, start, end):
    df = pd.read_csv(f"{DATA}/{symbol}.csv")
    return df[(df.t >= ms(start) - 200 * 3600_000) & (df.t < ms(end))].reset_index(drop=True)


# ---------------------------------------------------------------- features
def features(df):
    c, v = df.c, df.v.clip(lower=1e-9)
    lr = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for k in (1, 4, 12, 24, 72):
        f[f"r{k}"] = np.log(c / c.shift(k)) / (0.01 * np.sqrt(k))
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    f["rsi"] = (100 - 100 / (1 + up / dn.replace(0, 1e-12)) - 50) / 25
    f["ema"] = (c.ewm(span=9).mean() / c.ewm(span=21).mean() - 1) / 0.01
    f["sma100"] = (c / c.rolling(100).mean() - 1) / 0.05
    f["vol"] = lr.rolling(24).std() / 0.01 - 1
    lv = np.log(v)
    f["volz"] = (lv - lv.rolling(72).mean()) / lv.rolling(72).std().replace(0, 1)
    hr = (df.t // 3600_000) % 24
    f["hs"], f["hc"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    X = f.clip(-5, 5).to_numpy(np.float32)
    nxt = (c.shift(-1) / c - 1).to_numpy(np.float32)   # return of the NEXT bar
    ok = ~np.isnan(X).any(1) & ~np.isnan(nxt)
    ok[:100] = False
    return X, nxt, ok


N_FEAT = 12


# ---------------------------------------------------------------- brains
def shapes():
    dims = (N_FEAT,) + HIDDEN + (1,)
    return [(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]


def genome_size():
    return sum(i * o + o for i, o in shapes())


def unpack(G):
    """G: (P, n) -> list of (W (P,i,o), b (P,o))"""
    out, k = [], 0
    for i, o in shapes():
        W = G[:, k:k + i * o].reshape(-1, i, o); k += i * o
        b = G[:, k:k + o]; k += o
        out.append((W, b))
    return out


def think(G, X):
    """returns positions (P, T): 1 = holding the coin, 0 = in cash"""
    h = X[None]                                         # (1,T,F)
    layers = unpack(G)
    for j, (W, b) in enumerate(layers):
        h = np.matmul(h, W)                              # in-place ops keep memory low on small servers
        h += b[:, None]
        if j < len(layers) - 1:
            np.tanh(h, out=h)
    return (h[..., 0] > 0).astype(np.float32)


def pnl_bars(pos, nxt):
    """log-growth contribution of every bar, fees included. (P,T)"""
    chg = np.abs(np.diff(pos, axis=1, prepend=0))
    return np.log1p(pos * nxt) + chg * np.log1p(-FEE)


# ---------------------------------------------------------------- evolution
def prep_train(coins, final=False):
    sets = []
    end = TEST_END if final else TRAIN_END
    for s in coins:
        if not os.path.exists(f"{DATA}/{s}.csv"):
            continue
        df = load(s, TRAIN_START, end)
        X, nxt, ok = features(df)
        month = pd.to_datetime(df.t, unit="ms").dt.to_period("M").astype(str)
        mid = pd.factorize(month)[0]
        held = (mid % 4 == 3)                            # every 4th month is held out (interleaved)
        sets.append(dict(sym=s, X=X, nxt=np.nan_to_num(nxt), tr=ok & ~held, va=ok & held))
    if not sets:
        sys.exit("no data. run:  python evo.py download")
    return sets


def _coin_score(d, G, key):
    """daily mean log-return and max drawdown of every brain on one coin"""
    # brains are evaluated in small batches so memory stays low
    p = np.concatenate([pnl_bars(think(G[i:i + 25], d["X"]), d["nxt"])[:, d[key]]
                        for i in range(0, len(G), 25)])
    eq = np.cumsum(p, 1)
    dd = 1 - np.exp((eq - np.maximum.accumulate(np.maximum(eq, 0), 1)).min(1))
    return p.sum(1) / (p.shape[1] / 24), dd


_SETS, _POOL = None, None


def _worker(args):
    i, G, key = args
    return _coin_score(_SETS[i], G, key)


def start_pool(sets):
    """one process per coin (up to the CPU count); workers inherit the data via fork"""
    global _SETS, _POOL
    _SETS = sets
    n = min(len(sets), int(os.environ.get("WORKERS", os.cpu_count() or 1)))
    if n > 1 and "fork" in mp.get_all_start_methods():
        _POOL = mp.get_context("fork").Pool(n)
        print(f"parallel: {n} worker processes", flush=True)


def stop_pool():
    global _SETS, _POOL
    if _POOL:
        _POOL.close(); _POOL.join()
    _SETS, _POOL = None, None


def score(G, sets, key):
    """per coin: daily mean log-return and max drawdown -> robust score: mean - std across coins"""
    if _POOL is not None and sets is _SETS:
        res = _POOL.map(_worker, [(i, G, key) for i in range(len(sets))])
    else:
        res = [_coin_score(d, G, key) for d in sets]
    per = np.stack([r[0] for r in res], 1)               # (P, coins)
    dds = np.stack([r[1] for r in res], 1)
    return per.mean(1) - per.std(1), per, dds.max(1)


# ---------------------------------------------------------------- survival
# Rule #1: a brain that loses money, or whose account falls more than MAX_DD on any coin, DIES.
# Survivors breed. Children inherit from survivors AND are pushed away from what the dead did
# (direction = survivors' average brain - dead brains' average brain): every death teaches the next generation.
MAX_DD = 0.35


def evolve_run(sets, run, gens, pop, patience, rng, log):
    n = genome_size()
    G = rng.normal(0, 0.5, (pop, n)).astype(np.float32)
    sigma, lesson, lr = 0.1, np.zeros(n, np.float32), 0.5
    best = dict(val=-np.inf, g=None, gen=0)
    best_train, total_dead = -np.inf, 0
    t_gen = time.time()
    for gen in range(1, gens + 1):
        fit, per, dd = score(G, sets, "tr")
        alive = (per.mean(1) > 0) & (dd < MAX_DD)        # survival rule
        order = np.argsort(-fit)
        G, fit, alive = G[order], fit[order], alive[order]
        n_alive = int(alive.sum())
        n_dead = pop - n_alive
        total_dead += n_dead

        # held-out check on the best survivors (or best brains if all died)
        top = G[alive][:5] if n_alive else G[:5]
        vfit, _, _ = score(top, sets, "va")
        j = int(np.argmax(vfit))
        if vfit[j] > best["val"]:
            best = dict(val=float(vfit[j]), g=top[j].copy(), gen=gen)
        log.write(f"{run},{gen},{n_alive},{n_dead},{fit[0]:.6f},{vfit.max():.6f},{best['val']:.6f},{sigma:.4f}\n"); log.flush()
        STATUS["text"] = (f"🧬 جولة {run} · الجيل {gen}\nعايش {n_alive} · مات {n_dead} (المجموع {total_dead})\n"
                          f"أفضل أداء على الشهور المحجوزة: {best['val']*100:+.3f}% يوميًا")
        if gen % 250 == 0:
            tg(STATUS["text"])
        if gen % 25 == 0 or gen == 1:
            print(f"run {run} gen {gen:4d}  alive {n_alive:3d}  died {n_dead:3d} (total {total_dead})  "
                  f"best train {fit[0]*100:+.3f}%/day  best held-out {best['val']*100:+.3f}% (gen {best['gen']})  "
                  f"[{(time.time() - t_gen) / (1 if gen == 1 else 25):.1f}s/gen]", flush=True)
            t_gen = time.time()
        if gen - best["gen"] >= patience:
            print(f"run {run}: no held-out improvement for {patience} generations, stopping at gen {gen}")
            break

        # learn from the dead: which way did the winners go that the losers did not?
        if 0 < n_alive < pop:
            parents = G[alive][: max(2, pop // 4)]
            step = parents.mean(0) - G[~alive].mean(0)
            lesson = 0.7 * lesson + 0.3 * step / (np.linalg.norm(step) + 1e-9) * sigma * np.sqrt(n)
        elif n_alive == 0:                               # everyone died: restart from the best ever, lesson kept
            parents = (best["g"][None] if best["g"] is not None else G[:2])
        else:
            parents = G[: max(2, pop // 4)]

        # adapt: if the best keeps improving, explore less; if stuck, mutate harder
        if fit[0] > best_train + 1e-6:
            best_train, sigma = fit[0], max(0.01, sigma * 0.9)
        else:
            sigma = min(0.5, sigma * 1.02)

        # next generation: survivors live on (max 10%), the dead are replaced by children
        keep = G[alive][: max(1, pop // 10)] if n_alive else parents[:1]
        kids = []
        while len(keep) + len(kids) < pop:
            a, b = parents[rng.integers(len(parents))], parents[rng.integers(len(parents))]
            child = np.where(rng.random(n) < 0.5, a, b)
            child = child + lr * lesson * rng.random()   # move away from the mistakes
            child = child + rng.normal(0, sigma, n).astype(np.float32) * (rng.random(n) < 0.2)
            kids.append(child)
        G = np.concatenate([keep, np.array(kids, np.float32)]).astype(np.float32)
    print(f"run {run}: {total_dead} brains died in total")
    tg(f"🏁 انتهت الجولة {run} عند الجيل {gen}\n☠️ مات {total_dead} عقل\n🏆 أفضل عقل من الجيل {best['gen']}: {best['val']*100:+.3f}% يوميًا على الشهور المحجوزة")
    return best


def cmd_evolve(a):
    os.makedirs(BRAINS, exist_ok=True); os.makedirs(f"{REPORTS}/evo", exist_ok=True)
    global MAX_DD
    MAX_DD = a.max_dd
    sets = prep_train(a.coins, a.final)
    if a.final:
        print("FINAL mode: evolving on ALL data 2020 -> today (no final exam possible). Saved as brains/final.npy")
    print(f"Evolution: {a.runs} runs x {a.pop} brains, survival rule: lose money or drawdown >{MAX_DD:.0%} = death, "
          f"{len(sets)} coins, genome {genome_size()} weights")
    rng = np.random.default_rng(a.seed)
    winners = []
    start_pool(sets)
    with open(f"{REPORTS}/evo/log.csv", "w") as log:
        log.write("run,gen,alive,dead,train_best,heldout_top5,heldout_best,sigma\n")
        for r in range(1, a.runs + 1):
            b = evolve_run(sets, r, a.gens, a.pop, a.patience, rng, log)
            np.save(f"{BRAINS}/run{r}.npy", b["g"])
            winners.append((b["val"], r, b))
    stop_pool()
    val, r, b = max(winners, key=lambda w: w[0])
    name = "final" if a.final else "best"
    np.save(f"{BRAINS}/{name}.npy", b["g"])
    print(f"\nbest brain: run {r}, gen {b['gen']}, held-out {val*100:+.3f}%/day  ->  {BRAINS}/{name}.npy")


# ---------------------------------------------------------------- test (last months)
def cmd_test(a):
    g = np.load(f"{BRAINS}/best.npy")[None]
    os.makedirs(REPORTS, exist_ok=True)
    lines, finals, holds = [], [], []
    for s in a.coins:
        if not os.path.exists(f"{DATA}/{s}.csv"):
            continue
        df = load(s, TEST_START, TEST_END)
        X, nxt, ok = features(df)
        ok &= df.t.to_numpy() >= ms(TEST_START)
        pos = think(g, X)
        p = pnl_bars(pos, np.nan_to_num(nxt))[0][ok]
        eq = 1000 * np.exp(p.sum())
        c = df.c.to_numpy()[ok]
        hold = 1000 * c[-1] / c[0]
        trades = int(np.abs(np.diff(pos[0][ok])).sum())
        finals.append(eq); holds.append(hold)
        lines.append(f"{s:9s} bot ${eq:>10,.2f}   hold ${hold:>10,.2f}   trades {trades}")
    best = max(range(len(finals)), key=lambda i: finals[i])
    lines.append(f"\naverage   bot ${np.mean(finals):>10,.2f}   hold ${np.mean(holds):>10,.2f}")
    lines.append(f"best brain on last {TEST_MONTHS} months ({a.coins[best]}): $1,000 -> ${finals[best]:,.2f}")
    wins = sum(f > 1000 for f in finals)
    passed = np.mean(finals) > 1000 and wins > len(finals) / 2
    lines.append(f"profitable on {wins}/{len(finals)} coins  ->  {'PASSED' if passed else 'FAILED (this brain dies)'}")
    out = "\n".join(lines)
    print(out)
    tg(("✅ نجح العقل في الاختبار النهائي!" if passed else "💀 العقل فشل في الاختبار النهائي ومات.")
       + f"\nآخر {TEST_MONTHS} شهور: متوسط 1,000$ ← {np.mean(finals):,.2f}$ (الاحتفاظ: {np.mean(holds):,.2f}$)"
       + f"\nربح في {wins} من {len(finals)} عملة")
    open(f"{REPORTS}/test_last_{TEST_MONTHS}m.txt", "w").write(out + "\n")
    return passed


# ---------------------------------------------------------------- paper trading
def cmd_paper(a):
    f = f"{BRAINS}/final.npy" if os.path.exists(f"{BRAINS}/final.npy") else f"{BRAINS}/best.npy"
    print("using", f)
    g = np.load(f)[None]
    state_f = f"{REPORTS}/paper_state.json"
    os.makedirs(REPORTS, exist_ok=True)
    st = json.load(open(state_f)) if os.path.exists(state_f) else None
    print(f"paper trading {a.symbol} with fake $1,000, every {a.every} min. Ctrl+C to stop.")
    while True:
        try:
            df = fetch_klines(a.symbol, int(time.time() * 1000) - 260 * 3600_000)
            df = df[df.ct < time.time() * 1000].reset_index(drop=True)   # closed candles only
            X, _, _ = features(df)
            want = float(think(g, X[-1:])[0, 0]) if not np.isnan(X[-1]).any() else 0.0
            price = float(fetch_klines(a.symbol, int(time.time() * 1000) - 3600_000).c.iloc[-1])
            if st is None:
                st = dict(cash=1000.0, coin=0.0, start_price=price, trades=0)
            holding = st["coin"] > 0
            if (want == 1) != holding:
                tg(f"{'🟢 شراء' if want == 1 else '🔴 بيع'} {a.symbol[:-4]} على {price:,.2f}$", status=False)
            if want == 1 and not holding:
                st["coin"], st["cash"] = st["cash"] * (1 - FEE) / price, 0.0; st["trades"] += 1
            elif want == 0 and holding:
                st["cash"], st["coin"] = st["coin"] * price * (1 - FEE), 0.0; st["trades"] += 1
            eq = st["cash"] + st["coin"] * price
            hold = 1000 * price / st["start_price"]
            line = (f"{datetime.now():%Y-%m-%d %H:%M}  bot ${eq:,.2f} ({(eq/1000-1)*100:+.2f}%)  "
                    f"{a.symbol[:-4]} hold ${hold:,.2f}  trades {st['trades']}")
            print(line)
            STATUS["text"] = "📈 تداول ورقي\n" + line
            day = datetime.now().strftime("%Y-%m-%d")
            if st.get("last_report") != day and datetime.now().hour >= 20:
                st["last_report"] = day
                tg(f"📊 تقرير اليوم\nالبوت: {eq:,.2f}$ ({(eq/1000-1)*100:+.2f}%)\nالاحتفاظ بـ{a.symbol[:-4]}: {hold:,.2f}$\nالصفقات: {st['trades']}")
            open(f"{REPORTS}/paper5m.out", "a").write(line + "\n")
            json.dump(st, open(state_f, "w"))
        except Exception as e:
            print("error:", e)
        time.sleep(a.every * 60)


# ---------------------------------------------------------------- auto (for Railway)
def cmd_auto(a):
    """download -> evolve -> exam. Fail = the brain dies, try again with new blood.
    Pass = re-evolve on all data, then paper trade forever."""
    attempt = 0
    while True:
        attempt += 1
        print(f"\n========== attempt {attempt} ==========", flush=True)
        tg(f"🌱 المحاولة {attempt}: ولادة {a.pop} عقل جديد × {a.runs} جولات")
        cmd_download(a)
        a.seed, a.final = attempt, False
        cmd_evolve(a)
        if cmd_test(a):
            a.final = True
            tg("🔁 يتعلم الحين من جديد على كل البيانات لين اليوم، وبعدها يبدأ التداول الورقي")
            cmd_evolve(a)
            tg("🚀 بدأ التداول الورقي بـ 1,000$ وهمية، يقرا السوق كل 5 دقايق")
            return cmd_paper(a)
        if attempt % a.attempts == 0:
            print(f"{a.attempts} attempts failed. waiting 24h for new market data ...", flush=True)
            tg(f"😴 فشلت {a.attempts} محاولات. بيرتاح 24 ساعة وبعدها يحاول مع بيانات جديدة")
            time.sleep(24 * 3600)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "evolve", "test", "paper", "auto"):
        p = sub.add_parser(name)
        p.add_argument("--coins", nargs="+", default=COINS)
    for name in ("evolve", "auto"):
        e = sub.choices[name]
        e.add_argument("--runs", type=int, default=3)
        e.add_argument("--pop", type=int, default=100)
        e.add_argument("--gens", type=int, default=4000)
        e.add_argument("--patience", type=int, default=400)
        e.add_argument("--seed", type=int, default=7)
        e.add_argument("--max-dd", type=float, default=MAX_DD, help="drawdown that kills a brain (0.35 = 35%%)")
        e.add_argument("--final", action="store_true", help="evolve on all data up to today (after test passed)")
    sub.choices["auto"].add_argument("--attempts", type=int, default=5)
    for name in ("paper", "auto"):
        pp = sub.choices[name]
        pp.add_argument("--symbol", default="BTCUSDT")
        pp.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    tg_start()
    {"download": cmd_download, "evolve": cmd_evolve, "test": cmd_test, "paper": cmd_paper, "auto": cmd_auto}[a.cmd](a)
