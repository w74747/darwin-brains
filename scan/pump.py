"""Pump scanner: does chasing strong moves on Binance coins pay, after costs, on data it was not tuned on?

Abdullah's question (2026-12-10): many coins rise 10-40% in a day, so why do our brains make ~1-3% a month?
This tests the obvious strategy honestly:
  * every Binance spot coin quoted in USDT, INCLUDING coins delisted since (otherwise we only see survivors)
  * 1h candles, 2023-01 -> last full month
  * signal at the close of an hour: the coin jumped >= X% in that hour, volume >= V x its usual hourly volume,
    and the close broke the highest high of the last 72 hours; only the first signal in 24 h counts
  * entry at the next hour's open; exit at take-profit TP, stop-loss SL or after H hours, whichever comes first
    (if TP and SL are both inside one candle we assume the stop came first: the pessimistic choice)
  * costs: fee 0.1% + slippage 0.1% per side (and a harsher 0.3% slippage check)
  * settings are chosen on the DESIGN years (2023-01 -> 2025-06) and judged on the TEST months (2025-07 ->)
  * each chosen setting is compared with RANDOM entries in the same coins and months with the same exits
    (the monkey test): a strategy has an edge only if it beats the monkeys
Paper research only: nothing here places orders.
"""
import io, os, re, sys, json, time, zipfile, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

VISION = "https://data.binance.vision"
LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
START = os.environ.get("SCAN_START", "2023-01")
SPLIT = pd.Timestamp(os.environ.get("SCAN_SPLIT", "2025-07-01")).value // 10**6   # ms: design before, test after
FEE, SLIP = 0.001, float(os.environ.get("SLIP", "0.001"))
MIN_N = int(os.environ.get("MIN_N", "100"))        # a setting needs this many design trades to be chosen
LIQ = float(os.environ.get("LIQ", "100000"))         # $ traded in the signal hour, so the trade is possible
OUT = os.environ.get("SCAN_OUT", "scan/results")
CACHE = os.environ.get("SCAN_CACHE", "scan/cache")

STABLE = {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI", "PAX", "SUSD", "UST", "USTC", "EUR", "GBP", "AUD",
          "TRY", "BRL", "RUB", "UAH", "NGN", "ZAR", "BIDR", "IDRT", "BKRW", "AEUR", "EURI", "USDS", "USDSB",
          "PAXG", "XUSD", "USD1", "BFUSD", "RLUSD", "USDE", "PYUSD"}
JUMPS, VOLX = [0.03, 0.05, 0.08, 0.12], [3, 5, 10]
TPS, SLS, HOLDS = [0.05, 0.10, 0.20, 0.40], [0.03, 0.05, 0.10], [6, 24, 72]
FRESH, BREAK, BASE = 24, 72, 168


# ---------------------------------------------------------------- data
def _get(url, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "darwin-brains research"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    return None


def symbols():
    """every spot symbol ever published on data.binance.vision (delisted ones included)"""
    out, marker = [], ""
    while True:
        url = f"{LIST}?delimiter=/&prefix=data/spot/monthly/klines/" + (f"&marker={marker}" if marker else "")
        xml = _get(url).decode()
        out += re.findall(r"<Prefix>data/spot/monthly/klines/([A-Z0-9]+)/</Prefix>", xml)
        if "<IsTruncated>true</IsTruncated>" not in xml:
            break
        nm = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
        marker = nm.group(1) if nm else f"data/spot/monthly/klines/{out[-1]}/"
    keep = []
    for s in sorted(set(out)):
        if not s.endswith("USDT"):
            continue
        b = s[:-4]
        if b in STABLE or re.search(r"(UP|DOWN|BULL|BEAR)$", b) and len(b) > 4:
            continue
        keep.append(s)
    return keep


def months():
    last = (pd.Timestamp.now("UTC").tz_localize(None).to_period("M") - 1)
    return [str(m) for m in pd.period_range(START, last, freq="M")]


def load(sym):
    """1h candles of one symbol as a DataFrame t,o,h,l,c,qv (cached as .npz)"""
    path = f"{CACHE}/{sym}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return pd.DataFrame({k: z[k] for k in z.files})
    parts = []
    for m in months():
        raw = _get(f"{VISION}/data/spot/monthly/klines/{sym}/1h/{sym}-1h-{m}.zip")
        if not raw:
            continue
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            df = pd.read_csv(zf.open(zf.namelist()[0]), header=None, usecols=[0, 1, 2, 3, 4, 7])
        df.columns = ["t", "o", "h", "l", "c", "qv"]
        df = df[pd.to_numeric(df.t, errors="coerce").notna()].astype(float)
        df.loc[df.t > 1e14, "t"] //= 1000                    # 2025+ files are in microseconds
        parts.append(df)
    df = (pd.concat(parts).drop_duplicates("t").sort_values("t").reset_index(drop=True)
          if parts else pd.DataFrame(columns=["t", "o", "h", "l", "c", "qv"]))
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(path, **{k: df[k].to_numpy() for k in df.columns})
    return df


# ---------------------------------------------------------------- signals and exits
def regular(df):
    """put candles on a regular hourly grid (missing hours = no trading: flat, zero volume)"""
    if len(df) == 0:
        return df
    t0, t1 = int(df.t.iloc[0]), int(df.t.iloc[-1])
    grid = pd.DataFrame({"t": np.arange(t0, t1 + 1, 3_600_000, dtype=np.int64)})
    df = grid.merge(df.assign(t=df.t.astype(np.int64)), on="t", how="left")
    df["c"] = df.c.ffill()
    for k in ("o", "h", "l"):
        df[k] = df[k].fillna(df.c)
    df["qv"] = df.qv.fillna(0.0)
    return df


def features(df):
    c, h, qv = df.c.to_numpy(), df.h.to_numpy(), df.qv.to_numpy()
    r1 = np.full(len(c), np.nan)
    r1[1:] = c[1:] / c[:-1] - 1
    base = pd.Series(qv).shift(1).rolling(BASE, min_periods=48).median().to_numpy()
    volx = np.where(base > 0, qv / np.where(base > 0, base, 1), np.nan)
    hi = pd.Series(h).shift(1).rolling(BREAK, min_periods=BREAK).max().to_numpy()
    brk = c > hi
    return r1, volx, brk


def fresh(sig):
    """keep only the first signal in FRESH hours (the next hours of the same pump are not new trades)"""
    prev = pd.Series(sig.astype(float)).shift(1).rolling(FRESH, min_periods=1).max().fillna(0).to_numpy() > 0
    return sig & ~prev


def outcomes(df, idx, slip=SLIP):
    """net return of a trade entered at the open after each signal index, for every (TP, SL, H)
    returns {(tp, sl, hold): (returns, exit_index)}"""
    o, h, l, c = (df[k].to_numpy() for k in ("o", "h", "l", "c"))
    n, H = len(c), max(HOLDS)
    idx = idx[idx + 1 + 1 <= n - 1]
    out = {}
    if len(idx) == 0:
        return {k: (np.zeros(0), np.zeros(0, int)) for k in
                [(tp, sl, hd) for tp in TPS for sl in SLS for hd in HOLDS]}, idx
    win = idx[:, None] + 1 + np.arange(H)[None, :]           # candles after the entry candle start
    valid = win < n
    win = np.minimum(win, n - 1)
    entry = o[idx + 1] * (1 + FEE + slip)
    O, Hh, L, C = o[win], h[win], l[win], c[win]
    for tp in TPS:
        for sl in SLS:
            tpp, slp = entry / (1 + FEE + slip) * (1 + tp), entry / (1 + FEE + slip) * (1 - sl)
            hit_sl = (L <= slp[:, None]) & valid
            hit_tp = (Hh >= tpp[:, None]) & valid
            for hd in HOLDS:
                cols = np.arange(H) < hd
                s_any = (hit_sl & cols).any(1)
                t_any = (hit_tp & cols).any(1)
                s_at = np.where(s_any, np.argmax(hit_sl & cols, 1), H)
                t_at = np.where(t_any, np.argmax(hit_tp & cols, 1), H)
                last = np.minimum(hd - 1, valid.sum(1) - 1)
                px = C[np.arange(len(idx)), last]                    # time exit at the close
                ex = last.copy()
                stop = s_at <= t_at                                   # stop first when both in one candle
                k = np.arange(len(idx))
                sp = np.where(O[k, np.minimum(s_at, H - 1)] < slp, O[k, np.minimum(s_at, H - 1)], slp)
                tpx = np.where(O[k, np.minimum(t_at, H - 1)] > tpp, O[k, np.minimum(t_at, H - 1)], tpp)
                px = np.where(s_any & stop, sp, np.where(t_any, tpx, px))
                ex = np.where(s_any & stop, s_at, np.where(t_any, t_at, ex))
                ret = px * (1 - FEE - slip) / entry - 1
                out[(tp, sl, hd)] = (ret, idx + 1 + ex)
    return out, idx


# ---------------------------------------------------------------- run
def signals(df, jx, vx):
    r1, volx, brk = features(df)
    liq = df.qv.to_numpy() >= LIQ
    sig = fresh(np.nan_to_num(r1) >= jx) & (np.nan_to_num(volx) >= vx) & brk & liq
    return np.flatnonzero(sig)


def scan(data, slip=SLIP, only=None):
    """trades of every setting (or only one: (jump, volx, tp, sl, hold)); data = {sym: regular df}"""
    cols = {k: [] for k in ("sym", "jump", "volx", "tp", "sl", "hold", "t", "ret", "exit_t")}
    for sym, df in data.items():
        if len(df) < BASE + BREAK + 100:
            continue
        t = df.t.to_numpy()
        for jx in ([only[0]] if only else JUMPS):
            for vx in ([only[1]] if only else VOLX):
                res, idx = outcomes(df, signals(df, jx, vx), slip)
                if len(idx) == 0:
                    continue
                for (tp, sl, hd), (ret, ex) in res.items():
                    if only and not np.allclose((tp, sl, hd), only[2:]):
                        continue
                    n = len(idx)
                    cols["sym"].append(np.full(n, sym, dtype=object)); cols["jump"].append(np.full(n, jx, np.float32))
                    cols["volx"].append(np.full(n, vx, np.float32)); cols["tp"].append(np.full(n, tp, np.float32))
                    cols["sl"].append(np.full(n, sl, np.float32)); cols["hold"].append(np.full(n, hd, np.int16))
                    cols["t"].append(t[idx + 1]); cols["ret"].append(ret.astype(np.float32))
                    cols["exit_t"].append(t[np.minimum(ex, len(t) - 1)])
    if not cols["t"]:
        return pd.DataFrame(columns=list(cols))
    out = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    out["sym"] = out.sym.astype("category")
    return out


def monkeys(data, trades, cfg, reps=20, seed=1):
    """random entries: in every coin and month, as many random liquid hours as the strategy traded, same exits"""
    rng = np.random.default_rng(seed)
    tp, sl, hd = cfg
    rets = []
    for sym, g in trades.groupby("sym"):
        df = data[sym]
        t = df.t.to_numpy()
        liq = np.flatnonzero(df.qv.to_numpy() >= LIQ)
        if len(liq) == 0:
            continue
        mon = pd.to_datetime(t, unit="ms").to_period("M")
        need = g.assign(m=pd.to_datetime(g.t, unit="ms").dt.to_period("M")).groupby("m").size()
        for m, k in need.items():
            pool = liq[mon[liq] == m]
            if len(pool) == 0:
                continue
            for _ in range(reps):
                idx = np.sort(rng.choice(pool, size=min(k, len(pool)), replace=False)) - 1
                idx = idx[idx >= 0]
                res, _ = outcomes(df, idx)
                rets.append(res[(tp, sl, hd)][0])
    return np.concatenate(rets) if rets else np.zeros(0)


def portfolio(tr, frac=0.1, slots=10, start=1000.0):
    """$1,000, each trade gets 10% of the cash value at entry, at most 10 at once; monthly results"""
    tr = tr.sort_values("t")
    eq, open_ = start, []
    taken, curve = 0, []
    for _, r in tr.iterrows():
        open_.sort(key=lambda x: x[0])
        while open_ and open_[0][0] <= r.t:
            et, stake, ret = open_.pop(0)
            eq += stake * (1 + ret)
            curve.append((et, eq + sum(s for _, s, _ in open_)))
        if len(open_) >= slots:
            continue
        stake = frac * (eq + sum(s for _, s, _ in open_))
        if stake > eq:
            continue
        eq -= stake
        open_.append((r.exit_t, stake, r.ret))
        taken += 1
    for et, stake, ret in sorted(open_):
        eq += stake * (1 + ret)
        curve.append((et, eq))
    cv = pd.DataFrame(curve, columns=["t", "eq"])
    cv["m"] = pd.to_datetime(cv.t, unit="ms").dt.to_period("M")
    month_end = cv.groupby("m").eq.last()
    prev = month_end.shift(1).fillna(start)
    return float(eq), taken, (month_end / prev - 1)


def daily_context(data):
    """how often does a coin rise 10%+ in a UTC day, and what happens the next day"""
    hi10 = close10 = days = 0
    nxt = []
    for df in data.values():
        d = df.assign(day=pd.to_datetime(df.t, unit="ms").dt.floor("D"))
        g = d[d.qv > 0].groupby("day").agg(o=("o", "first"), h=("h", "max"), c=("c", "last"), qv=("qv", "sum"))
        g = g[g.qv >= 24 * LIQ / 10]
        if len(g) < 3:
            continue
        up_h, up_c = g.h / g.o - 1 >= 0.10, g.c / g.o - 1 >= 0.10
        days += len(g); hi10 += up_h.sum(); close10 += up_c.sum()
        nd = (g.c.shift(-1) / g.c - 1)[up_c].dropna()
        nxt += list(nd)
    nxt = np.array(nxt)
    return dict(coin_days=int(days), share_high_10=float(hi10 / max(days, 1)),
                share_close_10=float(close10 / max(days, 1)),
                next_day_mean_after_close_10=float(nxt.mean()) if len(nxt) else 0.0,
                next_day_up_share=float((nxt > 0).mean()) if len(nxt) else 0.0, n_next=int(len(nxt)))


def main():
    os.makedirs(OUT, exist_ok=True)
    syms = symbols()
    print(f"{len(syms)} USDT coins (delisted included), months {months()[0]} -> {months()[-1]}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        raw = dict(zip(syms, ex.map(load, syms)))
    data = {s: regular(d) for s, d in raw.items() if len(d) > 0}
    print(f"data: {len(data)} coins with candles, {sum(len(d) for d in data.values()):,} hours, "
          f"{time.time() - t0:.0f}s", flush=True)

    ctx = daily_context(data)
    tr = scan(data)
    tr["part"] = np.where(tr.t < SPLIT, "design", "test")
    key = ["jump", "volx", "tp", "sl", "hold"]
    tab = (tr.groupby(key + ["part"]).ret.agg(n="size", mean="mean", median="median",
                                              win=lambda r: (r > 0).mean(), total="sum")
           .unstack("part"))
    tab.columns = [f"{a}_{b}" for a, b in tab.columns]
    tab = tab.reindex(columns=[f"{a}_{b}" for a in ("n", "mean", "median", "win", "total")
                               for b in ("design", "test")]).fillna({"n_design": 0, "n_test": 0}).reset_index() \
        if len(tab) else pd.DataFrame(columns=key + ["n_design", "n_test", "mean_design", "mean_test", "win_design"])
    tab.to_csv(f"{OUT}/all_settings.csv", index=False)

    ok = tab[tab.n_design >= MIN_N].sort_values("mean_design", ascending=False)
    top = ok.head(5)
    report = dict(context=ctx, coins=len(data), settings=len(tab), split=str(pd.Timestamp(SPLIT, unit="ms").date()),
                  costs=f"fee {FEE:.1%} + slippage {SLIP:.1%} per side", top=[])
    for _, r in top.iterrows():
        cfg = (min(TPS, key=lambda v: abs(v - r.tp)), min(SLS, key=lambda v: abs(v - r.sl)), int(r.hold))
        sel = tr[(tr.jump == r.jump) & (tr.volx == r.volx) & (tr.tp == r.tp) & (tr.sl == r.sl) & (tr.hold == r.hold)]
        sel = sel.assign(sym=sel.sym.astype(str))
        test = sel[sel.part == "test"]
        monk = monkeys(data, test, cfg)
        harsh = scan(data, slip=0.003, only=(min(JUMPS, key=lambda v: abs(v - r.jump)), int(r.volx)) + cfg)
        harsh = harsh[harsh.t >= SPLIT]
        end, taken, monthly = portfolio(test) if len(test) else (1000.0, 0, pd.Series(dtype=float))
        report["top"].append(dict(
            setting=dict(jump=r.jump, volx=r.volx, tp=r.tp, sl=r.sl, hold=int(r.hold)),
            design=dict(n=int(r.n_design), mean=float(r.mean_design), win=float(r.win_design)),
            test=dict(n=int(len(test)), mean=float(test.ret.mean()) if len(test) else 0.0,
                      median=float(test.ret.median()) if len(test) else 0.0,
                      win=float((test.ret > 0).mean()) if len(test) else 0.0,
                      best=float(test.ret.max()) if len(test) else 0.0,
                      worst=float(test.ret.min()) if len(test) else 0.0),
            monkeys=dict(n=int(len(monk)), mean=float(monk.mean()) if len(monk) else 0.0,
                         win=float((monk > 0).mean()) if len(monk) else 0.0),
            test_slippage_0_3=float(harsh.ret.mean()) if len(harsh) else None,
            portfolio=dict(end=end, trades=taken, months={str(k): round(float(v), 4) for k, v in monthly.items()},
                           months_up=int((monthly > 0).sum()), months_total=int(len(monthly)))))
    # how many design-best settings still win in the test months (all settings with enough trades)
    both = tab[(tab.n_design >= MIN_N) & (tab.n_test >= MIN_N // 3)]
    report["settings_positive_design"] = int((both.mean_design > 0).sum())
    report["settings_positive_test"] = int((both.mean_test > 0).sum())
    report["settings_compared"] = int(len(both))
    report["corr_design_test"] = float(both[["mean_design", "mean_test"]].corr().iloc[0, 1]) if len(both) > 2 else None
    json.dump(report, open(f"{OUT}/report.json", "w"), indent=1, default=float)
    print(json.dumps(report, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
