"""Listing event study: when Binance announces a listing, is there money left for someone who reacts in
minutes (not milliseconds)?

Events (Binance announcement feed, catalog 48 "New Cryptocurrency Listing"):
  spot   "Binance Will List X (X)" / "Binance Lists ..."  -> measured on the USDT-M perpetual X (or 1000X) that
         already traded BEFORE the announcement (so a reaction was tradable)
  perp   "Binance Futures Will Launch XUSDT Perpetual"    -> measured on the spot pair XUSDT that already traded
For every event: price at the announcement minute T, the run-up before it (T-60 min -> T) and the instant jump
(T -> T+1 min, mostly taken by bots), then a trade entered at the open of minute T+delay and closed after hold,
LONG (ride the news) and SHORT (sell the news; perpetual only, spot cannot be shorted).
Costs per side: perpetual 0.05% fee + 0.1% slippage, spot 0.1% + 0.1%.
Baseline (monkeys): the same symbol at random minutes 5-30 days BEFORE the event, same delay and hold.
Settings are chosen on events before SPLIT and judged on events after it. Paper research only.
"""
import io, os, re, json, time, zipfile, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

FEED = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId=48&pageNo={}&pageSize=50"
VISION = "https://data.binance.vision/data"
START = pd.Timestamp(os.environ.get("EV_START", "2022-01-01")).value // 10**6
SPLIT = pd.Timestamp(os.environ.get("EV_SPLIT", "2025-07-01")).value // 10**6
OUT, CACHE = os.environ.get("EV_OUT", "scan/results_listings"), os.environ.get("EV_CACHE", "scan/cache_1m")
COST = {"perp": 0.0005 + 0.001, "spot": 0.001 + 0.001}
DELAYS, HOLDS = [1, 2, 5, 15, 60], [15, 60, 240, 1440, 4320]          # minutes
STOPS = [0.15, 0.25, 0.40]                                                 # short stop-loss: price up this much
MONKEYS, MIN_N = 5, int(os.environ.get("EV_MIN_N", "30"))
H = {"User-Agent": "Mozilla/5.0 (darwin-brains research)", "Accept": "application/json"}


def _save(path, **arrays):
    """atomic write: threads may ask for the same file at once"""
    os.makedirs(CACHE, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _load(path):
    try:
        z = np.load(path)
        return {k: z[k] for k in z.files}
    except Exception:
        return None


def _get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    return None


def announcements():
    out, p = [], 1
    while True:
        raw = _get(FEED.format(p))
        arts = json.loads(raw)["data"]["catalogs"][0]["articles"] if raw else []
        if not arts:
            break
        out += [(a["title"], int(a["releaseDate"])) for a in arts]
        if min(a["releaseDate"] for a in arts) < START:
            break
        p += 1
    return [a for a in out if a[1] >= START]


SKIP = re.compile(r"delist|remov|postpone|resume|monitoring|pre-market|bstocks|tokenized|"
                  r"fiat|concluded|copy trading|options|deliver|quarterly|\bon earn\b|vip loan|\bconvert\b|margin\b", re.I)


def classify(title):
    """[(type, ticker)] for one announcement title; [] when it is not a plain new listing"""
    if SKIP.search(title):
        return []
    m = re.search(r"Futures Will Launch.*?Perpetual", title, re.I)
    if m:
        ts = re.findall(r"\b(?:1000000|1000)?([A-Z0-9]{2,15}?)USDT\b", title)
        return [("perp", t) for t in dict.fromkeys(ts)]
    if re.search(r"\bWill List\b|\bLists\b|\bWill Add\b.*\bSpot\b|HODLer Airdrops|Launchpool|Megadrop", title, re.I):
        ts = re.findall(r"\(([A-Z0-9]{2,15})\)", title)
        return [("spot", t) for t in dict.fromkeys(ts)]
    return []


def day_url(kind, sym, day):
    base = f"{VISION}/futures/um/daily/klines" if kind == "um" else f"{VISION}/spot/daily/klines"
    return f"{base}/{sym}/1m/{sym}-1m-{day}.zip"


def day_candles(kind, sym, day):
    """1m candles of one UTC day as arrays (t ms, o, c, h, l); empty when the pair did not trade"""
    path = f"{CACHE}/{kind}_{sym}_{day}.npz"
    if os.path.exists(path) and (z := _load(path)) is not None:
        return z
    raw = _get(day_url(kind, sym, day))
    d = {k: np.zeros(0) for k in ("t", "o", "h", "l", "c")}
    if raw:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            df = pd.read_csv(zf.open(zf.namelist()[0]), header=None, usecols=[0, 1, 2, 3, 4])
        df = df[pd.to_numeric(df[0], errors="coerce").notna()].astype(float)
        t = df[0].to_numpy()
        t = np.where(t > 1e14, t // 1000, t)
        d = dict(t=t, o=df[1].to_numpy(), h=df[2].to_numpy(), l=df[3].to_numpy(), c=df[4].to_numpy())
    _save(path, **d)
    return d


def window(kind, sym, t0, before_days=1, after_days=4):
    days = pd.date_range(pd.Timestamp(t0, unit="ms").normalize() - pd.Timedelta(days=before_days),
                         periods=before_days + after_days, freq="D")
    parts = [day_candles(kind, sym, str(d.date())) for d in days]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("t", "o", "h", "l", "c")}


def market_for(typ, tic, t0):
    """(kind, symbol) that already traded the day before the announcement, else None"""
    cands = ([("um", f"{tic}USDT"), ("um", f"1000{tic}USDT"), ("um", f"1000000{tic}USDT")] if typ == "spot"
             else [("spot", f"{tic}USDT")])
    prev = str((pd.Timestamp(t0, unit="ms").normalize() - pd.Timedelta(days=1)).date())
    for kind, sym in cands:
        if len(day_candles(kind, sym, prev)["t"]) > 100:
            return kind, sym
    return None


def funding(sym, t_from, t_to):
    """sum of funding rates paid at funding times in (t_from, t_to]; a short RECEIVES this (negative = pays)"""
    tot, seen = 0.0, False
    for m in pd.period_range(pd.Timestamp(t_from, unit="ms").to_period("M"),
                             pd.Timestamp(t_to, unit="ms").to_period("M"), freq="M"):
        path = f"{CACHE}/fund_{sym}_{m}.npz"
        z = _load(path) if os.path.exists(path) else None
        if z is not None:
            t, r = z["t"], z["r"]
        else:
            raw = _get(f"{VISION}/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip")
            t = r = np.zeros(0)
            if raw:
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    df = pd.read_csv(zf.open(zf.namelist()[0]))
                t, r = df.iloc[:, 0].to_numpy(float), df.iloc[:, -1].to_numpy(float)
            _save(path, t=t, r=r)
        if len(t):
            seen = True
            tot += float(r[(t > t_from) & (t <= t_to)].sum())
    return tot if seen else np.nan


def trade_returns(w, t0, cost):
    """{(side, delay, hold): net return} for a trade around minute t0 (ms), plus run-up / jump"""
    t, o, c, h = w["t"], w["o"], w["c"], w["h"]
    i0 = np.searchsorted(t, (t0 // 60000) * 60000)          # the minute the announcement fell in
    if i0 >= len(t) or i0 < 61:
        return None
    res = dict(runup=float(o[i0] / c[i0 - 60] - 1), jump=float(c[i0] / o[i0] - 1))
    for d in DELAYS:
        e = i0 + d
        if e >= len(t):
            continue
        for hd in HOLDS:
            x = e + hd - 1
            if x >= len(t):
                continue
            g = c[x] / o[e]
            res[("long", d, hd)] = float(g * (1 - cost) / (1 + cost) - 1)
            res[("short", d, hd)] = float((2 - g) * (1 - cost) / (1 + cost) - 1)   # 1x short, same costs
            hi = h[e:x + 1]
            for sl in STOPS:                                  # stop: buy back when the price rises sl above entry
                lvl = o[e] * (1 + sl)
                hit = np.flatnonzero(hi >= lvl)
                if len(hit):
                    j = e + hit[0]
                    px = max(o[j], lvl) if j > e else lvl        # a jump over the stop fills at the open
                    gs = px / o[e]
                else:
                    gs = g
                res[(f"short_sl{int(sl * 100)}", d, hd)] = float((2 - gs) * (1 - cost) / (1 + cost) - 1)
    return res


def study(events):
    """events: [(type, ticker, t0, title)] -> rows (one per event) and monkey rows"""
    rows, monk = [], []
    rng = np.random.default_rng(7)

    def one(ev):
        typ, tic, t0, title = ev
        mk = market_for(typ, tic, t0)
        if not mk:
            return None, []
        kind, sym = mk
        cost = COST["perp" if kind == "um" else "spot"]
        r = trade_returns(window(kind, sym, t0), t0, cost)
        if r is None:
            return None, []
        if kind == "um":
            for d in (1, 60):
                for hd in (1440, 4320):
                    a = (t0 // 60000 + d) * 60000
                    r[f"fund_{d}_{hd}"] = funding(sym, a, a + hd * 60000)
        base = []
        for _ in range(MONKEYS):
            tm = t0 - int(rng.integers(5 * 86400_000, 30 * 86400_000))
            tm = (tm // 60000) * 60000
            rm = trade_returns(window(kind, sym, tm, 1, 4), tm, cost)
            if rm:
                base.append(dict(rm, typ=typ, sym=sym, t=t0))
        return dict(r, typ=typ, tic=tic, sym=sym, kind=kind, t=t0, title=title), base

    with ThreadPoolExecutor(12) as ex:
        for r, b in ex.map(one, events):
            if r:
                rows.append(r)
                monk += b
    return rows, monk


def table(rows, monk):
    """one line per (event type, side, delay, hold): design/test means, win share, monkey mean"""
    out = []
    for typ in ("spot", "perp"):
        ev = [r for r in rows if r["typ"] == typ]
        mk = [m for m in monk if m["typ"] == typ]
        for side in ["long", "short"] + [f"short_sl{int(s * 100)}" for s in STOPS]:
            if side.startswith("short") and typ == "perp":          # the measured market is spot: no shorting
                continue
            for d in DELAYS:
                for hd in HOLDS:
                    k = (side, d, hd)
                    des = np.array([r[k] for r in ev if k in r and r["t"] < SPLIT])
                    tes = np.array([r[k] for r in ev if k in r and r["t"] >= SPLIT])
                    mon = np.array([m[k] for m in mk if k in m])
                    out.append(dict(typ=typ, side=side, delay=d, hold=hd,
                                    n_design=len(des), mean_design=float(des.mean()) if len(des) else np.nan,
                                    median_design=float(np.median(des)) if len(des) else np.nan,
                                    win_design=float((des > 0).mean()) if len(des) else np.nan,
                                    n_test=len(tes), mean_test=float(tes.mean()) if len(tes) else np.nan,
                                    median_test=float(np.median(tes)) if len(tes) else np.nan,
                                    win_test=float((tes > 0).mean()) if len(tes) else np.nan,
                                    n_monkey=len(mon), mean_monkey=float(mon.mean()) if len(mon) else np.nan))
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    ann = announcements()
    events = [(typ, tic, t0, title) for title, t0 in ann for typ, tic in classify(title)]
    print(f"{len(ann)} announcements since {pd.Timestamp(START, unit='ms').date()}, {len(events)} listing events",
          flush=True)
    pd.DataFrame([(title, t0, ";".join(f"{a}:{b}" for a, b in classify(title))) for title, t0 in ann],
                 columns=["title", "t", "events"]).to_csv(f"{OUT}/titles.csv", index=False)
    rows, monk = study(events)
    print(f"{len(rows)} events had a market that traded before the announcement", flush=True)
    tab = table(rows, monk)
    tab.to_csv(f"{OUT}/settings.csv", index=False)
    pd.DataFrame([{(f"{k[0]}_{k[1]}_{k[2]}" if isinstance(k, tuple) else k): v for k, v in r.items()}
                  for r in rows]).to_csv(f"{OUT}/events.csv", index=False)
    rep = dict(events=len(events), measured=len(rows), split=str(pd.Timestamp(SPLIT, unit="ms").date()),
               costs={k: f"{v:.2%} per side" for k, v in COST.items()}, by_type={}, best=[])
    for typ in ("spot", "perp"):
        ev = [r for r in rows if r["typ"] == typ]
        if not ev:
            continue
        ru, ju = np.array([r["runup"] for r in ev]), np.array([r["jump"] for r in ev])
        rep["by_type"][typ] = dict(n=len(ev), n_design=sum(r["t"] < SPLIT for r in ev),
                                   n_test=sum(r["t"] >= SPLIT for r in ev),
                                   runup_mean=float(ru.mean()), jump_mean=float(ju.mean()),
                                   jump_median=float(np.median(ju)))
    ok = tab[(tab.n_design >= MIN_N) & (tab.n_test >= MIN_N // 3)].copy()
    ok["edge_design"] = ok.mean_design - ok.mean_monkey
    for _, r in ok.sort_values("mean_design", ascending=False).head(8).iterrows():
        rep["best"].append({k: (float(v) if isinstance(v, (float, np.floating)) else
                                int(v) if isinstance(v, (int, np.integer)) else v) for k, v in r.items()})
    rep["settings_compared"] = int(len(ok))
    rep["positive_design"] = int((ok.mean_design > 0).sum())
    rep["positive_test"] = int((ok.mean_test > 0).sum())
    rep["positive_both"] = int(((ok.mean_design > 0) & (ok.mean_test > 0)).sum())
    json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float)[:8000])


if __name__ == "__main__":
    main()
