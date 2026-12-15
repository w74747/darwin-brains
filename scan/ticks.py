"""Speed study: how much of the jump after a Binance listing announcement is left for a bot that reacts
in 1, 2, 5, 10 or 30 seconds?  Uses every trade (aggTrades, ms timestamps) from data.binance.vision.

Events: the same as scan/listings.py (spot listing -> the perpetual that already traded; futures launch -> the
spot pair that already traded). For each event and reaction time L: BUY at the first trade after T+L
(+ slippage), SELL at the last trade before T+L+hold. Costs per side: perpetual 0.05% fee + 0.1% slippage,
spot 0.1% + 0.1% (and a harsher 0.3% slippage check, because fast markets move between order and fill).
Also: where the price peaks in the first 10 minutes, and the jump a millisecond-fast bot sees.
Events before SPLIT are the design set, after it the test set. Paper research only.
"""
import io, os, sys, json, time, zipfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import listings as L

LATS = [1, 2, 5, 10, 30, 60]                 # seconds after the announcement
HOLDS = [60, 300, 900, 3600]                 # seconds held
OUT = os.environ.get("TK_OUT", "scan/results_ticks")


def trades(kind, sym, day):
    """aggTrades of one UTC day: (t ms, price) sorted; downloaded and dropped (files can be large)"""
    base = f"{L.VISION}/futures/um/daily/aggTrades" if kind == "um" else f"{L.VISION}/spot/daily/aggTrades"
    raw = L._get(f"{base}/{sym}/{sym}-aggTrades-{day}.zip")
    if not raw:
        return np.zeros(0), np.zeros(0)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        f = zf.open(zf.namelist()[0])
        head = f.read(64); f.close()
        has_header = not head[:1].isdigit()
        df = pd.read_csv(zf.open(zf.namelist()[0]), header=0 if has_header else None, usecols=[1, 5])
    df.columns = ["p", "t"]
    t = df.t.to_numpy(np.float64)
    t = np.where(t > 1e14, t // 1000, t)                     # microseconds in newer files
    o = np.argsort(t, kind="stable")
    return t[o], df.p.to_numpy(np.float64)[o]


def measure(t, p, t0, cost):
    """returns per (lat, hold) for a long entered L s after t0, plus the reference numbers"""
    i_ref = np.searchsorted(t, t0) - 1
    if i_ref < 0 or i_ref >= len(t) - 1 or t0 - t[i_ref] > 600_000:
        return None
    ref = p[i_ref]
    r = dict(ref=float(ref), first_trade_s=float((t[i_ref + 1] - t0) / 1000))
    w = (t >= t0) & (t <= t0 + 600_000)
    if w.any():
        k = np.argmax(p[w]); r["peak"] = float(p[w][k] / ref - 1); r["peak_s"] = float((t[w][k] - t0) / 1000)
    for lat in LATS:
        j = np.searchsorted(t, t0 + lat * 1000)
        if j >= len(t):
            continue
        entry = p[j]
        r[f"move_{lat}"] = float(entry / ref - 1)            # how much was already gone when we arrived
        for hd in HOLDS:
            x = np.searchsorted(t, t0 + (lat + hd) * 1000) - 1
            if x <= j:
                continue
            for tag, slip in (("", 0.001), ("_harsh", 0.003)):
                c = cost - 0.001 + slip
                r[f"long_{lat}_{hd}{tag}"] = float(p[x] / entry * (1 - c) / (1 + c) - 1)
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    ann = L.announcements()
    events = [(typ, tic, t0, title) for title, t0 in ann for typ, tic in L.classify(title)]
    rows = []
    for k, (typ, tic, t0, title) in enumerate(events):
        mk = L.market_for(typ, tic, t0)
        if not mk:
            continue
        kind, sym = mk
        day = str(pd.Timestamp(t0, unit="ms").date())
        t, p = trades(kind, sym, day)
        if len(t) == 0:
            continue
        if (t0 % 86_400_000) > 86_400_000 - 4_000_000:          # near midnight: the hour after is tomorrow
            t2, p2 = trades(kind, sym, str((pd.Timestamp(t0, unit="ms") + pd.Timedelta(days=1)).date()))
            t, p = np.concatenate([t, t2]), np.concatenate([p, p2])
        r = measure(t, p, t0, L.COST["perp" if kind == "um" else "spot"])
        if r:
            rows.append(dict(r, typ=typ, sym=sym, t=t0, title=title))
            print(f"{k}/{len(events)} {sym} first trade +{r['first_trade_s']:.1f}s, peak {r.get('peak', 0):+.1%} "
                  f"at {r.get('peak_s', 0):.0f}s, gone after 2s {r.get('move_2', 0):+.1%}", flush=True)
        del t, p
    ev = pd.DataFrame(rows)
    ev.to_csv(f"{OUT}/events.csv", index=False)
    ev["part"] = np.where(ev.t < L.SPLIT, "design", "test")
    rep = dict(events=len(ev), split=str(pd.Timestamp(L.SPLIT, unit="ms").date()), by=[])
    for typ in ("spot", "perp"):
        e = ev[ev.typ == typ]
        if not len(e):
            continue
        rep[f"{typ}_peak_mean"] = float(e.peak.mean()); rep[f"{typ}_peak_s_median"] = float(e.peak_s.median())
        for lat in LATS:
            rep[f"{typ}_gone_after_{lat}s"] = float(e[f"move_{lat}"].mean())
        for lat in LATS:
            for hd in HOLDS:
                for tag in ("", "_harsh"):
                    c = f"long_{lat}_{hd}{tag}"
                    if c not in e:
                        continue
                    g = e.groupby("part")[c]
                    rep["by"].append(dict(typ=typ, lat=lat, hold=hd, slip="0.3%" if tag else "0.1%",
                                          **{f"{k}_{p_}": float(v) for k, s in
                                             (("n", g.size()), ("mean", g.mean()), ("median", g.median()),
                                              ("win", g.apply(lambda r: (r > 0).mean())))
                                             for p_, v in s.items()}))
    json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "by"}, indent=1))


if __name__ == "__main__":
    main()
