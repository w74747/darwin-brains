"""Features + targets from the market memory, one row per coin per hour (only the past is used).

For every coin and every full hour t (decision at the close of the minute before the hour):
  price:      log returns over 1m, 5m, 15m, 1h, 4h, 1d, 1w, 1M; volatility 1h/1d/1w; distance to the
              1d/1w/1M high and low; coin age
  liquidity:  $ traded 1h and 1d (log), volume now vs usual (5m vs 1d, 1h vs 1w, 1d vs 1M),
              trades 1h vs 1w, average trade size 1h vs 1w (big players)
  pressure:   share of $ bought by takers over 5m, 1h, 1d and its change
  futures:    open interest ($, change 1h/4h/1d), OI vs spot liquidity, top-trader long/short (accounts,
              positions), all-account long/short, taker long/short volume ratio, funding (last, 3-day mean)
  events:     hours since the last new-listing / delisting / news / activity / airdrop announcement that
              names the coin, and how many in the last 7 days
Targets: log return from t to t + 1m, 15m, 30m, 1h, 4h, 1d, 1w, 1M, 3M (NaN when the future is unknown).
Market-wide features (BTC trend, breadth) are added when all coins are joined (scan/brain.py).
Command: python scan/features.py --shard I --of N  (reads release assets, uploads memory-features/feat_I.parquet)
"""
import argparse, os, subprocess, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM
import update as UP

MIN = 60_000
TGT = {"1m": 1, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440, "1w": 10080, "1M": 43200, "3M": 129600}
RET = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440, "1w": 10080, "1M": 43200}
EV_KINDS = ["new_listing", "delisting", "news", "activities", "airdrop"]
WORK = os.environ.get("FEAT_WORK", "scan/feat_work")


def grid(df):
    """regular 1-minute grid: missing minutes = no trading (flat price, zero volume)"""
    t0, t1 = int(df.t.iloc[0]), int(df.t.iloc[-1])
    t = np.arange(t0, t1 + MIN, MIN, dtype=np.int64)
    idx = ((df.t.to_numpy() - t0) // MIN).astype(np.int64)
    c = np.full(len(t), np.nan); c[idx] = df.c.to_numpy()
    c = pd.Series(c).ffill().to_numpy()
    h = c.copy(); h[idx] = df.h.to_numpy()
    l = c.copy(); l[idx] = df.l.to_numpy()
    out = {"t": t, "c": c, "h": h, "l": l}
    for k in ("qv", "tbq", "n"):
        a = np.zeros(len(t)); a[idx] = df[k].to_numpy(); out[k] = a
    return out


def coin_rows(sym, spot, met, fund, ev, micro=None):
    g = grid(spot)
    t, c, h, l = g["t"], g["c"], g["h"], g["l"]
    n = len(t)
    lc = np.log(np.maximum(c, 1e-12))
    # decision points: the minute whose close ends a full hour
    dec = np.flatnonzero(((t + MIN) % 3_600_000) == 0)
    dec = dec[dec >= 60]
    if len(dec) == 0:
        return None
    f = {"t": t[dec] + MIN, "sym": np.full(len(dec), sym)}
    for k, w in RET.items():
        j = dec - w
        f[f"r_{k}"] = np.where(j >= 0, lc[dec] - lc[np.maximum(j, 0)], np.nan)
    r1 = np.diff(lc, prepend=lc[0]); R2 = np.cumsum(r1 * r1)
    for k, w in (("1h", 60), ("1d", 1440), ("1w", 10080)):
        j = dec - w
        f[f"vol_{k}"] = np.where(j >= 0, np.sqrt((R2[dec] - R2[np.maximum(j, 0)]) / w), np.nan)
    Q, B, N = (np.cumsum(g[k]) for k in ("qv", "tbq", "n"))

    def wsum(A, w):
        j = dec - w
        return np.where(j >= 0, A[dec] - A[np.maximum(j, 0)], np.nan)
    q = {w: wsum(Q, w) for w in (5, 60, 1440, 10080, 43200)}
    b = {w: wsum(B, w) for w in (5, 60, 1440)}
    nn = {w: wsum(N, w) for w in (60, 10080)}
    with np.errstate(divide="ignore", invalid="ignore"):
        f["liq_1h"], f["liq_1d"] = np.log1p(q[60]), np.log1p(q[1440])
        f["vx_5m_1d"] = (q[5] / 5) / (q[1440] / 1440)
        f["vx_1h_1w"] = (q[60] / 60) / (q[10080] / 10080)
        f["vx_1d_1M"] = (q[1440] / 1440) / (q[43200] / 43200)
        f["nx_1h_1w"] = (nn[60] / 60) / (nn[10080] / 10080)
        f["size_1h_1w"] = (q[60] / nn[60]) / (q[10080] / nn[10080])
        for w, k in ((5, "5m"), (60, "1h"), (1440, "1d")):
            f[f"buy_{k}"] = b[w] / q[w]
    f["buy_chg"] = f["buy_1h"] - f["buy_1d"]
    hh = pd.Series(h).rolling(60, min_periods=1).max().to_numpy()      # hourly highs/lows, then windows
    ll = pd.Series(l).rolling(60, min_periods=1).min().to_numpy()
    H, L = hh[dec], ll[dec]
    for k, w in (("1d", 24), ("1w", 168), ("1M", 720)):
        f[f"hi_{k}"] = lc[dec] - np.log(pd.Series(H).rolling(w, min_periods=1).max().to_numpy())
        f[f"lo_{k}"] = lc[dec] - np.log(pd.Series(L).rolling(w, min_periods=1).min().to_numpy())
    f["age_d"] = (t[dec] - t[0]) / 86_400_000
    for k, w in TGT.items():                                           # targets (the future)
        j = dec + w
        f[f"y_{k}"] = np.where(j < n, lc[np.minimum(j, n - 1)] - lc[dec], np.nan)
    out = pd.DataFrame(f)
    if met is not None and len(met):                                   # futures metrics (5 min)
        m = met.sort_values("t").copy()
        m["t"] = m.t.astype(np.int64)
        lo = np.log(m.oi_usd.clip(lower=1).astype(float))
        mi = pd.Series(lo.values, index=pd.to_datetime(m.t, unit="ms"))
        for k, w in (("1h", "1h"), ("4h", "4h"), ("1d", "1D")):
            prev = mi.reindex(mi.index - pd.Timedelta(w), method="ffill").values
            m[f"oi_chg_{k}"] = lo.values - prev
        m["oi_log"] = lo
        keep = ["t", "oi_log", "oi_chg_1h", "oi_chg_4h", "oi_chg_1d", "top_ls_acc", "top_ls_pos", "ls_acc", "taker_ls"]
        out = pd.merge_asof(out.sort_values("t"), m[keep], on="t", direction="backward",
                            tolerance=3 * 3_600_000)
        out["oi_vs_liq"] = out.oi_log - out.liq_1d
    if fund is not None and len(fund):
        fd = fund.sort_values("t").copy()
        fd["t"] = fd.t.astype(np.int64)
        fd["fund_3d"] = fd.rate.rolling(9, min_periods=1).mean()
        out = pd.merge_asof(out.sort_values("t"), fd.rename(columns={"rate": "fund"})[["t", "fund", "fund_3d"]],
                            on="t", direction="backward", tolerance=10 * 3_600_000)
    if micro is not None and len(micro):
        out = add_micro(out, micro)
    base = sym[:-4]
    names = {base, base.removeprefix("1000"), base.removeprefix("1000000")}
    for kind in EV_KINDS:                                              # announcements naming the coin
        te = np.sort(ev[(ev.kind == kind) & ev.tickers.fillna("").map(
            lambda s: bool(names & set(s.split(","))))].t.to_numpy(np.int64))
        tt = out.t.to_numpy()
        k = np.searchsorted(te, tt, side="right")
        last = np.where(k > 0, te[np.maximum(k - 1, 0)], -10**15) if len(te) else np.full(len(tt), -10**15)
        out[f"ev_{kind}_h"] = np.minimum((tt - last) / 3_600_000, 24 * 365).astype(np.float32)
        out[f"ev_{kind}_7d"] = (k - np.searchsorted(te, tt - 7 * 86_400_000, side="right")).astype(np.float32)
    for col in out.columns:
        if out[col].dtype == np.float64:
            out[col] = out[col].astype(np.float32)
    return out


def micro_features(mi):
    """hourly micro memory (scan/micro.py, t = end of hour) -> factors over 1h / 4h / 1d"""
    m = mi.sort_values("t").reset_index(drop=True)
    eps = 1.0
    full = pd.DataFrame({"t": np.arange(int(m.t.iloc[0]), int(m.t.iloc[-1]) + 3_600_000, 3_600_000, dtype=np.int64)})
    m = full.merge(m, on="t", how="left")                       # missing hours = no data (not zero trading)
    for c in ("tot", "buy", "big_buy", "big_sell", "max1s", "maxtrade", "nsec", "b02", "a02", "b1", "a1", "b2", "a2",
              "b5", "a5", "d1_mean", "d1_min"):
        if c not in m:                                          # older book files lack some levels
            m[c] = np.nan
    out = pd.DataFrame({"t": m.t})
    for k, w in (("1h", 1), ("4h", 4), ("1d", 24)):
        S = lambda c: m[c].rolling(w, min_periods=max(1, w // 2)).sum()
        tot = S("tot")
        out[f"fbuy_{k}"] = S("buy") / (tot + eps)                      # futures takers buying
        out[f"whale_net_{k}"] = (S("big_buy") - S("big_sell")) / (tot + eps)
        out[f"whale_share_{k}"] = (S("big_buy") + S("big_sell")) / (tot + eps)
    tot1d = m.tot.rolling(24, min_periods=12).sum()
    out["burst_1h"] = m.max1s / (m.tot / 3600 + eps)                     # biggest second vs an average second
    out["burst_1d"] = m.max1s.rolling(24, min_periods=12).max() / (tot1d / 86400 + eps)
    out["maxtrade_1d"] = m.maxtrade.rolling(24, min_periods=12).max() / (tot1d + eps)
    out["active_1h"] = m.nsec / 3600
    out["fut_liq_1d"] = np.log1p(tot1d)
    d1 = m.b1 + m.a1
    out["book_imb_02"] = (m.b02 - m.a02) / (m.b02 + m.a02 + eps)       # more waiting buyers (+) or sellers (-)
    out["book_imb_1"] = (m.b1 - m.a1) / (d1 + eps)
    out["book_imb_5"] = (m.b5 - m.a5) / (m.b5 + m.a5 + eps)
    out["book_d1_log"] = np.log1p(d1)
    out["book_pull_1h"] = m.d1_min / (m.d1_mean + eps)                 # liquidity pulled during the hour
    out["book_chg_1d"] = np.log1p(d1) - np.log1p(d1.shift(24))
    out["book_ask_thin"] = np.log1p(m.a1) - np.log1p(m.a5)            # few sellers near the price
    out["book_vs_flow_1d"] = np.log1p(d1) - np.log1p(tot1d)           # thin book vs what trades
    out = out.replace([np.inf, -np.inf], np.nan)
    return out[out.t.isin(mi.t.astype(np.int64))].reset_index(drop=True)


def add_micro(out, micro):
    mf = micro_features(micro)
    out = pd.merge_asof(out.sort_values("t"), mf, on="t", direction="backward", tolerance=2 * 3_600_000)
    if "fut_liq_1d" in out:
        out["fut_vs_spot_1d"] = out.fut_liq_1d - out.liq_1d
    return out


def fetch(tag, name, dest):
    """direct download (public repo: no API calls, so no hourly API limit)"""
    p = os.path.join(dest, tag, name)
    if os.path.exists(p):
        return p
    os.makedirs(os.path.dirname(p), exist_ok=True)
    raw = MEM.get(f"https://github.com/{MEM.REPO}/releases/download/{tag}/{name}")
    if not raw:
        return None
    with open(p, "wb") as fh:
        fh.write(raw)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    names = sorted(MEM.existing(MEM.REL["spot1m"]))
    mine = names[a.shard::a.of]
    have_m, have_f = MEM.existing(MEM.REL["metrics"]), MEM.existing(MEM.REL["funding"])
    have_x = {n[:-8] for n in MEM.existing("memory-micro")}                 # perpetuals with micro memory
    ev = pd.read_parquet(fetch(MEM.REL["events"], "events.parquet", WORK))
    parts = []
    for k, name in enumerate(mine):
        t0 = time.time()
        sp = fetch(MEM.REL["spot1m"], name, WORK)
        if not sp:
            continue
        sym = name[:-8]
        spot = UP.joined(pd.read_parquet(sp), "spot1m", sym, WORK)          # + the newer weekly deltas
        met = UP.joined(pd.read_parquet(fetch(MEM.REL["metrics"], name, WORK)) if name in have_m else None,
                        "metrics", sym, WORK)
        fund = UP.joined(pd.read_parquet(fetch(MEM.REL["funding"], name, WORK)) if name in have_f else None,
                         "funding", sym, WORK)
        micro = None
        perp = MEM.perp_of(name[:-8], have_x)
        if perp:
            pth = fetch("memory-micro", f"{perp}.parquet", WORK)
            micro = pd.read_parquet(pth) if pth else None
        micro = UP.joined(micro, "micro", sym, WORK)
        rows = coin_rows(name[:-8], spot, met, fund, ev, micro) if len(spot) > 2000 else None
        for tag in ("spot1m", "metrics", "funding"):
            p = os.path.join(WORK, MEM.REL[tag], name)
            if os.path.exists(p):
                os.remove(p)
        if perp and os.path.exists(os.path.join(WORK, "memory-micro", f"{perp}.parquet")):
            os.remove(os.path.join(WORK, "memory-micro", f"{perp}.parquet"))
        if rows is not None:
            parts.append(rows)
        print(f"[{k + 1}/{len(mine)}] {name}: {0 if rows is None else len(rows):,} hours ({time.time() - t0:.0f}s)",
              flush=True)
    df = pd.concat(parts, ignore_index=True)
    df["sym"] = df.sym.astype("category")
    MEM.ensure_tag("memory-features")
    MEM.WORK = WORK
    MEM.upload("memory-features", df, f"feat_{a.shard:02d}.parquet")
    print(f"shard {a.shard}: {len(df):,} rows, {df.shape[1]} columns", flush=True)


if __name__ == "__main__":
    main()
