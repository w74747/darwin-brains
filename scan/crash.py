"""Buying the rebound after a market-wide crash (spot only, no leverage).

events : from 1-minute prices of ~40 liquid coins, the market index = their median move. A crash = the
         median coin down >= 6% in 60 minutes (first minute; one crash per 24 h). For each crash: depth,
         the market's bottom in the next 3 h, and the first "rebound" minute after the trigger (median coin
         up >= 1% in 5 minutes). -> release scan-crash, events.parquet
coins  : (sharded, every coin) for each crash and each entry rule (trigger+1, rebound+1, trigger+5/15/30/60
         minutes) the coin's state at entry (drop from its 2 h high, day liquidity, its own last 5 minutes)
         and a spot BUY's outcome at the next minute's open: returns after 5m/15m/1h/4h/24h, best / worst
         price in 4 h / 24 h, take-profit / stop-loss exits. -> scan-crash, coins_sXX.parquet
Commands: python scan/crash.py events | python scan/crash.py coins --shard I --of N
"""
import argparse, io, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM
from features import fetch

TAG = "scan-crash"
MIN, DAY = 60_000, 1440
INDEX = ["ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT", "LTC", "TRX", "ATOM", "NEAR", "FIL",
         "ETC", "UNI", "AAVE", "XLM", "ALGO", "SAND", "MANA", "AXS", "GALA", "CRV", "CHZ", "EGLD", "THETA", "VET",
         "ICP", "HBAR", "EOS", "SHIB", "1INCH", "COMP", "SNX", "RUNE", "KAVA", "BCH", "APT", "OP", "ARB", "INJ"]
TPSL = [(0.05, 0.03), (0.10, 0.05), (0.20, 0.10), (0.30, 0.15)]


def load(sym, cols=("t", "o", "h", "l", "c", "qv")):
    p = fetch(MEM.REL["spot1m"], f"{sym}.parquet", MEM.WORK)
    if not p:
        return None
    df = pd.read_parquet(p, columns=list(cols)).drop_duplicates("t").sort_values("t")
    os.remove(p)
    return df


def events():
    grid = None
    for b in INDEX:
        df = load(f"{b}USDT", ("t", "c"))
        if df is None:
            continue
        s = df.set_index("t").c.rename(b)
        grid = s.to_frame() if grid is None else grid.join(s, how="outer")
        print("index coin", b, len(s), flush=True)
    grid = grid.sort_index()
    full = np.arange(grid.index[0], grid.index[-1] + MIN, MIN)
    grid = grid.reindex(full).ffill(limit=5)
    lr = np.log(grid)
    r60 = (lr - lr.shift(60)).median(axis=1, skipna=True)
    r5 = (lr - lr.shift(5)).median(axis=1, skipna=True)
    idx = (lr - lr.iloc[0]).median(axis=1, skipna=True)            # cumulative market index (log)
    n = grid.notna().sum(axis=1)
    ev, last = [], -10**15
    t = grid.index.to_numpy()
    trig = np.flatnonzero((r60.to_numpy() <= np.log(0.94)) & (n.to_numpy() >= 15))
    for i in trig:
        if t[i] - last < DAY * MIN:
            continue
        last = t[i]
        w = slice(i, min(i + 180, len(t)))
        b = i + int(np.argmin(idx.to_numpy()[w]))
        reb = np.flatnonzero(r5.to_numpy()[i:i + 360] >= np.log(1.01))
        ev.append(dict(t_trigger=int(t[i]), drop_60m=float(np.expm1(r60.iloc[i])),
                       t_bottom=int(t[b]), depth_to_bottom=float(np.expm1(idx.iloc[b] - idx.iloc[i - 60])),
                       t_rebound=int(t[i + reb[0]]) if len(reb) else None,
                       min_after_trigger_to_rebound=int(reb[0]) if len(reb) else None, coins=int(n.iloc[i])))
    out = pd.DataFrame(ev)
    print(out.assign(day=pd.to_datetime(out.t_trigger, unit="ms")).to_string(), flush=True)
    MEM.ensure_tag(TAG)
    MEM.upload(TAG, out, "events.parquet")


def outcome(o, h, l, c, i):
    e = o[i]
    out = {}
    for k, m in (("5m", 5), ("15m", 15), ("1h", 60), ("4h", 240), ("24h", DAY)):
        out[f"ret_{k}"] = c[min(i + m, len(c)) - 1] / e - 1
    for k, m in (("4h", 240), ("24h", DAY)):
        out[f"hi_{k}"] = h[i:i + m].max() / e - 1
        out[f"lo_{k}"] = l[i:i + m].min() / e - 1
    hh, ll, cc = h[i:i + DAY] / e - 1, l[i:i + DAY] / e - 1, c[i:i + DAY] / e - 1
    for tp, sl in TPSL:
        a = np.flatnonzero(ll <= -sl)
        b = np.flatnonzero(hh >= tp)
        a0 = a[0] if len(a) else 10**9
        b0 = b[0] if len(b) else 10**9
        out[f"tp{int(tp * 100)}_sl{int(sl * 100)}"] = -sl if a0 <= b0 and a0 < 10**9 else tp if b0 < 10**9 else cc[-1]
    return out


def coins(shard, of):
    raw = MEM.get(f"https://github.com/{MEM.REPO}/releases/download/{TAG}/events.parquet")
    ev = pd.read_parquet(io.BytesIO(raw))
    names = sorted(MEM.existing(MEM.REL["spot1m"]))[shard::of]
    rows = []
    for k, name in enumerate(names):
        df = load(name[:-8])
        if df is None or len(df) < 3 * DAY:
            continue
        t = df.t.to_numpy(np.int64)
        o, h, l, c, qv = (df[x].to_numpy(float) for x in ("o", "h", "l", "c", "qv"))
        cq = np.concatenate([[0.0], np.cumsum(qv)])
        for e in ev.itertuples():
            entries = {"trigger": e.t_trigger, "t+5m": e.t_trigger + 5 * MIN, "t+15m": e.t_trigger + 15 * MIN,
                       "t+30m": e.t_trigger + 30 * MIN, "t+60m": e.t_trigger + 60 * MIN}
            if e.t_rebound == e.t_rebound and e.t_rebound is not None:
                entries["rebound"] = int(e.t_rebound)
            # bottom confirmation per coin: down >= 25% from its 2 h high and already 5% / 10% off its low
            i0, i1 = np.searchsorted(t, e.t_trigger - 30 * MIN), np.searchsorted(t, e.t_trigger + 6 * 60 * MIN)
            for bounce in (0.05, 0.10):
                for j in range(max(i0, 240), min(i1, len(t) - 2)):
                    hi2 = h[j - 120:j + 1].max()
                    lo = l[i0:j + 1].min()
                    if l[j - 120:j + 1].min() <= hi2 * 0.75 and c[j] >= lo * (1 + bounce) and c[j] <= hi2 * 0.85:
                        entries[f"bounce{int(bounce * 100)}"] = int(t[j])
                        break
            for rule, te in entries.items():
                i = np.searchsorted(t, te)                         # the minute we decide on
                if i < 240 or i + 2 >= len(t) or t[i] - te > 5 * MIN:
                    continue
                liq = cq[i + 1] - cq[max(i + 1 - DAY, 0)]
                if liq < 300_000:
                    continue
                row = dict(sym=name[:-8], t_trigger=e.t_trigger, rule=rule, t=int(t[i]),
                           drop_2h=c[i] / h[i - 120:i + 1].max() - 1, low_2h=l[i - 120:i + 1].min() / h[i - 120:i + 1].max() - 1, drop_15m=c[i] / c[i - 15] - 1,
                           move_5m=c[i] / c[i - 5] - 1, liq_1d=float(np.log1p(liq)),
                           pre_24h=c[i - 60] / c[max(i - 60 - DAY, 0)] - 1)
                row.update(outcome(o, h, l, c, i + 1))
                rows.append(row)
        print(f"[{k + 1}/{len(names)}] {name} rows {len(rows)}", flush=True)
    out = pd.DataFrame(rows)
    if len(out):
        MEM.upload(TAG, out, f"coins_s{shard:02d}.parquet")
    print("done", len(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["events", "coins"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(MEM.WORK, exist_ok=True)
    events() if a.cmd == "events" else coins(a.shard, a.of)


if __name__ == "__main__":
    main()
