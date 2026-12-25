"""Sniping brain, step 1: every START of a rise, minute by minute, with what was known at that minute.

A start = the first minute (no other start of the coin in the 4 h before) where the price is up >= 3% in
5 minutes or >= 5% in 15 minutes, on a volume burst (last 5 minutes >= 3x the day's average minute), with
>= $300k traded that day. For each start we keep:
  * minute factors: moves over 1/5/15/60/240/1440 minutes, volume and trade-count bursts, taker-buy share,
    the day's range, distance from the 1d/7d/30d high, how calm the day was, liquidity, the hour of day;
  * outcomes for a spot BUY at the open of the next minute (before costs): returns after 15m/1h/4h/24h,
    the highest / lowest price in 4 h and 24 h, and take-profit / stop-loss exits.
The hourly memory (open interest, funding, long/short ratios, whales, order book, announcements) is joined
later (scan/snipe_train.py) from the last full hour before the start.
Output: release "scan-snipe", starts_sXX.parquet. Command: python scan/snipe.py --shard I --of N
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM
from features import fetch

TAG = "scan-snipe"
DAY = 1440
TPSL = [(0.05, 0.03), (0.10, 0.05), (0.20, 0.07), (0.30, 0.10)]


def outcomes(o, h, l, c, i):
    e = o[i]
    out = {}
    for k, m in (("ret_15m", 15), ("ret_1h", 60), ("ret_4h", 240), ("ret_24h", DAY)):
        out[k] = c[min(i + m, len(c)) - 1] / e - 1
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


def coin(sym, df, born):
    t = df.t.to_numpy(np.int64)
    o, h, l, c = (df[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    qv, n, tb = (df[k].to_numpy(float) for k in ("qv", "n", "tbq"))
    S = lambda x: np.concatenate([[0.0], np.cumsum(x)])
    cq, cn, ctb = S(qv), S(n), S(tb)
    N = len(c)
    W = 30 * DAY
    idx = np.arange(W, N - DAY)
    if not len(idx):
        return []
    r5 = c[idx] / c[idx - 5] - 1
    r15 = c[idx] / c[idx - 15] - 1
    day_q = cq[idx - 5] - cq[idx - 5 - DAY]
    burst = (cq[idx + 1] - cq[idx - 4]) / 5 / np.maximum(day_q / DAY, 1e-9)
    cand = idx[((r5 >= 0.03) | (r15 >= 0.05)) & (burst >= 3) & (day_q >= 300_000)]
    rows, last = [], -10**12
    for i in cand:
        if t[i] - last < 4 * 3_600_000 or t[i] - t[i - 15] > 20 * 60_000:
            continue
        last = t[i]
        win = lambda m: (cq[i + 1] - cq[i + 1 - m])
        f = dict(sym=sym, t=int(t[i]))
        for m, k in ((1, "1m"), (5, "5m"), (15, "15m"), (60, "1h"), (240, "4h"), (DAY, "1d"), (7 * DAY, "1w")):
            f[f"m_r_{k}"] = c[i] / c[i - m] - 1
        avg_min_q = max((cq[i - 4] - cq[i - 4 - DAY]) / DAY, 1e-9)
        avg_min_n = max((cn[i - 4] - cn[i - 4 - DAY]) / DAY, 1e-9)
        for m, k in ((1, "1m"), (5, "5m"), (15, "15m"), (60, "1h")):
            f[f"m_vx_{k}"] = win(m) / m / avg_min_q
            f[f"m_nx_{k}"] = (cn[i + 1] - cn[i + 1 - m]) / m / avg_min_n
            f[f"m_buy_{k}"] = (ctb[i + 1] - ctb[i + 1 - m]) / max(win(m), 1e-9)
        f["m_size_5m"] = win(5) / max(cn[i + 1] - cn[i - 4], 1) / max(avg_min_q / avg_min_n, 1e-9)   # bigger trades?
        f["m_liq_1d"] = np.log1p(cq[i - 4] - cq[i - 4 - DAY])
        f["m_calm_1d"] = c[i - 15] / c[i - 15 - DAY] - 1
        f["m_range_1d"] = h[i - DAY:i + 1].max() / l[i - DAY:i + 1].min() - 1
        for m, k in ((DAY, "1d"), (7 * DAY, "1w"), (30 * DAY, "1M")):
            f[f"m_from_hi_{k}"] = c[i] / h[max(i - m, 0):i].max() - 1
            f[f"m_from_lo_{k}"] = c[i] / l[max(i - m, 0):i].min() - 1
        f["m_wick_1m"] = (h[i] - c[i]) / max(h[i] - l[i], 1e-12)                  # selling into the jump?
        f["m_hour"] = (t[i] // 3_600_000) % 24
        f["m_age_d"] = (t[i] - born) / 86_400_000
        f.update(outcomes(o, h, l, c, i + 1))
        rows.append(f)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(MEM.WORK, exist_ok=True)
    names = sorted(MEM.existing(MEM.REL["spot1m"]))[a.shard::a.of]
    rows = []
    for k, name in enumerate(names):
        t0 = time.time()
        p = fetch(MEM.REL["spot1m"], name, MEM.WORK)
        if not p:
            continue
        df = pd.read_parquet(p, columns=["t", "o", "h", "l", "c", "qv", "n", "tbq"]).sort_values("t").reset_index(drop=True)
        os.remove(p)
        if len(df) < 31 * DAY:
            continue
        rows += coin(name[:-8], df, int(df.t.iloc[0]))
        print(f"[{k + 1}/{len(names)}] {name} {len(rows)} starts so far ({time.time() - t0:.0f}s)", flush=True)
    MEM.ensure_tag(TAG)
    out = pd.DataFrame(rows)
    if len(out):
        for col in out.columns:
            if out[col].dtype == "float64":
                out[col] = out[col].astype("float32")
        MEM.upload(TAG, out, f"starts_s{a.shard:02d}.parquet")
    print("done", len(out), flush=True)


if __name__ == "__main__":
    main()
