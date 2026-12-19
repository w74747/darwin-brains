"""Can we ride a wave from its first minutes? (research, minute by minute, every coin in the memory)

A "wave start" = the first jump of a coin in 24 hours: up >= JUMP within WIN minutes, after a calm day
(|move over the 24 h before| < 5%), on a volume burst (last 5 minutes >= VX x the average minute of that
day), with >= $500k traded that day. Entry = the open of the NEXT minute (we see the jump, then buy).
Exits, minute by minute over the next 24 h (a stop is assumed hit first when both are touched in a minute):
  hold 15m / 1h / 4h / 24h ; take-profit / stop-loss pairs ; trailing stops.
Output: one row per entry with every exit's return (before costs) -> release "scan-early", early_sXX.parquet.
Command: python scan/early.py --shard I --of N
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM
from features import fetch

TAG = "scan-early"
SETUPS = [(0.03, 5, 5), (0.05, 15, 5), (0.05, 5, 10), (0.10, 15, 5), (0.10, 60, 3)]   # (jump, minutes, volume x)
TPSL = [(0.05, 0.02), (0.05, 0.03), (0.10, 0.03), (0.10, 0.05), (0.20, 0.05), (0.20, 0.10), (0.30, 0.10)]
TRAIL = [0.03, 0.05, 0.10]
DAY = 1440


def exits(o, h, l, c, i):
    """returns of every exit for an entry at the open of minute i (before costs)"""
    e = o[i]
    end = min(i + DAY, len(c))
    hh, ll, cc = h[i:end] / e - 1, l[i:end] / e - 1, c[i:end] / e - 1
    out = {}
    for k, m in (("hold_15m", 15), ("hold_1h", 60), ("hold_4h", 240), ("hold_24h", DAY)):
        out[k] = cc[min(m, len(cc)) - 1]
    for tp, sl in TPSL:
        hit_sl = np.flatnonzero(ll <= -sl)
        hit_tp = np.flatnonzero(hh >= tp)
        a = hit_sl[0] if len(hit_sl) else 10**9
        b = hit_tp[0] if len(hit_tp) else 10**9
        out[f"tp{int(tp * 100)}_sl{int(sl * 100)}"] = -sl if a <= b and a < 10**9 else tp if b < 10**9 else cc[-1]
    peak = np.maximum.accumulate(np.concatenate([[0.0], hh[:-1]]))      # highest seen before each minute
    for tr in TRAIL:
        stop = (1 + peak) * (1 - tr) - 1
        hit = np.flatnonzero(ll <= stop)
        out[f"trail{int(tr * 100)}"] = stop[hit[0]] if len(hit) else cc[-1]
    out["max_up"], out["max_down"] = hh.max(), ll.min()
    return out


def coin(sym, df):
    t = df.t.to_numpy(np.int64)
    o, h, l, c = (df[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    qv = df.qv.to_numpy(float)
    cq = np.concatenate([[0.0], np.cumsum(qv)])
    n = len(c)
    rows = []
    for jump, win, vx in SETUPS:
        idx = np.arange(DAY + win, n - 1)
        r = c[idx] / c[idx - win] - 1
        calm = np.abs(c[idx - win] / c[idx - win - DAY] - 1) < 0.05
        day_q = cq[idx - win] - cq[idx - win - DAY]
        burst = (cq[idx + 1] - cq[idx - 4]) / 5 >= vx * day_q / DAY
        cand = idx[(r >= jump) & calm & burst & (day_q >= 500_000)]
        last = -10**12
        for i in cand:
            if t[i] - last < 86_400_000:                       # the first jump of the coin in 24 h only
                continue
            if t[i] - t[i - win] > (win + 5) * 60_000:          # holes in the data
                continue
            last = t[i]
            row = dict(sym=sym, t=int(t[i]), setup=f"{int(jump * 100)}%/{win}m/x{vx}", jump=r[idx.searchsorted(i)],
                       liq_day=day_q[idx.searchsorted(i)])
            row.update(exits(o, h, l, c, i + 1))
            rows.append(row)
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
        df = pd.read_parquet(p, columns=["t", "o", "h", "l", "c", "qv"]).sort_values("t").reset_index(drop=True)
        os.remove(p)
        rows += coin(name[:-8], df)
        print(f"[{k + 1}/{len(names)}] {name} {len(rows)} entries so far ({time.time() - t0:.0f}s)", flush=True)
    MEM.ensure_tag(TAG)
    out = pd.DataFrame(rows)
    if len(out):
        MEM.upload(TAG, out, f"early_s{a.shard:02d}.parquet")
    print("done", len(out), flush=True)


if __name__ == "__main__":
    main()
