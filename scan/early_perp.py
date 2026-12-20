"""The short-after-the-jump test again, on the REAL perpetual: futures 1-minute prices and funding.

Takes the wave starts found by scan/early.py (release scan-early) with jumps >= 5%, keeps those whose coin
had a USDT-M perpetual trading that day, and shorts the perpetual at the open of the next minute (the
same minute as the spot test), held 24 h, with a stop 30% / 50% above the entry. Funding paid or received
while short is added (a short receives a positive rate). Costs are added later in the analysis.
Output: release "scan-early", perp_sXX.parquet (one row per entry).
Command: python scan/early_perp.py --shard I --of N
"""
import argparse, io, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM

TAG = "scan-early"
VISION = "https://data.binance.vision/data/futures/um/daily/klines"
MIN, DAY = 60_000, 86_400_000


def day_klines(perp, day):
    raw = MEM.get(f"{VISION}/{perp}/1m/{perp}-1m-{day}.zip")
    if not raw:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1, 2, 3, 4])
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)
    d.columns = ["t", "o", "h", "l", "c"]
    d["t"] = MEM.fix_ms(d.t.astype(np.int64))
    return d


def funding_of(perp, cache={}):
    if perp not in cache:
        raw = MEM.get(f"https://github.com/{MEM.REPO}/releases/download/{MEM.REL['funding']}/{perp}.parquet")
        cache[perp] = pd.read_parquet(io.BytesIO(raw)) if raw else None
    return cache[perp]


def one(row, perp):
    t0 = int(row.t) + MIN                                      # entry minute (open), like the spot test
    days = sorted({str(pd.Timestamp(x, unit="ms").date()) for x in (t0, t0 + DAY)})
    parts = [day_klines(perp, d) for d in days]
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    k = pd.concat(parts).drop_duplicates("t").sort_values("t")
    k = k[(k.t >= t0) & (k.t < t0 + DAY)]
    if len(k) < 60 or k.t.iloc[0] != t0:
        return None
    e = k.o.iloc[0]
    hi, cl = k.h.to_numpy() / e - 1, k.c.to_numpy() / e - 1
    out = dict(sym=row.sym, perp=perp, t=int(row.t), setup=row.setup, spot_hold_24h=row.hold_24h,
               spot_max_up=row.max_up, perp_hold_24h=cl[-1], perp_max_up=hi.max(), minutes=len(k))
    f = funding_of(perp)
    for stop in (0.3, 0.5, None):
        hit = np.flatnonzero(hi >= stop) if stop else []
        if len(hit):
            ret, t_exit = -stop, int(k.t.iloc[hit[0]]) + MIN
        else:
            ret, t_exit = -cl[-1], t0 + DAY
        fund = float(f.rate[(f.t > t0) & (f.t <= t_exit)].sum()) if f is not None else np.nan
        key = f"stop{int(stop * 100)}" if stop else "nostop"
        out[f"short_{key}"], out[f"fund_{key}"] = ret, fund
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(MEM.WORK, exist_ok=True)
    parts = []
    for i in range(20):
        raw = MEM.get(f"https://github.com/{MEM.REPO}/releases/download/{TAG}/early_s{i:02d}.parquet")
        if raw:
            parts.append(pd.read_parquet(io.BytesIO(raw)))
    ev = pd.concat(parts, ignore_index=True)
    ev = ev[~ev.setup.str.startswith("3%")]
    syms = sorted(ev.sym.unique())[a.shard::a.of]
    ev = ev[ev.sym.isin(syms)]
    ums = set(MEM.um_symbols())
    rows, t_start = [], time.time()
    jobs = [(r, MEM.perp_of(r.sym, ums)) for r in ev.itertuples()]
    jobs = [(r, p) for r, p in jobs if p]
    with ThreadPoolExecutor(12) as ex:
        for k, res in enumerate(ex.map(lambda j: one(*j), jobs)):
            if res:
                rows.append(res)
            if k % 500 == 0:
                print(f"{k}/{len(jobs)} entries, {len(rows)} with a perpetual ({time.time() - t_start:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    MEM.ensure_tag(TAG)
    if len(out):
        MEM.upload(TAG, out, f"perp_s{a.shard:02d}.parquet")
    print("done", len(out), "of", len(jobs), flush=True)


if __name__ == "__main__":
    main()
