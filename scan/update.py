"""Keeps the market memory growing: every week the new days are added as small "delta" files, so the brain
can be re-trained on the newest market (continuous learning) without re-building 16 GB.

  python scan/update.py delta --shard I --of N   new days of spot 1m / metrics / funding / micro for the
                                                 shard's coins since the last delta -> release memory-updates
                                                 (<kind>_<last day>_s<I>.parquet; column sym)
  python scan/update.py events                   all announcements again (cheap) -> memory-events
  python scan/update.py mark                     records the new last day in memory-updates/manifest.json
Readers (features.py) join the base file of a coin with its rows from every delta (duplicates dropped).
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM, pump, micro as MI

TAG = "memory-updates"
BASE_END = "2026-12-10"          # the base memory (built 2026-12-14) is complete up to here; overlap is fine


def manifest():
    raw = MEM.get(f"https://github.com/{MEM.REPO}/releases/download/{TAG}/manifest.json")
    try:
        return json.loads(raw) if raw else {"last_day": BASE_END}
    except Exception:
        return {"last_day": BASE_END}


def window():
    first = (pd.Timestamp(manifest()["last_day"]) + pd.Timedelta(days=1)).date()
    last = (pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=2)).date()
    return [str(d.date()) for d in pd.date_range(first, last)]


def spot_days(sym, days):
    urls = [f"{MEM.VISION}/spot/daily/klines/{sym}/1m/{sym}-1m-{d}.zip" for d in days]
    parts = []
    with ThreadPoolExecutor(8) as ex:
        for raw in ex.map(MEM.get, urls):
            if raw:
                df = MEM.read_zip(raw, header=None, usecols=[0, 1, 2, 3, 4, 7, 8, 10])
                parts.append(df[pd.to_numeric(df[0], errors="coerce").notna()])
    if not parts:
        return None
    df = pd.concat(parts)
    df.columns = ["t", "o", "h", "l", "c", "qv", "n", "tbq"]
    df["t"] = MEM.fix_ms(df.t)
    for k in ("o", "h", "l", "c", "qv", "tbq"):
        df[k] = df[k].astype(float).astype("float32")
    df["n"] = df.n.astype("int32")
    return df.drop_duplicates("t").sort_values("t")


def metrics_days(perp, days):
    urls = [f"{MEM.VISION}/futures/um/daily/metrics/{perp}/{perp}-metrics-{d}.zip" for d in days]
    parts = []
    with ThreadPoolExecutor(8) as ex:
        parts = [MEM.read_zip(r) for r in ex.map(MEM.get, urls) if r]
    if not parts:
        return None
    df = pd.concat(parts)
    df["t"] = pd.to_datetime(df.create_time).values.astype("datetime64[ms]").astype("int64")
    df = df.drop(columns=["create_time", "symbol"]).rename(columns={
        "sum_open_interest": "oi", "sum_open_interest_value": "oi_usd",
        "count_toptrader_long_short_ratio": "top_ls_acc", "sum_toptrader_long_short_ratio": "top_ls_pos",
        "count_long_short_ratio": "ls_acc", "sum_taker_long_short_vol_ratio": "taker_ls"})
    for k in df.columns:
        if k != "t":
            df[k] = pd.to_numeric(df[k], errors="coerce").astype("float32")
    df["perp"] = perp
    return df.drop_duplicates("t").sort_values("t")


def funding_recent(perp):
    """funding of the last ~2 months from the monthly + daily archives (daily funding files do not exist:
    the current month comes from the monthly file once published, so take the last two months)"""
    months = [str(p) for p in pd.period_range(pd.Timestamp.now("UTC").tz_localize(None).to_period("M") - 2,
                                               periods=2, freq="M")]
    urls = [f"{MEM.VISION}/futures/um/monthly/fundingRate/{perp}/{perp}-fundingRate-{m}.zip" for m in months]
    parts = [MEM.read_zip(r) for r in map(MEM.get, urls) if r]
    if not parts:
        return None
    df = pd.concat(parts)
    return pd.DataFrame({"t": MEM.fix_ms(df.iloc[:, 0]), "rate": df.iloc[:, -1].astype("float32")})


def micro_days(perp, days):
    thr = None
    tr = [f"{MI.VISION}/aggTrades/{perp}/{perp}-aggTrades-{d}.zip" for d in days]
    bk = [f"{MI.VISION}/bookDepth/{perp}/{perp}-bookDepth-{d}.zip" for d in days]
    pt, pb = [], []
    with ThreadPoolExecutor(6) as ex:
        for rt, rb in zip(ex.map(MEM.get, tr), ex.map(MEM.get, bk)):
            if rt:
                r, thr = MI.trades_hours(rt, thr)
                if r is not None:
                    pt.append(r)
            if rb:
                pb.append(MI.book_hours(rb))
    if not pt and not pb:
        return None
    a = pd.concat(pt) if pt else pd.DataFrame()
    b = pd.concat(pb) if pb else pd.DataFrame()
    df = a.join(b, how="outer").sort_index()
    df.index.name = "t"
    return df.reset_index().astype({c: "float32" for c in df.columns})


def delta(shard, of):
    days = window()
    if not days:
        print("nothing new", flush=True)
        return
    syms = pump.symbols()[shard::of]
    ums = MEM.um_symbols()
    out = {k: [] for k in ("spot1m", "metrics", "funding", "micro")}
    for k, sym in enumerate(syms):
        t0 = time.time()
        s = spot_days(sym, days)
        if s is not None:
            out["spot1m"].append(s.assign(sym=sym))
        perp = MEM.perp_of(sym, ums)
        if perp:
            for kind, f in (("metrics", lambda: metrics_days(perp, days)), ("funding", lambda: funding_recent(perp)),
                            ("micro", lambda: micro_days(perp, days))):
                try:
                    d = f()
                    if d is not None:
                        out[kind].append(d.assign(sym=sym))
                except Exception as e:
                    print(f"  {sym} {kind} error {e!r}", flush=True)
        print(f"[{k + 1}/{len(syms)}] {sym} ({time.time() - t0:.0f}s)", flush=True)
    MEM.ensure_tag(TAG)
    os.makedirs(MEM.WORK, exist_ok=True)
    for kind, parts in out.items():
        if parts:
            df = pd.concat(parts, ignore_index=True)
            df["sym"] = df.sym.astype("category")
            MEM.upload(TAG, df, f"{kind}_{days[-1]}_s{shard:02d}.parquet")
            print(f"{kind}: {len(df):,} rows, days {days[0]} -> {days[-1]}", flush=True)


def mark():
    days = window()
    if days:
        os.makedirs(MEM.WORK, exist_ok=True)
        p = os.path.join(MEM.WORK, "manifest.json")
        json.dump({"last_day": days[-1], "updated": str(pd.Timestamp.now("UTC"))}, open(p, "w"))
        MEM.gh("release", "upload", TAG, p, "--clobber", "-R", MEM.REPO)
        print(f"memory complete up to {days[-1]}", flush=True)


_NAMES = None


def deltas(kind, sym, dest):
    """this coin's rows from every delta of a kind (used by features.py)"""
    global _NAMES
    if _NAMES is None:
        _NAMES = sorted(MEM.existing(TAG))
    parts = []
    for n in (n for n in _NAMES if n.startswith(kind + "_")):
        p = os.path.join(dest, TAG, n)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            raw = MEM.get(f"https://github.com/{MEM.REPO}/releases/download/{TAG}/{n}")
            if not raw:
                continue
            open(p, "wb").write(raw)
        d = pd.read_parquet(p, filters=[("sym", "==", sym)])
        if len(d):
            parts.append(d.drop(columns=["sym"]))
    return pd.concat(parts, ignore_index=True) if parts else None


def joined(base, kind, sym, dest):
    """base memory of a coin + its newer rows from the deltas"""
    d = deltas(kind, sym, dest)
    if d is None:
        return base
    df = d if base is None else pd.concat([base, d.astype({c: base[c].dtype for c in d.columns if c in base})],
                                          ignore_index=True)
    return df.drop_duplicates("t", keep="last").sort_values("t").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["delta", "events", "mark"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "delta":
        delta(a.shard, a.of)
    elif a.cmd == "mark":
        mark()
    else:
        os.makedirs(MEM.WORK, exist_ok=True)
        MEM.upload(MEM.REL["events"], MEM.events(), "events.parquet")


if __name__ == "__main__":
    main()
