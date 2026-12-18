"""Micro memory: what happens INSIDE each hour of every USDT-M perpetual, from Binance's free archives.

Per perpetual, one row per hour (t = the END of the hour, so a row only holds what was known at t):
  trades (aggTrades, every trade to the millisecond):
    tot, buy            $ traded / $ bought by takers in the hour
    big_buy, big_sell   $ in WHALE trades (notional >= the coin's 99.5th percentile trade of the day before)
    max1s               the most $ traded in a single second (bursts)
    maxtrade            the largest single trade in $
    nsec                seconds with at least one trade
  order book (bookDepth, a snapshot every 30 s: $ waiting within +-0.2/1/2/5% of the price):
    b02,a02,b1,a1,b2,a2,b5,a5   bids / asks at the last snapshot of the hour
    d1_mean, d1_min             mean / lowest (b1+a1) during the hour (liquidity pulled away?)
Liquidations are not archived by Binance: they are recorded live from now on (recorder.py).
Output: release "memory-micro", <PERP>.parquet. Resumable: perps already uploaded are skipped.
Command: python scan/micro.py --shard I --of N
"""
import argparse, io, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM

TAG = "memory-micro"
START = os.environ.get("MICRO_START", "2023-01-01")
H = 3_600_000
VISION = "https://data.binance.vision/data/futures/um/daily"
PCTS = {-0.2: "b02", 0.2: "a02", -1.0: "b1", 1.0: "a1", -2.0: "b2", 2.0: "a2", -5.0: "b5", 5.0: "a5"}


def unzip_csv(raw, **kw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = z.namelist()[0]
        with z.open(name) as fh:
            first = fh.readline()
        header = not first[:1].isdigit()                                     # newer files have a header line
        with z.open(name) as fh:
            return pd.read_csv(fh, skiprows=1 if header and "names" in kw else 0, **kw)


def trades_hours(raw, thr):
    """hourly trade aggregates of one day; returns (rows, the day's 99.5th percentile notional)"""
    df = unzip_csv(raw, header=None, usecols=[1, 2, 5, 6], names=["p", "q", "t", "m"])
    p, q = df.p.to_numpy(float), df.q.to_numpy(float)
    t = MEM.fix_ms(df.t.to_numpy())
    sell = df.m.astype(str).str.lower().eq("true").to_numpy()                            # buyer is maker = taker sold
    usd = p * q
    if not len(usd):
        return None, thr
    day_thr = float(np.quantile(usd, 0.995))
    thr = thr if thr else day_thr                                             # first day: its own threshold
    big = usd >= thr
    hr = t // H
    sec = t // 1000
    out = pd.DataFrame({"hr": hr, "usd": usd, "buy": np.where(sell, 0.0, usd),
                        "big_buy": np.where(big & ~sell, usd, 0.0), "big_sell": np.where(big & sell, usd, 0.0)})
    g = out.groupby("hr")
    rows = pd.DataFrame({"tot": g.usd.sum(), "buy": g.buy.sum(), "big_buy": g.big_buy.sum(),
                         "big_sell": g.big_sell.sum(), "maxtrade": g.usd.max()})
    s = pd.DataFrame({"hr": hr, "sec": sec, "usd": usd}).groupby(["hr", "sec"]).usd.sum()
    sg = s.groupby(level=0)
    rows["max1s"] = sg.max()
    rows["nsec"] = sg.size()
    rows.index = (rows.index + 1) * H                                         # t = end of the hour
    return rows, day_thr


def book_hours(raw):
    df = unzip_csv(raw)
    df["t"] = pd.to_datetime(df.timestamp).values.astype("datetime64[ms]").astype(np.int64)
    df["k"] = df.percentage.astype(float).round(1).map(PCTS)
    df = df.dropna(subset=["k"])
    w = df.pivot_table(index="t", columns="k", values="notional", aggfunc="last").sort_index()
    w["hr"] = w.index // H
    w["d1"] = w.get("b1", np.nan) + w.get("a1", np.nan)
    g = w.groupby("hr")
    rows = g[[c for c in PCTS.values() if c in w]].last()
    rows["d1_mean"], rows["d1_min"] = g.d1.mean(), g.d1.min()
    rows.index = (rows.index + 1) * H
    return rows


def perp_rows(perp):
    days = pd.date_range(START, pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=2))
    tr_urls = [f"{VISION}/aggTrades/{perp}/{perp}-aggTrades-{d.date()}.zip" for d in days]
    bk_urls = [f"{VISION}/bookDepth/{perp}/{perp}-bookDepth-{d.date()}.zip" for d in days]
    parts_t, parts_b, thr = [], [], None
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(days), 8):      # 8 days at a time: one map over all days would hold every file
            for raw_t, raw_b in zip(ex.map(MEM.get, tr_urls[i:i + 8]), ex.map(MEM.get, bk_urls[i:i + 8])):
                if raw_t:
                    try:
                        r, thr = trades_hours(raw_t, thr)
                        if r is not None:
                            parts_t.append(r)
                    except Exception as e:
                        print(f"  {perp} trades file error {e!r}", flush=True)
                if raw_b:
                    try:
                        parts_b.append(book_hours(raw_b))
                    except Exception as e:
                        print(f"  {perp} book file error {e!r}", flush=True)
    if not parts_t and not parts_b:
        return None
    a = pd.concat(parts_t) if parts_t else pd.DataFrame()
    b = pd.concat(parts_b) if parts_b else pd.DataFrame()
    a = a[~a.index.duplicated(keep="last")]
    b = b[~b.index.duplicated(keep="last")]
    df = a.join(b, how="outer").sort_index()
    df.index.name = "t"
    df = df.reset_index()
    for c in df.columns:
        if c != "t":
            df[c] = df[c].astype(np.float32)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(MEM.WORK, exist_ok=True)
    perps = sorted(MEM.um_symbols()) if not a.only else a.only.split(",")
    perps = [p for p in perps if p.endswith("USDT")][a.shard::a.of]
    MEM.ensure_tag(TAG)
    have = MEM.existing(TAG)
    for k, p in enumerate(perps):
        if f"{p}.parquet" in have:
            continue
        t0 = time.time()
        df = perp_rows(p)
        if df is None:
            print(f"[{k + 1}/{len(perps)}] {p}: no data", flush=True)
            continue
        mb = MEM.upload(TAG, df, f"{p}.parquet") / 1e6
        print(f"[{k + 1}/{len(perps)}] {p}: {len(df):,} hours, {mb:.1f}MB ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
