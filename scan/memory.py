"""Market memory: everything Binance publishes for free about every USDT coin, minute by minute, from 2022.

Per coin (delisted coins included, so the brain also learns from coins that died):
  spot1m   t, o, h, l, c, qv ($ traded = liquidity), n (number of trades), tbq ($ bought by takers:
           tbq/qv = buy pressure, the rest = sell pressure)                      -> release "memory-spot1m"
  metrics  every 5 min, USDT-M perpetual: open interest (contracts and $), top-trader long/short ratio
           (accounts and positions), all-account long/short ratio, taker buy/sell volume ratio
                                                                                  -> release "memory-metrics"
  funding  perpetual funding rate history                                         -> release "memory-funding"
Events: every Binance announcement (new listings, delistings, news, activities, airdrops) with its exact
time and the tickers it names                                                     -> release "memory-events"
Files are parquet (zstd), uploaded as GitHub release assets (free storage, no secrets).
Commands:  python scan/memory.py build --shard I --of N   |   python scan/memory.py events
The live bot will append to the same memory later; nothing here trades.
"""
import argparse, io, json, os, re, subprocess, sys, time, zipfile, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import pump                                     # symbols() incl. delisted, _get()

VISION = "https://data.binance.vision/data"
LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
START = os.environ.get("MEM_START", "2022-01")
WORK = os.environ.get("MEM_WORK", "scan/memory_work")
REPO = os.environ.get("GITHUB_REPOSITORY", "w74747/darwin-brains")
REL = {"spot1m": "memory-spot1m", "metrics": "memory-metrics", "funding": "memory-funding", "events": "memory-events"}
CATALOGS = {48: "new_listing", 161: "delisting", 49: "news", 93: "activities", 157: "airdrop", 50: "new_fiat"}
FEED = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId={}&pageNo={}&pageSize=50"
get = pump._get


def months():
    last = pd.Timestamp.now("UTC").tz_localize(None).to_period("M") - 1
    return [str(m) for m in pd.period_range(START, last, freq="M")]


def this_month_days():
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    first = today.replace(day=1)
    return [str(d.date()) for d in pd.date_range(first, today - pd.Timedelta(days=1), freq="D")]


def read_zip(raw, **kw):
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        return pd.read_csv(zf.open(zf.namelist()[0]), **kw)


def fix_ms(t):
    t = np.asarray(t, dtype=np.float64)
    return np.where(t > 1e14, t // 1000, t).astype(np.int64)        # 2025+ files are in microseconds


# ------------------------------------------------------------------ spot 1-minute candles
def spot1m(sym):
    urls = [f"{VISION}/spot/monthly/klines/{sym}/1m/{sym}-1m-{m}.zip" for m in months()]
    urls += [f"{VISION}/spot/daily/klines/{sym}/1m/{sym}-1m-{d}.zip" for d in this_month_days()]
    parts = []
    with ThreadPoolExecutor(8) as ex:
        for raw in ex.map(get, urls):
            if not raw:
                continue
            df = read_zip(raw, header=None, usecols=[0, 1, 2, 3, 4, 7, 8, 10])
            df = df[pd.to_numeric(df[0], errors="coerce").notna()]
            parts.append(df)
    if not parts:
        return None
    df = pd.concat(parts)
    df.columns = ["t", "o", "h", "l", "c", "qv", "n", "tbq"]
    df["t"] = fix_ms(df.t)
    df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    for k in ("o", "h", "l", "c", "qv", "tbq"):
        df[k] = df[k].astype(np.float64).astype(np.float32)
    df["n"] = df.n.astype(np.int32)
    return df


# ------------------------------------------------------------------ futures metrics (5 min) and funding
def um_symbols():
    """every USDT-M symbol that has metrics files"""
    out, marker = [], ""
    while True:
        url = f"{LIST}?delimiter=/&prefix=data/futures/um/daily/metrics/" + (f"&marker={marker}" if marker else "")
        xml = get(url).decode()
        out += re.findall(r"<Prefix>data/futures/um/daily/metrics/([A-Z0-9]+)/</Prefix>", xml)
        if "<IsTruncated>true</IsTruncated>" not in xml:
            break
        nm = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
        marker = nm.group(1) if nm else f"data/futures/um/daily/metrics/{out[-1]}/"
    return set(out)


def perp_of(sym, ums):
    b = sym[:-4]
    for p in (sym, f"1000{b}USDT", f"1000000{b}USDT", f"1M{b}USDT"):
        if p in ums:
            return p
    return None


def metrics(perp):
    days = pd.date_range(START + "-01", pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1))
    urls = [f"{VISION}/futures/um/daily/metrics/{perp}/{perp}-metrics-{d.date()}.zip" for d in days]
    parts = []
    with ThreadPoolExecutor(16) as ex:
        for raw in ex.map(get, urls):
            if raw:
                parts.append(read_zip(raw))
    if not parts:
        return None
    df = pd.concat(parts)
    df["t"] = pd.to_datetime(df.create_time).values.astype("datetime64[ms]").astype("int64")
    df = df.drop(columns=["create_time", "symbol"]).rename(columns={
        "sum_open_interest": "oi", "sum_open_interest_value": "oi_usd",
        "count_toptrader_long_short_ratio": "top_ls_acc", "sum_toptrader_long_short_ratio": "top_ls_pos",
        "count_long_short_ratio": "ls_acc", "sum_taker_long_short_vol_ratio": "taker_ls"})
    df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    for k in df.columns:
        if k != "t":
            df[k] = pd.to_numeric(df[k], errors="coerce").astype(np.float32)
    return df


def funding(perp):
    urls = [f"{VISION}/futures/um/monthly/fundingRate/{perp}/{perp}-fundingRate-{m}.zip" for m in months()]
    parts = []
    with ThreadPoolExecutor(8) as ex:
        for raw in ex.map(get, urls):
            if raw:
                parts.append(read_zip(raw))
    if not parts:
        return None
    df = pd.concat(parts)
    df = pd.DataFrame({"t": fix_ms(df.iloc[:, 0]), "rate": df.iloc[:, -1].astype(np.float32)})
    return df.drop_duplicates("t").sort_values("t").reset_index(drop=True)


# ------------------------------------------------------------------ announcements
def events():
    rows = []
    for cat, kind in CATALOGS.items():
        p = 1
        while True:
            raw = get(FEED.format(cat, p))
            try:
                arts = json.loads(raw)["data"]["catalogs"][0]["articles"] if raw else []
            except Exception:
                arts = []
            if not arts:
                break
            for a in arts:
                rows.append(dict(id=a["id"], t=int(a["releaseDate"]), kind=kind, title=a["title"]))
            if min(a["releaseDate"] for a in arts) < pd.Timestamp(START + "-01").value // 10**6:
                break
            p += 1
            time.sleep(0.3)
    df = pd.DataFrame(rows).drop_duplicates("id").sort_values("t").reset_index(drop=True)
    df["tickers"] = tickers(df.title)
    return df


def tickers(titles):
    """coins named in announcement titles: "(ABC)" or "ABCUSDT" """
    return titles.map(lambda s: ",".join(dict.fromkeys(
        re.findall(r"\(([A-Z0-9]{2,15})\)", s) + re.findall(r"\b(?:1000000|1000)?([A-Z0-9]{2,15}?)USDT\b", s))))


# ------------------------------------------------------------------ publishing
def gh(*args, check=True):
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=check).stdout


def ensure_tag(tag):
    if subprocess.run(["gh", "release", "view", tag, "-R", REPO], capture_output=True).returncode:
        gh("release", "create", tag, "-R", REPO, "--title", tag, "--notes",       # parallel jobs may race:
           "Market memory (darwin-brains): parquet files built by scan/memory.py / scan/features.py.",
           check=False)                                                          # one of them wins


def ensure_releases():
    for tag in REL.values():
        if subprocess.run(["gh", "release", "view", tag, "-R", REPO], capture_output=True).returncode:
            gh("release", "create", tag, "-R", REPO, "--title", tag, "--notes",
               "Market memory (darwin-brains): parquet files built by scan/memory.py from data.binance.vision.")


def existing(tag):
    out = gh("api", f"repos/{REPO}/releases/tags/{tag}", "--jq", "[.assets[].name]", check=False)
    try:
        return set(json.loads(out))
    except Exception:
        return set()


def upload(tag, df, name):
    path = os.path.join(WORK, name)
    df.to_parquet(path, compression="zstd", index=False)
    for k in range(5):                                      # uploads sometimes fail for a moment: retry
        r = subprocess.run(["gh", "release", "upload", tag, path, "--clobber", "-R", REPO], capture_output=True,
                           text=True)
        if r.returncode == 0:
            break
        print(f"upload {name} failed ({os.path.getsize(path) / 1e6:.0f}MB): {r.stderr.strip()[:300]}", flush=True)
        time.sleep(10 * (k + 1))
    else:
        raise RuntimeError(f"upload of {name} failed 5 times")
    size = os.path.getsize(path)
    os.remove(path)
    return size


def build(shard, of):
    os.makedirs(WORK, exist_ok=True)
    syms = pump.symbols()
    mine = syms[shard::of]
    ums = um_symbols()
    have = {k: existing(REL[k]) for k in ("spot1m", "metrics", "funding")}
    print(f"shard {shard}/{of}: {len(mine)} of {len(syms)} coins, {len(ums)} perpetuals with metrics", flush=True)
    for k, sym in enumerate(mine):
        t0 = time.time()
        msg = []
        if f"{sym}.parquet" not in have["spot1m"]:
            df = spot1m(sym)
            if df is not None:
                msg.append(f"1m {len(df):,} rows {upload(REL['spot1m'], df, f'{sym}.parquet') / 1e6:.0f}MB")
        perp = perp_of(sym, ums)
        if perp and f"{sym}.parquet" not in have["metrics"]:
            m = metrics(perp)
            if m is not None:
                m["perp"] = perp
                msg.append(f"metrics {len(m):,}")
                upload(REL["metrics"], m, f"{sym}.parquet")
            f = funding(perp)
            if f is not None:
                upload(REL["funding"], f, f"{sym}.parquet")
                msg.append(f"funding {len(f):,}")
        print(f"[{k + 1}/{len(mine)}] {sym}: {', '.join(msg) or 'nothing new'} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "events", "releases"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "releases":
        ensure_releases()
    elif a.cmd == "events":
        os.makedirs(WORK, exist_ok=True)
        ev = events()
        print(ev.kind.value_counts().to_string(), f"\n{len(ev)} announcements from {START}", flush=True)
        upload(REL["events"], ev, "events.parquet")
    else:
        build(a.shard, a.of)


if __name__ == "__main__":
    main()
