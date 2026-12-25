"""News sniping: when another exchange announces it will list a coin that ALREADY trades on Binance spot,
how much does it move on Binance spot in the first seconds / minutes, and could a spot buy catch it?

Announcements: Bithumb (KRW market additions) and OKX (new listings) are read here; Upbit refuses US
servers, so its history comes from the Railway recorder (scan/data/upbit_history.csv, optional).
For each announcement naming a ticker with a Binance <TICKER>USDT spot pair trading at that time:
Binance spot trades of that day (aggTrades, to the millisecond) give the price just before the
announcement, and the return of a BUY made 5 s / 30 s / 60 s / 5 min later, sold after 5 m / 15 m / 1 h /
4 h, plus the best price reached within an hour (before costs; costs are added in the analysis).
Output: release "scan-news", news.parquet. Command: python scan/news_snipe.py
"""
import io, json, os, re, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM

TAG = "scan-news"
VISION = "https://data.binance.vision/data/spot/daily/aggTrades"
KST = timezone(timedelta(hours=9))


def get_json(url):
    raw = MEM.get(url)
    try:
        return json.loads(raw) if raw else None
    except Exception:
        return None


def bithumb():
    out, page, seen = [], 1, 0
    while page <= 2000:
        d = get_json(f"https://api.bithumb.com/v1/notices?page={page}")
        if not d:
            print("bithumb stopped at page", page, "notices seen", seen, flush=True)
            break
        seen += len(d)
        for a in d:
            title = a.get("title") or ""
            cats = " ".join(a.get("categories") or [])
            if "추가" not in title or ("마켓" not in title and "마켓" not in cats):     # "KRW market addition"
                continue
            t = datetime.strptime(a["published_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)
            for tk in re.findall(r"\(([A-Z0-9]{2,12})\)", title):
                out.append(dict(exch="bithumb", t=int(t.timestamp() * 1000), ticker=tk, title=title))
        oldest = d[-1].get("published_at", "9999") if d else "0"
        if oldest < "2022-01-01":
            break
        page += 1
        time.sleep(0.3)
    print("bithumb notices seen", seen, "listings", len(out), flush=True)
    return out


def okx():
    out, page = [], 1
    while page <= 100:
        d = get_json(f"https://www.okx.com/api/v5/support/announcements?annType=announcements-new-listings&page={page}")
        items = [a for x in (d or {}).get("data") or [] for a in x.get("details") or []]
        if not items:
            break
        for a in items:
            title = a.get("title") or ""
            if "list" not in title.lower() or "delist" in title.lower():
                continue
            for tk in re.findall(r"\blist ([A-Z0-9]{2,12})\b", title):          # "OKX to list MEGA (MegaETH) ..."
                out.append(dict(exch="okx", t=int(a["pTime"]), ticker=tk, title=title))
        if min(int(a["pTime"]) for a in items) < 1_640_995_200_000:
            break
        page += 1
        time.sleep(0.5)
    return out


def upbit():
    """from scan/data/upbit_listings.txt (the Railway recorder log, see that file)"""
    p = os.path.join(os.path.dirname(__file__), "data", "upbit_listings.txt")
    out = []
    for line in open(p):
        if line.startswith("#") or not line.strip():
            continue
        ts, tickers, u = line.strip().split("|")
        t = int(datetime.fromisoformat(ts).timestamp() * 1000)
        for tk in tickers.split(","):
            out.append(dict(exch="upbit", t=t, ticker=tk, title=f"updated={u}"))
    return out


def day_trades(sym, day):
    raw = MEM.get(f"{VISION}/{sym}/{sym}-aggTrades-{day}.zip")
    if not raw:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[1, 5])
    d = d[pd.to_numeric(d[5], errors="coerce").notna()]
    return pd.DataFrame({"p": d[1].astype(float).to_numpy(), "t": MEM.fix_ms(d[5].astype(np.int64))}).sort_values("t")


def measure(ev, spot):
    sym = f"{ev['ticker']}USDT"
    if sym not in spot:
        return None
    t0 = ev["t"]
    days = sorted({str(datetime.fromtimestamp(x / 1000, timezone.utc).date()) for x in (t0 - 60_000, t0 + 5 * 3_600_000)})
    parts = [day_trades(sym, d) for d in days]
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    tr = pd.concat(parts)
    t, p = tr.t.to_numpy(), tr.p.to_numpy()
    i0 = np.searchsorted(t, t0) - 1
    if i0 < 0 or t0 - t[i0] > 10 * 60_000:                         # not trading just before the news
        return None
    px = lambda ms: p[min(np.searchsorted(t, t0 + ms), len(p) - 1)]   # first trade at or after t0 + ms
    base = p[i0]
    out = dict(ev, sym=sym, base=base)
    for lag, k in ((1_000, "1s"), (2_000, "2s"), (3_000, "3s"), (5_000, "5s"), (30_000, "30s"), (60_000, "60s"),
                   (300_000, "5m")):
        e = px(lag)
        out[f"entry_{k}"] = e / base - 1
        for hold, hk in ((60_000, "1m"), (300_000, "5m"), (900_000, "15m"), (3_600_000, "1h"), (4 * 3_600_000, "4h")):
            out[f"buy{k}_hold{hk}"] = px(lag + hold) / e - 1
        a0 = np.searchsorted(t, t0 + lag)
        a1 = np.searchsorted(t, t0 + lag + 3_600_000)
        path = p[a0:a1] / e - 1
        for tp, sl in ((0.05, 0.03), (0.10, 0.05), (0.20, 0.10), (0.50, 0.15)):
            hs = np.flatnonzero(path <= -sl)
            ht = np.flatnonzero(path >= tp)
            x0 = hs[0] if len(hs) else 10**9
            y0 = ht[0] if len(ht) else 10**9
            r = -sl if x0 <= y0 and x0 < 10**9 else tp if y0 < 10**9 else (path[-1] if len(path) else 0.0)
            out[f"buy{k}_tp{int(tp * 100)}_sl{int(sl * 100)}"] = r
    j = (t >= t0) & (t <= t0 + 3_600_000)
    out["max_1h"] = p[j].max() / base - 1 if j.any() else np.nan
    out["move_10s"] = px(10_000) / base - 1
    return out


def main():
    os.makedirs(MEM.WORK, exist_ok=True)
    evs = upbit() + (bithumb() + okx() if os.environ.get("NEWS_ALL") else [])
    print({e: sum(1 for x in evs if x["exch"] == e) for e in ("bithumb", "okx", "upbit")}, flush=True)
    import pump
    spot = set(pump.symbols())                                     # every USDT spot pair, delisted ones too
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(lambda e: measure(e, spot), evs):
            if r:
                rows.append(r)
    out = pd.DataFrame(rows)
    print("measured", len(out), "of", len(evs), flush=True)
    MEM.ensure_tag(TAG)
    if len(out):
        MEM.upload(TAG, out, "news.parquet")


if __name__ == "__main__":
    main()
