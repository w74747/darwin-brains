"""Which free data sources answer, and since when? (read-only probe, prints a report)"""
import json, re, sys, time, urllib.request, urllib.error

LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"


def get(url, n=600):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 darwin-brains research",
                                                   "Accept": "application/json,text/html,*/*"})
        with urllib.request.urlopen(req, timeout=30) as r:
            b = r.read()
            return r.status, b
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:n]
    except Exception as e:
        return None, str(e).encode()[:n]


def prefixes(prefix):
    out, marker = [], ""
    while True:
        st, b = get(f"{LIST}?delimiter=/&prefix={prefix}" + (f"&marker={marker}" if marker else ""))
        if st != 200:
            return out, st
        x = b.decode()
        out += [q for q in re.findall(r"<Prefix>([^<]+)</Prefix>", x) if q != prefix]
        out += re.findall(r"<Key>([^<]+)</Key>", x)
        if "<IsTruncated>true</IsTruncated>" not in x:
            return out, st
        nm = re.search(r"<NextMarker>([^<]+)</NextMarker>", x)
        marker = nm.group(1) if nm else out[-1]


def section(t):
    print(f"\n===== {t}", flush=True)


section("data.binance.vision futures um daily datasets")
ds, st = prefixes("data/futures/um/daily/")
print(st, [d.split("/")[-2] for d in ds if d.endswith("/")])
for kind in ("bookDepth", "bookTicker", "liquidationSnapshot", "aggTrades", "trades", "metrics"):
    for sym in ("BTCUSDT", "DOGEUSDT"):
        files, st = prefixes(f"data/futures/um/daily/{kind}/{sym}/")
        z = sorted(f for f in files if f.endswith(".zip"))
        print(kind, sym, st, len(z), z[:1], z[-1:])
section("spot daily datasets")
ds, st = prefixes("data/spot/daily/")
print(st, [d.split("/")[-2] for d in ds if d.endswith("/")])
section("option / other")
ds, st = prefixes("data/futures/um/monthly/")
print(st, [d.split("/")[-2] for d in ds if d.endswith("/")])

section("sample bookDepth file")
files, _ = prefixes("data/futures/um/daily/bookDepth/BTCUSDT/")
z = sorted(f for f in files if f.endswith(".zip"))
if z:
    import io, zipfile
    st, b = get(f"https://data.binance.vision/{z[-1]}")
    if st == 200:
        with zipfile.ZipFile(io.BytesIO(b)) as zf:
            txt = zf.read(zf.namelist()[0]).decode()
        lines = txt.splitlines()
        print(len(lines), "lines"); print("\n".join(lines[:15]))
section("sample liquidationSnapshot file")
files, _ = prefixes("data/futures/um/daily/liquidationSnapshot/BTCUSDT/")
z = sorted(f for f in files if f.endswith(".zip"))
if z:
    import io, zipfile
    st, b = get(f"https://data.binance.vision/{z[-1]}")
    if st == 200:
        with zipfile.ZipFile(io.BytesIO(b)) as zf:
            txt = zf.read(zf.namelist()[0]).decode()
        print("\n".join(txt.splitlines()[:8]))

section("announcement / news APIs")
apis = {
    "upbit": "https://api-manager.upbit.com/api/v1/announcements?os=web&page=1&per_page=5&category=trade",
    "upbit_notices": "https://api-manager.upbit.com/api/v1/notices?page=1&per_page=5",
    "bybit": "https://api.bybit.com/v5/announcements/index?locale=en-US&limit=5&type=new_crypto",
    "okx": "https://www.okx.com/api/v5/support/announcements?annType=announcements-new-listings",
    "bithumb": "https://api.bithumb.com/v1/notices?page=1",
    "coinbase_products": "https://api.exchange.coinbase.com/products",
    "coinbase_status": "https://status.coinbase.com/history.rss",
    "kucoin": "https://api.kucoin.com/api/v3/announcements?annType=new-listings&pageSize=5",
    "gate": "https://www.gate.io/api/v4/announcements",
    "cryptopanic_rss": "https://cryptopanic.com/news/rss/",
    "coindesk_rss": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "cointelegraph_rss": "https://cointelegraph.com/rss",
    "reddit_cc": "https://www.reddit.com/r/CryptoCurrency/new.json?limit=5",
    "gdelt": "https://api.gdeltproject.org/api/v2/doc/doc?query=bitcoin&mode=artlist&format=json&maxrecords=3",
    "binance_fapi": "https://fapi.binance.com/fapi/v1/ping",
    "binance_depth_spot": "https://data-api.binance.vision/api/v3/depth?symbol=BTCUSDT&limit=5",
    "bybit_liq_public": "https://api.bybit.com/v5/market/tickers?category=linear&symbol=BTCUSDT",
    "okx_liq": "https://www.okx.com/api/v5/public/liquidation-orders?instType=SWAP&uly=BTC-USDT&state=filled&limit=3",
    "blockchair_eth": "https://api.blockchair.com/ethereum/stats",
    "mempool_btc": "https://mempool.space/api/v1/fees/recommended",
    "etherscan_nokey": "https://api.etherscan.io/api?module=stats&action=ethprice",
    "whale_alert": "https://api.whale-alert.io/v1/status",
    "coingecko": "https://api.coingecko.com/api/v3/ping",
    "defillama_flows": "https://api.llama.fi/protocols",
    "hyperliquid": "https://api.hyperliquid.xyz/info",
}
for k, u in apis.items():
    st, b = get(u, 300)
    print(f"{k:20s} {st} {b[:220]!r}", flush=True)
    time.sleep(0.5)
