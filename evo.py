#!/usr/bin/env python3
"""
Brain Lab: evolve neural-network trading brains (no monkey test).

  python evo.py download            # candles from Binance (public, no API key), INTERVAL env: 5m (default), 1m, 15m, 1h
  python evo.py evolve              # 3 runs x 100 brains, up to 4000 generations
  python evo.py test                # final exam: best brain on the last 6 months, $1,000 start
  python evo.py evolve --final      # only if the exam passed: re-evolve on ALL data 2020 -> today
  python evo.py paper               # live paper trading with fake $1,000, checks every 5 min
  python evo.py auto                # all of the above, non-stop on one machine
  python evo.py pod                 # one GPU session on RunPod: budget check -> evolve -> exam -> deliver brain

Requires: numpy, pandas   (pip install numpy pandas). Optional: torch (GPU evolution, used automatically)
Simulation only. Not financial advice.
"""
import argparse, re, subprocess, io, json, math, os, sys, threading, time, urllib.parse, urllib.request, zipfile

# one math thread per process: many threads fighting over tiny matrices made Railway ~30x slower.
# Speed comes from evaluating coins in parallel processes instead (see score()).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import multiprocessing as mp
from datetime import datetime, timezone

import numpy as np
import pandas as pd

STATE = os.environ.get("STATE_DIR", ".")             # on Railway: the mounted volume, e.g. /data
DATA = os.path.join(STATE, "data")
BRAINS = os.path.join(STATE, "brains")
REPORTS = os.path.join(STATE, "reports")
API = "https://data-api.binance.vision/api/v3/klines"   # public market-data mirror of api.binance.com
BULK = "https://data.binance.vision/data/spot/monthly/klines"   # monthly zip archives (fast for small candles)
FUND_BULK = "https://data.binance.vision/data/futures/um/monthly/fundingRate"   # futures funding, monthly zips
FUND_API = "https://fapi.binance.com/fapi/v1/fundingRate"                       # latest funding (public)
KCOLS = ["t", "o", "h", "l", "c", "v", "ct", "qv", "n", "tb"]   # + quote volume, trade count, taker-buy volume
CODE = os.path.dirname(os.path.abspath(__file__))        # the repo: delivered brains + cost ledger live here

# candle size: 5m for fast scalping (default). Feature windows are counted in candles, not hours.
INTERVAL = os.environ.get("INTERVAL", "5m")
BAR_MIN = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240}[INTERVAL]
BAR_MS = BAR_MIN * 60_000
BARS_PER_DAY = 1440 // BAR_MIN
MARKET = os.environ.get("MARKET", "crypto")             # crypto (Binance) or forex (Dukascopy: FX pairs + gold)
VOL_HOUR = 0.001 if MARKET == "forex" else 0.01         # typical hourly move: forex ~0.1%, crypto ~1%
BAR_VOL = VOL_HOUR * math.sqrt(BAR_MIN / 60)              # typical move of one candle
_MINUTES = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240}


def use_interval(iv):
    """switch every candle-size setting (MIXED evolution handles several candle sizes in one run)"""
    global INTERVAL, BAR_MIN, BAR_MS, BARS_PER_DAY, BAR_VOL
    INTERVAL, BAR_MIN = iv, _MINUTES[iv]
    BAR_MS, BARS_PER_DAY = BAR_MIN * 60_000, 1440 // BAR_MIN
    BAR_VOL = VOL_HOUR * math.sqrt(BAR_MIN / 60)

CRYPTO = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT",
          "DOGEUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "TRXUSDT"]
# forex: cost per side as a fraction of price = half the typical spread + a typical ECN commission (conservative)
FX_FEE = {"EURUSD": 0.00006, "USDJPY": 0.00006, "GBPUSD": 0.00008, "EURJPY": 0.0001, "GBPJPY": 0.00012,
          "XAUUSD": 0.00012}
FX_POINT = {"EURUSD": 1e5, "GBPUSD": 1e5, "USDJPY": 1e3, "EURJPY": 1e3, "GBPJPY": 1e3, "XAUUSD": 1e3}
FX_RANGE = {"EURUSD": (0.8, 1.6), "GBPUSD": (1.0, 1.8), "USDJPY": (80, 200), "EURJPY": (100, 220),
            "GBPJPY": (120, 260), "XAUUSD": (1000, 6000)}   # sanity check of the price scale
COINS = list(FX_FEE) if MARKET == "forex" else CRYPTO
REF = "EURUSD" if MARKET == "forex" else "BTCUSDT"      # the "whole market" reference for v2/v3 inputs
TRAIN_START = "2020-01-01"
TEST_MONTHS = int(os.environ.get("TEST_MONTHS", "6"))  # the last months are the final exam (train = 2020 -> before them)
NOW = datetime.now(timezone.utc)
TEST_END = (NOW + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
TEST_START = (NOW - pd.DateOffset(months=TEST_MONTHS)).strftime("%Y-%m-%d")
TRAIN_END = TEST_START                                # evolution + held-out months: 2020 -> 6 months ago
FEE = float(os.environ.get("FEE", "0.001"))          # per side: 0.001 = Binance spot 0.1%
RENT = float(os.environ.get("RENT", "0"))             # $ of compute each brain must earn back on $1,000
HIDDEN = tuple(int(x) for x in os.environ.get("HIDDEN", "16,8").split(","))   # brain size: neurons per layer
REG = float(os.environ.get("REG", "0"))                 # penalty on big weights: a simple brain beats one that memorises
MONTH_RULE = os.environ.get("MONTH_RULE", "1") == "1"   # exam: profitable in more than half of the exam months
# ---- profit levers (all off by default = the brains we already have)
MIN_RETURN = float(os.environ.get("MIN_RETURN", "0"))  # yearly return a brain must make to live / pass (0.15 = 15%)
SHORT = os.environ.get("SHORT") == "1"                  # 1 = may also bet on a fall (futures-style short, paper only)
SHORT_DZ = float(os.environ.get("SHORT_DZ", "0.5"))     # |output| below this = cash (only with SHORT)
FEATURES = os.environ.get("FEATURES", "v1")             # v2 = + long trend, BTC market trend (16 inputs)
#                                                         v3 = v2 + buy/sell pressure, whales, liquidity,
#                                                              market breadth, ETH, strength vs BTC, funding (24)
#                                                         fx1 = v2 + forex drivers (forex only, 29 inputs):
#                                                              day of week, sessions, USD/JPY strength, gold,
#                                                              unusual activity, yesterday's high/low,
#                                                              US 2y yield, 10y-2y curve, VIX (FRED, key needed)
WARMUP = 480 if FEATURES == "fx1" else 420 if FEATURES in ("v2", "v3") else 100   # candles before the first decision
if FEATURES == "fx1" and os.environ.get("MARKET") != "forex":
    raise SystemExit("FEATURES=fx1 is for MARKET=forex")
if os.environ.get("MARKET") == "forex" and FEATURES == "v3":
    raise SystemExit("FEATURES=v3 uses buy/sell volume and funding, which forex does not have: use v2 with MARKET=forex")
# MIXED=1: the trading style is in the genes, evolution finds where the profit is.
# Two extra genes: candle size (one of MIX_INTERVALS) and market (spot long-only 0.1% fee, or futures
# long/short FUT_FEE). Children inherit the style; it mutates now and then; losing styles die out.
MIXED = os.environ.get("MIXED") == "1"
MIX_INTERVALS = os.environ.get("MIX_INTERVALS", "15m,1h,4h").split(",")
FUT_FEE = float(os.environ.get("FUT_FEE", "0.0005"))
RISK = float(os.environ.get("RISK", "1"))               # score = mean - RISK * std of daily return across coins
# Reward for good days (Abdullah 2026-12-09: "reward the brain for the days it makes a high profit").
# GOOD_DAY = daily return that counts as a good day (e.g. 0.01 = +1%); DAY_W = weight of the bonus.
# bonus = DAY_W * share of good days * log(1 + GOOD_DAY): with DAY_W=1 every good day counts double its threshold.
# Survival does NOT change: a brain still has to earn the rent overall and stay above the 35% drawdown.
GOOD_DAY = float(os.environ.get("GOOD_DAY", "0"))
DAY_W = float(os.environ.get("DAY_W", "1"))


def config():
    """settings a brain was born with: it must trade with the same ones"""
    return dict(interval=INTERVAL, fee=FEE, short=SHORT, short_dz=SHORT_DZ, features=FEATURES,
                min_return=MIN_RETURN, rent=RENT, hidden=",".join(map(str, HIDDEN)), assets=MARKET,
                good_day=GOOD_DAY, day_w=DAY_W)


def styles():
    """every (candle size, market) a MIXED brain can be born with"""
    return [(iv, m) for iv in MIX_INTERVALS for m in ("spot", "futures")]


def style_of(G):
    """(P, n+2) genomes -> index into styles() for every brain (last two genes)"""
    k = len(MIX_INTERVALS)
    iv = np.clip(np.floor((G[:, -2] + 1.5) / 3 * k), 0, k - 1).astype(int)
    return iv * 2 + (G[:, -1] > 0).astype(int)


def style_config(i):
    iv, m = styles()[i]
    return dict(interval=iv, fee=FUT_FEE if m == "futures" else FEE, short=m == "futures", short_dz=SHORT_DZ,
                features=FEATURES, min_return=MIN_RETURN, rent=RENT, market=m, hidden=",".join(map(str, HIDDEN)),
                assets=MARKET, good_day=GOOD_DAY, day_w=DAY_W)



# ---------------------------------------------------------------- telegram
# Set TELEGRAM_BOT_TOKEN (Railway variable, never in the code). Then send /start to the bot:
# the first chat that does becomes the owner (or set TELEGRAM_CHAT_ID yourself). Commands: /status
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
STATUS = {"text": "بدأ التشغيل"}


def _owner_file():
    return os.path.join(REPORTS, "telegram_owner.json")


def tg_owner():
    if os.environ.get("TELEGRAM_CHAT_ID"):
        return os.environ["TELEGRAM_CHAT_ID"]
    try:
        return json.load(open(_owner_file()))["chat_id"]
    except Exception:
        return None


def _tg_call(method, params, timeout=15):
    url = f"https://api.telegram.org/bot{TG_TOKEN}/{method}"
    data = urllib.parse.urlencode(params).encode()
    with urllib.request.urlopen(url, data=data, timeout=timeout) as r:
        return json.loads(r.read())


TG_VERBOSE = os.environ.get("TG_VERBOSE") == "1"        # 1 = also every run, attempt, extinction (old behaviour)


def tg(text, status=True, final=False):
    """send a message to the owner (silently skipped if Telegram is not set up).
    Only final results go out by default (final=True); progress details only with TG_VERBOSE=1."""
    if status:
        STATUS["text"] = text
    if not final and not TG_VERBOSE:
        return
    if not TG_TOKEN or not tg_owner():
        return
    try:
        _tg_call("sendMessage", {"chat_id": tg_owner(), "text": text[:4000]})
    except Exception as e:
        print("telegram error:", e)


def _tg_poll():
    offset = 0
    while True:
        try:
            res = _tg_call("getUpdates", {"offset": offset, "timeout": 50}, timeout=60)
            for u in res.get("result", []):
                offset = u["update_id"] + 1
                m = u.get("message") or {}
                chat, text = str(m.get("chat", {}).get("id", "")), (m.get("text") or "").strip()
                if not chat:
                    continue
                if tg_owner() is None and text.startswith("/start"):
                    os.makedirs(REPORTS, exist_ok=True)
                    json.dump({"chat_id": chat}, open(_owner_file(), "w"))
                    tg("🧬 أهلًا! صرت مالك darwin-brains.\nبوصلك كل جديد: الأجيال، الموت، الاختبار، والتداول الورقي.\n"
                       f"اكتب /status في أي وقت.\nمعرّف محادثتك (تحتاجه في RunPod): {chat}", status=False, final=True)
                elif chat == str(tg_owner()):
                    if text.startswith("/id"):
                        tg(f"معرّف محادثتك: {chat}", status=False, final=True)
                    else:
                        tg("📍 " + STATUS["text"], status=False, final=True)
        except Exception as e:
            print("telegram poll error:", e)
            time.sleep(10)


def tg_start():
    if TG_TOKEN:
        threading.Thread(target=_tg_poll, daemon=True).start()
        print("telegram: on" + ("" if tg_owner() else "  (send /start to the bot to claim it)"))


# ---------------------------------------------------------------- data
def ms(d):
    return int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def fetch_klines(symbol, start_ms, end_ms=None, limit=1000):
    rows, cur = [], start_ms
    while True:
        url = f"{API}?symbol={symbol}&interval={INTERVAL}&startTime={cur}&limit={limit}"
        if end_ms:
            url += f"&endTime={end_ms}"
        with urllib.request.urlopen(url, timeout=30) as r:
            batch = json.loads(r.read())
        if not batch:
            break
        rows += batch
        cur = batch[-1][0] + BAR_MS
        if len(batch) < limit or (end_ms and cur >= end_ms):
            break
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "ct", "qv", "n", "tb", "tq", "x"])
    df = df[KCOLS].astype(float)
    df["t"] = df["t"].astype("int64")
    df["ct"] = df["ct"].astype("int64")
    return df


def data_path(symbol):
    if symbol in FX_FEE:
        return f"{DATA}/FX_{symbol}_{INTERVAL}.csv"
    return f"{DATA}/{symbol}.csv" if INTERVAL == "1h" else f"{DATA}/{symbol}_{INTERVAL}.csv"


def fee_of(symbol, default=None):
    """trading cost per side: forex pairs have their own spread-based cost"""
    return FX_FEE.get(symbol, FEE if default is None else default)


def parse_bulk(raw):
    """one monthly zip from data.binance.vision -> DataFrame (t, o, h, l, c, v, ct) in ms"""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        txt = z.read(z.namelist()[0]).decode()
    rows = [r.split(",")[:10] for r in txt.strip().splitlines()]
    if rows and not rows[0][0].isdigit():               # some archives have a header row
        rows = rows[1:]
    df = pd.DataFrame(rows, columns=KCOLS).astype(float)
    for k in ("t", "ct"):                               # archives from 2025 use microseconds
        df[k] = np.where(df[k] > 1e14, df[k] // 1000, df[k]).astype("int64")
    return df


def _fetch_month(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return parse_bulk(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:                           # coin not listed yet that month
                return None
            if attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        time.sleep(2 * (attempt + 1))


def fetch_bulk(symbol, start_ms):
    """all full months from start_ms to last month, as zips, 8 months at a time (~10x faster)"""
    from concurrent.futures import ThreadPoolExecutor
    months = []
    m = pd.Timestamp(start_ms, unit="ms").to_period("M")
    last = (pd.Timestamp(NOW.replace(tzinfo=None)) - pd.DateOffset(months=1)).to_period("M")
    while m <= last:
        months.append(f"{BULK}/{symbol}/{INTERVAL}/{symbol}-{INTERVAL}-{m}.zip")
        m += 1
    with ThreadPoolExecutor(max_workers=8) as ex:
        parts = [p for p in ex.map(_fetch_month, months) if p is not None]   # map keeps month order
    return pd.concat(parts) if parts else pd.DataFrame(columns=KCOLS)


def old_any(path):
    """a data file that exists and has candles"""
    try:
        return os.path.getsize(path) > 100
    except OSError:
        return False


def cmd_download(a):
    if MIXED and not getattr(a, "_one", False):         # every candle size the genes can choose
        keep = INTERVAL
        for iv in MIX_INTERVALS:
            use_interval(iv); a._one = True
            cmd_download(a)
        a._one = False
        use_interval(keep)
        return
    os.makedirs(DATA, exist_ok=True)
    for s in a.coins:
        path = data_path(s)
        print(f"downloading {s} {INTERVAL} ...", end=" ", flush=True)
        try:
            old = pd.read_csv(path) if os.path.exists(path) else None
            if old is not None and "tb" in old.columns:  # refresh: keep old candles, fetch only new ones
                start = int(old.t.iloc[-1]) + BAR_MS
            else:                                       # new, or an old file without buy/sell volume
                old, start = None, ms(TRAIN_START)
            if s in FX_FEE and old_any(path) and os.environ.get("FX_OFFLINE") == "1":
                print("using the data fetched by GitHub Actions (branch fx-data), no Dukascopy call")
                continue
            h1 = f"{DATA}/FX_{s}_1h.csv"
            if s in FX_FEE and BAR_MIN > 60 and old_any(h1):   # 2h/4h: built from the 1h candles, no new download
                df = fx_resample(pd.read_csv(h1))
                df.to_csv(path, index=False)
                print(f"{len(df)} candles (from the 1h file)")
                continue
            if s in FX_FEE:                             # forex: Dukascopy
                holes = missing_months(old) if old is not None and BAR_MIN >= 60 else []
                if holes:
                    print(f"{s}: filling {len(holes)} missing months", flush=True)
                bulk, new = None, fetch_fx(s, start, holes)
            else:
                bulk = fetch_bulk(s, start) if (NOW.timestamp() * 1000 - start) > 40 * 86400_000 else None
                if bulk is not None and len(bulk):
                    start = int(bulk.t.iloc[-1]) + BAR_MS
                new = fetch_klines(s, start, ms(TEST_END))
            df = pd.concat([x for x in (old, bulk, new) if x is not None and len(x)])
            df = df.drop_duplicates("t").sort_values("t")
            df = df[df.ct < time.time() * 1000]
            df.to_csv(path, index=False)
            print(f"{len(df)} candles" + (f", last close {df.c.iloc[-1]:g}" if s in FX_FEE and len(df) else ""))
        except Exception as e:
            print("failed:", e)
    if FEATURES == "fx1" and not getattr(a, "_fred", False):
        a._fred = True
        download_fred()
    if FEATURES == "v3" and MARKET != "forex" and not getattr(a, "_fund", False):
        a._fund = True                                  # funding does not depend on the candle size
        for s in a.coins:
            print(f"downloading {s} futures funding ...", end=" ", flush=True)
            try:
                print(f"{len(download_funding(s))} funding times")
            except Exception as e:
                print("failed (the input will be 0):", e)


# ---------------------------------------------------------------- forex data (Dukascopy, free, no key)
DUKA = "https://datafeed.dukascopy.com/datafeed"


def parse_duka(raw, base_ms, point):
    """LZMA-compressed candles: big-endian rows of (seconds from base, open, close, low, high as int, volume float)"""
    import lzma, struct
    if not raw:
        return pd.DataFrame(columns=["t", "o", "h", "l", "c", "v"])
    data = lzma.decompress(raw)
    rows = list(struct.iter_unpack(">5if", data[: len(data) // 24 * 24]))
    a = np.array([r[:5] for r in rows], dtype=np.float64)
    v = np.array([r[5] for r in rows], dtype=np.float64)
    return pd.DataFrame(dict(t=(base_ms + a[:, 0] * 1000).astype("int64"), o=a[:, 1] / point, h=a[:, 4] / point,
                             l=a[:, 3] / point, c=a[:, 2] / point, v=v))


def _duka_get(url, deadline=None):
    for attempt in range(4):
        if deadline and time.time() > deadline:          # the whole download ran out of time: give up fast
            return None
        try:                                            # a browser-like agent: the feed throttles bare scripts
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (darwin-brains research)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
        except Exception:
            pass
        time.sleep(1 + 2 * attempt)
    return None                                         # gave up on this file; the caller counts it


def missing_months(df):
    """months between TRAIN_START and last month that have no candle at all (holes left by failed downloads)"""
    have = set(pd.to_datetime(df.t, unit="ms").dt.to_period("M"))
    last = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M") - 1
    return [m for m in pd.period_range(pd.Timestamp(ms(TRAIN_START), unit="ms").to_period("M"), last, freq="M")
            if m not in have]


def fetch_fx(symbol, start_ms, holes=()):
    """candles of one forex pair from start_ms to now at INTERVAL (hour files for >= 1h, minute files below);
    holes: older months to fetch again (hour files only)"""
    from concurrent.futures import ThreadPoolExecutor
    point, jobs = FX_POINT[symbol], []
    start = pd.Timestamp(start_ms, unit="ms")
    end = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if BAR_MIN >= 60:
        for m in holes:
            jobs.append((f"{DUKA}/{symbol}/{m.year}/{m.month - 1:02d}/BID_candles_hour_1.bi5",
                         int(pd.Timestamp(m.start_time).timestamp() * 1000)))
        m = start.to_period("M")
        while m <= end.to_period("M"):
            base = int(pd.Timestamp(m.start_time).timestamp() * 1000)
            jobs.append((f"{DUKA}/{symbol}/{m.year}/{m.month - 1:02d}/BID_candles_hour_1.bi5", base))
            m += 1
    else:
        d = start.normalize()
        while d <= end:
            if d.weekday() != 5:                           # Saturday: the market is closed
                base = int(d.timestamp() * 1000)
                jobs.append((f"{DUKA}/{symbol}/{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5", base))
            d += pd.Timedelta(days=1)
    t0 = time.time()
    deadline = t0 + float(os.environ.get("FX_DL_MAX_MIN", "45")) * 60   # a stuck feed must not burn the GPU hours
    done, lock = [0, 0], threading.Lock()
    print(f"{symbol}: fetching {len(jobs)} Dukascopy files", flush=True)
    def one(j):
        raw = _duka_get(j[0], deadline)
        out = None
        if raw is not None:
            try:
                out = parse_duka(raw, j[1], point)
            except Exception:
                out = None
        with lock:
            done[0] += 1; done[1] += out is None
            if done[0] % 500 == 0:
                print(f"{symbol}: {done[0]}/{len(jobs)} files, {done[1]} bad, {time.time() - t0:.0f}s", flush=True)
        return out
    threads = int(os.environ.get("FX_THREADS", "3"))      # the feed throttles many parallel requests
    with ThreadPoolExecutor(max_workers=threads) as ex:
        got = list(ex.map(one, jobs))
    for again in (1, 2):                                # files that failed get two more, slower, chances
        miss = [i for i, p in enumerate(got) if p is None]
        if not miss or time.time() > deadline:
            break
        time.sleep(10 * again)
        print(f"{symbol}: retrying {len(miss)} files (pass {again + 1})", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, threads // 2)) as ex:
            for i, p in zip(miss, ex.map(one, [jobs[i] for i in miss])):
                got[i] = p
    print(f"{symbol}: {len(jobs)} files in {time.time() - t0:.0f}s", flush=True)
    bad = sum(p is None for p in got)
    if bad:
        print(f"{symbol}: {bad} of {len(jobs)} files could not be read", flush=True)
    if bad > len(jobs) * 0.2:
        raise RuntimeError(f"too many missing files ({bad}/{len(jobs)})")
    parts = [p for p in got if p is not None]
    df = pd.concat([p for p in parts if len(p)]) if any(len(p) for p in parts) else pd.DataFrame(columns=["t", "o", "h", "l", "c", "v"])
    return fx_scale(symbol, fx_resample(df))


def fx_scale(symbol, df):
    """make sure prices are in real units (guards against a wrong point size in the archive)"""
    if df.empty or symbol not in FX_RANGE:
        return df
    lo, hi = FX_RANGE[symbol]
    med = float(df.c.median())
    for f in (1, 10, 100, 1000, 0.1, 0.01, 0.001):
        if lo <= med * f <= hi:
            if f != 1:
                print(f"{symbol}: prices rescaled x{f:g} (median {med:g})", flush=True)
                for k in ("o", "h", "l", "c"):
                    df[k] = df[k] * f
                df["qv"] = df.v * df.c
            return df
    raise ValueError(f"{symbol}: prices look wrong (median {med:g}), not using them")


def fx_resample(df):
    """1-minute or 1-hour candles -> INTERVAL candles; flat zero-volume filler candles (closed market) dropped"""
    df = df[df.v > 0]
    if df.empty:
        return pd.DataFrame(columns=KCOLS)
    g = (df.t // BAR_MS) * BAR_MS
    out = df.groupby(g).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"))
    out = out.reset_index().rename(columns={"index": "t"})
    out.columns = ["t", "o", "h", "l", "c", "v"]
    out["ct"] = out.t + BAR_MS - 1
    out["qv"], out["n"], out["tb"] = out.v * out.c, 1.0, out.v / 2   # forex has no buy/sell split: neutral
    return out[KCOLS]


def fund_path(symbol):
    return f"{DATA}/{symbol}_funding.csv"


def _parse_funding(raw):
    """monthly fundingRate zip -> DataFrame (t ms, rate)"""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        txt = z.read(z.namelist()[0]).decode()
    rows = [r.split(",") for r in txt.strip().splitlines()]
    rows = [r for r in rows if r and r[0].isdigit()]    # skip the header
    return pd.DataFrame(dict(t=[int(r[0]) for r in rows], rate=[float(r[-1]) for r in rows]))


def download_funding(symbol):
    """futures funding rate history: monthly zips + the latest from the futures API (if reachable)"""
    from concurrent.futures import ThreadPoolExecutor
    path = fund_path(symbol)
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["t", "rate"])
    m = (pd.Timestamp(int(old.t.iloc[-1]), unit="ms") if len(old) else pd.Timestamp(TRAIN_START)).to_period("M")
    last = (pd.Timestamp(NOW.replace(tzinfo=None)) - pd.DateOffset(months=1)).to_period("M")
    urls = []
    while m <= last:
        urls.append(f"{FUND_BULK}/{symbol}/{symbol}-fundingRate-{m}.zip")
        m += 1

    def get(u):
        try:
            with urllib.request.urlopen(u, timeout=60) as r:
                return _parse_funding(r.read())
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=8) as ex:
        parts = [p for p in ex.map(get, urls) if p is not None]
    parts = [old] + parts
    try:
        parts.append(fetch_funding_live(symbol, int(max(p.t.max() for p in parts if len(p)) if any(len(p) for p in parts)
                                                    else ms(TRAIN_START))))
    except Exception:
        pass                                            # futures API blocked here: monthly files only
    df = pd.concat([p for p in parts if len(p)]).drop_duplicates("t").sort_values("t")
    df.to_csv(path, index=False)
    return df


def fetch_funding_live(symbol, start_ms=None):
    url = f"{FUND_API}?symbol={symbol}&limit=1000" + (f"&startTime={start_ms}" if start_ms else "")
    with urllib.request.urlopen(url, timeout=30) as r:
        rows = json.loads(r.read())
    return pd.DataFrame(dict(t=[int(x["fundingTime"]) for x in rows], rate=[float(x["fundingRate"]) for x in rows]))


def load_funding(symbol):
    return pd.read_csv(fund_path(symbol)) if os.path.exists(fund_path(symbol)) else None


def load(symbol, start, end):
    df = pd.read_csv(data_path(symbol))
    return df[(df.t >= ms(start) - (WARMUP + 100) * BAR_MS) & (df.t < ms(end))].reset_index(drop=True)


# ---------------------------------------------------------------- features
def features(df, btc=None, fund=None):
    """btc: market table (t, c = BTC close; v3 also eth, breadth). fund: funding history (t, rate), v3 only.
    Every input at candle i only uses candles <= i (no look-ahead, tested)."""
    c, v = df.c, df.v.clip(lower=1e-9)
    lr = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for k in (1, 4, 12, 24, 72):
        f[f"r{k}"] = np.log(c / c.shift(k)) / (BAR_VOL * np.sqrt(k))
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    f["rsi"] = (100 - 100 / (1 + up / dn.replace(0, 1e-12)) - 50) / 25
    f["ema"] = (c.ewm(span=9).mean() / c.ewm(span=21).mean() - 1) / BAR_VOL
    f["sma100"] = (c / c.rolling(100).mean() - 1) / (5 * BAR_VOL)
    f["vol"] = lr.rolling(24).std() / BAR_VOL - 1
    lv = np.log(v)
    f["volz"] = (lv - lv.rolling(72).mean()) / lv.rolling(72).std().replace(0, 1)
    hr = (df.t // 3600_000) % 24
    f["hs"], f["hc"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    if FEATURES in ("v2", "v3", "fx1"):
        f["r288"] = np.log(c / c.shift(288)) / (BAR_VOL * np.sqrt(288))          # the big trend
        f["sma400"] = (c / c.rolling(400).mean() - 1) / (10 * BAR_VOL)
        b = (btc if btc is not None else df)[["t", "c"]]
        bc = pd.Series(df.t.map(dict(zip(b.t, b.c))).to_numpy(), index=df.index).ffill()
        f["btc24"] = np.log(bc / bc.shift(24)) / (BAR_VOL * np.sqrt(24))          # what the whole market does
        f["btc288"] = np.log(bc / bc.shift(288)) / (BAR_VOL * np.sqrt(288))
    if FEATURES == "v3":
        if "tb" not in df.columns:
            raise SystemExit("FEATURES=v3 needs buy/sell volume: run  python evo.py download  again")
        vv, tb = df.v.clip(lower=1e-12), df.tb
        f["buy1"] = (tb / vv - 0.5) * 4                                           # buy vs sell pressure, now
        f["buy12"] = (tb.rolling(12).sum() / vv.rolling(12).sum() - 0.5) * 8      # ... over 12 candles
        ats = np.log((df.qv / df.n.clip(lower=1)).clip(lower=1e-9))               # average trade size in $
        f["whale"] = (ats - ats.rolling(288).mean()) / ats.rolling(288).std().replace(0, 1)
        lq = np.log(df.qv.clip(lower=1e-9))                                       # liquidity: $ traded
        f["liq"] = (lq - lq.rolling(288).mean()) / lq.rolling(288).std().replace(0, 1)
        b = btc if btc is not None else pd.DataFrame(dict(t=df.t, c=df.c, eth=df.c, breadth=0.0))
        m = df[["t"]].merge(b, on="t", how="left").ffill()
        f["eth24"] = np.log(m.eth / m.eth.shift(24)).to_numpy() / (BAR_VOL * np.sqrt(24))
        f["breadth"] = m.breadth.to_numpy() * 2                                   # how many coins are rising
        f["vsbtc"] = f["r24"] - f["btc24"]                                        # stronger or weaker than BTC
        if fund is not None and len(fund):
            fr = pd.merge_asof(df[["t"]], fund.sort_values("t")[["t", "rate"]].astype({"t": "int64"}),
                               on="t", direction="backward").rate
            f["fund"] = (fr.fillna(0) * 1e4).to_numpy()                           # 1 = 0.01% per 8 h (normal)
        else:
            f["fund"] = 0.0
    if FEATURES == "fx1":
        fx_inputs(f, df, btc)
    X = f.clip(-5, 5).to_numpy(np.float32)
    nxt = (c.shift(-1) / c - 1).to_numpy(np.float32)   # return of the NEXT bar
    ok = ~np.isnan(X).any(1) & ~np.isnan(nxt)
    ok[:WARMUP] = False
    return X, nxt, ok


N_FEAT = {"v2": 16, "v3": 24, "fx1": 29}.get(FEATURES, 12)


# ---------------------------------------------------------------- brains
def shapes():
    dims = (N_FEAT,) + HIDDEN + (1,)
    return [(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]


def genome_size():
    return sum(i * o + o for i, o in shapes()) + (2 if MIXED else 0)    # MIXED: + candle-size gene + market gene


def random_brains(rng, pop):
    """new random brains; each layer scaled to its width so big brains do not start saturated"""
    parts = []
    for i, o in shapes():
        sd = min(0.5, 1.5 / math.sqrt(i))
        parts += [rng.normal(0, sd, (pop, i * o)), rng.normal(0, 0.5, (pop, o))]
    if MIXED:
        parts.append(np.zeros((pop, 2)))
    return np.concatenate(parts, 1).astype(np.float32)


def n_weights():
    return sum(i * o + o for i, o in shapes())


def complexity(G):
    """mean squared weight of every brain (REG penalty)"""
    return (G[:, :n_weights()].astype(np.float64) ** 2).mean(1)


def unpack(G):
    """G: (P, n) -> list of (W (P,i,o), b (P,o))"""
    out, k = [], 0
    for i, o in shapes():
        W = G[:, k:k + i * o].reshape(-1, i, o); k += i * o
        b = G[:, k:k + o]; k += o
        out.append((W, b))
    return out


def think(G, X, short=None):
    """returns positions (P, T): 1 = holding the coin, 0 = in cash, -1 = short (only with SHORT=1)"""
    h = X[None]                                         # (1,T,F)
    layers = unpack(G)
    for j, (W, b) in enumerate(layers):
        h = np.matmul(h, W)                              # in-place ops keep memory low on small servers
        h += b[:, None]
        if j < len(layers) - 1:
            np.tanh(h, out=h)
    return decide(h[..., 0], SHORT if short is None else short)


def decide(out, short=None):
    """network output -> position. Long-only: > 0 = hold. SHORT: > dz long, < -dz short, else cash"""
    if SHORT if short is None else short:
        return ((out > SHORT_DZ).astype(np.float32) - (out < -SHORT_DZ).astype(np.float32))
    return (out > 0).astype(np.float32)


def pnl_bars(pos, nxt, fee=None):
    """log-growth contribution of every bar, fees included. (P,T)"""
    chg = np.abs(np.diff(pos, axis=1, prepend=0))
    return np.log1p(pos * nxt) + chg * np.log1p(-(FEE if fee is None else fee))


# ---------------------------------------------------------------- evolution
def prep_mixed(coins, final=False):
    """MIXED: training sets for every style {style index: sets}; spot and futures share the candles"""
    out, keep = {}, INTERVAL
    for iv in MIX_INTERVALS:
        use_interval(iv)
        base = prep_train(coins, final, allow_empty=True)
        if not base:
            print(f"no {iv} data: brains born with {iv} candles die in this session", flush=True)
            continue
        for i, (siv, m) in enumerate(styles()):
            if siv == iv:
                c = style_config(i)
                out[i] = [dict(d, fee=fee_of(d["sym"], c["fee"]) if MARKET == "forex" else c["fee"],
                               short=c["short"], bpd=BARS_PER_DAY) for d in base]
    use_interval(keep)
    if not out:
        sys.exit("no data for any candle size. run:  python evo.py download")
    return out


FRED_SERIES = {"DGS2": "us2y", "DGS10": "us10y", "VIXCLS": "vix"}   # daily, from FRED (free key: FRED_API_KEY)


def fred_path(sid):
    return f"{DATA}/FRED_{sid}.csv"


def download_fred():
    """US 2y / 10y yields and VIX, daily since 2019. The key is read from the env and never printed."""
    key = os.environ.get("FRED_API_KEY", "")
    if not key:
        raise SystemExit("FEATURES=fx1 needs FRED_API_KEY (free key, set it in RunPod secrets / Railway variables)")
    os.makedirs(DATA, exist_ok=True)
    for sid in FRED_SERIES:
        url = (f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&api_key={key}"
               f"&file_type=json&observation_start=2019-01-01")
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                obs = json.loads(r.read())["observations"]
        except urllib.error.HTTPError as e:
            raise SystemExit(f"FRED {sid}: HTTP {e.code} (check FRED_API_KEY)") from None
        except Exception as e:
            raise SystemExit(f"FRED {sid}: download failed ({type(e).__name__})") from None
        df = pd.DataFrame([(o["date"], o["value"]) for o in obs if o["value"] not in (".", "")], columns=["date", "v"])
        df.to_csv(fred_path(sid), index=False)
        print(f"FRED {sid}: {len(df)} days, last {df.date.iloc[-1]} = {df.v.iloc[-1]}", flush=True)


def fred_on(t_ms):
    """FRED values known at each candle time. A day's value is used from the NEXT day on (no look-ahead)."""
    out = pd.DataFrame(dict(t=np.asarray(t_ms, dtype="int64")))
    for sid, name in FRED_SERIES.items():
        p = fred_path(sid)
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}: run  python evo.py download  with FRED_API_KEY set")
        d = pd.read_csv(p)
        d["t"] = (pd.to_datetime(d.date) + pd.Timedelta(days=1)).values.astype("datetime64[ms]").astype("int64")  # known next day
        out = pd.merge_asof(out.sort_values("t"), d[["t", "v"]].rename(columns={"v": name}).sort_values("t"),
                            on="t", direction="backward")
    return out


def fx_market(dfs):
    """forex market table: close of every instrument on one time axis + FRED values"""
    closes = pd.concat({s: d.set_index("t").c for s, d in dfs.items()}, axis=1).sort_index().ffill()
    m = closes.reset_index().rename(columns={"index": "t"})
    m["c"] = m[REF] if REF in m else m.iloc[:, 1]
    fr = fred_on(m.t)
    return m.merge(fr, on="t", how="left")


def fx_inputs(f, df, mkt):
    """forex drivers beyond price (13 inputs). mkt: fx_market() table. Only data known at the candle."""
    t = pd.to_datetime(df.t, unit="ms")
    dow = t.dt.dayofweek
    f["dows"], f["dowc"] = np.sin(2 * np.pi * dow / 7).to_numpy(), np.cos(2 * np.pi * dow / 7).to_numpy()
    hr = t.dt.hour
    f["asia"] = ((hr >= 0) & (hr < 7)).astype(float).to_numpy()                 # Tokyo session (UTC)
    f["overlap"] = ((hr >= 13) & (hr < 16)).astype(float).to_numpy()           # London + New York together
    m = df[["t"]].merge(mkt, on="t", how="left").ffill()
    k = 24
    def r(col):
        return (np.log(m[col] / m[col].shift(k)) / (BAR_VOL * np.sqrt(k))).to_numpy() if col in m else 0.0
    f["usd"] = (-np.nan_to_num(r("EURUSD")) - np.nan_to_num(r("GBPUSD")) + np.nan_to_num(r("USDJPY"))) / 3
    f["jpy"] = -(np.nan_to_num(r("USDJPY")) + np.nan_to_num(r("EURJPY")) + np.nan_to_num(r("GBPJPY"))) / 3
    f["gold"] = r("XAUUSD") if "XAUUSD" in m else 0.0
    a = np.log(df.c).diff().abs()
    f["unusual"] = (a.rolling(4).mean() / a.rolling(480).mean().replace(0, np.nan) - 1).to_numpy()
    day = df.t // 86_400_000
    hi, lo = df.h.groupby(day).max(), df.l.groupby(day).min()
    ph, pl = day.map(hi.shift(1)), day.map(lo.shift(1))                       # yesterday's high / low
    f["pdh"] = ((df.c - ph) / (df.c * 10 * BAR_VOL)).to_numpy()
    f["pdl"] = ((df.c - pl) / (df.c * 10 * BAR_VOL)).to_numpy()
    us2y, us10y, vix = (pd.to_numeric(m[c], errors="coerce") for c in ("us2y", "us10y", "vix"))
    f["us2y"] = (us2y - us2y.shift(5 * 24 * 60 // BAR_MIN)).to_numpy() * 5    # yield change over ~5 days
    f["curve"] = (us10y - us2y).to_numpy()                                    # 10y - 2y (recession signal)
    f["vix"] = ((vix - 20) / 10).to_numpy()


def market_table(dfs):
    """the whole market on one time axis: t, c (BTC close), eth (ETH close), breadth (-1..1: how many of
    the coins rose over the last 24 candles). dfs: {symbol: candles}"""
    closes = pd.concat({s: d.set_index("t").c for s, d in dfs.items()}, axis=1).sort_index()
    up = np.sign(np.log(closes / closes.shift(24)))
    out = pd.DataFrame(index=closes.index)
    out["c"] = closes[REF] if REF in closes else closes.iloc[:, 0]
    second = "GBPUSD" if MARKET == "forex" else "ETHUSDT"
    out["eth"] = closes[second] if second in closes else out["c"]
    out["breadth"] = up.mean(axis=1)                    # NaN coins (not listed yet) are left out
    return out.reset_index().rename(columns={"index": "t"})


def _btc(start, end, coins=None):
    """market inputs (FEATURES v2/v3): BTC close, and for v3 ETH + market breadth of all coins"""
    if FEATURES not in ("v2", "v3", "fx1") or not os.path.exists(data_path(REF)):
        return None
    if FEATURES == "fx1":
        return fx_market({s: load(s, start, end) for s in (coins or COINS) if os.path.exists(data_path(s))})
    if FEATURES == "v2":
        return load(REF, start, end)[["t", "c"]]
    return market_table({s: load(s, start, end) for s in (coins or COINS) if os.path.exists(data_path(s))})


def prep_train(coins, final=False, allow_empty=False):
    sets = []
    end = TEST_END if final else TRAIN_END
    btc = _btc(TRAIN_START, end, coins)
    for s in coins:
        if not os.path.exists(data_path(s)):
            continue
        df = load(s, TRAIN_START, end)
        X, nxt, ok = features(df, btc, load_funding(s) if FEATURES == "v3" else None)
        month = pd.to_datetime(df.t, unit="ms").dt.to_period("M").astype(str)
        mid = pd.factorize(month)[0]
        held = (mid % 4 == 3)                            # every 4th month is held out (interleaved)
        sets.append(dict(sym=s, X=X, nxt=np.nan_to_num(nxt), tr=ok & ~held, va=ok & held))
        if MARKET == "forex":
            sets[-1]["fee"] = fee_of(s)                     # each pair has its own spread
    if not sets and not allow_empty:
        sys.exit("no data. run:  python evo.py download")
    return sets


def _coin_score(d, G, key):
    """daily mean log-return and max drawdown of every brain on one coin"""
    # brains are evaluated in small batches so memory stays low
    ps, trades = [], []
    for i in range(0, len(G), 25):
        pos = think(G[i:i + 25], d["X"], d.get("short"))
        ps.append(pnl_bars(pos, d["nxt"], d.get("fee"))[:, d[key]])
        trades.append(np.abs(np.diff(pos, axis=1, prepend=0))[:, d[key]].sum(1))
    p = np.concatenate(ps)
    eq = np.cumsum(p, 1)
    dd = 1 - np.exp((eq - np.maximum.accumulate(np.maximum(eq, 0), 1)).min(1))
    bpd = d.get("bpd", BARS_PER_DAY)
    days = p.shape[1] / bpd
    return p.sum(1) / days, dd, np.concatenate(trades) / days, good_days(p, bpd)


def good_days(p, bpd):
    """share of days (blocks of bpd candles) whose log-return beats GOOD_DAY; zeros when GOOD_DAY is off"""
    n = int(p.shape[1] // max(1, int(round(bpd))))
    if not GOOD_DAY or n == 0:
        return np.zeros(p.shape[0])
    b = int(round(bpd))
    day = p[:, :n * b].reshape(p.shape[0], n, b).sum(2)
    return (day > math.log1p(GOOD_DAY)).mean(1)


# ---- GPU backend (PyTorch). Used automatically when a CUDA GPU is present (RunPod), or BACKEND=torch.
_TORCH = None


def torch_backend():
    global _TORCH
    if _TORCH is None:
        _TORCH = False
        want = os.environ.get("BACKEND", "auto")
        if want in ("auto", "torch"):
            try:
                import torch
                if want == "torch" or torch.cuda.is_available():
                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    _TORCH = (torch, dev)
                    print(f"backend: torch on {dev}"
                          + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""), flush=True)
            except ImportError:
                pass
    return _TORCH


def _coin_score_torch(d, G, key):
    torch, dev = _TORCH
    if "_t" not in d:                                   # data goes to the GPU once
        d["_t"] = dict(X=torch.as_tensor(d["X"], device=dev), nxt=torch.as_tensor(d["nxt"], device=dev),
                       tr=torch.as_tensor(d["tr"], device=dev), va=torch.as_tensor(d["va"], device=dev))
    t = d["_t"]
    X, nxt, m = t["X"], t["nxt"], t[key]
    T = X.shape[0]
    chunk = max(1, int(3e8 // (T * HIDDEN[0])))          # brains per batch, sized to fit GPU memory
    Gt = torch.as_tensor(G, device=dev)
    fee = math.log1p(-d.get("fee", FEE))
    short = d.get("short", SHORT)
    bpd = d.get("bpd", BARS_PER_DAY)
    pers, dds, acts, goods = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(G), chunk):
            layers = unpack(Gt[i:i + chunk])
            h = X[None]
            for j, (W, b) in enumerate(layers):
                h = torch.matmul(h, W) + b[:, None]
                if j < len(layers) - 1:
                    h = torch.tanh(h)
            o = h[..., 0]
            pos = ((o > SHORT_DZ).float() - (o < -SHORT_DZ).float()) if short else (o > 0).float()
            chg = torch.abs(torch.diff(pos, dim=1, prepend=torch.zeros_like(pos[:, :1])))
            p = (torch.log1p(pos * nxt) + chg * fee)[:, m].double()
            eq = torch.cumsum(p, 1)
            peak = torch.cummax(torch.clamp(eq, min=0), 1).values
            dds.append((1 - torch.exp((eq - peak).min(1).values)).cpu().numpy())
            pers.append((p.sum(1) / (p.shape[1] / bpd)).cpu().numpy())
            acts.append((chg[:, m].sum(1) / (p.shape[1] / bpd)).cpu().numpy())
            b = int(round(bpd)); n = p.shape[1] // max(1, b)
            if GOOD_DAY and n:
                day = p[:, :n * b].reshape(p.shape[0], n, b).sum(2)
                goods.append((day > math.log1p(GOOD_DAY)).double().mean(1).cpu().numpy())
            else:
                goods.append(np.zeros(p.shape[0]))
    return np.concatenate(pers), np.concatenate(dds), np.concatenate(acts), np.concatenate(goods)


_SETS, _POOL = None, None


def _worker(args):
    i, G, key = args
    return _coin_score(_SETS[i], G, key)


def start_pool(sets):
    """one process per coin (up to the CPU count); workers inherit the data via fork"""
    global _SETS, _POOL
    _SETS = sets
    if torch_backend():                                 # the GPU does the parallel work
        return
    n = min(len(sets), int(os.environ.get("WORKERS", os.cpu_count() or 1)))
    if n > 1 and "fork" in mp.get_all_start_methods():
        _POOL = mp.get_context("fork").Pool(n)
        print(f"parallel: {n} worker processes", flush=True)


def stop_pool():
    global _SETS, _POOL
    if _POOL:
        _POOL.close(); _POOL.join()
    _SETS, _POOL = None, None


MIN_TRADES_DAY = float(os.environ.get("MIN_TRADES_DAY", "0.05"))   # a brain that never trades is not skilled, just idle
LAST_ACTIVITY = None                                    # trades per day per brain (mean over coins) of the last score()


def score(G, sets, key):
    """per coin: daily mean log-return and max drawdown -> robust score: mean - RISK * std across coins.
    MIXED: sets is {style index: sets}, every brain is scored with the style in its genes."""
    global LAST_ACTIVITY
    if isinstance(sets, dict):
        st = style_of(G)
        fit, per, dd, act = np.zeros(len(G)), None, np.zeros(len(G)), np.zeros(len(G))
        ncoin = len(next(iter(sets.values())))
        for i in np.unique(st):
            idx = np.where(st == i)[0]
            if int(i) not in sets:                      # a style without data this session: these brains die
                per = np.zeros((len(G), ncoin)) if per is None else per
                fit[idx], per[idx], dd[idx], act[idx] = -1.0, -1.0, 1.0, 0.0
                continue
            f, p, d = score(G[idx], sets[int(i)], key)
            per = np.zeros((len(G), p.shape[1])) if per is None else per
            fit[idx], per[idx], dd[idx], act[idx] = f, p, d, LAST_ACTIVITY
        LAST_ACTIVITY = act
        return fit, per, dd
    if torch_backend():
        res = [_coin_score_torch(d, G, key) for d in sets]
    elif _POOL is not None and sets is _SETS:
        res = _POOL.map(_worker, [(i, G, key) for i in range(len(sets))])
    else:
        res = [_coin_score(d, G, key) for d in sets]
    per = np.stack([r[0] for r in res], 1)               # (P, coins)
    dds = np.stack([r[1] for r in res], 1)
    LAST_ACTIVITY = np.stack([r[2] for r in res], 1).mean(1)
    fit = per.mean(1) - RISK * per.std(1)
    if GOOD_DAY:                                        # reward the days with a high profit
        fit = fit + DAY_W * np.stack([r[3] for r in res], 1).mean(1) * math.log1p(GOOD_DAY)
    return fit, per, dds.max(1)


# ---------------------------------------------------------------- survival
# Rule #1: a brain that loses money, or whose account falls more than MAX_DD on any coin, DIES.
# Survivors breed. Children inherit from survivors AND are pushed away from what the dead did
# (direction = survivors' average brain - dead brains' average brain): every death teaches the next generation.
MAX_DD = 0.35


def rent_per_day(sets):
    """the compute bill spread over the training days: a brain must earn this on top of fees to live"""
    if isinstance(sets, dict):
        sets = next(iter(sets.values()))
    days = np.mean([d["tr"].sum() / d.get("bpd", BARS_PER_DAY) for d in sets])
    rent = math.log1p(RENT / 1000) / days if RENT > 0 else 0.0
    return max(rent, math.log1p(MIN_RETURN) / 365)       # MIN_RETURN: a brain must earn this much a year to live


def seed_brains():
    """SEED_BRAINS=brains/latest.npy,brains/candidate_1.npy: the first generation are their children
    (small mutations) instead of random brains. None = random start."""
    paths = [p.strip() for p in os.environ.get("SEED_BRAINS", "").split(",") if p.strip()]
    found = [np.load(p if os.path.isabs(p) else os.path.join(CODE, p)).astype(np.float32)
             for p in paths if os.path.exists(p if os.path.isabs(p) else os.path.join(CODE, p))]
    return np.stack(found) if found else None


def seeds_saw_exam():
    """True if a seed brain was re-trained on all data (so it has seen the exam months)"""
    for p in [p.strip() for p in os.environ.get("SEED_BRAINS", "").split(",") if p.strip()]:
        meta = os.path.join(CODE, p.replace(".npy", ".json"))
        if p.endswith("_exam.npy"):
            continue
        try:
            if json.load(open(meta)).get("retrained_on_all_data", True):
                return True
        except Exception:
            return True
    return False


def _save_ckpt(path, **st):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **{k: (np.array(json.dumps(v)) if k in ("rng", "best_meta") else v) for k, v in st.items()})
    os.replace(tmp, path)                               # atomic: a crash never leaves half a checkpoint


def evolve_run(sets, run, gens, pop, patience, rng, log, ckpt=None):
    """ckpt: file path. The run saves itself every 50 generations and resumes from there after a restart."""
    n = genome_size()
    rent = rent_per_day(sets)
    if ckpt and os.path.exists(ckpt):
        z = np.load(ckpt)
        meta = json.loads(str(z["best_meta"]))
        if meta.get("done"):
            print(f"run {run}: already finished before the restart (checkpoint)", flush=True)
            return dict(val=meta["val"], g=z["best_g"], gen=meta["gen"])
        rng.bit_generator.state = json.loads(str(z["rng"]))
        G, lesson = z["G"], z["lesson"]
        sigma, best_train, total_dead, extinct_for, start = (float(z["sigma"]), float(z["best_train"]),
                                                             int(z["total_dead"]), int(z["extinct_for"]), int(z["gen"]))
        best = dict(val=meta["val"], g=(z["best_g"] if meta["gen"] else None), gen=meta["gen"])
        lr = 0.5
        print(f"run {run}: resumed from checkpoint at gen {start}", flush=True)
        tg(f"♻️ الجولة {run} كمّلت من نقطة الحفظ عند الجيل {start} بدل ما تبدأ من الصفر")
        return _evolve_loop(sets, run, gens, pop, patience, rng, log, ckpt, n, rent, G, sigma, lesson, lr, best,
                            best_train, total_dead, extinct_for, start)
    seeds = seed_brains()
    if seeds is not None:                               # continue from brains that already succeeded
        G = seeds[rng.integers(len(seeds), size=pop)] + rng.normal(0, 0.05, (pop, n)).astype(np.float32)
        G[:len(seeds)] = seeds[:pop]                    # the parents themselves compete too
        G = G.astype(np.float32)
    else:
        G = random_brains(rng, pop)
    if MIXED and (seeds is None or seeds.shape[1] != n):  # every style gets an equal start
        G[:, -2] = rng.uniform(-1.5, 1.5, pop)
        G[:, -1] = rng.uniform(-1, 1, pop)
    sigma, lesson, lr = 0.1, np.zeros(n, np.float32), 0.5
    best = dict(val=-np.inf, g=None, gen=0)
    return _evolve_loop(sets, run, gens, pop, patience, rng, log, ckpt, n, rent, G, sigma, lesson, lr, best,
                        -np.inf, 0, 0, 1)


def _evolve_loop(sets, run, gens, pop, patience, rng, log, ckpt, n, rent, G, sigma, lesson, lr, best,
                 best_train, total_dead, extinct_for, start):
    def save(next_gen, done=False):
        if ckpt:
            os.makedirs(os.path.dirname(ckpt), exist_ok=True)
            _save_ckpt(ckpt, G=G, lesson=lesson, sigma=sigma, best_train=best_train, total_dead=total_dead,
                       extinct_for=extinct_for, gen=next_gen, rng=rng.bit_generator.state,
                       best_g=(best["g"] if best["g"] is not None else np.zeros(n, np.float32)),
                       best_meta=dict(val=float(best["val"]), gen=int(best["gen"]), done=done))
    gen = start - 1
    extinction = int(os.environ.get("EXTINCTION", "150"))    # whole population dead this many gens in a row = species extinct
    t_gen = time.time()
    for gen in range(start, gens + 1):
        fit, per, dd = score(G, sets, "tr")
        if REG:
            fit = fit - REG * complexity(G)
        active = LAST_ACTIVITY >= MIN_TRADES_DAY
        alive = (per.mean(1) > rent) & (dd < MAX_DD) & active   # survival: beat fees, pay the rent AND actually trade
        order = np.argsort(-fit)
        G, fit, alive = G[order], fit[order], alive[order]
        n_alive = int(alive.sum())
        n_dead = pop - n_alive
        total_dead += n_dead
        extinct_for = extinct_for + 1 if n_alive == 0 else 0

        # held-out check on the best survivors (or best brains if all died)
        top = G[alive][:5] if n_alive else G[:5]
        vfit, _, _ = score(top, sets, "va")
        if REG:
            vfit = vfit - REG * complexity(top)
        j = int(np.argmax(vfit))
        if vfit[j] > best["val"]:
            best = dict(val=float(vfit[j]), g=top[j].copy(), gen=gen)
        log.write(f"{run},{gen},{n_alive},{n_dead},{fit[0]:.6f},{vfit.max():.6f},{best['val']:.6f},{sigma:.4f}\n"); log.flush()
        STATUS["text"] = (f"🧬 جولة {run} · الجيل {gen}\nعايش {n_alive} · مات {n_dead} (المجموع {total_dead})\n"
                          f"أفضل أداء على الشهور المحجوزة: {best['val']*100:+.3f}% يوميًا")
        if gen % 250 == 0:
            tg(STATUS["text"])
        if MIXED and (gen % 25 == 0 or gen == 1):
            cnt = np.bincount(style_of(G[alive] if n_alive else G), minlength=len(styles()))
            mix = " ".join(f"{iv}-{m[0]}:{c}" for (iv, m), c in zip(styles(), cnt) if c)
            print(f"run {run} gen {gen:4d}  styles {'alive' if n_alive else 'all'}: {mix}", flush=True)
            STATUS["text"] += f"\nالأساليب: {mix}"
        if gen % 25 == 0 or gen == 1:
            print(f"run {run} gen {gen:4d}  alive {n_alive:3d}  died {n_dead:3d} (total {total_dead})  "
                  f"best train {fit[0]*100:+.3f}%/day  best held-out {best['val']*100:+.3f}% (gen {best['gen']})  "
                  f"[{(time.time() - t_gen) / (1 if gen == 1 else 25):.1f}s/gen]", flush=True)
            t_gen = time.time()
        if extinction and extinct_for >= extinction:
            print(f"run {run}: extinct - no brain survived {extinction} generations in a row, ending the run", flush=True)
            tg(f"☠️ انقرضت الجولة {run}: ما عاش ولا عقل {extinction} جيل ورا بعض، نبدأ سلالة جديدة بدل ما نضيّع الوقت")
            break
        if gen - best["gen"] >= patience:
            print(f"run {run}: no held-out improvement for {patience} generations, stopping at gen {gen}")
            break

        # learn from the dead: which way did the winners go that the losers did not?
        if 0 < n_alive < pop:
            parents = G[alive][: max(2, pop // 4)]
            step = parents.mean(0) - G[~alive].mean(0)
            lesson = 0.7 * lesson + 0.3 * step / (np.linalg.norm(step) + 1e-9) * sigma * np.sqrt(n)
        elif n_alive == 0:                               # everyone died: restart from the best ever, lesson kept
            parents = (best["g"][None] if best["g"] is not None else G[:2])
        else:
            parents = G[: max(2, pop // 4)]

        # adapt: if the best keeps improving, explore less; if stuck, mutate harder
        if fit[0] > best_train + 1e-6:
            best_train, sigma = fit[0], max(0.01, sigma * 0.9)
        else:
            sigma = min(0.5, sigma * 1.02)

        # next generation: survivors live on (max 10%), the dead are replaced by children
        keep = G[alive][: max(1, pop // 10)] if n_alive else parents[:1]
        kids = []
        while len(keep) + len(kids) < pop:
            a, b = parents[rng.integers(len(parents))], parents[rng.integers(len(parents))]
            child = np.where(rng.random(n) < 0.5, a, b)
            child = child + lr * lesson * rng.random()   # move away from the mistakes
            child = child + rng.normal(0, sigma, n).astype(np.float32) * (rng.random(n) < 0.2)
            if MIXED and rng.random() < 0.05:            # now and then a child tries another style
                child[-2], child[-1] = rng.uniform(-1.5, 1.5), rng.uniform(-1, 1)
            kids.append(child)
        G = np.concatenate([keep, np.array(kids, np.float32)]).astype(np.float32)
        if gen % 50 == 0:
            save(gen + 1)
    save(gen + 1, done=True)
    print(f"run {run}: {total_dead} brains died in total")
    tg(f"🏁 انتهت الجولة {run} عند الجيل {gen}\n☠️ مات {total_dead} عقل\n🏆 أفضل عقل من الجيل {best['gen']}: {best['val']*100:+.3f}% يوميًا على الشهور المحجوزة")
    return best


def cmd_evolve(a):
    os.makedirs(BRAINS, exist_ok=True); os.makedirs(f"{REPORTS}/evo", exist_ok=True)
    global MAX_DD
    MAX_DD = a.max_dd
    sets = prep_mixed(a.coins, a.final) if MIXED else prep_train(a.coins, a.final)
    if a.final:
        print("FINAL mode: evolving on ALL data 2020 -> today (no final exam possible). Saved as brains/final.npy")
    print(f"Evolution: {a.runs} runs x {a.pop} brains, "
          + (f"MIXED styles {styles()} (futures fee {FUT_FEE:.3%})" if MIXED else f"{INTERVAL} candles, fee {FEE:.3%}/side")
          + ", "
          f"survival rule: earn less than rent ${RENT:g} or drawdown >{MAX_DD:.0%} = death, "
          f"{len(next(iter(sets.values())) if MIXED else sets)} coins, genome {genome_size()} weights", flush=True)
    rng = np.random.default_rng(a.seed)
    winners = []
    start_pool(next(iter(sets.values())) if MIXED else sets)
    new_log = not getattr(a, "ckpt_tag", None) or not os.path.exists(f"{REPORTS}/evo/log.csv")
    with open(f"{REPORTS}/evo/log.csv", "w" if new_log else "a") as log:
        if new_log:
            log.write("run,gen,alive,dead,train_best,heldout_top5,heldout_best,sigma\n")
        for r in range(1, a.runs + 1):
            tag = getattr(a, "ckpt_tag", None)
            ck = f"{STATE}/ckpt/{tag}_{'final' if a.final else 'evo'}_r{r}.npz" if tag else None
            b = evolve_run(sets, r, a.gens, a.pop, a.patience, rng, log, ckpt=ck)
            np.save(f"{BRAINS}/run{r}.npy", b["g"])
            winners.append((b["val"], r, b))
    stop_pool()
    val, r, b = max(winners, key=lambda w: w[0])
    name = "final" if a.final else "best"
    np.save(f"{BRAINS}/{name}.npy", b["g"])
    print(f"\nbest brain: run {r}, gen {b['gen']}, held-out {val*100:+.3f}%/day  ->  {BRAINS}/{name}.npy")


# ---------------------------------------------------------------- test (last months)
def cmd_test(a, brain=None, quiet=False):
    g = np.load(brain or f"{BRAINS}/best.npy")[None]
    if MIXED and g.shape[1] == genome_size():          # the brain trades with the style in its genes
        cfg = style_config(int(style_of(g)[0]))
        keep = INTERVAL
        use_interval(cfg["interval"])
        try:
            return _exam(a, g, quiet, cfg)
        finally:
            use_interval(keep)
    return _exam(a, g, quiet, config())


def _exam(a, g, quiet, cfg):
    os.makedirs(REPORTS, exist_ok=True)
    lines, finals, holds, per_coin, months, daily = [], [], [], {}, {}, {}
    btc = _btc(TEST_START, TEST_END, a.coins)
    for s in a.coins:
        if not os.path.exists(data_path(s)):
            continue
        df = load(s, TEST_START, TEST_END)
        X, nxt, ok = features(df, btc, load_funding(s) if FEATURES == "v3" else None)
        ok &= df.t.to_numpy() >= ms(TEST_START)
        pos = think(g, X, cfg["short"])
        p = pnl_bars(pos, np.nan_to_num(nxt), fee_of(s, cfg["fee"]) if MARKET == "forex" else cfg["fee"])[0][ok]
        eq = 1000 * np.exp(p.sum())
        mo = pd.to_datetime(df.t.to_numpy()[ok], unit="ms").to_period("M").astype(str)
        for k, v in pd.Series(p).groupby(mo).sum().items():     # this coin's result in every exam month
            months.setdefault(k, []).append(v)
        dy = pd.to_datetime(df.t.to_numpy()[ok], unit="ms").normalize()
        for k, v in pd.Series(p).groupby(dy).sum().items():     # and on every exam day
            daily.setdefault(k, []).append(v)
        c = df.c.to_numpy()[ok]
        hold = 1000 * c[-1] / c[0]
        trades = int(np.abs(np.diff(pos[0][ok])).sum())
        finals.append(eq); holds.append(hold); per_coin[s] = [round(eq, 2), round(hold, 2), trades]
        lines.append(f"{s:9s} bot ${eq:>10,.2f}   hold ${hold:>10,.2f}   trades {trades}")
    best = max(range(len(finals)), key=lambda i: finals[i])
    lines.append(f"\naverage   bot ${np.mean(finals):>10,.2f}   hold ${np.mean(holds):>10,.2f}")
    lines.append(f"best brain on last {TEST_MONTHS} months ({a.coins[best]}): $1,000 -> ${finals[best]:,.2f}")
    wins = sum(f > 1000 for f in finals)
    avg_trades = np.mean([v[2] for v in per_coin.values()])
    min_exam = float(os.environ.get("MIN_EXAM_TRADES", "6"))
    need = max(1000 + RENT, 1000 * (1 + MIN_RETURN) ** (TEST_MONTHS / 12))   # MIN_RETURN: the yearly hurdle
    mret = {k: float(np.mean(np.expm1(v))) for k, v in sorted(months.items())}   # average result per month
    good = sum(v > 0 for v in mret.values())
    passed = np.mean(finals) > need and wins > len(finals) / 2 and avg_trades >= min_exam
    if MONTH_RULE:                                      # one lucky month is not enough: most months must win
        passed = passed and good > len(mret) / 2
    lines.append("months: " + "  ".join(f"{k} {v:+.1%}" for k, v in mret.items())
                 + f"  ->  {good}/{len(mret)} profitable" + (" (needs more than half)" if MONTH_RULE else ""))
    lines.append(f"average trades per coin {avg_trades:.1f} (needs >= {min_exam:g}: an idle brain is not a skilled one)")
    lines.append(f"profitable on {wins}/{len(finals)} coins, needs average > ${need:,.2f} (rent ${RENT:g}"
                 f"{f', yearly hurdle {MIN_RETURN:.0%}' if MIN_RETURN else ''})"
                 f"  ->  {'PASSED' if passed else 'FAILED (this brain dies)'}")
    monthly = (np.mean(finals) / 1000) ** (1 / TEST_MONTHS) - 1
    cost = "spread per pair" if MARKET == "forex" else f"fee {cfg['fee']:.3%}"
    side = ("long/short" if cfg["short"] else "long-only") if MARKET == "forex" else \
        ("futures long/short" if cfg["short"] else "spot long-only")
    lines.append(f"style {cfg['interval']} {side}, {cost}  ->  about {monthly:+.2%} a month")
    dret = np.array([np.mean(np.expm1(v)) for _, v in sorted(daily.items())])   # average over coins, every day
    thr = GOOD_DAY or 0.01                              # what counts as a good day in the report (default +1%)
    day = dict(avg=float(dret.mean()) if len(dret) else 0.0, best=float(dret.max()) if len(dret) else 0.0,
               worst=float(dret.min()) if len(dret) else 0.0, days=int(len(dret)),
               good=int((dret > thr).sum()), bad=int((dret < -thr).sum()), threshold=thr)
    lines.append(f"days: average {day['avg']:+.3%}/day, best {day['best']:+.2%}, worst {day['worst']:+.2%}, "
                 f"{day['good']} of {day['days']} days above {thr:+.1%}, {day['bad']} below {-thr:+.1%}")
    out = "\n".join(lines)
    print(out)
    if not quiet:
        tg(final=True, text=("✅ نجح العقل في الاختبار النهائي!" if passed else "💀 العقل فشل في الاختبار النهائي ومات.")
           + f"\nآخر {TEST_MONTHS} شهور: متوسط 1,000$ ← {np.mean(finals):,.2f}$ (الاحتفاظ: {np.mean(holds):,.2f}$)"
           + f"\nربح في {wins} من {len(finals)} عملة" + (f" · الإيجار المطلوب: {RENT:g}$" if RENT else ""))
    open(f"{REPORTS}/test_last_{TEST_MONTHS}m.txt", "w").write(out + "\n")
    a._exam = dict(avg=float(np.mean(finals)), hold=float(np.mean(holds)), wins=int(wins), coins=len(finals),
                   avg_trades=float(avg_trades), passed=bool(passed), monthly=float(monthly), style=cfg,
                   months=mret, daily=day,
                   per_coin=per_coin)                   # coin: [bot $, hold $, trades]
    return passed


EXAMS = os.path.join(CODE, "ledger", f"exams{'_' + os.environ['EXP'] if os.environ.get('EXP') else ''}.csv")       # every exam a pod gives, passed or not: honest experiment record


def log_exam(ex, attempt, run):
    os.makedirs(os.path.dirname(EXAMS), exist_ok=True)
    new = not os.path.exists(EXAMS)
    c = ex.get("style") or config()
    with open(EXAMS, "a") as f:
        if new:
            f.write("date,interval,fee,short,features,min_return,attempt,run,avg,hold,wins,coins,avg_trades,passed\n")
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M},{c['interval']},{c['fee']},{int(c['short'])},"
                f"{c['features']},{c['min_return']},{attempt},{run},{ex['avg']:.2f},{ex['hold']:.2f},"
                f"{ex['wins']},{ex['coins']},{ex['avg_trades']:.1f},{int(ex['passed'])}\n")


# ---------------------------------------------------------------- paper trading
def brain_for_paper():
    """the brain delivered by the GPU (repo brains/latest.npy) wins; else this machine's own"""
    for f in (f"{CODE}/brains/latest.npy", f"{BRAINS}/final.npy", f"{BRAINS}/best.npy"):
        if os.path.exists(f):
            return f
    return None


def brain_identity(f):
    """same file content = same brain, even after a redeploy rewrites the file (new file time)"""
    import hashlib
    return f"{os.path.basename(f)}:{hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]}"


def cmd_paper(a):
    f = brain_for_paper()
    if not f:
        msg = "⏳ ما فيه عقل ناجح لين الحين. التداول الورقي ينتظر أول عقل يجتاز الاختبار النهائي."
        print(msg); tg(msg)
        while not brain_for_paper():
            time.sleep(600)
        f = brain_for_paper()
    g = np.load(f)[None]
    brain_id = brain_identity(f)
    state_f = f"{REPORTS}/paper_state.json"
    os.makedirs(REPORTS, exist_ok=True)
    st = json.load(open(state_f)) if os.path.exists(state_f) else None
    if st and str(st.get("brain", "")).count(":") == 2 and st["brain"].endswith(f"{float(np.abs(g).sum()):.4f}"):
        st["brain"] = brain_id                          # old id format (had the file time): same brain, keep account
    if st and st.get("brain") != brain_id:             # a new brain arrived: fresh fake $1,000
        tg(f"🧠 عقل جديد استلم التداول الورقي ({os.path.basename(f)}). الحساب القديم انتهى عند "
           f"{st.get('last_equity', 1000):,.2f}$، ويبدأ حساب جديد بـ 1,000$.", final=True)
        st = None
    print(f"paper trading {a.symbol} {INTERVAL} with fake $1,000 using {f}. Ctrl+C to stop.")
    while True:
        try:
            df = fetch_klines(a.symbol, int(time.time() * 1000) - 260 * BAR_MS)
            df = df[df.ct < time.time() * 1000].reset_index(drop=True)   # closed candles only
            X, _, _ = features(df)
            want = float(think(g, X[-1:])[0, 0]) if not np.isnan(X[-1]).any() else 0.0
            price = float(df.c.iloc[-1])
            if st is None:
                st = dict(cash=1000.0, coin=0.0, start_price=price, trades=0, brain=brain_id)
            holding = st["coin"] > 0
            if (want == 1) != holding:
                tg(f"{'🟢 شراء' if want == 1 else '🔴 بيع'} {a.symbol[:-4]} على {price:,.2f}$", status=False)
            if want == 1 and not holding:
                st["coin"], st["cash"] = st["cash"] * (1 - FEE) / price, 0.0; st["trades"] += 1
            elif want == 0 and holding:
                st["cash"], st["coin"] = st["coin"] * price * (1 - FEE), 0.0; st["trades"] += 1
            eq = st["cash"] + st["coin"] * price
            st["last_equity"] = eq
            hold = 1000 * price / st["start_price"]
            line = (f"{datetime.now():%Y-%m-%d %H:%M}  bot ${eq:,.2f} ({(eq/1000-1)*100:+.2f}%)  "
                    f"{a.symbol[:-4]} hold ${hold:,.2f}  trades {st['trades']}")
            print(line, flush=True)
            STATUS["text"] = "📈 تداول ورقي\n" + line
            day = datetime.now().strftime("%Y-%m-%d")
            if st.get("last_report") != day and datetime.now().hour >= 20:
                st["last_report"] = day
                tg(f"📊 تقرير اليوم\nالبوت: {eq:,.2f}$ ({(eq/1000-1)*100:+.2f}%)\nالاحتفاظ بـ{a.symbol[:-4]}: {hold:,.2f}$\nالصفقات: {st['trades']}", final=True)
            open(f"{REPORTS}/paper5m.out", "a").write(line + "\n")
            json.dump(st, open(state_f, "w"))
        except Exception as e:
            print("error:", e)
        # wake up just after the next candle closes
        step = a.every * 60_000
        time.sleep(max(5, (step - time.time() * 1000 % step) / 1000 + 5))


# ---------------------------------------------------------------- tournament (Railway, paper only)
# Every passing brain trades all 12 coins with its own fake $1,000 ($1,000/12 per coin), side by side.
# A brain that falls 35% below its best dies at once; every week the last one dies, until one champion is left.
# Brains born with other settings (candle size, short, inputs, fee) trade in their own worker process.
TOUR = os.path.join(REPORTS, "tournament")
TOUR_DD = float(os.environ.get("TOUR_DD", "0.35"))
TOUR_WEEK = float(os.environ.get("TOUR_DAYS", "7")) * 86400
_CFG_DEFAULT = dict(interval="15m", fee=0.001, short=False, short_dz=0.5, features="v1", hidden="16,8")


def tour_brains():
    """{name: config} of every brain that passed the exam (repo brains/candidate*.npy + its json)"""
    import glob
    out = {}
    for f in sorted(glob.glob(f"{CODE}/brains/candidate*.npy")):
        name = os.path.basename(f)[:-4]
        try:
            meta = json.load(open(f[:-4] + ".json"))
        except Exception:
            continue
        if not meta.get("exam", {}).get("passed", True):
            continue
        if meta.get("assets", "crypto") != "crypto":      # forex brains need a live forex feed (not yet)
            continue
        out[name] = {k: meta.get(k, v) for k, v in _CFG_DEFAULT.items()}
    return out


def tour_groups(brains):
    """brains with the same settings share one worker: {group id: (config, [names])}"""
    groups = {}
    for name, c in brains.items():
        gid = f"{c['interval']}_{c['features']}_{'s' if c['short'] else 'l'}_{c['fee']:g}"
        if c["hidden"] != "16,8":
            gid += "_h" + c["hidden"].replace(",", "x")
        groups.setdefault(gid, (c, []))[1].append(name)
    return groups


def tour_step(acc, pos_new, price, fee):
    """one candle for one coin account {v, pos, px}: mark to market, then pay the fee for any change"""
    if acc["px"]:
        acc["v"] *= 1 + acc["pos"] * (price / acc["px"] - 1)
    acc["v"] *= (1 - fee) ** abs(pos_new - acc["pos"])
    if pos_new != acc["pos"]:
        acc["trades"] = acc.get("trades", 0) + 1
    acc["pos"], acc["px"] = pos_new, price
    return acc


def tour_tick(st, G, dfs, dead, funds=None):
    """one closed candle for every brain of a worker: decide per coin, mark accounts, apply the 35% death"""
    if FEATURES == "v3":
        btc = market_table(dfs)
    else:
        btc = dfs[REF][["t", "c"]] if REF in dfs else None
    for s, df in dfs.items():
        X, _, _ = features(df, btc, (funds or {}).get(s))
        price = float(df.c.iloc[-1])
        st["hold"].setdefault(s, price)                               # buy & hold benchmark from the start
        st.setdefault("last", {})[s] = price
        for n, b in st["brains"].items():
            if not b["alive"] or n in dead:
                b["alive"] = False
                continue
            if n not in G:                                                # brain file gone: it no longer trades
                continue
            acc = b["coins"].setdefault(s, dict(v=1000 / len(dfs), pos=0.0, px=0.0, trades=0))
            want = float(think(G[n], X[-1:])[0, 0]) if not np.isnan(X[-1]).any() else 0.0
            tour_step(acc, want, price, FEE)
    for n, b in st["brains"].items():
        if not b["coins"]:
            continue
        b["equity"] = sum(a["v"] for a in b["coins"].values())
        b["trades"] = sum(a.get("trades", 0) for a in b["coins"].values())
        b["peak"] = max(b["peak"], b["equity"])
        if b["alive"] and b["equity"] < b["peak"] * (1 - TOUR_DD):
            b["alive"], b["died"] = False, f"drawdown {1 - b['equity'] / b['peak']:.0%}"
    return st


def _tour_state(gid):
    return os.path.join(TOUR, f"group_{gid}.json")


def tour_worker(gid, names):
    """runs with the group's settings in its env: trades the group's brains on every closed candle"""
    os.makedirs(TOUR, exist_ok=True)
    G = {n: np.load(f"{CODE}/brains/{n}.npy")[None] for n in names}
    path = _tour_state(gid)
    st = json.load(open(path)) if os.path.exists(path) else dict(brains={}, start=time.time(), hold={})
    for n in names:
        st["brains"].setdefault(n, dict(joined=time.time(), coins={}, peak=1000.0, equity=1000.0, alive=True))
    print(f"tournament worker {gid}: {', '.join(names)} ({INTERVAL}, features {FEATURES}, short {SHORT}, fee {FEE})",
          flush=True)
    while True:
        try:
            dead = json.load(open(os.path.join(TOUR, "dead.json"))) if os.path.exists(os.path.join(TOUR, "dead.json")) else {}
            now = int(time.time() * 1000)
            dfs = {}
            for s in COINS:
                df = fetch_klines(s, now - (WARMUP + 150) * BAR_MS)
                dfs[s] = df[df.ct < now].reset_index(drop=True)          # closed candles only
            funds = {}
            if FEATURES == "v3":                                          # latest funding, same as in training
                for s in COINS:
                    try:
                        funds[s] = fetch_funding_live(s, now - 3 * 86400_000)
                    except Exception:
                        funds[s] = load_funding(s)
            tour_tick(st, G, dfs, dead, funds)
            st["updated"] = time.time()
            tmp = path + ".tmp"
            json.dump(st, open(tmp, "w")); os.replace(tmp, path)
        except Exception as e:
            print(f"tournament {gid} error:", e, flush=True)
        step = BAR_MS
        time.sleep(max(5, (step - time.time() * 1000 % step) / 1000 + 5))


def tour_board():
    """all brains of all groups, best first, plus the equal-weight buy & hold of the 12 coins"""
    import glob
    rows, holds = [], []
    for path in glob.glob(os.path.join(TOUR, "group_*.json")):
        try:
            st = json.load(open(path))
        except Exception:
            continue
        gid = os.path.basename(path)[6:-5]
        for n, b in st["brains"].items():
            rows.append(dict(name=n, group=gid, **{k: b.get(k) for k in ("equity", "alive", "died", "trades", "joined")}))
        if st.get("hold") and st.get("last"):
            holds.append(1000 * np.mean([st["last"][s] / st["hold"][s] for s in st["hold"] if s in st["last"]]))
    rows.sort(key=lambda r: (not r["alive"], -(r["equity"] or 0)))
    return rows, (float(np.mean(holds)) if holds else None)


def tour_text(rows, hold):
    medal = ["🥇", "🥈", "🥉"]
    lines = ["🏆 البطولة (تداول ورقي، كل عقل 1,000$ على 12 عملة)"]
    for i, r in enumerate(rows):
        eq = r["equity"] or 1000
        tag = (medal[i] if i < 3 else "▫️") if r["alive"] else "💀"
        lines.append(f"{tag} {r['name']} [{r['group']}]: {eq:,.2f}$ ({(eq / 1000 - 1) * 100:+.2f}%) · صفقات {r['trades'] or 0}"
                     + (f" · مات: {r['died']}" if not r["alive"] and r.get("died") else ""))
    if hold:
        lines.append(f"📦 الاحتفاظ بالـ12 عملة: {hold:,.2f}$ ({(hold / 1000 - 1) * 100:+.2f}%)")
    return "\n".join(lines)


def tour_weekly_kill(rows, dead, now, start):
    """every TOUR_DAYS the last living brain dies, until one is left. Returns the name killed or None"""
    alive = [r for r in rows if r["alive"] and r["name"] not in dead]
    week = int((now - start) // TOUR_WEEK)
    if week < 1 or len(alive) < 2 or dead.get("_week", 0) >= week:
        return None
    worst = min(alive, key=lambda r: r["equity"] or 1000)
    dead[worst["name"]] = f"آخر الترتيب في الأسبوع {week}"
    dead["_week"] = week
    return worst["name"]


def cmd_tournament(a):
    import subprocess as sp
    from zoneinfo import ZoneInfo
    os.makedirs(TOUR, exist_ok=True)
    meta_f = os.path.join(TOUR, "tournament.json")
    meta = json.load(open(meta_f)) if os.path.exists(meta_f) else dict(start=time.time())
    json.dump(meta, open(meta_f, "w"))
    procs, known = {}, None
    while not tour_brains():
        STATUS["text"] = "⏳ البطولة تنتظر أول عقل ناجح (brains/candidate*.npy)"
        time.sleep(600)
    tg("🏁 بدأت البطولة: كل عقل ناجح يتداول ورقياً على 12 عملة بـ 1,000$ وهمية. "
       "اللي ينزل 35% عن أعلى قمة له يموت، وكل أسبوع يموت الأخير.", final=True)
    while True:
        brains = tour_brains()
        if brains != known:                                    # new brains arrived: (re)start the workers
            for p in procs.values():
                p.terminate()
            procs = {}
            for gid, (c, names) in tour_groups(brains).items():
                env = dict(os.environ, INTERVAL=c["interval"], FEATURES=c["features"], SHORT="1" if c["short"] else "0",
                           SHORT_DZ=str(c["short_dz"]), FEE=str(c["fee"]), HIDDEN=c["hidden"])
                procs[gid] = sp.Popen([sys.executable, "-u", os.path.abspath(__file__), "tournament-worker",
                                       "--group", gid, "--brains", ",".join(names)], env=env)
            if known is not None:
                tg(f"🆕 دخل البطولة: {', '.join(sorted(set(brains) - set(known))) or '-'}", final=True)
            known = brains
        for gid, p in list(procs.items()):
            if p.poll() is not None:                           # a worker crashed: start it again next loop
                known = None
        rows, hold = tour_board()
        dead_f = os.path.join(TOUR, "dead.json")
        dead = json.load(open(dead_f)) if os.path.exists(dead_f) else {}
        killed = tour_weekly_kill(rows, dead, time.time(), meta["start"])
        if killed:
            json.dump(dead, open(dead_f, "w"))
            tg(f"⚔️ نهاية الأسبوع: {killed} مات لأنه آخر الترتيب.\n\n" + tour_text(*tour_board()), final=True)
        STATUS["text"] = tour_text(rows, hold)
        local = datetime.now(ZoneInfo("Asia/Muscat"))
        day = local.strftime("%Y-%m-%d")
        if meta.get("last_report") != day and local.hour >= 20 and rows:
            meta["last_report"] = day
            json.dump(meta, open(meta_f, "w"))
            tg("📊 تقرير اليوم\n" + tour_text(rows, hold), final=True)
        time.sleep(60)


# ---------------------------------------------------------------- auto (for Railway)
def cmd_auto(a):
    """download -> evolve -> exam. Fail = the brain dies, try again with new blood.
    Pass = re-evolve on all data, then paper trade forever."""
    attempt = 0
    while True:
        attempt += 1
        print(f"\n========== attempt {attempt} ==========", flush=True)
        tg(f"🌱 المحاولة {attempt}: ولادة {a.pop} عقل جديد × {a.runs} جولات")
        cmd_download(a)
        a.seed, a.final = attempt, False
        cmd_evolve(a)
        if cmd_test(a):
            a.final = True
            tg("🔁 يتعلم الحين من جديد على كل البيانات لين اليوم، وبعدها يبدأ التداول الورقي")
            cmd_evolve(a)
            tg("🚀 بدأ التداول الورقي بـ 1,000$ وهمية، يقرا السوق كل 5 دقايق")
            return cmd_paper(a)
        if attempt % a.attempts == 0:
            print(f"{a.attempts} attempts failed. waiting 24h for new market data ...", flush=True)
            tg(f"😴 فشلت {a.attempts} محاولات. بيرتاح 24 ساعة وبعدها يحاول مع بيانات جديدة")
            time.sleep(24 * 3600)


# ---------------------------------------------------------------- RunPod (one GPU session)
EXP = os.environ.get("EXP", "")                          # experiment tag: own ledger file + brain names, so
_SUF = f"_{EXP}" if EXP else ""                         # pods running side by side never collide on git push
LEDGER = os.path.join(CODE, "ledger", f"spend{_SUF}.csv")   # committed to the repo: survives pod deletion


def month_spend():
    """this month's GPU spend over ALL ledger files (every experiment pays from the same budget)"""
    import csv, glob                                   # tolerant: a note with a comma must never stop a session
    month, total = NOW.strftime("%Y-%m"), 0.0
    for path in glob.glob(os.path.join(CODE, "ledger", "spend*.csv")):
        with open(path, newline="") as f:
            for row in csv.reader(f):
                try:
                    if row[0][:7] == month:
                        total += float(row[2])
                except (IndexError, ValueError):        # header or a broken line
                    pass
    return total


def cmd_pod(a):
    """budget check -> download -> evolve -> exam (up to --attempts) -> deliver the brain if one passed.
    run.sh commits ledger/ and brains/latest.* to GitHub and deletes the pod afterwards."""
    t0 = float(os.environ.get("POD_START", time.time()))
    deadline = t0 + float(os.environ.get("MAX_HOURS", "6")) * 3600 - 20 * 60   # 20 min to deliver before the hard stop
    name = os.environ.get("BRAIN_NAME", "latest")       # "candidate" = confirmation run, does not touch paper trading
    price = float(os.environ.get("GPU_PRICE", "0.34"))   # $/hour of the rented GPU
    budget = float(os.environ.get("BUDGET", "15"))       # $ per month
    spent = month_spend()
    if spent >= budget:
        tg(f"🛑 ميزانية الشهر خلصت: صرفنا {spent:.2f}$ من {budget:.2f}$. ما بدأت تطوّر جديد.", final=True)
        print("budget exhausted"); return
    lever = " · ".join(x for x in (f"تجربة {EXP}" if EXP else "",
                                    f"أساليب مختلطة {','.join(MIX_INTERVALS)} سبوت/عقود" if MIXED else "",
                                    "Short" if SHORT else "",
                                    "معلومات v2" if FEATURES == "v2" else "",
                                    f"شرط ربح {MIN_RETURN:.0%} سنوياً" if MIN_RETURN else "") if x)
    tg(f"🚀 بدأ التطوّر على كرت الشاشة" + ("" if MIXED else f" · شموع {INTERVAL}") + (f" · {lever}" if lever else "")
       + f" · الصرف هذا الشهر {spent:.2f}$ من {budget:.2f}$")
    progress("pod started, downloading data")
    cmd_download(a)
    progress("data downloaded")
    if os.environ.get("COLLECT") == "1":
        return pod_collect(a, t0, deadline, price, budget, spent)
    result, passed, took = "failed", False, 0.0
    for attempt in range(1, a.attempts + 1):
        if attempt > 1 and time.time() + 1.2 * took > deadline:
            tg(f"⏱️ ما يكفي الوقت لمحاولة {attempt}، وقفت قبل الحد الأقصى عشان ما نخسر النتائج")
            break
        t_att = time.time()
        a.seed, a.final = int(time.time()) % 100000 + attempt, False
        tg(f"🌱 المحاولة {attempt} من {a.attempts}: ولادة {a.pop} عقل × {a.runs} جولات")
        cmd_evolve(a)
        took = time.time() - t_att
        if cmd_test(a):
            passed = True
            break
        cost = (time.time() - t0) / 3600 * price
        if spent + cost >= budget:
            tg(f"🛑 وقفت المحاولات: الصرف وصل {spent + cost:.2f}$ من ميزانية {budget:.2f}$", final=True)
            break
    if passed:
        final = time.time() + 1.2 * took <= deadline
        if final:
            tg("🔁 نجح عقل! يتعلم الحين من جديد على كل البيانات لين اليوم"
               + ("" if name != "latest" else "، وبعدها يتسلّم التداول الورقي"))
            a.final = True
            cmd_evolve(a)
        else:
            tg("⏱️ نجح عقل، بس الوقت ما يكفي لإعادة التعلم على كل البيانات، فبسلّم العقل اللي نجح كما هو")
        os.makedirs(f"{CODE}/brains", exist_ok=True)
        np.save(f"{CODE}/brains/{name}.npy", np.load(f"{BRAINS}/{'final' if final else 'best'}.npy"))
        if final:                                       # the exam-taker never saw the exam months: clean seed later
            np.save(f"{CODE}/brains/{name}_exam.npy", np.load(f"{BRAINS}/best.npy"))
        json.dump(dict(date=NOW.strftime("%Y-%m-%d %H:%M"), **config(),
                       retrained_on_all_data=final, exam=getattr(a, "_exam", {})),
                  open(f"{CODE}/brains/{name}.json", "w"), indent=1)
        result = "passed" if name == "latest" else f"passed:{name}"
    hours = (time.time() - t0) / 3600
    cost = hours * price
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    new = not os.path.exists(LEDGER)
    with open(LEDGER, "a") as f:
        if new:
            f.write("date,hours,cost,interval,result\n")
        f.write(f"{NOW.strftime('%Y-%m-%d')},{hours:.2f},{cost:.2f},{INTERVAL},{result}\n")
    ex = getattr(a, "_exam", {})
    tg(f"🧾 انتهت جلسة كرت الشاشة: {hours:.1f} ساعة · {cost:.2f}$ · الصرف هذا الشهر {spent + cost:.2f}$ من {budget:.2f}$\n"
       + ((f"✅ العقل الجديد في طريقه للتداول الورقي" if name == "latest" else f"✅ عقل تأكيد ناجح انحفظ باسم {name}")
          + f" (الاختبار: {ex.get('avg', 0):,.2f}$ مقابل الاحتفاظ {ex.get('hold', 0):,.2f}$)"
          if passed else "💀 ما نجح ولا عقل هالمرة. الكرت ينطفي الحين."), final=True)


def deliver_now(msg):
    """on a pod: push a passing brain to GitHub right away, so nothing found is lost if the pod dies later"""
    script = os.path.join(CODE, "runpod", "deliver.sh")
    if os.environ.get("RUNPOD_POD_ID") and os.path.exists(script):
        r = subprocess.run(["bash", script, msg], cwd=CODE)
        print(f"deliver: {'ok' if r.returncode == 0 else 'FAILED'} ({msg})", flush=True)


def _mask(text):
    """hide anything that looks like a secret before a log line leaves the pod"""
    text = re.sub(r"x-access-token:[^@\s]*@", "x-access-token:***@", text)
    return re.sub(r"(?i)(api_key|token|key)=[^&\s]+", r"\1=***", text)


def progress(note, log="/workspace/pod.log", lines=60):
    """on a pod: push a short progress file (+ every exam so far) to GitHub, so a pod that dies silently
    still shows how far it got (2026-12-08: two forex pods vanished without any commit)"""
    if not os.environ.get("RUNPOD_POD_ID"):
        return
    tail = ""
    try:
        with open(log, errors="replace") as f:
            tail = "".join(f.readlines()[-lines:])
    except OSError:
        pass
    os.makedirs(f"{CODE}/ledger", exist_ok=True)
    with open(f"{CODE}/ledger/progress{'_' + EXP if EXP else ''}.txt", "w") as f:
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · {note}\n"
                f"hours since start: {(time.time() - float(os.environ.get('POD_START', time.time()))) / 3600:.2f}\n\n"
                + _mask(tail))
    deliver_now(f"[pod] progress{' ' + EXP if EXP else ''}: {note}")


def _session(mode):
    """pod progress that survives a restart (needs STATE_DIR on a disk that survives, e.g. a network volume)"""
    path = f"{STATE}/ckpt/session.json"
    try:
        ses = json.load(open(path))
        if ses.get("mode") == mode and time.time() - ses.get("started", 0) < 24 * 3600:
            return ses, path
    except Exception:
        pass
    return dict(mode=mode, started=time.time(), seed_base=int(time.time()) % 100000, attempt=0,
                found=0, tested=0, hours=0.0), path


def pod_collect(a, t0, deadline, price, budget, spent):
    """COLLECT=1: keep evolving until the time is used, exam EVERY run's champion, keep every brain that passes
    as brains/candidate_<n>.npy|json (no re-train on all data: that is done later only for the brain we pick).
    Resumes after a pod restart from STATE/ckpt (session + per-run checkpoints + candidates found so far)."""
    import glob, shutil
    os.makedirs(f"{CODE}/brains", exist_ok=True)
    ses, ses_path = _session("collect")
    keep_dir = f"{STATE}/ckpt/candidates"
    os.makedirs(keep_dir, exist_ok=True)
    for f in glob.glob(f"{keep_dir}/candidate_*"):     # brains found before a restart go back into the repo
        shutil.copy(f, f"{CODE}/brains/")
    hours_before = ses["hours"]
    if ses["attempt"]:
        tg(f"♻️ الجلسة كمّلت بعد إعادة التشغيل: {ses['attempt']} محاولات خلصت، ونجح {ses['found']} من {ses['tested']}")
    pre = f"candidate_{EXP + '_' if EXP else ''}"      # e.g. candidate_4h_1 for EXP=4h
    n = len([f for f in os.listdir(f"{CODE}/brains") if f.startswith(pre) and f[len(pre):-4].isdigit()
             and f.endswith(".npy")])
    found, tested, took, attempt = ses["found"], ses["tested"], 0.0, ses["attempt"]
    winners = []                                        # passing brains of this session, for the final message
    target = int(os.environ.get("TARGET", "0"))          # stop once this many brains passed (0 = use all the time)
    while attempt < a.attempts and not (target and found >= target):
        attempt += 1
        if took and time.time() + 1.2 * took > deadline:
            tg(f"⏱️ الوقت ما يكفي لمحاولة {attempt}، أسلّم اللي عندي")
            break
        if spent + hours_before * price + (time.time() - t0) / 3600 * price >= budget:
            tg("🛑 الميزانية وصلت حدها، أسلّم اللي عندي", final=True)
            break
        t_att = time.time()
        a.seed, a.final, a.ckpt_tag = ses["seed_base"] + attempt, False, f"{ses['seed_base']}_a{attempt}"
        tg(f"🌱 المحاولة {attempt}: {a.pop} عقل × {a.runs} جولات · لين الحين نجح {found} من {tested}")
        cmd_evolve(a)
        took = time.time() - t_att
        for r in range(1, a.runs + 1):
            tested += 1
            ok = cmd_test(a, f"{BRAINS}/run{r}.npy", quiet=True)
            log_exam(a._exam, attempt, r)
            if ok:
                n += 1; found += 1
                np.save(f"{CODE}/brains/{pre}{n}.npy", np.load(f"{BRAINS}/run{r}.npy"))
                ex = a._exam
                json.dump(dict(date=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), **(a._exam.get("style") or config()),
                               attempt=attempt, run=r, retrained_on_all_data=False,
                               seeded_from=os.environ.get("SEED_BRAINS", ""), exam_contaminated=seeds_saw_exam(),
                               exam=ex),
                          open(f"{CODE}/brains/{pre}{n}.json", "w"), indent=1)
                for ext in ("npy", "json"):
                    shutil.copy(f"{CODE}/brains/{pre}{n}.{ext}", keep_dir)
                sty = ex.get("style") or config()
                tg(f"✅ عقل ناجح {pre}{n}: 1,000$ ← {ex['avg']:,.2f}$ (الاحتفاظ {ex['hold']:,.2f}$) · ربح في {ex['wins']} من {ex['coins']}"
                   f"\nالأسلوب: شموع {sty['interval']} · {'عقود شراء/بيع' if sty['short'] else 'سبوت شراء فقط'}"
                   f" · تقريباً {ex.get('monthly', 0):+.2%} شهرياً")
                deliver_now(f"[pod] {pre}{n} passed the exam")
                winners.append((ex["avg"], f"{pre}{n}", sty["interval"], bool(sty["short"]), ex.get("monthly", 0), ex["wins"],
                                ex["coins"], ex["hold"]))
        ses.update(attempt=attempt, found=found, tested=tested, hours=hours_before + (time.time() - t0) / 3600)
        json.dump(ses, open(ses_path, "w"))
        progress(f"attempt {attempt} done ({took / 60:.0f} min), passed {found}/{tested}")
    hours = hours_before + (time.time() - t0) / 3600
    cost = hours * price
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    new = not os.path.exists(LEDGER)
    with open(LEDGER, "a") as f:
        if new:
            f.write("date,hours,cost,interval,result\n")
        f.write(f"{NOW.strftime('%Y-%m-%d')},{hours:.2f},{cost:.2f},{INTERVAL},collected:{found}/{tested}\n")
    shutil.rmtree(f"{STATE}/ckpt", ignore_errors=True)    # session delivered: next pod starts fresh
    lines = [f"🧾 النتيجة النهائية{' (' + EXP + ')' if EXP else ''}: نجح {found} عقل من {tested} في الاختبار النهائي",
             f"⏱️ {hours:.1f} ساعة · 💵 {cost:.2f}$ · الصرف هذا الشهر {month_spend():.2f}$"]
    if winners:
        lines.append(f"📦 الاحتفاظ بنفس الفترة: {winners[0][7]:,.0f}$")
        lines.append("🏆 أفضل العقول:")
        for avg, name, iv, short, mo, w, c, _ in sorted(winners, reverse=True)[:5]:
            side = ("شراء/بيع" if short else "شراء فقط")
            lines.append(f"• {name}: {avg:,.0f}$ ({mo:+.1%} شهرياً) · شموع {iv} · {side} · ربح في {w}/{c}")
    else:
        lines.append("ما نجح ولا عقل هالمرة.")
    tg("\n".join(lines), final=True)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "evolve", "test", "paper", "auto", "pod", "tournament", "tournament-worker"):
        p = sub.add_parser(name)
        p.add_argument("--coins", nargs="+", default=COINS)
    for name in ("evolve", "auto", "pod"):
        e = sub.choices[name]
        e.add_argument("--runs", type=int, default=3)
        e.add_argument("--pop", type=int, default=100)
        e.add_argument("--gens", type=int, default=4000)
        e.add_argument("--patience", type=int, default=400)
        e.add_argument("--seed", type=int, default=7)
        e.add_argument("--max-dd", type=float, default=MAX_DD, help="drawdown that kills a brain (0.35 = 35%%)")
        e.add_argument("--final", action="store_true", help="evolve on all data up to today (after test passed)")
    sub.choices["auto"].add_argument("--attempts", type=int, default=5)
    sub.choices["pod"].add_argument("--attempts", type=int, default=3)
    for name in ("paper", "auto"):
        pp = sub.choices[name]
        pp.add_argument("--symbol", default="BTCUSDT")
        pp.add_argument("--every", type=int, default=BAR_MIN, help="minutes between checks (default: candle size)")
    sub.choices["tournament-worker"].add_argument("--group", required=True)
    sub.choices["tournament-worker"].add_argument("--brains", required=True)
    a = ap.parse_args()
    if a.cmd in ("paper", "auto", "tournament"):
        tg_start()
    if a.cmd == "tournament-worker":
        sys.exit(tour_worker(a.group, a.brains.split(",")))
    {"download": cmd_download, "evolve": cmd_evolve, "test": cmd_test, "paper": cmd_paper, "auto": cmd_auto,
     "pod": cmd_pod, "tournament": cmd_tournament}[a.cmd](a)
