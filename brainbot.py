"""Brain bot (PAPER ONLY): trades the learning brain's daily rule with a fake $1,000.

Every day at 00:00 UTC the brain (LightGBM, trained on 2022-01 -> 2025-06, the exact model that sat the
exam: brains/brain_1d.txt) predicts every coin's next-day return from the same factors it learned on
(scan/features.py + scan/brain.py market features). The bot then:
  * closes yesterday's shorts,
  * SHORTS (paper) the 5 coins the brain likes least among USDT perpetuals with >= $500k spot volume a day,
  * 20% of the account in total (4% each); a coin that already rose > 20% in the last day ("hot") gets
    a quarter of that, because those cause most disasters (chosen on the first exam half, checked on the
    second),
  * a fixed stop 50% above the entry (disaster insurance; tight and trailing stops lost money in tests),
  * fees + slippage 0.1% per side, funding received/paid while the short is open.
Data: Binance public endpoints only (no keys, no orders). Spot 1-minute candles of the last 32 days are
cached on the volume; futures metrics (open interest, long/short ratios) and funding are fetched at 23:45.
Command: python -u brainbot.py   (started by `evo.py tournament`; BRAINBOT=0 disables it)
"""
import gzip, json, math, os, sys, time, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scan"))
os.environ.setdefault("MEM_START", (pd.Timestamp.now("UTC") - pd.Timedelta(days=400)).strftime("%Y-%m"))

STATE = os.environ.get("STATE_DIR", "./state")
DIR = os.path.join(STATE, "reports", "brainbot")
CACHE = os.path.join(DIR, "spot1m")
MODEL = os.path.join(HERE, "brains", "brain_1d.txt")
SPOT = "https://data-api.binance.vision"
FAPI = "https://fapi.binance.com"
DAY, MIN = 86_400_000, 60_000
KEEP = 32 * DAY                     # minutes kept per coin (features look back 30 days)
K = 5                               # shorts per day
ALLOC = float(os.environ.get("BRAINBOT_ALLOC", "0.2"))
HOT_R1D, HOT_W = math.log(1.2), 0.25
STOP = 0.5
COST = 0.001                        # fee + slippage per side
MIN_LIQ = 500_000
START_CASH = 1000.0


# ------------------------------------------------------------------ the model (pure numpy, no lightgbm)
class Trees:
    """LightGBM text model -> numpy prediction (numerical splits; same missing-value rules as LightGBM)"""

    def __init__(self, path):
        txt = open(path).read()
        head, *blocks = txt.split("\nTree=")
        self.names = next(l for l in head.splitlines() if l.startswith("feature_names=")).split("=", 1)[1].split()
        self.trees = []
        for b in blocks:
            b = b.split("end of trees")[0]
            if "num_leaves=" not in b:
                continue
            kv = dict(l.split("=", 1) for l in b.splitlines()[1:] if "=" in l)
            nl = int(kv["num_leaves"])
            leaf = np.array(kv["leaf_value"].split(), float)
            if nl == 1:
                self.trees.append((None, leaf))
                continue
            arr = lambda k, t: np.array(kv[k].split(), t)
            self.trees.append((dict(f=arr("split_feature", int), th=arr("threshold", float),
                                    dt=arr("decision_type", int), l=arr("left_child", int),
                                    r=arr("right_child", int)), leaf))

    def predict(self, X):
        X = np.asarray(X, float)
        out = np.zeros(len(X))
        for node, leaf in self.trees:
            if node is None:
                out += leaf[0]
                continue
            cur = np.zeros(len(X), int)                  # >= 0: internal node, < 0: ~leaf
            res = np.zeros(len(X))
            active = np.arange(len(X))
            while len(active):
                n = cur[active]
                v = X[active, node["f"][n]]
                dt = node["dt"][n]
                miss = (dt >> 2) & 3                      # 0 none, 1 zero, 2 NaN
                dleft = (dt & 2) > 0
                nan = np.isnan(v)
                v = np.where(nan & (miss != 2), 0.0, v)
                is_miss = ((miss == 1) & (np.abs(v) <= 1e-35)) | ((miss == 2) & nan)
                go_left = np.where(is_miss, dleft, v <= node["th"][n])
                nxt = np.where(go_left, node["l"][n], node["r"][n])
                cur[active] = nxt
                done = nxt < 0
                res[active[done]] = leaf[~nxt[done]]
                active = active[~done]
            out += res
        return out


# ------------------------------------------------------------------ http
def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "darwin-brains paper bot",
                                                       "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":      # ~8x smaller candle downloads
                    raw = gzip.decompress(raw)
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            if e.code in (418, 429):
                time.sleep(60)
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    return None


class Pace:
    """at most `rate` requests per second across threads"""

    def __init__(self, rate):
        self.gap, self.next, self.lock = 1.0 / rate, 0.0, threading.Lock()

    def __call__(self):
        with self.lock:
            now = time.time()
            wait = max(0.0, self.next - now)
            self.next = max(now, self.next) + self.gap
        time.sleep(wait)


SPOT_PACE, FUT_PACE = Pace(8), Pace(3)          # spot: weight 2/req vs 6000/min; futures/data: 1000 per 5 min


# ------------------------------------------------------------------ data
def is_stock(s):
    """Binance tokenized stocks (AAPLB, NVDAB, SOXLB ...): base ends in B and they lack the trading group
    TRD_GRP_016 that every crypto pair has (checked 2026-12-20 on exchangeInfo). Crypto only: they are skipped."""
    perms = {p for ps in s.get("permissionSets") or [] for p in ps} | set(s.get("permissions") or [])
    return s["baseAsset"].endswith("B") and len(s["baseAsset"]) > 3 and "TRD_GRP_016" not in perms


def spot_symbols():
    import pump
    info = get(f"{SPOT}/api/v3/exchangeInfo?permissions=SPOT") or {}
    out = []
    for s in info.get("symbols", []):
        if s.get("quoteAsset") != "USDT" or s.get("status") != "TRADING":
            continue
        b = s["baseAsset"]
        if b in pump.STABLE or (len(b) > 4 and b.endswith(("UP", "DOWN", "BULL", "BEAR"))):
            continue
        if is_stock(s):
            continue
        out.append(s["symbol"])
    return sorted(out)


def perp_symbols():
    info = get(f"{FAPI}/fapi/v1/exchangeInfo") or {}
    return {s["symbol"] for s in info.get("symbols", [])
            if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"}


def perp_of(sym, perps):
    b = sym[:-4]
    for p in (sym, f"1000{b}USDT", f"1000000{b}USDT", f"1M{b}USDT"):
        if p in perps:
            return p
    return None


def listed_at(sym, ages):
    if sym not in ages:
        SPOT_PACE()
        k = get(f"{SPOT}/api/v3/klines?symbol={sym}&interval=1d&startTime=0&limit=1")
        if k:
            ages[sym] = int(k[0][0])
    return ages.get(sym)


def update_spot(sym, until):
    """cache of 1-minute candles up to (not incl.) `until`, last 32 days"""
    p = os.path.join(CACHE, f"{sym}.npz")
    cols = ["t", "h", "l", "c", "qv", "n", "tbq"]
    have = dict(np.load(p)) if os.path.exists(p) else {c: np.zeros(0) for c in cols}
    start = int(have["t"][-1]) + MIN if len(have["t"]) else until - KEEP
    start = max(start, until - KEEP)
    rows = []
    while start < until:
        SPOT_PACE()
        k = get(f"{SPOT}/api/v3/klines?symbol={sym}&interval=1m&startTime={start}&endTime={until - 1}&limit=1000")
        if k is None:
            return None
        if not k:
            break
        rows += [(r[0], r[2], r[3], r[4], r[7], r[8], r[10]) for r in k]
        start = int(k[-1][0]) + MIN
        if len(k) < 1000:
            break
    if rows:
        new = np.array(rows, float)
        for i, c in enumerate(cols):
            have[c] = np.concatenate([have[c], new[:, i]])
    keep = (have["t"] >= until - KEEP) & (have["t"] < until)
    have = {c: v[keep] for c, v in have.items()}
    tmp = p + ".tmp.npz"
    np.savez(tmp, **have)
    os.replace(tmp, p)
    df = pd.DataFrame(have)
    if len(df) and df.t.iloc[-1] < until - MIN:            # quiet last minute: flat candle, no volume
        last = df.iloc[-1]
        df = pd.concat([df, pd.DataFrame([dict(t=until - MIN, h=last.c, l=last.c, c=last.c, qv=0, n=0, tbq=0)])],
                       ignore_index=True)
    return df


def metrics_now(perp):
    names = {"openInterestHist": None, "topLongShortAccountRatio": "top_ls_acc",
             "topLongShortPositionRatio": "top_ls_pos", "globalLongShortAccountRatio": "ls_acc",
             "takerlongshortRatio": "taker_ls"}
    df = None
    for ep, col in names.items():
        FUT_PACE()
        d = get(f"{FAPI}/futures/data/{ep}?symbol={perp}&period=5m&limit=300")
        if not d:
            if ep == "openInterestHist":
                return None
            continue
        x = pd.DataFrame(d)
        x["t"] = x.timestamp.astype(np.int64)
        if ep == "openInterestHist":
            x = pd.DataFrame({"t": x.t, "oi": x.sumOpenInterest.astype(float),
                              "oi_usd": x.sumOpenInterestValue.astype(float)})
        else:
            x = pd.DataFrame({"t": x.t, col: x["buySellRatio" if ep == "takerlongshortRatio" else "longShortRatio"]
                              .astype(float)})
        df = x if df is None else df.merge(x, on="t", how="left")
    for c in ("top_ls_acc", "top_ls_pos", "ls_acc", "taker_ls"):
        if c not in df:
            df[c] = np.nan
    return df.sort_values("t").reset_index(drop=True)


def funding_now(perp):
    FUT_PACE()
    d = get(f"{FAPI}/fapi/v1/fundingRate?symbol={perp}&limit=12")
    if not d:
        return None
    return pd.DataFrame({"t": [int(r["fundingTime"]) for r in d], "rate": [float(r["fundingRate"]) for r in d]})


def funding_between(perp, t0, t1):
    d = get(f"{FAPI}/fapi/v1/fundingRate?symbol={perp}&startTime={t0}&endTime={t1}&limit=100") or []
    return float(sum(float(r["fundingRate"]) for r in d if t0 < int(r["fundingTime"]) <= t1))


def price(perp):
    d = get(f"{FAPI}/fapi/v1/ticker/price?symbol={perp}")
    return float(d["price"]) if d else None


def high_since(perp, t0):
    d = get(f"{FAPI}/fapi/v1/klines?symbol={perp}&interval=1m&startTime={t0}&limit=1000")
    return max((float(r[2]) for r in d), default=None) if d else None


def book_now(perp):
    """$ waiting within +-0.2/1/2/5% of the mid price (same levels as the archive's bookDepth)"""
    FUT_PACE()
    d = get(f"{FAPI}/fapi/v1/depth?symbol={perp}&limit=1000")
    if not d or not d.get("bids") or not d.get("asks"):
        return None
    bids = np.array(d["bids"], float)
    asks = np.array(d["asks"], float)
    mid = (bids[0, 0] + asks[0, 0]) / 2
    out = dict(t=int(d.get("T") or time.time() * 1000), mid=mid, spread=(asks[0, 0] - bids[0, 0]) / mid)
    for pct, k in ((0.2, "02"), (1, "1"), (2, "2"), (5, "5")):
        out[f"b{k}"] = float((bids[:, 0] * bids[:, 1])[bids[:, 0] >= mid * (1 - pct / 100)].sum())
        out[f"a{k}"] = float((asks[:, 0] * asks[:, 1])[asks[:, 0] <= mid * (1 + pct / 100)].sum())
    out["full_depth"] = bool(bids[-1, 0] < mid * 0.95 and asks[-1, 0] > mid * 1.05)   # 1000 levels reached 5%?
    return out


def trades_now(perp, hours=4, max_req=40):
    """every trade of the last hours (aggTrades): taker buys, whale trades (top 0.5% by size), bursts"""
    end = int(time.time() * 1000)
    start = end - hours * 3_600_000
    rows, cur, n = [], start, 0
    while cur < end and n < max_req:
        FUT_PACE()
        d = get(f"{FAPI}/fapi/v1/aggTrades?symbol={perp}&startTime={cur}&endTime={min(cur + 3_599_000, end)}&limit=1000")
        n += 1
        if d is None:
            return None
        if not d:
            cur += 3_600_000
            continue
        rows += [(int(x["T"]), float(x["p"]) * float(x["q"]), bool(x["m"])) for x in d]
        cur = int(d[-1]["T"]) + 1 if len(d) == 1000 else min(cur + 3_600_000, end)
    if not rows:
        return None
    t, usd, sell = (np.array(c) for c in zip(*rows))
    thr = np.quantile(usd, 0.995)
    big = usd >= thr
    tot = usd.sum()
    sec = pd.Series(usd).groupby(t // 1000).sum()
    return dict(hours=hours, complete=bool(cur >= end), trades=len(usd), tot=float(tot),
                fbuy=float(usd[~sell].sum() / tot), whale_thr=float(thr),
                whale_net=float((usd[big & ~sell].sum() - usd[big & sell].sum()) / tot),
                whale_share=float(usd[big].sum() / tot), max1s=float(sec.max()), maxtrade=float(usd.max()))


# ------------------------------------------------------------------ the bot
class Bot:
    def __init__(self, path=os.path.join(DIR, "state.json")):
        self.path = path
        self.s = dict(cash=START_CASH, open=[], closed=[], last_decision=0, last_prep=0, ages={}, log=[])
        if os.path.exists(path):
            try:
                self.s.update(json.load(open(path)))
            except Exception:
                pass
        self.prep = {}                                    # perp -> (metrics, funding), gathered at 23:45

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        json.dump(self.s, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)

    def note(self, msg):
        print(f"brainbot {msg}", flush=True)
        self.s["log"] = (self.s["log"] + [f"{pd.Timestamp.now('UTC'):%m-%d %H:%M} {msg}"])[-30:]

    # -- equity
    def equity(self, prices=None):
        eq = self.s["cash"]
        for p in self.s["open"]:
            px = (prices or {}).get(p["perp"]) or p["entry"]
            eq += p["stake"] * (2 - px / p["entry"])             # the stake (taken from cash) + the short's P&L
        return eq

    def close(self, p, px, t, why):
        fund = funding_between(p["perp"], p["t"], t)
        r = (2 - px / p["entry"]) * (1 - COST) / (1 + COST) - 1 + fund
        pnl = p["stake"] * r
        self.s["cash"] += p["stake"] + pnl
        self.s["closed"].append(dict(p, exit=px, t_exit=t, ret=r, pnl=pnl, why=why, funding=fund))
        self.note(f"closed {p['perp']} {why}: {r * 100:+.1f}% (${pnl:+.2f})")

    def check_stops(self):
        now = int(time.time() * 1000)
        keep = []
        for p in self.s["open"]:
            hi = high_since(p["perp"], p.get("checked", p["t"]))
            if hi is not None and hi >= p["entry"] * (1 + STOP):
                self.close(p, p["entry"] * (1 + STOP), now, "stop")
            else:
                if hi is not None:
                    p["checked"] = now - 2 * MIN
                keep.append(p)
        if len(keep) != len(self.s["open"]):
            self.s["open"] = keep
            self.save()

    # -- 23:45: futures data for the candidates
    def prepare(self, T):
        perps = perp_symbols()
        syms = spot_symbols()
        cand = {s: perp_of(s, perps) for s in syms}
        cand = {s: p for s, p in cand.items() if p}
        liq = self.s.get("liq", {})
        if liq:                                           # skip coins far below the volume floor
            cand = {s: p for s, p in cand.items() if liq.get(s, MIN_LIQ) >= MIN_LIQ / 3}
        prep = {}
        for s, p in cand.items():
            m = metrics_now(p)
            prep[s] = (p, m, funding_now(p) if m is not None else None)
        self.prep = prep
        self.events(refresh=True)
        self.s["last_prep"] = T
        self.note(f"futures data ready for {sum(1 for v in prep.values() if v[1] is not None)} perpetuals")

    def events(self, refresh=False):
        """Binance announcements naming coins (full year once, then the newest page of each catalog)"""
        import memory as MEM
        path = os.path.join(DIR, "events.csv")
        ev = pd.read_csv(path, dtype={"tickers": str}) if os.path.exists(path) else None
        if refresh or ev is None:
            try:
                if ev is None:
                    ev = MEM.events()
                else:
                    new = []
                    for cat, kind in MEM.CATALOGS.items():
                        d = get(MEM.FEED.format(cat, 1)) or {}
                        arts = ((d.get("data") or {}).get("catalogs") or [{}])[0].get("articles") or []
                        new += [dict(id=a["id"], t=int(a["releaseDate"]), kind=kind, title=a["title"]) for a in arts]
                        time.sleep(2)
                    if new:
                        nd = pd.DataFrame(new)
                        nd["tickers"] = MEM.tickers(nd.title)
                        ev = pd.concat([ev, nd]).drop_duplicates("id").sort_values("t")
                ev.to_csv(path, index=False)
            except Exception as e:
                self.note(f"events error {e!r}")
        if ev is None:
            ev = pd.DataFrame(dict(id=[], t=[], kind=[], title=[], tickers=[]))
        return ev

    # -- 00:00: decide
    def features(self, T):
        import features as F
        syms = spot_symbols()
        ev = self.events()
        rows = []

        def one(sym):
            spot = update_spot(sym, T)
            if spot is None or len(spot) < 2 * 1440 or spot.t.iloc[-1] < T - 10 * MIN:
                return None
            perp, met, fund = self.prep.get(sym, (None, None, None))
            r = F.coin_rows(sym, spot.astype({"t": np.int64}), met, fund, ev)
            if r is None:
                return None
            r = r[r.t == T]
            if not len(r):
                return None
            born = listed_at(sym, self.s["ages"])
            if born:
                r = r.assign(age_d=np.float32((T - born) / DAY))
            return r.assign(perp=perp)
        with ThreadPoolExecutor(16) as ex:
            for r in ex.map(one, syms):
                if r is not None:
                    rows.append(r)
        df = pd.concat(rows, ignore_index=True)
        self.s["liq"] = {s: float(np.expm1(v)) for s, v in zip(df.sym, df.liq_1d)}
        return df

    def model(self):
        """the newest walk-forward brain (release brain-live, re-trained weekly) if it passed its exam,
        else the brain that sat the original exam (brains/brain_1d.txt)"""
        base = "https://github.com/w74747/darwin-brains/releases/download/brain-live"
        try:
            with urllib.request.urlopen(f"{base}/live_1d.json", timeout=30) as r:
                info = json.loads(r.read())
            if info.get("passed"):
                p = os.path.join(DIR, f"live_1d_{info['trained_until']}.txt")
                if not os.path.exists(p):
                    with urllib.request.urlopen(f"{base}/live_1d.txt", timeout=60) as r:
                        raw = r.read()
                    open(p + ".tmp", "wb").write(raw)
                    os.replace(p + ".tmp", p)
                return Trees(p), f"live {info['trained_until']}"
        except Exception as e:
            if not isinstance(e, urllib.error.HTTPError):
                self.note(f"live brain not loaded ({e!r}); using the exam brain")
        return Trees(MODEL), "exam 2025-06"

    def decide(self, T):
        import brain as B
        model, version = self.model()
        df = B.market(self.features(T))
        for c in model.names:
            if c not in df:
                df[c] = np.nan
        df = df.assign(pred=model.predict(df[model.names].to_numpy(float)))
        everything = df                                     # every coin's factors go to the journal
        df = df[np.expm1(df.liq_1d.astype(float)) >= MIN_LIQ]
        shortable = df[df.oi_log.notna() & df.perp.notna()].sort_values("pred")
        self.note(f"{len(df)} coins scored by brain {version}, {len(shortable)} shortable")
        now = int(time.time() * 1000)
        prices = {p["perp"]: price(p["perp"]) for p in self.s["open"]}
        for p in self.s["open"]:                           # close yesterday's shorts
            self.close(p, prices[p["perp"]] or p["entry"], now, "day over")
        self.s["open"] = []
        eq = self.s["cash"]
        picks = []
        for _, r in shortable.head(K).iterrows():
            px = price(r.perp)
            if not px:
                continue
            hot = bool(r.r_1d > HOT_R1D)
            stake = eq * ALLOC / K * (HOT_W if hot else 1.0)
            self.s["cash"] -= stake
            self.s["open"].append(dict(sym=r.sym, perp=r.perp, entry=px, t=now, stake=stake, hot=hot,
                                       pred=float(r.pred), r_1d=float(r.r_1d)))
            picks.append(f"{r.perp}{' (hot)' if hot else ''}")
        self.s["last_decision"] = T
        self.s.setdefault("days", []).append(dict(T=T, equity=self.equity(), picks=picks, brain=version))
        self.note(f"day {pd.Timestamp(T, unit='ms').date()}: short {', '.join(picks) or 'nothing'}")
        self.save()
        try:
            self.journal(T, everything, shortable, version)
        except Exception as e:
            self.note(f"journal error {e!r}")

    def journal(self, T, everything, shortable, version):
        """keeps what the bot saw each day, to learn from later: every coin's factors and the brain's
        prediction, the order book of every shortable perpetual, and whale / trade stats of the picks"""
        day = str(pd.Timestamp(T, unit="ms").date())
        d = os.path.join(DIR, "journal")
        os.makedirs(d, exist_ok=True)
        everything.assign(brain=version, picked=everything.sym.isin([p["sym"] for p in self.s["open"]])) \
            .to_csv(os.path.join(d, f"{day}_factors.csv.gz"), index=False)
        rows = []
        for perp in shortable.perp.dropna().unique():
            b = book_now(perp)
            if b:
                rows.append(dict(perp=perp, **b))
        pd.DataFrame(rows).to_csv(os.path.join(d, f"{day}_book.csv.gz"), index=False)
        tr = []
        for p in self.s["open"]:
            w = trades_now(p["perp"], hours=4)
            if w:
                tr.append(dict(perp=p["perp"], **w))
        pd.DataFrame(tr).to_csv(os.path.join(d, f"{day}_picks_trades.csv"), index=False)
        self.note(f"journal {day}: {len(everything)} coins, {len(rows)} order books, {len(tr)} picks' trades")

    def status(self):
        s = self.s
        eq = self.equity()
        cl = s.get("closed", [])
        win = sum(1 for c in cl if c["pnl"] > 0)
        lines = [f"🧠 عقل البيع اليومي (ورقي): الرصيد ${eq:,.2f} من $1,000 | صفقات مغلقة {len(cl)}"
                 + (f"، رابحة {win}" if cl else "")]
        if s.get("open"):
            lines.append("المفتوحة: " + "، ".join(f"{p['perp']}{'🔥' if p.get('hot') else ''}" for p in s["open"]))
        elif not s.get("last_decision"):
            lines.append("ينتظر أول قرار الساعة 4:00 فجراً بتوقيت مسقط")
        return "\n".join(lines)

    def run(self):
        os.makedirs(CACHE, exist_ok=True)
        self.note("started")
        last_stop = 0
        while True:
            try:
                now = int(time.time() * 1000)
                T = now // DAY * DAY                          # today 00:00 UTC
                nxt = T + DAY
                if nxt - now <= 15 * MIN and self.s["last_prep"] < nxt:
                    self.prepare(nxt)
                elif self.s["last_decision"] < T and now - T < 6 * 3_600_000:
                    if not self.prep:                         # (re)started after 23:45: gather now
                        self.prepare(T)
                    self.decide(T)
                    self.prep = {}
                if self.s["open"] and now - last_stop >= MIN:
                    self.check_stops()
                    last_stop = now
                if not os.listdir(CACHE) and nxt - now > 2 * 3_600_000:   # first start: warm the cache
                    self.note("filling the 1-minute cache")
                    with ThreadPoolExecutor(16) as ex:
                        list(ex.map(lambda s: update_spot(s, now // MIN * MIN), spot_symbols()))
                    self.note("cache ready")
            except Exception as e:
                import traceback
                self.note(f"error {e!r}")
                traceback.print_exc()
                time.sleep(60)
            time.sleep(15)


if __name__ == "__main__":
    Bot().run()
