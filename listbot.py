"""Listing paper bot: the one rule that held up on data it had not seen (scan/listings.py, 2026-12-15).

When Binance announces a SPOT listing of a coin that already has a USDT-M perpetual, wait 60 minutes, then
PAPER-short the perpetual with 10% of the fake account; buy back when the price rises 25% above the entry
(stop) or after 72 hours. Backtest 2023-2026: +9.7% per trade before 2025-07, +7.2% after (47 trades),
worst -46%; this bot is the live check on the future. PAPER ONLY: no keys, no orders, public data only.
Costs as in the study: 0.05% fee + 0.1% slippage per side; funding is added at the close (a short receives
positive funding). State: $STATE_DIR/reports/listbot/state.json. Telegram (Arabic) via evo.tg.
"""
import json, os, re, sys, time, urllib.request
from datetime import datetime, timezone

FEED = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId=48&pageNo=1&pageSize=20"
FAST = FEED                                                    # same query as the minute check (known to work)
FAST_POLL = float(os.environ.get("LISTBOT_FAST", "8"))        # seconds between looks (2 s got HTTP 429 from Binance)
FAST_HOLD = 300                                                # fast trade: buy at once, sell after 5 minutes
ORDER_MS = 300                                                 # time an order would need to reach the exchange
FAPI = "https://fapi.binance.com/fapi/v1"
DELAY_MIN, HOLD_MIN, STOP, FRAC = 60, 4320, 0.25, 0.10
COST = 0.0005 + 0.001
START_CASH = 1000.0
H = {"User-Agent": "Mozilla/5.0 (darwin-brains paper bot)", "Accept": "application/json",
     "Cache-Control": "no-cache", "Pragma": "no-cache"}   # ask caches for the newest copy (extra URL params give HTTP 400)

SKIP = re.compile(r"delist|remov|postpone|resume|monitoring|pre-market|bstocks|tokenized|"
                  r"fiat|concluded|copy trading|options|deliver|quarterly|\bon earn\b|vip loan|\bconvert\b|margin\b", re.I)


def classify(title):
    """tickers of a plain new SPOT listing (same rule as scan/listings.py); [] otherwise"""
    if SKIP.search(title) or re.search(r"Futures Will Launch", title, re.I):
        return []
    if re.search(r"\bWill List\b|\bLists\b|\bWill Add\b.*\bSpot\b|HODLer Airdrops|Launchpool|Megadrop", title, re.I):
        return list(dict.fromkeys(re.findall(r"\(([A-Z0-9]{2,15})\)", title)))
    return []


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=30) as r:
        return json.loads(r.read())


def articles(url=FEED):
    return [(a["id"], a["title"], int(a["releaseDate"]))
            for a in get_json(url)["data"]["catalogs"][0]["articles"]]


def first_trade_after(sym, t_ms):
    """price of the first trade at or after t_ms on the perpetual (what a market order would have met)"""
    ts = get_json(f"{FAPI}/aggTrades?symbol={sym}&startTime={int(t_ms)}&endTime={int(t_ms) + 60_000}&limit=1")
    return (float(ts[0]["p"]), int(ts[0]["T"])) if ts else (None, None)


def perp_for(ticker, t0, info=None):
    """the USDT perpetual of ticker that was trading at least a day before t0 (ms), else None"""
    info = info or get_json(f"{FAPI}/exchangeInfo")
    syms = {s["symbol"]: s for s in info["symbols"]
            if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"}
    for sym in (f"{ticker}USDT", f"1000{ticker}USDT", f"1000000{ticker}USDT"):
        s = syms.get(sym)
        if s and int(s.get("onboardDate", 0)) < t0 - 86_400_000:
            return sym
    return None


def last_price(sym):
    return float(get_json(f"{FAPI}/ticker/price?symbol={sym}")["price"])


def high_since(sym, t_ms):
    """highest 1m high since t_ms (catches a squeeze between two checks)"""
    ks = get_json(f"{FAPI}/klines?symbol={sym}&interval=1m&startTime={int(t_ms)}&limit=1000")
    return max((float(k[2]) for k in ks), default=0.0)


def funding_sum(sym, t_from, t_to):
    rs = get_json(f"{FAPI}/fundingRate?symbol={sym}&startTime={int(t_from)}&endTime={int(t_to)}&limit=1000")
    return sum(float(r["fundingRate"]) for r in rs)


def short_return(entry, exit_px, fund):
    """net return of a 1x short with costs on both sides; fund = funding received (positive rate)"""
    g = exit_px / entry
    return (2 - g) * (1 - COST) / (1 + COST) - 1 + fund


class Bot:
    def __init__(self, path, send=print, now=lambda: time.time() * 1000, api=None):
        self.path, self.send, self.now = path, send, now
        self.api = api or sys.modules[__name__]
        self.s = json.load(open(path)) if os.path.exists(path) else None

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        json.dump(self.s, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)

    def equity(self):
        return self.s["cash"] + sum(p["stake"] for p in self.s["open"])

    def start(self, arts):
        """first run: everything already published is history, not a signal"""
        self.s = dict(cash=START_CASH, seen=[a[0] for a in arts], pending=[], open=[], closed=[],
                      started=self.now())
        self.save()
        self.send("🤖 بدأ بوت الإدراج الورقي: إذا Binance أعلن إدراج عملة لها عقد آجل من قبل، نبيعها بيع ورقي "
                  "بعد ساعة بـ 10% من الحساب الوهمي (1,000$)، وقف خسارة +25%، وإغلاق بعد 3 أيام.")

    def fast(self, arts, now):
        """quick look: record how many seconds after its publish time we saw each new announcement, and
        register a FAST paper trade (buy the perpetual at once, sell after 5 min) for spot listings"""
        if self.s is None:
            return
        fs = self.s.setdefault("fast_seen", [])
        if not fs:                                                 # first quick look: all of it is old
            fs += [a[0] for a in arts]
            return
        for aid, title, t0 in arts:
            if aid in fs:
                continue
            fs.append(aid)
            lat = (now - t0) / 1000
            self.s.setdefault("latency", []).append(round(lat, 2))
            print(f"listbot: saw '{title[:60]}' {lat:.1f}s after publish", flush=True)
            for tic in classify(title):
                sym = self.api.perp_for(tic, t0)
                if sym:
                    self.s.setdefault("fast_pending", []).append(
                        dict(sym=sym, title=title, t0=t0, seen=now, lat=lat))
        self.s["fast_seen"] = fs[-200:]

    def fast_results(self, now):
        """5+ minutes later: price the fast trade from the real trades (entry = first trade after we would
        have sent the order, exit = first trade 5 minutes later)"""
        for f in list(self.s.get("fast_pending", [])):
            if now < f["seen"] + (FAST_HOLD + 120) * 1000:
                continue
            self.s["fast_pending"].remove(f)
            entry, te = self.api.first_trade_after(f["sym"], f["seen"] + ORDER_MS)
            ref, _ = self.api.first_trade_after(f["sym"], f["t0"] - 60_000)
            exit_px, _ = self.api.first_trade_after(f["sym"], (te or 0) + FAST_HOLD * 1000) if entry else (None, None)
            if not entry or not exit_px:
                continue
            r = exit_px / entry * (1 - COST) / (1 + COST) - 1
            gone = entry / ref - 1 if ref else float("nan")
            self.s.setdefault("fast_closed", []).append(dict(f, entry=entry, exit=exit_px, ret=r, gone=gone))
            fc = self.s["fast_closed"]
            self.send(f"⚡ اختبار السرعة {f['sym']}: شفنا الإعلان بعد {f['lat']:.1f} ثانية؛ "
                      f"السعر كان ارتفع {gone:+.1%} قبل وصولنا.\n"
                      f"شراء ورقي فوري وبيع بعد 5 دقائق: {r:+.1%} | "
                      f"متوسط صفقات السرعة {sum(x['ret'] for x in fc) / len(fc):+.1%} ({len(fc)} صفقة).")

    def step(self, arts=None):
        arts = arts if arts is not None else self.api.articles()
        if self.s is None:
            return self.start(arts)
        now = self.now()
        for aid, title, t0 in arts:                                  # 1) new announcements
            if aid in self.s["seen"]:
                continue
            self.s["seen"].append(aid)
            for tic in classify(title):
                sym = self.api.perp_for(tic, t0)
                if not sym:
                    continue
                at = t0 + DELAY_MIN * 60_000
                self.s["pending"].append(dict(sym=sym, title=title, t0=t0, at=at))
                self.send(f"📢 إعلان إدراج: {title}\nالعقد: {sym}\n"
                          f"بيع ورقي بعد ساعة (الساعة {fmt(at)} بتوقيت مسقط).")
        for p in list(self.s["pending"]):                           # 2) entries due
            if now < p["at"]:
                continue
            self.s["pending"].remove(p)
            px = self.api.last_price(p["sym"])
            stake = round(FRAC * self.equity(), 2)
            if stake <= 0 or stake > self.s["cash"]:
                continue
            self.s["cash"] -= stake
            pos = dict(p, entry=px, entry_t=now, stake=stake, stop=px * (1 + STOP), exit_by=now + HOLD_MIN * 60_000)
            self.s["open"].append(pos)
            self.send(f"🔻 بيع ورقي {p['sym']} بسعر {px:g} بمبلغ {stake:,.2f}$\n"
                      f"وقف الخسارة {pos['stop']:g} (+25%)، الإغلاق بعد 3 أيام ({fmt(pos['exit_by'])}).")
        for pos in list(self.s["open"]):                            # 3) stops and time exits
            hi = self.api.high_since(pos["sym"], pos.get("checked", pos["entry_t"]))
            pos["checked"] = now
            reason = None
            if hi >= pos["stop"]:
                exit_px, reason = pos["stop"], "وقف الخسارة"
            elif now >= pos["exit_by"]:
                exit_px, reason = self.api.last_price(pos["sym"]), "انتهت 3 أيام"
            if not reason:
                continue
            fund = self.api.funding_sum(pos["sym"], pos["entry_t"], now)
            r = short_return(pos["entry"], exit_px, fund)
            back = pos["stake"] * (1 + r)
            self.s["cash"] += back
            self.s["open"].remove(pos)
            self.s["closed"].append(dict(pos, exit=exit_px, exit_t=now, fund=fund, ret=r, reason=reason))
            n = len(self.s["closed"])
            wins = sum(c["ret"] > 0 for c in self.s["closed"])
            self.send(f"{'✅' if r > 0 else '❌'} أغلقنا {pos['sym']} ({reason}) بسعر {exit_px:g}: "
                      f"{r:+.1%} ({back - pos['stake']:+,.2f}$)\n"
                      f"الحساب الوهمي: {self.equity():,.2f}$ | الصفقات {n}، الرابحة {wins}.")
        self.fast_results(now)
        self.s["seen"] = self.s["seen"][-500:]
        self.save()

    def status(self):
        if not self.s:
            return "🤖 بوت الإدراج: لم يبدأ بعد"
        closed = self.s["closed"]
        avg = sum(c["ret"] for c in closed) / len(closed) if closed else 0.0
        lat = sorted(self.s.get("latency", []))
        fc = self.s.get("fast_closed", [])
        speed = (f"\n⚡ سرعتنا: {len(lat)} إعلان، الوسيط {lat[len(lat) // 2]:.1f} ثانية، "
                 f"تحت ثانيتين {sum(x < 2 for x in lat)}" if lat else "\n⚡ سرعتنا: لا إعلانات بعد")
        if fc:
            speed += f" | صفقات السرعة {len(fc)}، متوسطها {sum(x['ret'] for x in fc) / len(fc):+.1%}"
        return (f"🤖 بوت الإدراج الورقي: الحساب {self.equity():,.2f}$ (بدأ بـ 1,000$)\n"
                f"صفقات مغلقة {len(closed)}، متوسطها {avg:+.1%} | مفتوحة {len(self.s['open'])} | "
                f"تنتظر {len(self.s['pending'])}" + speed)


def fmt(t_ms):
    from zoneinfo import ZoneInfo
    return datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc).astimezone(ZoneInfo("Asia/Muscat")).strftime("%m-%d %H:%M")


def main():
    import evo
    bot = Bot(os.path.join(evo.REPORTS, "listbot", "state.json"), send=lambda t: evo.tg(t, status=False))
    print(f"listing paper bot: one look at the feed every {FAST_POLL:g}s, trades checked every minute", flush=True)
    last_step, pause, errors, arts = 0.0, FAST_POLL, 0, None
    while True:
        try:
            now = time.time() * 1000
            arts = articles(FAST)                                   # ONE request serves both checks
            bot.fast(arts, now)
            errors, pause = 0, FAST_POLL
        except Exception as e:
            errors += 1
            arts = None
            too_many = "429" in str(e) or "418" in str(e)          # Binance says: slow down
            pause = 300.0 if too_many else min(60.0, FAST_POLL * 2 ** min(errors, 5))
            if errors in (1, 5, 20) or too_many:
                print(f"listbot look error ({errors}x, next in {pause:.0f}s):", e, flush=True)
        if arts is not None and time.time() - last_step >= 60:
            last_step = time.time()
            try:
                bot.step(arts)
            except Exception as e:                                  # network hiccups: try again next minute
                print("listbot error:", e, flush=True)
        time.sleep(pause)


if __name__ == "__main__":
    main()
