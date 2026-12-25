"""Upbit-listing sniper (PAPER ONLY, Binance spot, no leverage): the honest live test of a speed race.

Research (scan/news_snipe.py, 131 Upbit listings 2022-2026 of coins already trading on Binance spot): the
Binance spot price jumps right after Upbit announces the listing. Bought 1 second after the announcement:
+5.5% / +9.7% median after 1 minute (design / exam), ~80% winners. Bought 2 seconds after it, most of the move
is gone (already +9% / +16%), after 5 seconds nothing is left. So everything depends on how fast we see it.

This bot polls Upbit's announcement feed as fast as Upbit allows (POLL seconds, backing off on HTTP 429),
and on a new listing of a coin with a Binance <TICKER>USDT spot pair it:
  * measures our delay (now - the announcement's time) and what the price did meanwhile (Binance trades),
  * paper-buys at the current Binance price: 10% of a fake $1,000, take-profit +20% / stop -10% within 1 hour,
    else sold after 1 hour, 0.3% costs.
Files: $STATE/reports/upbitbot/state.json, listings.csv. Command: python -u upbitbot.py (started by
`evo.py tournament`; UPBITBOT=0 disables it).
"""
import csv, json, os, re, time
from datetime import datetime

import recorder as R

STATE = os.environ.get("STATE_DIR", "./state")
DIR = os.path.join(STATE, "reports", "upbitbot")
FEED = "https://api-manager.upbit.com/api/v1/announcements?os=web&page=1&per_page=10&category=trade"
SPOT = "https://data-api.binance.vision"
POLL = float(os.environ.get("UPBITBOT_POLL", "3"))
STAKE, TP, SL, HOLD, COST = 0.10, 0.20, 0.10, 3600, 0.003


def is_listing(title):
    return ("신규 거래지원" in title or "디지털 자산 추가" in title) and "종료" not in title


def tickers(title):
    """tickers in a listing title: '비트텐서(TAO) 신규 ...' or '... 디지털 자산 추가 (AXS, STX)'"""
    out = re.findall(r"\(([A-Z0-9]{1,12})\)", title)
    for grp in re.findall(r"\(([A-Z0-9, ]+)\)", title):
        out += [x.strip() for x in grp.split(",") if x.strip()]
    return [t for t in dict.fromkeys(out) if t not in ("KRW", "BTC", "USDT")]


def ann_time(a):
    ts = a.get("first_listed_at") or a.get("listed_at") or a.get("created_at")
    return int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000)


def price(sym):
    d = R.get_json(f"{SPOT}/api/v3/ticker/price?symbol={sym}")
    return float(d["price"]) if isinstance(d, dict) and "price" in d else None


def price_at(sym, t):
    """last Binance trade before t (ms)"""
    d = R.get_json(f"{SPOT}/api/v3/aggTrades?symbol={sym}&startTime={t - 60_000}&endTime={t}&limit=1000")
    return float(d[-1]["p"]) if isinstance(d, list) and d else None


class Bot:
    def __init__(self, path=None):
        self.path = path or os.path.join(DIR, "state.json")
        self.s = dict(cash=1000.0, open=[], closed=[], seen=[])
        if os.path.exists(self.path):
            try:
                self.s.update(json.load(open(self.path)))
            except Exception:
                pass

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        json.dump(self.s, open(self.path + ".tmp", "w"))
        os.replace(self.path + ".tmp", self.path)

    def log(self, row):
        p = os.path.join(DIR, "listings.csv")
        new = not os.path.exists(p)
        with open(p, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def on_listing(self, a, now):
        t0 = ann_time(a)
        for tk in tickers(a.get("title") or ""):
            sym = f"{tk}USDT"
            px = price(sym)
            if px is None:
                continue                                         # not on Binance spot
            base = price_at(sym, t0)
            delay = (now - t0) / 1000
            row = dict(t_announce=t0, t_seen=now, delay_s=round(delay, 1), sym=sym, price_before=base, price_bought=px,
                       move_before_buy=round(px / base - 1, 4) if base else None, title=a.get("title"))
            self.log(row)
            print(f"upbitbot LISTING {sym}: seen {delay:.1f}s after Upbit; price already "
                  f"{(px / base - 1) * 100 if base else float('nan'):+.1f}% -> paper buy", flush=True)
            if delay > 600:                                      # an old one (bot restart): record only
                continue
            stake = (self.s["cash"] + sum(p["stake"] for p in self.s["open"])) * STAKE
            self.s["cash"] -= stake
            self.s["open"].append(dict(sym=sym, t=now, entry=px, stake=stake))

    def manage(self, now):
        keep = []
        for p in self.s["open"]:
            px = price(p["sym"])
            r = px / p["entry"] - 1 if px else 0.0
            if px and (r >= TP or r <= -SL or now - p["t"] >= HOLD * 1000):
                net = r - COST
                self.s["cash"] += p["stake"] * (1 + net)
                self.s["closed"].append(dict(p, exit=px, ret=net, t_exit=now))
                print(f"upbitbot sold {p['sym']}: {net * 100:+.1f}% (${p['stake'] * net:+.2f})", flush=True)
            else:
                keep.append(p)
        self.s["open"] = keep

    def run(self):
        os.makedirs(DIR, exist_ok=True)
        print(f"upbitbot started (paper, Binance spot; Upbit feed every {POLL:.0f}s)", flush=True)
        first = not self.s["seen"]
        wait = POLL
        hc, h0 = {"ok": 0, "429": 0, "other": 0}, time.time()
        while True:
            try:
                d = R.get_json(FEED)
                now = int(time.time() * 1000)
                if time.time() - h0 >= 3600:
                    print(f"upbitbot last hour: feed ok {hc['ok']}, refused 429 {hc['429']}, other errors {hc['other']}",
                          flush=True)
                    self.s["feed"] = dict(hc)
                    hc, h0 = {"ok": 0, "429": 0, "other": 0}, time.time()
                if isinstance(d, dict) and d.get("_error") == 429:
                    hc["429"] += 1
                    wait = min(wait * 2, 60)
                elif isinstance(d, dict) and "_error" in d:
                    hc["other"] += 1
                    if hc["other"] <= 3:
                        print(f"upbitbot feed error {d['_error']}", flush=True)
                else:
                    hc["ok"] += 1
                    wait = POLL
                    items = ((d.get("data") or {}).get("notices") or (d.get("data") or {}).get("list") or []) \
                        if isinstance(d, dict) else []
                    for a in items:
                        key = str(a.get("id"))
                        if key in self.s["seen"]:
                            continue
                        self.s["seen"] = (self.s["seen"] + [key])[-500:]
                        if not first and is_listing(a.get("title") or ""):
                            self.on_listing(a, now)
                    first = False
                if self.s["open"]:
                    self.manage(now)
                self.save()
            except Exception as e:
                print(f"upbitbot error {e!r}", flush=True)
            time.sleep(wait)

    def status(self):
        cl = self.s.get("closed", [])
        eq = self.s["cash"] + sum(p["stake"] for p in self.s.get("open", []))
        line = f"🇰🇷 قناص إدراجات Upbit (ورقي، فوري): الرصيد ${eq:,.2f} | صفقات {len(cl)}"
        if cl:
            line += f"، رابحة {sum(1 for c in cl if c['ret'] > 0)}"
        f = self.s.get("feed")
        if f:
            line += f" | آخر ساعة: قراءات ناجحة {f['ok']}، مرفوضة {f['429'] + f['other']}"
        return line


if __name__ == "__main__":
    Bot().run()
