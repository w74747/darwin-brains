"""Crash-bounce bot (PAPER ONLY, spot, no leverage): buys coins that bounce off a crash, sells 1 hour later.

The rule (scan/crash.py, 2022-2026 minute data): a coin that fell >= 25% within 2 hours and is already 5%
off its low (but still >= 15% under its 2-hour high) rose in the next hour by +6.4% (median) / 88% winners
in 2022 -> mid 2025 and +1.9% / 67% in the exam after it (without the 10 Oct 2025 crash; with it far more).
Costs 0.3% per trade (fees + spread in a fast market) are taken off.

Live: one Binance websocket (!miniTicker@arr) gives every spot price each second. Minute bars are built
here (last 3 h kept). Each minute every crypto USDT pair with >= $300k traded in 24 h is checked. A signal
is bought (paper) at the next price if fewer than MAX_OPEN trades are open: STAKE of the account each,
sold 60 minutes later. Every signal is logged even when not bought, so the rule can be judged in full.
Files: $STATE/reports/crashbot/state.json, signals.csv. Command: python -u crashbot.py (started by
`evo.py tournament`; CRASHBOT=0 disables it).
"""
import csv, json, os, time, threading
from collections import defaultdict, deque

import recorder as R

STATE = os.environ.get("STATE_DIR", "./state")
DIR = os.path.join(STATE, "reports", "crashbot")
MIN = 60_000
DROP, BOUNCE, CAP = 0.25, 0.05, 0.85
HOLD = 60 * MIN
STAKE, MAX_OPEN = 0.10, 5
COST = 0.003
MIN_Q = 300_000
STABLE = {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI", "PAX", "EUR", "GBP", "AEUR", "USDE", "PYUSD", "USD1", "XUSD",
          "BFUSD", "RLUSD", "EURI", "USDS", "USTC", "WBTC", "WBETH", "BNSOL"}


class Bars:
    """1-minute bars (high, low, close) per symbol from 1-second prices, last 180 minutes"""

    def __init__(self):
        self.b = defaultdict(lambda: deque(maxlen=181))      # (minute, high, low, close)
        self.q = {}                                            # 24 h quote volume
        self.lock = threading.Lock()

    def tick(self, sym, t, price, q):
        m = t // MIN * MIN
        with self.lock:
            d = self.b[sym]
            if d and d[-1][0] == m:
                _, hi, lo, _ = d[-1]
                d[-1] = (m, max(hi, price), min(lo, price), price)
            else:
                d.append((m, price, price, price))
            self.q[sym] = q

    def view(self, sym):
        with self.lock:
            return list(self.b[sym]), self.q.get(sym, 0.0)


INDEX = ["ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT", "LTC", "TRX", "ATOM", "NEAR", "FIL",
         "ETC", "UNI", "AAVE", "XLM", "ALGO", "SAND", "MANA", "AXS", "GALA", "CRV", "CHZ", "EGLD", "THETA", "VET",
         "ICP", "HBAR", "EOS", "SHIB", "1INCH", "COMP", "SNX", "RUNE", "KAVA", "BCH", "APT", "OP", "ARB", "INJ"]


def market_drop(bars_of, now_min):
    """median move of the index coins over the last 60 complete minutes (the crash trigger: <= -6%)"""
    moves = []
    for b in INDEX:
        bars = [x for x in bars_of(f"{b}USDT") if x[0] < now_min]
        if len(bars) >= 61 and bars[-1][0] == now_min - MIN and bars[-61][0] == now_min - 61 * MIN:
            moves.append(bars[-1][3] / bars[-61][3] - 1)
    if len(moves) < 15:
        return None
    moves.sort()
    return moves[len(moves) // 2]


def signal(bars, now_min, since):
    """the crash-bounce condition on the minutes before now_min (complete minutes only); `since` = 30 minutes
    before the market crash trigger (the low is measured from there, as in scan/crash.py)"""
    b = [x for x in bars if x[0] < now_min]
    if len(b) < 121 or b[-1][0] != now_min - MIN:
        return None
    last2h = b[-121:]
    hi2 = max(x[1] for x in last2h)
    lo2 = min(x[2] for x in last2h)
    close = b[-1][3]
    lows = [x[2] for x in b if x[0] >= since]
    if not lows:
        return None
    lo_recent = min(lows)
    if lo2 <= hi2 * (1 - DROP) and close >= lo_recent * (1 + BOUNCE) and close <= hi2 * CAP:
        return dict(high_2h=hi2, low=lo_recent, close=close, drop=lo2 / hi2 - 1, off_low=close / lo_recent - 1)
    return None


class Bot:
    def __init__(self, path=None):
        self.path = path or os.path.join(DIR, "state.json")
        self.s = dict(cash=1000.0, open=[], closed=[], last_signal={})
        if os.path.exists(self.path):
            try:
                self.s.update(json.load(open(self.path)))
            except Exception:
                pass
        self.bars = Bars()

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        json.dump(self.s, open(self.path + ".tmp", "w"))
        os.replace(self.path + ".tmp", self.path)

    def log_signal(self, row):
        p = os.path.join(DIR, "signals.csv")
        new = not os.path.exists(p)
        with open(p, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def equity(self):
        eq = self.s["cash"]
        for p in self.s["open"]:
            bars, _ = self.bars.view(p["sym"])
            px = bars[-1][3] if bars else p["entry"]
            eq += p["stake"] * px / p["entry"]
        return eq

    def minute(self, now_min):
        # close trades held for an hour
        keep = []
        for p in self.s["open"]:
            if now_min - p["t"] >= HOLD:
                bars, _ = self.bars.view(p["sym"])
                px = bars[-1][3] if bars else p["entry"]
                r = px / p["entry"] - 1 - COST
                self.s["cash"] += p["stake"] * (1 + r)
                self.s["closed"].append(dict(p, exit=px, ret=r, t_exit=now_min))
                print(f"crashbot sold {p['sym']} after 1h: {r * 100:+.1f}% (${p['stake'] * r:+.2f})", flush=True)
            else:
                keep.append(p)
        self.s["open"] = keep
        # the market: a crash trigger opens a 6 h window (as in the research: trigger - 30 min .. + 6 h)
        md = market_drop(lambda s: self.bars.view(s)[0], now_min)
        if md is not None and md <= -0.06 and now_min - self.s.get("trigger", 0) > 24 * 3_600_000:
            self.s["trigger"] = now_min
            print(f"crashbot MARKET CRASH: the median coin fell {md * 100:.1f}% in 60 minutes", flush=True)
        trig = self.s.get("trigger", 0)
        if not (0 <= now_min - trig <= 6 * 3_600_000):
            self.save()
            return
        for sym in list(self.bars.b):
            bars, q = self.bars.view(sym)
            if q < MIN_Q:
                continue
            sig = signal(bars, now_min, trig - 30 * MIN)
            if not sig or now_min - self.s["last_signal"].get(sym, 0) < 6 * 3_600_000:
                continue
            self.s["last_signal"][sym] = now_min
            bought = len(self.s["open"]) < MAX_OPEN
            row = dict(t=now_min, sym=sym, quote_24h=round(q), bought=bought, **{k: round(v, 6) for k, v in sig.items()})
            self.log_signal(row)
            if bought:
                stake = self.equity() * STAKE
                self.s["cash"] -= stake
                self.s["open"].append(dict(sym=sym, t=now_min, entry=sig["close"], stake=stake))
            print(f"crashbot signal {sym}: fell {sig['drop'] * 100:.0f}% in 2h, {sig['off_low'] * 100:+.1f}% off the low"
                  + (" -> paper buy" if bought else " (5 trades already open)"), flush=True)
        self.save()

    def stream(self):
        while True:
            ws = None
            try:
                ws = R.WS("wss://stream.binance.com:9443/ws/!miniTicker@arr", timeout=60)
                print("crashbot: price stream connected", flush=True)
                t0 = time.time()
                while time.time() - t0 < 23 * 3600:
                    msg = json.loads(ws.recv())
                    for x in msg if isinstance(msg, list) else []:
                        s = x.get("s", "")
                        if not s.endswith("USDT") or s[:-4] in STABLE:
                            continue
                        self.bars.tick(s, int(x["E"]), float(x["c"]), float(x["q"]))
            except Exception as e:
                print(f"crashbot stream error {e!r}", flush=True)
                time.sleep(5)
            finally:
                if ws:
                    ws.close()

    def run(self):
        os.makedirs(DIR, exist_ok=True)
        threading.Thread(target=self.stream, daemon=True).start()
        print("crashbot started (paper, spot)", flush=True)
        last = 0
        while True:
            now_min = int(time.time() * 1000) // MIN * MIN
            if now_min > last and time.time() * 1000 - now_min > 2000:
                last = now_min
                try:
                    self.minute(now_min)
                except Exception as e:
                    print(f"crashbot error {e!r}", flush=True)
            time.sleep(1)

    def status(self):
        cl = self.s.get("closed", [])
        win = sum(1 for c in cl if c["ret"] > 0)
        line = f"💥 بوت ارتداد الانهيار (ورقي، فوري): الرصيد ${self.s['cash'] + sum(p['stake'] for p in self.s['open']):,.2f} | صفقات {len(cl)}"
        if cl:
            line += f"، رابحة {win}"
        if self.s.get("open"):
            line += " | مفتوحة: " + "، ".join(p["sym"] for p in self.s["open"])
        return line


if __name__ == "__main__":
    Bot().run()
