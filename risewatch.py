"""Rise watcher (records only, NO trading, not even paper): a live test of the rise signals with live data.

Every hour, right after the hour closes, for every liquid spot coin (>= $500k traded in the last day) that
just jumped (up >= 4% in the hour or >= 3% in 15 minutes), it computes the same factors the rise indicator
learned from (scan/features.py, futures metrics and funding, Binance announcements, and whale / taker /
burst figures from the last 25 hours of futures trades), scores it with the indicator (brains/rise_1d.txt:
LightGBM trained on such jumps 2022-01 -> 2024-12, early stopped on 2025-01 -> 06; numpy prediction), and
records it. Two rules are tracked (both found on the exam period, so this live record is their real test):
  A = indicator >= threshold AND whales bought more than they sold in the last hour AND up >= 4% in the hour
  B = indicator >= threshold AND whales bought more than they sold AND futures takers bought > 55%
24 hours later the outcome is recorded: return after 1h, 4h, 24h (from the hour-close price, minus 0.2% costs)
and the highest / lowest price on the way (for later stop-loss / take-profit studies).
Files: $STATE/reports/risewatch/signals.csv (every jump scored), outcomes.csv. Command: python -u risewatch.py
(started by `evo.py tournament`; RISEWATCH=0 disables it).
"""
import csv, json, math, os, time
import numpy as np
import pandas as pd

import brainbot as BB

DIR = os.path.join(BB.STATE, "reports", "risewatch")
MODEL = os.path.join(BB.HERE, "brains", "rise_1d.txt")
META = json.load(open(MODEL.replace(".txt", ".json")))
H, MIN, DAY = 3_600_000, 60_000, 86_400_000
COST = 0.002
JUMP_1H, JUMP_15M = math.log(1.04), math.log(1.03)
AGG_PACE = BB.Pace(1.5)            # futures aggTrades weigh 20: 1.5/s = 1,800 of the 2,400 per minute


def jumped(spot, T):
    """(r_1h, r_15m, $ traded last day) at the close of the hour ending at T, from the 1-minute cache"""
    t = spot.t.to_numpy()
    c = spot.c.to_numpy(float)
    i = np.searchsorted(t, T - MIN)
    if i >= len(t) or t[i] != T - MIN:
        return None
    at = lambda ms: c[max(np.searchsorted(t, T - MIN - ms), 0)]
    liq = float(spot.qv.to_numpy(float)[np.searchsorted(t, T - DAY):i + 1].sum())
    return math.log(c[i] / at(H)), math.log(c[i] / at(15 * MIN)), liq


def jumped_before(spot, T):
    """was there such a jump in any of the 24 hours before (the 'fresh' factor)?"""
    for k in range(1, 25):
        j = jumped(spot, T - k * H)
        if j and (j[0] >= JUMP_1H or j[1] >= JUMP_15M):
            return True
    return False


def trade_hours(perp, T, hours=25, cap=10):
    """hourly futures trade figures for the hours before T, like scan/micro.py: $ traded and bought by takers
    (exact, from 1h candles) + whale buys / sells (trades >= the 99.5th percentile size), the busiest second and
    the largest trade (from up to `cap` x 1000 trades per hour; whale sums scaled up when an hour is capped)"""
    k = BB.get(f"{BB.FAPI}/fapi/v1/klines?symbol={perp}&interval=1h&startTime={T - hours * H}&endTime={T - 1}&limit={hours}")
    if not k:
        return None
    kl = {int(r[0]): (float(r[7]), float(r[10])) for r in k}        # open time -> (quote volume, taker buy quote)
    trades = []
    for h0 in range(T - hours * H, T, H):
        frm = None
        for _ in range(cap):
            AGG_PACE()
            q = f"&fromId={frm}" if frm is not None else f"&startTime={h0}&endTime={h0 + H - 1}"
            d = BB.get(f"{BB.FAPI}/fapi/v1/aggTrades?symbol={perp}{q}&limit=1000")
            if not d:
                break
            d = [x for x in d if int(x["T"]) < h0 + H]
            trades += [(int(x["T"]), float(x["p"]) * float(x["q"]), bool(x["m"])) for x in d]
            if len(d) < 1000:
                break
            frm = int(d[-1]["a"]) + 1
    if not trades:
        return None
    t, usd, sell = (np.array(c) for c in zip(*trades))
    thr = float(np.quantile(usd, 0.995))
    df = pd.DataFrame(dict(hr=t // H, usd=usd, sell=sell, sec=t // 1000))
    rows = []
    for hr, g in df.groupby("hr"):
        tot_k, buy_k = kl.get(int(hr) * H, (np.nan, np.nan))
        scale = tot_k / g.usd.sum() if g.usd.sum() > 0 and np.isfinite(tot_k) else 1.0
        big = g.usd >= thr
        rows.append(dict(t=(int(hr) + 1) * H, tot=tot_k, buy=buy_k,
                         big_buy=float(g.usd[big & ~g.sell].sum()) * scale,
                         big_sell=float(g.usd[big & g.sell].sum()) * scale,
                         max1s=float(g.groupby("sec").usd.sum().max()), maxtrade=float(g.usd.max()),
                         nsec=float(g.sec.nunique())))
    return pd.DataFrame(rows)


class Watch:
    def __init__(self):
        os.makedirs(DIR, exist_ok=True)
        self.model = BB.Trees(MODEL)
        self.path = os.path.join(DIR, "state.json")
        self.s = dict(last_hour=0, ages={})
        if os.path.exists(self.path):
            try:
                self.s.update(json.load(open(self.path)))
            except Exception:
                pass

    def save(self):
        json.dump(self.s, open(self.path + ".tmp", "w"))
        os.replace(self.path + ".tmp", self.path)

    def append(self, name, rows):
        if not rows:
            return
        p = os.path.join(DIR, name)
        new = not os.path.exists(p)
        cols = list(rows[0].keys())
        with open(p, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(rows)

    def hour(self, T):
        import features as F
        syms = BB.spot_symbols()
        perps = BB.perp_symbols()
        cand = []
        for sym in syms:
            spot = BB.update_spot(sym, T)
            if spot is None or len(spot) < 2 * 1440:
                continue
            j = jumped(spot, T)
            if j and j[2] >= BB.MIN_LIQ and (j[0] >= JUMP_1H or j[1] >= JUMP_15M):
                cand.append((sym, spot, j))
        ev = BB.Bot(os.path.join(DIR, "events_reader.json")).events()
        rows = []
        for sym, spot, (r1h, r15, liq) in cand:
            perp = BB.perp_of(sym, perps)
            met = BB.metrics_now(perp) if perp else None
            fund = BB.funding_now(perp) if perp else None
            micro = trade_hours(perp, T) if perp else None
            r = F.coin_rows(sym, spot.astype({"t": np.int64}), met, fund, ev, micro)
            if r is None or not len(r[r.t == T]):
                continue
            r = r[r.t == T].iloc[0].to_dict()
            born = BB.listed_at(sym, self.s["ages"])
            if born:
                r["age_d"] = (T - born) / DAY
            r["fresh"] = 0.0 if jumped_before(spot, T) else 1.0
            r["before"] = r["r_1d"] - r["r_1h"]
            x = np.array([[float(r.get(c, np.nan)) if r.get(c) is not None else np.nan for c in self.model.names]])
            pred = float(self.model.predict(x)[0])
            ind = pred >= META["threshold"]
            wb = (r.get("whale_net_1h") or 0) > 0
            a = bool(ind and wb and r["r_1h"] >= JUMP_1H)
            b = bool(ind and wb and (r.get("fbuy_1h") or 0) > 0.55)
            px = float(spot.c.iloc[-1])
            live = BB.get(f"{BB.SPOT}/api/v3/ticker/price?symbol={sym}")
            row = dict(t=T, sym=sym, perp=perp or "", pred=round(pred, 5), indicator=ind, rule_a=a, rule_b=b,
                       close=px, price_at_record=float(live["price"]) if live else np.nan,
                       recorded_at=int(time.time() * 1000), trades_ok=micro is not None)
            row.update({c: r.get(c) for c in self.model.names})
            rows.append(row)
        self.append("signals.csv", rows)
        n_a = sum(r["rule_a"] for r in rows)
        n_b = sum(r["rule_b"] for r in rows)
        print(f"risewatch {pd.Timestamp(T, unit='ms'):%m-%d %H:%M}: {len(cand)} jumps, {len(rows)} scored, "
              f"indicator {sum(r['indicator'] for r in rows)}, rule A {n_a}, rule B {n_b}"
              + (f" -> {', '.join(r['sym'] for r in rows if r['rule_a'] or r['rule_b'])}" if n_a + n_b else ""),
              flush=True)

    def outcomes(self, now):
        """24 h after each recorded jump: what happened (spot 1h candles)"""
        p = os.path.join(DIR, "signals.csv")
        if not os.path.exists(p):
            return
        sig = pd.read_csv(p, usecols=["t", "sym", "close", "indicator", "rule_a", "rule_b"])
        o = os.path.join(DIR, "outcomes.csv")
        done = set()
        if os.path.exists(o):
            done = {(int(r.t), r.sym) for r in pd.read_csv(o, usecols=["t", "sym"]).itertuples()}
        rows = []
        for r in sig.itertuples():
            if (int(r.t), r.sym) in done or now < r.t + DAY + 5 * MIN:
                continue
            k = BB.get(f"{BB.SPOT}/api/v3/klines?symbol={r.sym}&interval=1h&startTime={int(r.t)}&limit=24")
            if not k or len(k) < 24:
                continue
            c = [float(x[4]) for x in k]
            rows.append(dict(t=int(r.t), sym=r.sym, indicator=r.indicator, rule_a=r.rule_a, rule_b=r.rule_b,
                             ret_1h=c[0] / r.close - 1 - COST, ret_4h=c[3] / r.close - 1 - COST,
                             ret_24h=c[23] / r.close - 1 - COST,
                             high_24h=max(float(x[2]) for x in k) / r.close - 1,
                             low_24h=min(float(x[3]) for x in k) / r.close - 1))
            done.add((int(r.t), r.sym))
        self.append("outcomes.csv", rows)
        for r in rows:                                     # the log keeps every result readable from outside
            tag = "A+B" if r["rule_a"] and r["rule_b"] else "A" if r["rule_a"] else "B" if r["rule_b"] else \
                "indicator" if r["indicator"] else "jump"
            print(f"risewatch result {pd.Timestamp(r['t'], unit='ms'):%m-%d %H:%M} {r['sym']} [{tag}] "
                  f"1h {r['ret_1h'] * 100:+.1f}% 4h {r['ret_4h'] * 100:+.1f}% 24h {r['ret_24h'] * 100:+.1f}% "
                  f"high {r['high_24h'] * 100:+.1f}% low {r['low_24h'] * 100:+.1f}%", flush=True)

    def run(self):
        print("risewatch started (records signals only, no trading)", flush=True)
        while True:
            try:
                now = int(time.time() * 1000)
                T = now // H * H
                if self.s["last_hour"] < T and now - T >= 20_000:
                    self.hour(T)
                    self.s["last_hour"] = T
                    self.save()
                    self.outcomes(now)
            except Exception as e:
                import traceback
                print(f"risewatch error {e!r}", flush=True)
                traceback.print_exc()
                time.sleep(60)
            time.sleep(20)


def status():
    o = os.path.join(DIR, "outcomes.csv")
    s = os.path.join(DIR, "signals.csv")
    n = sum(1 for _ in open(s)) - 1 if os.path.exists(s) else 0
    line = f"📡 مراقب الصعود (تسجيل فقط): قفزات مسجلة {max(n, 0):,}"
    if os.path.exists(o):
        d = pd.read_csv(o)
        for k, name in (("rule_a", "A"), ("rule_b", "B")):
            x = d[d[k].astype(str) == "True"]
            if len(x):
                line += f" | القاعدة {name}: {len(x)} نتيجة، متوسط يوم {x.ret_24h.mean() * 100:+.1f}%، رابحة {(x.ret_24h > 0).mean() * 100:.0f}%"
    return line


if __name__ == "__main__":
    Watch().run()
