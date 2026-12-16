import os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import listbot as LB

H = 3_600_000


class FakeAPI:
    def __init__(self):
        self.arts = [(1, "Binance Will List Old (OLD)", 0)]
        self.price, self.hi = 10.0, 10.0
    def articles(self): return self.arts
    def perp_for(self, tic, t0): return f"{tic}USDT" if tic != "NOPERP" else None
    def last_price(self, sym): return self.price
    def high_since(self, sym, t): return self.hi
    def funding_sum(self, sym, a, b): return 0.001


def test_classify_matches_the_study():
    assert LB.classify("Binance Will List Pyth Network (PYTH) with Seed Tag Applied") == ["PYTH"]
    assert LB.classify("Binance Futures Will Launch USDⓈ-M PYTHUSDT Perpetual Contract") == []
    assert LB.classify("Binance Will Delist ABC (ABC)") == []


def test_bot_flow_entry_stop_and_time_exit(tmp_path):
    api, clock, msgs = FakeAPI(), [10 * H], []
    bot = LB.Bot(str(tmp_path / "s.json"), send=msgs.append, now=lambda: clock[0], api=api)
    bot.step()                                                     # first run: old news is ignored
    assert bot.s["pending"] == [] and len(msgs) == 1
    api.arts = [(2, "Binance Will List Alpha (AAA) and Beta (BBB) and (NOPERP)", 10 * H)] + api.arts
    bot.step()
    assert [p["sym"] for p in bot.s["pending"]] == ["AAAUSDT", "BBBUSDT"]
    clock[0] = 11 * H                                              # one hour later: both entered
    bot.step()
    assert len(bot.s["open"]) == 2 and abs(bot.s["open"][0]["stake"] - 100) < 1e-9
    assert abs(bot.s["open"][1]["stake"] - 100) < 1e-9             # 10% of equity (equity counts open stakes)
    api.hi = 12.6                                                  # squeeze over the +25% stop
    clock[0] = 11 * H + 60_000
    bot.step()
    assert len(bot.s["closed"]) == 2 and all(c["reason"] == "وقف الخسارة" for c in bot.s["closed"])
    r = bot.s["closed"][0]["ret"]
    assert abs(r - LB.short_return(10.0, 12.5, 0.001)) < 1e-12 and r < -0.25
    # a new trade that runs its 3 days
    api.hi, api.price = 10.0, 8.0
    api.arts = [(3, "Binance Will List Gamma (CCC)", 20 * H)] + api.arts
    clock[0] = 20 * H; bot.step(); clock[0] = 21 * H; api.price = 10.0; bot.step()
    api.price = 8.0; clock[0] = 21 * H + 72 * H; bot.step()
    last = bot.s["closed"][-1]
    assert last["reason"] == "انتهت 3 أيام" and last["ret"] > 0.15
    reloaded = LB.Bot(str(tmp_path / "s.json"), api=api)
    assert "الحساب" in reloaded.status() and len(reloaded.s["closed"]) == 3


def test_fast_latency_and_fast_trade(tmp_path):
    api, clock, msgs = FakeAPI(), [10 * H], []
    api.first_trade_after = lambda sym, t: ((110.0, t + 50) if t < 10 * H + 100_000 else (120.0, t)) \
        if t >= 10 * H else (100.0, t)
    bot = LB.Bot(str(tmp_path / "s.json"), send=msgs.append, now=lambda: clock[0], api=api)
    bot.step()
    bot.fast(api.arts, clock[0])                                   # first quick look: history only
    assert "latency" not in bot.s
    arts = [(9, "Binance Will List Fast (FST)", 10 * H - 1500)] + api.arts
    bot.fast(arts, 10 * H)
    assert bot.s["latency"] == [1.5] and bot.s["fast_pending"][0]["sym"] == "FSTUSDT"
    clock[0] = 10 * H + 8 * 60_000
    bot.step(arts)
    fc = bot.s["fast_closed"][0]
    assert abs(fc["gone"] - 0.10) < 1e-12 and fc["ret"] > 0.08     # 110 -> 120 minus costs
    assert "⚡" in msgs[-1] and "سرعتنا" in bot.status()
