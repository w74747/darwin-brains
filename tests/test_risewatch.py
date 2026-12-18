import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import risewatch as RW

H, MIN = 3_600_000, 60_000


def test_indicator_numpy_equals_lightgbm():
    t = RW.BB.Trees(RW.MODEL)
    assert t.names == RW.META["features"]
    d = pd.read_csv(os.path.join(ROOT, "tests", "data", "rise_check.csv"))
    assert np.allclose(t.predict(d[t.names].to_numpy(float)), d.pred, atol=1e-9)


def test_jump_detection():
    T = 100 * H
    t = np.arange(T - 3 * 24 * H, T, MIN, dtype=np.int64)
    c = np.ones(len(t))
    c[t >= T - 30 * MIN] = 1.05                            # +5% in the last half hour
    spot = pd.DataFrame(dict(t=t, c=c, qv=np.full(len(t), 1000.0)))
    r1h, r15, liq = RW.jumped(spot, T)
    assert np.isclose(r1h, np.log(1.05)) and np.isclose(r15, 0) and np.isclose(liq, 1440 * 1000)
    assert not RW.jumped_before(spot, T)
    assert RW.jumped_before(spot, T + H)                      # an hour later, this jump makes it 'not fresh'


def test_trade_hours(monkeypatch):
    T = 10 * H
    monkeypatch.setattr(RW, "AGG_PACE", lambda: None)
    trades = {h: [{"a": i, "T": h + i * 1000, "p": "10", "q": "1", "m": i % 2 == 1} for i in range(10)]
              for h in range(T - 2 * H, T, H)}
    trades[T - H].append({"a": 99, "T": T - H + 50_000, "p": "10", "q": "100", "m": False})   # a whale buy

    def fake(url, tries=4):
        if "klines" in url:
            return [[h, 0, 0, 0, 0, 0, 0, "2000", 0, 0, "1500"] for h in range(T - 2 * H, T, H)]
        start = int(url.split("startTime=")[1].split("&")[0])
        return trades.get(start, [])
    monkeypatch.setattr(RW.BB, "get", fake)
    df = RW.trade_hours("XUSDT", T, hours=2)
    last = df[df.t == T].iloc[0]
    assert last.tot == 2000 and last.buy == 1500 and last.maxtrade == 1000
    assert last.big_buy > 0 and last.big_sell == 0
    assert np.isclose(last.big_buy, 1000 * 2000 / 1100)       # scaled to the exact hourly volume


def test_one_hour_end_to_end(tmp_path, monkeypatch):
    T = (pd.Timestamp("2026-06-01").value // 10**6) // H * H
    t = np.arange(T - 32 * 24 * H, T, MIN, dtype=np.int64)
    rng = np.random.default_rng(0)
    c = 10 * np.exp(np.cumsum(rng.normal(0, 0.001, len(t))))
    c[t >= T - 20 * MIN] *= 1.08                              # jumps at the end
    spot = pd.DataFrame(dict(t=t, h=c * 1.001, l=c * 0.999, c=c, qv=np.full(len(t), 2000.0),
                             n=np.full(len(t), 10), tbq=np.full(len(t), 1100.0)))
    monkeypatch.setattr(RW, "DIR", str(tmp_path))
    B = RW.BB
    monkeypatch.setattr(B, "spot_symbols", lambda: ["XUSDT", "YUSDT"])
    monkeypatch.setattr(B, "perp_symbols", lambda: {"XUSDT"})
    monkeypatch.setattr(B, "update_spot", lambda s, u: spot if s == "XUSDT" else spot.assign(c=10.0))
    monkeypatch.setattr(B, "metrics_now", lambda p: None)
    monkeypatch.setattr(B, "funding_now", lambda p: None)
    monkeypatch.setattr(B, "listed_at", lambda s, a: T - 400 * 86_400_000)
    monkeypatch.setattr(RW, "trade_hours", lambda p, T: pd.DataFrame(dict(
        t=[T - H, T], tot=[1e6, 2e6], buy=[5e5, 1.4e6], big_buy=[1e4, 3e5], big_sell=[1e4, 1e4],
        max1s=[1e4, 9e4], maxtrade=[5e3, 6e4], nsec=[3000, 3500])))
    monkeypatch.setattr(B, "get", lambda url, tries=4: {"price": "11"})
    monkeypatch.setattr(B.Bot, "events", lambda self, refresh=False: pd.DataFrame(dict(id=[], t=[], kind=[], title=[], tickers=[])))
    w = RW.Watch()
    w.hour(T)
    s = pd.read_csv(tmp_path / "signals.csv")
    assert list(s.sym) == ["XUSDT"] and s.whale_net_1h.iloc[0] > 0 and s.fresh.iloc[0] == 1
    assert np.isfinite(s.pred.iloc[0])
