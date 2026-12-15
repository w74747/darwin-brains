import importlib.util, os
import numpy as np

spec = importlib.util.spec_from_file_location("listings", os.path.join(os.path.dirname(__file__), "..", "scan", "listings.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)


def test_classify_titles():
    assert L.classify("Binance Will List Predict (PREDICT) with Seed Tag Applied") == [("spot", "PREDICT")]
    assert L.classify("Introducing Lombard (BARD) on Binance HODLer Airdrops! Earn BARD With BNB") == [("spot", "BARD")]
    assert L.classify("Binance Will List Pyth Network (PYTH)") == [("spot", "PYTH")]
    assert L.classify("Binance Futures Will Launch USDⓈ-M 1000PEPEUSDT and WIFUSDT Perpetual Contract") == \
        [("perp", "PEPE"), ("perp", "WIF")]
    assert L.classify("Binance Will Delist ABC (ABC)") == []
    assert L.classify("Binance Will Add Predict (PREDICT) on Earn, Buy Crypto, Convert, VIP Loan, Margin & Futures") == []


def test_trade_returns_timing_and_costs():
    t = np.arange(0, 6000) * 60000
    o = np.full(6000, 100.0); c = o.copy()
    i0 = 3000
    c[i0] = 110; o[i0 + 1:] = 110; c[i0 + 1:] = 110          # jump inside the announcement minute
    c[i0 + 5 + 60 - 1] = 121; o[i0 + 5] = 110
    w = dict(t=t, o=o, c=c, h=np.maximum(o, c), l=np.minimum(o, c))
    r = L.trade_returns(w, i0 * 60000 + 5000, 0.001)
    assert abs(r["jump"] - 0.10) < 1e-12 and abs(r["runup"]) < 1e-12
    assert abs(r[("long", 5, 60)] - (1.1 * 0.999 / 1.001 - 1)) < 1e-12
    assert r[("short", 5, 60)] < -0.09
    assert abs(r[("long", 1, 15)] - (0.999 / 1.001 - 1)) < 1e-12     # entered after the jump: only costs


def test_short_stop_loss():
    t = np.arange(0, 9000) * 90000
    o = np.full(9000, 100.0); c = o.copy(); h = o.copy()
    i0 = 3000
    h[i0 + 60 + 10] = 130                                     # squeeze 10 min after entry, then back down
    c[i0 + 60 + 4320 - 1] = 80
    w = dict(t=t, o=o, c=c, h=h, l=np.minimum(o, c))
    r = L.trade_returns(w, i0 * 90000, 0.0)
    assert abs(r[("short", 60, 4320)] - 0.20) < 1e-12         # without stop: +20%
    assert abs(r[("short_sl25", 60, 4320)] - (-0.25)) < 1e-12  # stopped at +25%
    assert abs(r[("short_sl40", 60, 4320)] - 0.20) < 1e-12     # 40% stop not hit


def test_tick_measure():
    import importlib.util, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scan"))
    spec = importlib.util.spec_from_file_location("ticks", os.path.join(os.path.dirname(__file__), "..", "scan", "ticks.py"))
    T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
    t0 = 1_000_000_000
    t = np.array([t0 - 5000, t0 + 500, t0 + 1500, t0 + 3000, t0 + 63000, t0 + 4000_000], float)
    p = np.array([100, 105, 108, 110, 120, 90], float)
    r = T.measure(t, p, t0, 0.0015)
    assert abs(r["move_1"] - 0.08) < 1e-12 and abs(r["move_2"] - 0.10) < 1e-12   # first trade after +1s is 108
    c = 0.0015
    assert abs(r["long_2_300"] - (120 / 110 * (1 - c) / (1 + c) - 1)) < 1e-12 and "long_2_60" not in r
    assert abs(r["peak"] - 0.20) < 1e-12 and r["peak_s"] == 63
