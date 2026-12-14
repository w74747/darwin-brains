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
    t = np.arange(0, 6000) * 60000
    o = np.full(6000, 100.0); c = o.copy(); h = o.copy()
    i0 = 3000
    h[i0 + 60 + 10] = 130                                     # squeeze 10 min after entry, then back down
    c[i0 + 60 + 4320 - 1] = 80
    w = dict(t=t, o=o, c=c, h=h, l=np.minimum(o, c))
    r = L.trade_returns(w, i0 * 60000, 0.0)
    assert abs(r[("short", 60, 4320)] - 0.20) < 1e-12         # without stop: +20%
    assert abs(r[("short_sl25", 60, 4320)] - (-0.25)) < 1e-12  # stopped at +25%
    assert abs(r[("short_sl40", 60, 4320)] - 0.20) < 1e-12     # 40% stop not hit
