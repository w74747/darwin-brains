import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import brainbot as BB

MIN, DAY = 60_000, 86_400_000


def test_numpy_trees_match_lightgbm():
    """the bot's numpy model gives exactly what LightGBM gave on exam rows (saved by the training run)"""
    t = BB.Trees(os.path.join(ROOT, "brains", "brain_1d.txt"))
    d = pd.read_csv(os.path.join(ROOT, "tests", "data", "brain_1d_check.csv"))
    p = t.predict(d[t.names].to_numpy(float))
    assert np.allclose(p, d.pred, atol=1e-9)


def test_features_from_a_32_day_cache_equal_the_full_history():
    """features need at most 30 days back: a 32-day cache gives the same numbers as the whole memory"""
    import features as F
    rng = np.random.default_rng(0)
    n = 60 * 1440
    t = np.arange(n, dtype=np.int64) * MIN
    c = 10 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    spot = pd.DataFrame(dict(t=t, h=c * 1.001, l=c * 0.999, c=c, qv=rng.random(n) * 1e4, n=rng.integers(1, 50, n),
                             tbq=rng.random(n) * 5e3))
    ev = pd.DataFrame(dict(t=[int(t[100])], kind=["news"], tickers=["ABC"]))
    T = int(t[-1]) + MIN
    full = F.coin_rows("ABCUSDT", spot, None, None, ev)
    part = F.coin_rows("ABCUSDT", spot[spot.t >= T - BB.KEEP].reset_index(drop=True), None, None, ev)
    a, b = full[full.t == T].iloc[0], part[part.t == T].iloc[0]
    for col in full.columns:
        if col in ("t", "sym", "age_d") or col.startswith("y_"):
            continue
        assert np.isclose(float(a[col]), float(b[col]), rtol=1e-4, equal_nan=True), col


def test_short_accounting_stop_and_funding(tmp_path, monkeypatch):
    monkeypatch.setattr(BB, "funding_between", lambda perp, a, b: 0.001)
    bot = BB.Bot(str(tmp_path / "s.json"))
    bot.s["cash"] = 1000 - 40
    bot.s["open"] = [dict(sym="AUSDT", perp="AUSDT", entry=10.0, t=0, stake=40.0, hot=False)]
    monkeypatch.setattr(BB, "high_since", lambda perp, t0: 16.0)       # +60%: the 50% stop fires
    bot.check_stops()
    assert bot.s["open"] == []
    r = bot.s["closed"][0]["ret"]
    assert np.isclose(r, (2 - 1.5) * (1 - BB.COST) / (1 + BB.COST) - 1 + 0.001)
    assert np.isclose(bot.s["cash"], 1000 + 40 * r)
    assert "عقل البيع اليومي" in bot.status()


def test_get_reads_gzip(monkeypatch):
    import gzip, io, json as js

    class R(io.BytesIO):
        headers = {"Content-Encoding": "gzip"}
        def __enter__(self): return self
        def __exit__(self, *a): pass
    monkeypatch.setattr(BB.urllib.request, "urlopen", lambda req, timeout: R(gzip.compress(js.dumps([1, 2]).encode())))
    assert BB.get("https://x") == [1, 2]


def test_book_and_trades_journal_numbers(monkeypatch):
    monkeypatch.setattr(BB, "FUT_PACE", lambda: None)
    book = {"T": 1, "bids": [["99.9", "10"], ["99", "10"], ["90", "100"]], "asks": [["100.1", "5"], ["101.5", "5"], ["120", "1"]]}
    now = 10 * 3_600_000
    trades = [{"T": now - 1000 * i, "p": "10", "q": "1", "m": i % 2 == 0} for i in range(199)] + \
             [{"T": now - 500, "p": "10", "q": "500", "m": False}]                       # one whale buy
    calls = []

    def fake(url, tries=4):
        calls.append(url)
        if "depth" in url:
            return book
        return trades if len(calls) == 1 else []
    monkeypatch.setattr(BB, "get", fake)
    b = BB.book_now("XUSDT")
    assert np.isclose(b["b1"], 99.9 * 10 + 99 * 10) and np.isclose(b["a1"], 100.1 * 5)
    assert np.isclose(b["a2"], 100.1 * 5 + 101.5 * 5) and b["full_depth"]
    calls.clear()
    monkeypatch.setattr(BB.time, "time", lambda: now / 1000)
    w = BB.trades_now("XUSDT", hours=1)
    assert w["trades"] == 200 and w["maxtrade"] == 5000 and w["whale_net"] > 0.7


def test_tokenized_stocks_are_skipped():
    crypto = {"baseAsset": "SHIB", "permissionSets": [["SPOT", "TRD_GRP_015", "TRD_GRP_016", "TRD_GRP_017"]]}
    eden = {"baseAsset": "EDEN", "permissionSets": [["SPOT", "TRD_GRP_016", "TRD_GRP_017"]]}
    stock = {"baseAsset": "SOXLB", "permissionSets": [["SPOT", "TRD_GRP_017", "TRD_GRP_018"]]}
    arb = {"baseAsset": "ARB", "permissionSets": [["SPOT", "TRD_GRP_017"]]}       # 3 letters: never a stock token
    assert not BB.is_stock(crypto) and not BB.is_stock(eden) and BB.is_stock(stock) and not BB.is_stock(arb)


def test_equity_counts_open_stakes():
    import brainbot as BB
    b = BB.Bot.__new__(BB.Bot)
    b.s = dict(cash=800.0, open=[dict(perp="XUSDT", entry=10.0, stake=200.0)], closed=[])
    assert abs(b.equity() - 1000.0) < 1e-9                       # unchanged price: nothing lost
    assert abs(b.equity({"XUSDT": 9.0}) - 1020.0) < 1e-9         # short gains 10% of 200
