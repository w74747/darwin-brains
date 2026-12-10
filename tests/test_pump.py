import importlib.util, os, sys
import numpy as np, pandas as pd

spec = importlib.util.spec_from_file_location("pump", os.path.join(os.path.dirname(__file__), "..", "scan", "pump.py"))
pump = importlib.util.module_from_spec(spec); spec.loader.exec_module(pump)


def candles(c, qv=1e6):
    c = np.asarray(c, float)
    t = np.arange(len(c)) * 3_600_000 + 1_700_000_000_000
    return pd.DataFrame(dict(t=t, o=np.r_[c[0], c[:-1]], h=np.maximum(np.r_[c[0], c[:-1]], c),
                             l=np.minimum(np.r_[c[0], c[:-1]], c), c=c, qv=qv))


def test_take_profit_stop_and_costs():
    c = [100.0] * 10 + [100, 112, 112, 112]          # signal at 9, entry at open of 10 (=100), +12% next candle
    df = candles(c)
    res, idx = pump.outcomes(df, np.array([9]))
    r, ex = res[(0.10, 0.05, 6)]
    cost = (1 - pump.FEE - pump.SLIP) / (1 + pump.FEE + pump.SLIP)
    assert abs(r[0] - (1.10 * cost - 1)) < 1e-9 and ex[0] == 11       # exit at the take-profit price
    c2 = [100.0] * 10 + [100, 90, 120, 120]                            # stop is hit first
    r2, _ = pump.outcomes(candles(c2), np.array([9]))[0][(0.10, 0.05, 6)]
    assert r2[0] < -0.05                                               # gap below the stop: exit at the open (90)
    r3, _ = pump.outcomes(candles([100.0] * 10 + [100, 101, 102, 103, 104, 105, 106, 107]),
                          np.array([9]))[0][(0.40, 0.10, 6)]
    assert abs(r3[0] - (105 * cost / 100 - 1)) < 1e-9                   # time exit at the close of the 6th candle


def test_no_look_ahead_and_fresh_signals():
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 600)))
    df = candles(c, qv=rng.uniform(1e5, 2e5, 600))
    r1, volx, brk = pump.features(df)
    df2 = df.copy(); df2.loc[400:, ["o", "h", "l", "c", "qv"]] *= 3     # change the future only
    a, b, c_ = pump.features(df2)
    assert np.allclose(np.nan_to_num(r1[:400]), np.nan_to_num(a[:400]))
    assert np.allclose(np.nan_to_num(volx[:400]), np.nan_to_num(b[:400])) and (brk[:400] == c_[:400]).all()
    sig = np.zeros(100, bool); sig[[10, 11, 20, 40, 70]] = True
    assert list(np.flatnonzero(pump.fresh(sig))) == [10, 70]


def test_scan_monkeys_portfolio_end_to_end():
    rng = np.random.default_rng(1)
    data = {}
    for k in range(3):
        n = 2000
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        jumps = rng.choice(np.arange(300, n - 100), 15, replace=False)
        for j in jumps:
            c[j:] *= 1.15
        qv = rng.uniform(2e5, 3e5, n); qv[jumps] *= 20
        data[f"C{k}USDT"] = pump.regular(candles(c, qv))
    tr = pump.scan(data)
    assert len(tr) and set(tr.columns) >= {"sym", "jump", "ret", "t", "exit_t"}
    sel = tr[(tr.jump == 0.08) & (tr.volx == 5) & (tr.tp == 0.1) & (tr.sl == 0.05) & (tr.hold == 24)]
    assert len(sel) > 0 and (sel.exit_t > sel.t).all() | (sel.exit_t >= sel.t).all()
    m = pump.monkeys(data, sel, (0.1, 0.05, 24), reps=2)
    assert len(m) > 0
    end, taken, monthly = pump.portfolio(sel)
    assert taken > 0 and end > 0


def test_main_report_on_synthetic(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    raw = {}
    for k in range(4):
        n = 24 * 400
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        qv = rng.uniform(2e5, 3e5, n)
        for j in rng.choice(np.arange(300, n - 100), 40, replace=False):
            c[j:] *= 1.12; qv[j] *= 15
        df = candles(c, qv); df["t"] = np.arange(n) * 3_600_000 + pd.Timestamp("2024-06-01").value // 10**6
        raw[f"C{k}USDT"] = df
    monkeypatch.setattr(pump, "symbols", lambda: list(raw))
    monkeypatch.setattr(pump, "load", lambda s: raw[s])
    monkeypatch.setattr(pump, "SPLIT", pd.Timestamp("2025-01-01").value // 10**6)
    monkeypatch.setattr(pump, "OUT", str(tmp_path))
    monkeypatch.setattr(pump, "MIN_N", 10)
    import json
    pump.main()
    rep = json.load(open(tmp_path / "report.json"))
    assert rep["coins"] == 4 and "context" in rep and rep["top"]
    assert rep["top"][0]["test"]["n"] > 0 and rep["top"][0]["monkeys"]["n"] > 0
