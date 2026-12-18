import importlib.util, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scan"))
spec = importlib.util.spec_from_file_location("brain", os.path.join(os.path.dirname(__file__), "..", "scan", "brain.py"))
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)


def fake(n_coins=30, hours=24 * 60, seed=0):
    rng = np.random.default_rng(seed)
    t0 = B.SPLIT - 40 * 86_400_000
    rows = []
    for k in range(n_coins):
        sym = "BTCUSDT" if k == 0 else f"C{k}"
        x = rng.normal(0, 1, hours)
        d = dict(t=t0 + np.arange(hours) * 3_600_000, sym=sym, r_1h=x * 0.01, r_1d=rng.normal(0, .02, hours),
                 r_1w=rng.normal(0, .05, hours), vx_1h_1w=rng.uniform(.5, 2, hours), liq_1d=np.full(hours, 15.0))
        for hz in B.TGT:
            d[f"y_{hz}"] = 0.002 * x + rng.normal(0, 0.01, hours)    # r_1h predicts every horizon a little
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def test_market_ic_and_trading_beat_monkeys():
    df = B.market(fake())
    assert {"btc_1d", "breadth_1d", "rel_1d"} <= set(df.columns)
    test = df[df.t >= B.SPLIT]
    p = test.r_1h.to_numpy()                                        # a perfect-direction "brain"
    m, n = B.ic(p, test.y_1h.to_numpy(), test.t.to_numpy())
    assert m > 0.1 and n > 100
    r = B.trade(test, p, "1h")
    assert r["long_top"]["mean"] > r["monkeys"]["mean"] and r["short_bottom"]["mean"] > r["monkeys_short"]["mean"]


def test_lightgbm_learns_and_explains():
    import lightgbm as lgb
    df = B.market(fake(10, 24 * 30))
    cols = B.feature_cols(df)
    m = lgb.train(dict(objective="l2", verbose=-1, num_leaves=7), lgb.Dataset(df[cols], df.y_1h), 30)
    e = B.explain(m, df[cols], cols, n=3)
    assert e[0]["factor"] == "r_1h" and e[0]["when_high"] > 0 > e[0]["when_low"]


def test_guard_filters_dangerous_coins():
    df = B.market(fake())
    test = df[df.t >= B.SPLIT].copy()
    test["oi_log"] = 1.0; test["ls_acc"] = 1.0
    p = test.r_1h.to_numpy()
    danger = pd.Series(np.where(test.sym == "C1", 1.0, 0.0), index=test.index)   # C1 always dangerous
    B.SERIES.clear()
    B.trade(test, -p, "1h", danger=danger, tag="g")
    assert all("C1" not in s["shorted"].split(",") for s in B.SERIES["g"])
