import importlib.util, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scan"))
spec = importlib.util.spec_from_file_location("features", os.path.join(os.path.dirname(__file__), "..", "scan", "features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)


def synth(days=40, seed=0):
    rng = np.random.default_rng(seed)
    n = days * 1440
    t = pd.Timestamp("2024-01-01").value // 10**6 + np.arange(n) * 60_000
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    qv = rng.uniform(1e3, 2e3, n)
    df = pd.DataFrame(dict(t=t, o=c, h=c * 1.001, l=c * 0.999, c=c, qv=qv, n=rng.integers(5, 20, n).astype(np.int32),
                           tbq=qv * 0.5))
    return df.drop(index=np.arange(5000, 5010)).reset_index(drop=True)          # a gap in the data


def test_rows_targets_and_no_look_ahead():
    spot = synth()
    met = pd.DataFrame(dict(t=spot.t[::5].to_numpy(), oi=1.0, oi_usd=np.linspace(1e6, 2e6, len(spot.t[::5])),
                            top_ls_acc=1.1, top_ls_pos=1.2, ls_acc=0.9, taker_ls=1.0))
    fund = pd.DataFrame(dict(t=spot.t[::480].to_numpy(), rate=np.float32(0.0001)))
    ev = pd.DataFrame(dict(t=[spot.t.iloc[3000]], kind=["new_listing"], title=["Binance Will List X (ABC)"],
                           tickers=["ABC"]))
    out = F.coin_rows("ABCUSDT", spot, met, fund, ev)
    g = F.grid(spot)
    lc = np.log(g["c"])
    row = out.iloc[200]
    i = np.searchsorted(g["t"], row.t - 60_000)                      # decision minute
    assert abs(row.r_1h - (lc[i] - lc[i - 60])) < 1e-5 and abs(row.y_4h - (lc[i + 240] - lc[i])) < 1e-5
    assert np.isnan(out.y_3M).all() and abs(out.buy_1h.dropna() - 0.5).max() < 1e-6
    assert out.ev_new_listing_h.iloc[0] > 24 * 300 and out[out.t > spot.t.iloc[3000]].ev_new_listing_h.min() <= 1
    # features must not change when the future changes
    spot2 = spot.copy(); k = len(spot2) // 2
    spot2.loc[k:, ["o", "h", "l", "c"]] *= 1.5; spot2.loc[k:, "qv"] *= 9
    out2 = F.coin_rows("ABCUSDT", spot2, met, fund, ev)
    feats = [c for c in out.columns if not c.startswith("y_") and c not in ("sym",)]
    early = out.t < spot.t.iloc[k] - 60_000
    a, b = out.loc[early, feats].to_numpy(float), out2.loc[early, feats].to_numpy(float)
    assert np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9), rtol=1e-5, atol=1e-6)
