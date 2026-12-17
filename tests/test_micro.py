import io, os, sys, zipfile
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scan"))
import micro as M

H = 3_600_000


def zipped(text):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("x.csv", text)
    return b.getvalue()


def test_trades_hours_whales_bursts_and_hour_end():
    t0 = 1_700_000_000_000 // H * H
    lines = ["agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"]
    lines += [f"{i},10,1,0,0,{t0 + i * 100},false" for i in range(10)]          # 10 small buys, same second
    lines.append(f"99,10,100,0,0,{t0 + 5_000},true")                             # one whale sell ($1000)
    lines.append(f"100,10,2,0,0,{t0 + H + 10},false")                            # next hour
    rows, thr = M.trades_hours(zipped("\n".join(lines)), thr=500.0)
    first = rows.loc[t0 + H]                                                     # t = END of the hour
    assert first.tot == 1100 and first.buy == 100
    assert first.big_sell == 1000 and first.big_buy == 0
    assert first.max1s == 1000 and first.maxtrade == 1000 and first.nsec == 2
    assert rows.loc[t0 + 2 * H].tot == 20
    # microsecond timestamps (2025+ files) and no header give the same result
    lines2 = [l.replace(f",{t0}", f",{t0 * 0}") for l in lines[1:]]
    us = [",".join(x if k != 5 else str(int(x) * 1000) for k, x in enumerate(l.split(","))) for l in lines[1:]]
    rows2, _ = M.trades_hours(zipped("\n".join(us)), thr=500.0)
    assert np.allclose(rows2.loc[t0 + H].to_numpy(float), first.to_numpy(float))


def test_book_hours_last_snapshot_and_mean():
    t0 = pd.Timestamp("2026-01-01")
    lines = ["timestamp,percentage,depth,notional"]
    for k, (b1, a1) in enumerate(((100, 50), (10, 50))):                          # bids pulled in the 2nd snapshot
        ts = (t0 + pd.Timedelta(seconds=30 * k)).strftime("%Y-%m-%d %H:%M:%S")
        for pct, v in ((-0.2, 1), (0.2, 2), (-1, b1), (1, a1), (-2, 300), (2, 300), (-5, 900), (5, 800)):
            lines.append(f"{ts},{pct:.2f},0,{v}")
    r = M.book_hours(zipped("\n".join(lines)))
    row = r.iloc[0]
    assert r.index[0] == t0.value // 10**6 + H
    assert row.b1 == 10 and row.a1 == 50 and row.d1_mean == 105 and row.d1_min == 60 and row.a5 == 800


def test_micro_factors_use_only_the_past():
    import features as F
    t = (np.arange(48) + 1) * H
    rng = np.random.default_rng(1)
    mi = pd.DataFrame(dict(t=t, tot=rng.random(48) * 1e6 + 1e5, buy=5e4, big_buy=1e4, big_sell=2e4, max1s=1e4,
                           maxtrade=5e3, nsec=1000, b02=1, a02=1, b1=10, a1=10, b2=20, a2=20, b5=50, a5=40,
                           d1_mean=20, d1_min=15))
    a = F.micro_features(mi)
    mi2 = mi.copy(); mi2.loc[40:, "tot"] *= 100                       # change the future
    b = F.micro_features(mi2)
    assert np.allclose(a.iloc[:40].fillna(0).to_numpy(), b.iloc[:40].fillna(0).to_numpy())
    assert np.isclose(a.whale_net_1h.iloc[0], (1e4 - 2e4) / (mi.tot.iloc[0] + 1))
