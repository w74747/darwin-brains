"""Sniping brain, step 2: learn which rise starts keep going, from everything known at that minute.

Inputs: the starts of scan/snipe.py (release scan-snipe) + the hourly memory (release memory-features:
open interest, funding, long/short ratios, whales, order book, announcements, market) of the last full hour
before each start. A LightGBM brain learns, per exit policy, the return of a spot BUY at the next minute's
open. Honest split: learn 2022-01 -> 2024-12, early stop + pick the threshold on 2025-01 -> 06, exam
2025-07 -> now (never seen). Costs: 0.3% per trade (fees + spread + slippage on a fast move).
Output: report.json + exam_trades.csv + the brain (snipe_<policy>.txt) -> branch snipe-results.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM

WORK, OUT = MEM.WORK, os.environ.get("SNIPE_OUT", "out")
H = 3_600_000
COST = 0.003
VAL, SPLIT = [pd.Timestamp(x).value // 10**6 for x in ("2025-01-01", "2025-07-01")]
POLICIES = ["ret_15m", "ret_1h", "ret_4h", "tp5_sl3", "tp10_sl5", "tp20_sl7", "tp30_sl10"]


def load():
    parts = []
    for i in range(40):
        raw = MEM.get(f"https://github.com/{MEM.REPO}/releases/download/scan-snipe/starts_s{i:02d}.parquet")
        if raw:
            p = os.path.join(WORK, f"starts_{i}.parquet")
            open(p, "wb").write(raw)
            parts.append(pd.read_parquet(p))
    st = pd.concat(parts, ignore_index=True)
    st["sym"] = st.sym.astype(str)
    st["hour"] = st.t // H * H                                     # last full hour ends at or before the start
    keys = set(zip(st.sym, st.hour))
    hp = []
    for i in range(20):
        raw = MEM.get(f"https://github.com/{MEM.REPO}/releases/download/memory-features/feat_{i:02d}.parquet")
        if not raw:
            continue
        p = os.path.join(WORK, "feat.parquet")
        open(p, "wb").write(raw)
        t = pq.read_table(p)
        d = t.drop([c for c in t.column_names if c.startswith("y_")]).to_pandas()
        d["sym"] = d.sym.astype(str)
        d = d[[k in keys for k in zip(d.sym, d.t)]]
        hp.append(d.rename(columns={"t": "hour"}))
        os.remove(p)
        print("hourly memory part", i, len(d), flush=True)
    hf = pd.concat(hp, ignore_index=True)
    df = st.merge(hf, on=["sym", "hour"], how="left")
    print("starts", len(st), "with hourly memory", int(df.liq_1d.notna().sum()) if "liq_1d" in df else 0, flush=True)
    return df


def main():
    import lightgbm as lgb
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    df = load()
    X = [c for c in df.columns if c not in ["sym", "t", "hour"] + POLICIES + ["ret_24h", "hi_4h", "lo_4h", "hi_24h", "lo_24h"]]
    tr, va, ex = df.t < VAL, (df.t >= VAL) & (df.t < SPLIT), df.t >= SPLIT
    params = dict(objective="huber", alpha=0.05, learning_rate=0.03, num_leaves=31, min_data_in_leaf=200,
                  feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, seed=1, verbose=-1)
    report = dict(starts=int(len(df)), design=int(tr.sum()), valid=int(va.sum()), exam=int(ex.sum()), policies={})
    keep = []
    for pol in POLICIES:
        y = df[pol].astype(float)
        m = lgb.train(params, lgb.Dataset(df.loc[tr, X], y[tr].clip(-0.5, 0.5)), 3000,
                      valid_sets=[lgb.Dataset(df.loc[va, X], y[va].clip(-0.5, 0.5))],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
        pv = m.predict(df.loc[va, X], num_iteration=m.best_iteration)
        pe = m.predict(df.loc[ex, X], num_iteration=m.best_iteration)
        r = {"all_starts_exam": dict(n=int(ex.sum()), mean=float(y[ex].mean() - COST), win=float((y[ex] - COST > 0).mean())),
             "trees": int(m.best_iteration)}
        for q in (0.8, 0.9, 0.95, 0.98, 0.99):
            thr = float(np.quantile(pv, q))                        # threshold from the validation half-year
            sel = pe >= thr
            ye = y[ex].to_numpy()[sel] - COST
            te = df.t[ex].to_numpy()[sel]
            mon = pd.Series(ye, index=pd.to_datetime(te, unit="ms")).resample("ME").mean().dropna() if len(ye) else pd.Series()
            vv = y[va].to_numpy()[pv >= thr] - COST
            r[f"top{int(round((1 - q) * 100))}%"] = dict(
                valid_mean=float(vv.mean()) if len(vv) else None,
                n=int(sel.sum()), mean=float(ye.mean()) if len(ye) else None, median=float(np.median(ye)) if len(ye) else None,
                win=float((ye > 0).mean()) if len(ye) else None, months_up=f"{int((mon > 0).sum())}/{len(mon)}",
                per_month=float(len(ye) / 18))
            if q == 0.95:
                keep.append(pd.DataFrame({"policy": pol, "t": te, "sym": df.sym[ex].to_numpy()[sel], "ret": ye}))
        imp = pd.Series(m.feature_importance("gain"), index=X).sort_values(ascending=False)
        r["top_factors"] = {k: round(float(v / imp.sum()), 3) for k, v in imp.head(15).items()}
        report["policies"][pol] = r
        m.save_model(os.path.join(OUT, f"snipe_{pol}.txt"), num_iteration=m.best_iteration)
        print(pol, json.dumps({k: v for k, v in r.items() if k != "top_factors"}, default=float), flush=True)
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=1, default=float)
    pd.concat(keep).to_csv(os.path.join(OUT, "exam_trades.csv"), index=False)


if __name__ == "__main__":
    main()
