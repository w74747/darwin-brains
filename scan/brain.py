"""The learning brain: learns from the market memory what happened after every hour of every coin, at
9 horizons (1 minute ... 3 months), then sits an exam on months it never saw.

Model: gradient-boosted trees (LightGBM), one per horizon, trained to predict the coin's return over the
horizon from everything known at that moment (scan/features.py + market-wide features added here:
BTC trend over 1h/1d/1w, breadth = share of coins up over 1d, median volume surge).
Only tradable moments are used: at least $500k traded in the last day.
Design: 2022-01 -> 2025-06 (the last 6 design months steer early stopping); rows whose horizon would reach
into the exam are dropped. Exam: 2025-07 -> today, never seen.
Exam questions, per horizon:
  * information: rank correlation between predicted and real returns across coins at each moment (IC)
  * trading: at decision moments spaced by the horizon, BUY the k coins the brain likes most and SHORT the
    k it likes least (perpetuals), net of costs; compared with k RANDOM coins at the same moments (monkeys)
  * explanation: which factors the brain uses most, and in which direction they push
Paper research only. Output: scan/results_brain/report.json (+ importance.csv)
"""
import json, os, sys, subprocess
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import memory as MEM
from features import TGT

OUT = os.environ.get("BRAIN_OUT", "scan/results_brain")
WORK = os.environ.get("BRAIN_WORK", "scan/brain_work")
SPLIT = pd.Timestamp(os.environ.get("BRAIN_SPLIT", "2025-07-01")).value // 10**6
VALID = pd.Timestamp(os.environ.get("BRAIN_VALID", "2025-01-01")).value // 10**6
MIN_LIQ = float(os.environ.get("BRAIN_MIN_LIQ", "500000"))
K = int(os.environ.get("BRAIN_K", "5"))
MAX_ROWS = int(os.environ.get("BRAIN_MAX_ROWS", "6000000"))
COST_LONG, COST_SHORT = 0.001 + 0.0005, 0.0005 + 0.0005            # per side: fee + slippage
H_MS = {k: v * 60_000 for k, v in TGT.items()}
HZ = [h for h in os.environ.get("BRAIN_HZ", ",".join(TGT)).split(",") if h]   # horizons to train
SAVE = os.environ.get("BRAIN_SAVE", "0") == "1"
FINAL = os.environ.get("BRAIN_FINAL", "0") == "1"                   # walk-forward: after a passed exam, learn ALL                     # keep the trained model (paper bot)
GUARD = os.environ.get("BRAIN_GUARD", "1") == "1"


def load():
    os.makedirs(WORK, exist_ok=True)
    from features import fetch
    for name in sorted(MEM.existing("memory-features")):
        if name.startswith("feat_"):
            os.replace(fetch("memory-features", name, WORK), os.path.join(WORK, name))
    drop = tuple(x for x in os.environ.get("BRAIN_DROP", "").split(",") if x)
    parts = []
    for f in sorted(os.listdir(WORK)):
        if not f.startswith("feat_"):
            continue
        p = pd.read_parquet(os.path.join(WORK, f))
        if drop:                                    # left-out factors are never used: free their memory early
            p = p.drop(columns=[c for c in p.columns if c.startswith(drop)])
        for c in p.columns:                         # factors as float32 (targets y_* keep their precision)
            if p[c].dtype == np.float64 and not c.startswith("y_"):
                p[c] = p[c].astype(np.float32)
        parts.append(p)
    df = pd.concat(parts, ignore_index=True)
    df["sym"] = df.sym.astype(str)
    return df


def market(df):
    """market-wide features at every hour (known at that moment)"""
    btc = df[df.sym == "BTCUSDT"][["t", "r_1h", "r_1d", "r_1w"]].rename(        # symbols keep their USDT suffix
        columns={"r_1h": "btc_1h", "r_1d": "btc_1d", "r_1w": "btc_1w"})
    g = df.groupby("t")
    mk = pd.DataFrame({"breadth_1d": g.r_1d.apply(lambda r: float((r > 0).mean())),
                       "mkt_vx": g.vx_1h_1w.median(), "mkt_r_1d": g.r_1d.median()}).reset_index()
    out = df.merge(btc, on="t", how="left").merge(mk, on="t", how="left")
    for c in ("btc_1h", "btc_1d", "btc_1w", "breadth_1d", "mkt_vx", "mkt_r_1d"):
        out[c] = out[c].astype(np.float32)
    out["rel_1d"] = (out.r_1d - out.mkt_r_1d).astype(np.float32)          # coin vs the market
    return out


DROP = tuple(x for x in os.environ.get("BRAIN_DROP", "").split(",") if x)   # factor prefixes left out


def feature_cols(df):
    return [c for c in df.columns if c not in ("t", "sym") and not c.startswith("y_")
            and not (DROP and c.startswith(DROP))]


def ic(pred, y, t):
    """mean cross-sectional rank correlation per moment"""
    d = pd.DataFrame({"p": pred, "y": y, "t": t}).dropna()
    s = d.groupby("t").apply(lambda g: g.p.rank().corr(g.y.rank()) if len(g) >= 10 else np.nan).dropna()
    return float(s.mean()), int(len(s))


SERIES = {}                                                      # per-moment results (portfolio simulation)


def trade(test, pred, hz, k=K, rng=None, danger=None, crowd_q=None, tag=None):
    """long top-k / short bottom-k at moments spaced by the horizon; monkeys = random k coins"""
    rng = rng or np.random.default_rng(0)
    d = test.assign(p=pred).dropna(subset=["p", f"y_{hz}"])
    if danger is not None:
        d = d.assign(danger=danger.reindex(d.index).to_numpy())
    step = max(H_MS[hz], 3_600_000)
    t0 = d.t.min()
    d = d[((d.t - t0) % step) == 0]
    lo, sh, mo, ms = [], [], [], []
    has_perp = "oi_log" in d.columns
    for _, g in d.groupby("t"):
        if len(g) < 4 * k:
            continue
        g = g.sort_values("p")
        y = np.expm1(g[f"y_{hz}"].to_numpy())
        lo.append(np.mean((1 + y[-k:]) * (1 - COST_LONG) / (1 + COST_LONG) - 1))
        pick = rng.choice(len(y), k, replace=False)
        mo.append(np.mean((1 + y[pick]) * (1 - COST_LONG) / (1 + COST_LONG) - 1))
        gs = g[g.oi_log.notna()] if has_perp else g                     # only coins that can be shorted
        if danger is not None:                                          # the guard: skip coins likely to pump
            gs = gs.loc[gs.danger.rank(method="first") <= int(0.7 * len(gs))] if len(gs) >= 10 else gs
        if crowd_q is not None and "ls_acc" in gs:                      # skip coins most people already short
            gs = gs[~(gs.ls_acc <= crowd_q)]
        if len(gs) >= 4 * k:
            ys = np.expm1(gs[f"y_{hz}"].to_numpy())
            fund = gs["fund"].fillna(0).to_numpy() * (TGT[hz] / 480) if "fund" in gs else 0 * ys
            s = (1 - ys) * (1 - COST_SHORT) / (1 + COST_SHORT) - 1 + fund   # a short receives positive funding
            sh.append(np.mean(s[:k]))
            ms.append(np.mean(s[rng.choice(len(s), k, replace=False)]))
            SERIES.setdefault(tag or hz, []).append(dict(t=int(g.t.iloc[0]), short=sh[-1], monkey_short=ms[-1],
                                                  long=lo[-1], monkey=mo[-1],
                                                  shorted=",".join(gs.sym.iloc[:k])))
    f = lambda a: dict(n=len(a), mean=float(np.mean(a)) if a else None, median=float(np.median(a)) if a else None,
                       win=float(np.mean(np.array(a) > 0)) if a else None)
    return dict(long_top=f(lo), short_bottom=f(sh), monkeys=f(mo), monkeys_short=f(ms))


def explain(model, X, cols, n=15):
    """importance (gain) and direction: mean contribution where the factor is high vs low"""
    gain = pd.Series(model.feature_importance("gain"), index=cols).sort_values(ascending=False)
    top = list(gain.index[:n])
    xs = X.sample(min(len(X), 200_000), random_state=0)
    contrib = pd.DataFrame(model.predict(xs, pred_contrib=True)[:, :-1], columns=cols, index=xs.index)
    out = []
    for c in top:
        v = xs[c]
        hi, lo_ = v >= v.quantile(0.8), v <= v.quantile(0.2)
        out.append(dict(factor=c, share=float(gain[c] / gain.sum()),
                        when_high=float(contrib.loc[hi, c].mean()), when_low=float(contrib.loc[lo_, c].mean())))
    return out


def main():
    import lightgbm as lgb
    os.makedirs(OUT, exist_ok=True)
    df = market(load())
    df = df[np.exp(df.liq_1d.astype(float)) >= MIN_LIQ].reset_index(drop=True)
    cols = feature_cols(df)
    print(f"{len(df):,} tradable coin-hours, {df.sym.nunique()} coins, {len(cols)} factors", flush=True)
    rep = dict(rows=int(len(df)), coins=int(df.sym.nunique()), factors=cols,
               design=f"{pd.Timestamp(df.t.min(), unit='ms').date()} -> {pd.Timestamp(SPLIT, unit='ms').date()}",
               exam=f"{pd.Timestamp(SPLIT, unit='ms').date()} -> {pd.Timestamp(df.t.max(), unit='ms').date()}",
               horizons={})
    imp_all = []
    for hz in HZ:
        y = f"y_{hz}"
        des = df[(df.t + H_MS[hz] < SPLIT) & df[y].notna()]
        test = df[(df.t >= SPLIT)]
        if len(des) < 10_000 or test[y].notna().sum() < 1000:
            rep["horizons"][hz] = "not enough data"
            continue
        tr, va = des[des.t + H_MS[hz] < VALID], des[des.t >= VALID]
        if len(tr) > MAX_ROWS:
            tr = tr.sample(MAX_ROWS, random_state=1)
        lo_, hi_ = tr[y].quantile([0.005, 0.995])                   # tame extreme moves while learning
        params = dict(objective="huber", alpha=float(tr[y].abs().quantile(0.9)), learning_rate=0.05,
                      num_leaves=63, min_data_in_leaf=500, feature_fraction=0.8, bagging_fraction=0.7,
                      bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=os.cpu_count())
        dtr = lgb.Dataset(tr[cols], tr[y].clip(lo_, hi_))
        dva = lgb.Dataset(va[cols], va[y].clip(lo_, hi_), reference=dtr)
        m = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        p_va, p_te = m.predict(va[cols]), m.predict(test[cols])
        r = dict(trees=int(m.best_iteration), train_rows=int(len(tr)),
                 ic_valid=ic(p_va, va[y].to_numpy(), va.t.to_numpy()),
                 ic_exam=ic(p_te, test[y].to_numpy(), test.t.to_numpy()),
                 exam_trading=trade(test, p_te, hz), explain=explain(m, des[cols], cols))
        if SAVE:                                                        # the exact brain that sat the exam
            m.save_model(f"{OUT}/model_{hz}.txt", num_iteration=m.best_iteration)
            json.dump(dict(cols=cols, horizon=hz, design_until=str(pd.Timestamp(SPLIT, unit="ms").date()),
                           trees=int(m.best_iteration), min_liq=MIN_LIQ),
                      open(f"{OUT}/model_{hz}.json", "w"), indent=1)
            p_chk = m.predict(test[cols].head(2000), num_iteration=m.best_iteration)
            test.head(2000).assign(pred=p_chk).to_parquet(f"{OUT}/model_{hz}_check.parquet")
        if FINAL:
            ex = r["exam_trading"]["short_bottom"]
            ok = bool(ex["mean"] is not None and ex["mean"] > 0
                      and ex["mean"] > (r["exam_trading"]["monkeys_short"]["mean"] or 0))
            info = dict(horizon=hz, cols=cols, exam_from=str(pd.Timestamp(SPLIT, unit="ms").date()),
                        exam_short=ex, exam_monkeys=r["exam_trading"]["monkeys_short"], passed=ok,
                        trained_until=str(pd.Timestamp(int(df.t.max()), unit="ms").date()), min_liq=MIN_LIQ)
            if ok:                                                      # same recipe, now on every known row
                allr = df[df[y].notna() & (df.t + H_MS[hz] <= int(df.t.max()))]
                if len(allr) > MAX_ROWS:
                    allr = allr.sample(MAX_ROWS, random_state=1)
                fm = lgb.train(params, lgb.Dataset(allr[cols], allr[y].clip(lo_, hi_)), max(int(m.best_iteration), 10))
                fm.save_model(f"{OUT}/live_{hz}.txt")
                info["trees"] = int(fm.num_trees())
            json.dump(info, open(f"{OUT}/live_{hz}.json", "w"), indent=1, default=float)
            print("walk-forward", json.dumps({k: v for k, v in info.items() if k != "cols"}, default=float), flush=True)
        if GUARD and hz in ("1h", "4h", "1d"):                          # the guard brain for shorts
            jump = np.log(1.05) if hz != "1h" else np.log(1.03)
            gd = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500,
                                feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1,
                                num_threads=os.cpu_count(), is_unbalance=True),
                           lgb.Dataset(tr[cols], (tr[y] > jump).astype(int)), 2000,
                           valid_sets=[lgb.Dataset(va[cols], (va[y] > jump).astype(int))],
                           callbacks=[lgb.early_stopping(100, verbose=False)])
            dz = pd.Series(gd.predict(test[cols]), index=test.index)
            crowd = float(des.ls_acc.quantile(0.2)) if "ls_acc" in des else None
            hit = (test[y] > jump)
            top = dz >= dz.quantile(0.8)
            r["guard"] = dict(jump=float(np.expm1(jump)), pump_rate=float(hit.mean()),
                              pump_rate_flagged=float(hit[top].mean()), pump_rate_rest=float(hit[~top].mean()),
                              explain=explain(gd, des[cols], cols, n=10))
            r["exam_trading_guarded"] = trade(test, p_te, hz, danger=dz, crowd_q=crowd, tag=f"{hz}_guarded")
        rep["horizons"][hz] = r
        print(hz, json.dumps({k: v for k, v in r.items() if k != "explain"}), flush=True)
        imp_all += [dict(horizon=hz, **e) for e in r["explain"]]
        json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1, default=float)
    pd.DataFrame(imp_all).to_csv(f"{OUT}/importance.csv", index=False)
    for hz, rows in SERIES.items():
        pd.DataFrame(rows).to_csv(f"{OUT}/series_{hz}.csv", index=False)
    json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
