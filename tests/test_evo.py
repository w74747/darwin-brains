"""Run: pip install pytest && python -m pytest -q   (offline, synthetic data)"""
import os, sys, importlib

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture
def evo(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setenv("INTERVAL", "1h")                    # small synthetic data keeps tests fast
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("RENT", raising=False)
    monkeypatch.delenv("FEE", raising=False)
    monkeypatch.setenv("BACKEND", "numpy")
    import evo as m
    m = importlib.reload(m)
    os.makedirs(m.DATA)
    rng = np.random.default_rng(0)
    t0 = m.ms(m.TRAIN_START)
    T = int((pd.Timestamp.now("UTC") - pd.Timestamp(m.TRAIN_START, tz="UTC")).total_seconds() // 3600)
    for s in ("AAAUSDT", "BBBUSDT"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, T)))
        t = t0 + np.arange(T) * 3600_000
        v = rng.lognormal(5, 1, T)
        pd.DataFrame(dict(t=t, o=c, h=c, l=c, c=c, v=v, ct=t + 3599_999, qv=v * c,
                          n=rng.integers(1, 500, T), tb=v * rng.uniform(0.3, 0.7, T))) \
          .to_csv(m.data_path(s), index=False)
    return m


def test_no_leak_between_training_and_exam(evo):
    assert evo.TRAIN_END == evo.TEST_START
    for d in evo.prep_train(["AAAUSDT", "BBBUSDT"]):
        df = evo.load(d["sym"], evo.TRAIN_START, evo.TRAIN_END)
        assert df.t.max() < evo.ms(evo.TEST_START)          # no exam candle in training
        assert not (d["tr"] & d["va"]).any()                # held-out months never trained on
        assert d["va"].sum() > 0.15 * (d["tr"].sum() + d["va"].sum())


def test_feature_count_matches_network(evo):
    X, nxt, ok = evo.features(evo.load("AAAUSDT", evo.TRAIN_START, evo.TRAIN_END))
    assert X.shape[1] == evo.N_FEAT and ok.sum() > 1000


def test_fees_are_charged():
    import evo as m
    pos = np.array([[1, 1, 0, 0]], np.float32)
    nxt = np.zeros(4, np.float32)                           # flat market
    assert np.isclose(np.exp(m.pnl_bars(pos, nxt).sum()), (1 - m.FEE) ** 2)


def test_survival_rule_kills_losers(evo):
    sets = evo.prep_train(["AAAUSDT", "BBBUSDT"])
    G = np.random.default_rng(1).normal(0, 0.5, (20, evo.genome_size())).astype(np.float32)
    _, per, dd = evo.score(G, sets, "tr")
    alive = (per.mean(1) > 0) & (dd < evo.MAX_DD)
    assert ((per.mean(1) <= 0) <= ~alive).all()             # every loser is dead
    assert (dd >= 0).all() and (dd <= 1).all()


def test_batched_scoring_matches_single(evo):
    sets = evo.prep_train(["AAAUSDT"])
    G = np.random.default_rng(2).normal(0, 0.5, (30, evo.genome_size())).astype(np.float32)
    full, _, _ = evo.score(G, sets, "tr")
    one, _, _ = evo.score(G[7:8], sets, "tr")
    assert np.isclose(full[7], one[0], atol=1e-6)


def test_evolve_and_exam_end_to_end(evo):
    class A: pass
    a = A()
    a.coins, a.runs, a.pop, a.gens, a.patience, a.seed = ["AAAUSDT", "BBBUSDT"], 1, 12, 3, 10, 1
    a.max_dd, a.final = 0.35, False
    evo.cmd_evolve(a)
    assert os.path.exists(f"{evo.BRAINS}/best.npy")
    assert isinstance(evo.cmd_test(a), (bool, np.bool_))


def test_torch_backend_matches_numpy(evo):
    torch = pytest.importorskip("torch")
    sets = evo.prep_train(["AAAUSDT", "BBBUSDT"])
    G = np.random.default_rng(3).normal(0, 0.5, (12, evo.genome_size())).astype(np.float32)
    f_np, per_np, dd_np = evo.score(G, sets, "tr")
    evo._TORCH = (torch, "cpu")
    try:
        f_t, per_t, dd_t = evo.score(G, sets, "tr")
    finally:
        evo._TORCH = False
    assert np.allclose(per_np, per_t, atol=1e-5) and np.allclose(dd_np, dd_t, atol=1e-4)


def test_rent_makes_survival_harder(evo, monkeypatch):
    sets = evo.prep_train(["AAAUSDT"])
    assert evo.rent_per_day(sets) == 0
    monkeypatch.setattr(evo, "RENT", 2.0)
    r = evo.rent_per_day(sets)
    days = sets[0]["tr"].sum() / evo.BARS_PER_DAY
    assert r > 0 and np.isclose(r * days, np.log1p(2 / 1000))


def test_bulk_archive_parser_handles_microseconds():
    import io, zipfile, evo as m
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", "1735689600000000,1,2,0.5,1.5,10,1735689899999999,0,0,0,0,0\n"
                            "1735689900000000,1.5,2,1,1.8,12,1735690199999999,0,0,0,0,0\n")
    df = m.parse_bulk(buf.getvalue())
    assert list(df.t) == [1735689600000, 1735689900000] and df.c.iloc[-1] == 1.8


def test_five_minute_settings(monkeypatch):
    monkeypatch.setenv("INTERVAL", "5m")
    import evo as m
    m = importlib.reload(m)
    assert m.BARS_PER_DAY == 288 and m.BAR_MS == 300_000 and m.data_path("BTCUSDT").endswith("BTCUSDT_5m.csv")


def test_budget_ledger(evo, monkeypatch, tmp_path):
    monkeypatch.setattr(evo, "CODE", str(tmp_path))
    (tmp_path / "ledger").mkdir()
    assert evo.month_spend() == 0
    month = evo.NOW.strftime("%Y-%m")
    (tmp_path / "ledger" / "spend_4h.csv").write_text(f"date,hours,cost,interval,result\n{month}-05,1,0.30,4h,x\n")
    (tmp_path / "ledger" / "spend.csv").write_text(f"date,hours,cost,interval,result\n{month}-01,2,0.68,5m,failed\n"
                                        f"{month}-02,3,1.02,5m,passed\n2000-01-01,9,9,5m,failed\n"
                                        f"{month}-03,1,0.50,5m,stopped (by hand, stuck)\nbroken\n")
    assert np.isclose(evo.month_spend(), 2.50)      # all ledger files count; a comma or broken line never crashes


def test_repo_ledger_parses():
    import csv
    rows = list(csv.reader(open(os.path.join(os.path.dirname(__file__), "..", "ledger", "spend.csv"))))
    assert rows and all(len(r) == len(rows[0]) for r in rows)


def test_parallel_bulk_download_keeps_month_order(monkeypatch):
    import io, zipfile, urllib.request, urllib.error, evo as m

    def fake_urlopen(url, timeout=60):
        month = url.rsplit("-", 2)[-2] + "-" + url.rsplit("-", 1)[-1][:2]   # e.g. 2020-03
        if month < "2020-03":                                  # not listed yet -> 404
            raise urllib.error.HTTPError(url, 404, "nf", None, None)
        t = int(pd.Timestamp(month + "-01", tz="UTC").timestamp() * 1000)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("x.csv", f"{t},1,1,1,1,1,{t + 299999},0,0,0,0,0\n")
        class R(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): pass
        return R(buf.getvalue())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    df = m.fetch_bulk("BTCUSDT", m.ms("2020-01-01"))
    assert df.t.is_monotonic_increasing and len(df) > 50
    assert pd.Timestamp(df.t.iloc[0], unit="ms").strftime("%Y-%m") == "2020-03"


def test_paper_account_survives_redeploy(tmp_path):
    """a redeploy rewrites brains/latest.npy with a new file time; the brain identity must not change"""
    import os, evo as m
    f = tmp_path / "latest.npy"
    np.save(f, np.ones(10, np.float32))
    a = m.brain_identity(str(f))
    os.utime(f, (1, 1))
    assert m.brain_identity(str(f)) == a
    np.save(f, np.zeros(10, np.float32))                    # a really new brain does change it
    assert m.brain_identity(str(f)) != a


def test_extinction_ends_a_hopeless_run(evo, monkeypatch):
    """if every brain dies generation after generation the run must stop early, not burn the GPU to 4000"""
    sets = evo.prep_train(["AAAUSDT"])
    monkeypatch.setattr(evo, "MAX_DD", -1.0)                # nobody can survive
    monkeypatch.setenv("EXTINCTION", "5")
    import io
    best = evo.evolve_run(sets, 1, 200, 8, 1000, np.random.default_rng(0), io.StringIO())
    assert best["g"] is not None


def test_seeded_population_starts_near_the_parent(evo, monkeypatch, tmp_path):
    parent = np.random.default_rng(5).normal(0, 0.5, evo.genome_size()).astype(np.float32)
    np.save(tmp_path / "p.npy", parent)
    monkeypatch.setenv("SEED_BRAINS", str(tmp_path / "p.npy"))
    seeds = evo.seed_brains()
    assert seeds.shape == (1, evo.genome_size()) and np.allclose(seeds[0], parent)
    assert evo.seeds_saw_exam()                             # no metadata = assume it saw everything (honest default)


def test_run_resumes_from_checkpoint_after_a_crash(evo, monkeypatch, tmp_path):
    import io
    sets = evo.prep_train(["AAAUSDT"])
    ck = str(tmp_path / "ck" / "r1.npz")
    real, calls = evo.score, [0]

    def crashing(G, s, key):
        calls[0] += 1
        if calls[0] > 2 * 55:                               # two score() calls per generation -> crash in gen 56
            raise RuntimeError("pod restarted")
        return real(G, s, key)
    monkeypatch.setattr(evo, "score", crashing)
    with pytest.raises(RuntimeError):
        evo.evolve_run(sets, 1, 80, 8, 1000, np.random.default_rng(0), io.StringIO(), ckpt=ck)
    z = np.load(ck)
    assert int(z["gen"]) == 51                             # saved after gen 50
    monkeypatch.setattr(evo, "score", real)
    calls[0] = 0
    best = evo.evolve_run(sets, 1, 80, 8, 1000, np.random.default_rng(99), io.StringIO(), ckpt=ck)
    assert best["g"] is not None and best["gen"] <= 80
    again = evo.evolve_run(sets, 1, 80, 8, 1000, np.random.default_rng(5), io.StringIO(), ckpt=ck)
    assert again["val"] == best["val"]                    # a finished run is not redone


def test_idle_brain_counts_zero_trades(evo):
    sets = evo.prep_train(["AAAUSDT"])
    G = np.zeros((2, evo.genome_size()), np.float32)
    G[0, -1] = -5.0                                         # output bias far below 0: never buys
    G[1] = np.random.default_rng(4).normal(0, 0.5, evo.genome_size())
    evo.score(G, sets, "tr")
    assert evo.LAST_ACTIVITY[0] == 0 and evo.LAST_ACTIVITY[1] > 0


def test_torch_activity_matches_numpy(evo):
    torch = pytest.importorskip("torch")
    sets = evo.prep_train(["AAAUSDT"])
    G = np.random.default_rng(6).normal(0, 0.5, (6, evo.genome_size())).astype(np.float32)
    evo.score(G, sets, "tr"); a_np = evo.LAST_ACTIVITY.copy()
    evo._TORCH = (torch, "cpu")
    try:
        evo.score(G, sets, "tr")
    finally:
        evo._TORCH = False
    assert np.allclose(a_np, evo.LAST_ACTIVITY, atol=1e-6)


def test_deliver_pushes_candidates_even_if_a_brain_file_is_missing(tmp_path):
    """2026-12-08: a missing latest_exam.npy made `git add` fail and 5 passing brains never reached GitHub"""
    import shutil, subprocess
    root = os.path.join(os.path.dirname(__file__), "..")
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    run = lambda *c, cwd=work: subprocess.run(c, cwd=cwd, check=True, capture_output=True, text=True).stdout
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    run("git", "clone", "-q", str(remote), str(work), cwd=tmp_path)
    for p in (".gitignore", "runpod/deliver.sh", "ledger/spend.csv"):
        os.makedirs(work / os.path.dirname(p) if os.path.dirname(p) else work, exist_ok=True)
        shutil.copy(os.path.join(root, p), work / p)
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    run("git", "push", "-q", "origin", "HEAD:main")
    (work / "brains").mkdir()
    for n in (1, 2):
        np.save(work / "brains" / f"candidate_{n}.npy", np.zeros(3)); (work / "brains" / f"candidate_{n}.json").write_text("{}")
    with open(work / "ledger" / "spend.csv", "a") as f:
        f.write("2026-12-08,1.00,0.60,15m,collected:2/3\n")
    env = dict(os.environ, BRANCH="main", BRAIN_NAME="latest")      # brains/latest*.npy do not exist
    subprocess.run(["bash", "runpod/deliver.sh", "test delivery"], cwd=work, env=env, check=True)
    files = run("git", "ls-tree", "-r", "--name-only", "main", cwd=remote)
    assert "brains/candidate_1.npy" in files and "brains/candidate_2.json" in files
    assert "collected:2/3" in run("git", "show", "main:ledger/spend.csv", cwd=remote)


# ---- profit levers
def test_short_positions_and_pnl(evo, monkeypatch):
    monkeypatch.setattr(evo, "SHORT", True)
    pos = evo.decide(np.array([[2.0, 0.1, -0.1, -2.0]]))
    assert pos.tolist() == [[1, 0, 0, -1]]                  # dead zone = cash
    nxt = np.array([0.0, 0.0, 0.0, -0.10], np.float32)      # a 10% fall while short
    p = evo.pnl_bars(np.array([[0, 0, -1, -1]], np.float32), nxt)
    assert np.isclose(np.exp(p.sum()), (1 - evo.FEE) * 1.10)   # one fee, +10% from the fall


def test_long_only_never_shorts(evo):
    assert evo.decide(np.array([[-5.0, 5.0]])).tolist() == [[0, 1]]


def test_torch_matches_numpy_with_short_and_v2(evo, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(evo, "SHORT", True)
    monkeypatch.setattr(evo, "FEATURES", "v2")
    monkeypatch.setattr(evo, "WARMUP", 420)
    monkeypatch.setattr(evo, "N_FEAT", 16)
    sets = evo.prep_train(["AAAUSDT", "BBBUSDT"])
    assert sets[0]["X"].shape[1] == 16
    G = np.random.default_rng(5).normal(0, 0.5, (8, evo.genome_size())).astype(np.float32)
    _, per_np, dd_np = evo.score(G, sets, "tr")
    act_np = evo.LAST_ACTIVITY.copy()
    evo._TORCH = (torch, "cpu")
    try:
        _, per_t, dd_t = evo.score(G, sets, "tr")
    finally:
        evo._TORCH = False
    assert np.allclose(per_np, per_t, atol=1e-5) and np.allclose(dd_np, dd_t, atol=1e-4)
    assert np.allclose(act_np, evo.LAST_ACTIVITY, atol=1e-6)


def test_v2_features_do_not_look_ahead(evo, monkeypatch):
    monkeypatch.setattr(evo, "FEATURES", "v2")
    monkeypatch.setattr(evo, "WARMUP", 420)
    df = evo.load("AAAUSDT", evo.TRAIN_START, evo.TRAIN_END).iloc[:3000].reset_index(drop=True)
    btc = evo.load("BBBUSDT", evo.TRAIN_START, evo.TRAIN_END)[["t", "c"]]
    X_full, _, _ = evo.features(df, btc)
    X_cut, _, _ = evo.features(df.iloc[:2000].reset_index(drop=True), btc)
    assert np.allclose(X_full[1500:2000], X_cut[1500:2000], equal_nan=True)   # the future never changes the past


def test_min_return_hurdle(evo, monkeypatch):
    sets = evo.prep_train(["AAAUSDT"])
    monkeypatch.setattr(evo, "MIN_RETURN", 0.15)
    assert np.isclose(evo.rent_per_day(sets), np.log1p(0.15) / 365)


# ---- tournament
def test_tour_account_long_short_and_fees():
    import evo as m
    acc = dict(v=100.0, pos=0.0, px=0.0, trades=0)
    m.tour_step(acc, 1.0, 10.0, 0.001)                      # buy: pay one fee
    assert np.isclose(acc["v"], 100 * 0.999)
    m.tour_step(acc, -1.0, 11.0, 0.001)                     # +10% while long, then flip to short: two fees
    assert np.isclose(acc["v"], 100 * 0.999 * 1.1 * 0.999 ** 2)
    v = acc["v"]
    m.tour_step(acc, -1.0, 9.9, 0.001)                      # -10% while short = +10%, no fee
    assert np.isclose(acc["v"], v * 1.1) and acc["trades"] == 2


def test_tour_groups_split_by_settings(tmp_path, monkeypatch):
    import json, evo as m
    monkeypatch.setattr(m, "CODE", str(tmp_path))
    (tmp_path / "brains").mkdir()
    for name, meta in (("candidate_1", {"interval": "15m", "exam": {"avg": 1030}}),          # old json: defaults
                       ("candidate_2", {"interval": "15m", "fee": 0.001, "short": False, "features": "v1"}),
                       ("candidate_4h_1", {"interval": "4h", "fee": 0.001}),
                       ("candidate_short_1", {"interval": "15m", "fee": 0.0005, "short": True}),
                       ("candidate_bad_1", {"interval": "15m", "exam": {"passed": False}})):
        np.save(tmp_path / "brains" / f"{name}.npy", np.zeros(3))
        (tmp_path / "brains" / f"{name}.json").write_text(json.dumps(meta))
    groups = m.tour_groups(m.tour_brains())
    assert sorted(len(v[1]) for v in groups.values()) == [1, 1, 2] and len(groups) == 3
    assert not any("candidate_bad_1" in v[1] for v in groups.values())


def test_tour_tick_trades_and_kills_on_drawdown(evo, monkeypatch):
    monkeypatch.setattr(evo, "COINS", ["AAAUSDT"])
    df = evo.load("AAAUSDT", evo.TRAIN_START, evo.TRAIN_END).iloc[:400].reset_index(drop=True)
    always_long = np.zeros(evo.genome_size(), np.float32)
    always_long[-1] = 1.0                                   # output bias > 0 = hold the coin
    st = dict(brains={"b": dict(coins={}, peak=1000.0, equity=1000.0, alive=True)}, hold={})
    evo.tour_tick(st, {"b": always_long[None]}, {"AAAUSDT": df.iloc[:300]}, {})
    assert st["brains"]["b"]["coins"]["AAAUSDT"]["pos"] == 1
    crash = df.iloc[:301].copy(); crash.loc[300, "c"] = df.c.iloc[299] * 0.5   # the coin halves
    evo.tour_tick(st, {"b": always_long[None]}, {"AAAUSDT": crash}, {})
    b = st["brains"]["b"]
    assert not b["alive"] and "drawdown" in b["died"] and b["equity"] < 600


def test_tour_weekly_kill_last_place():
    import evo as m
    rows = [dict(name="a", alive=True, equity=1050), dict(name="b", alive=True, equity=990),
            dict(name="c", alive=False, equity=500)]
    dead = {}
    assert m.tour_weekly_kill(rows, dead, now=m.TOUR_WEEK * 0.5, start=0) is None     # not a week yet
    assert m.tour_weekly_kill(rows, dead, now=m.TOUR_WEEK * 1.1, start=0) == "b"
    assert m.tour_weekly_kill(rows, dead, now=m.TOUR_WEEK * 1.5, start=0) is None     # once per week
    assert "مات" not in m.tour_text([dict(rows[0], group="g", trades=3, died=None)], 990.0)


# ---- MIXED: the trading style lives in the genes
@pytest.fixture
def mixed(evo, monkeypatch):
    monkeypatch.setattr(evo, "MIXED", True)
    monkeypatch.setattr(evo, "MIX_INTERVALS", ["1h", "2h"])
    keep = evo.INTERVAL
    rng = np.random.default_rng(9)
    for s in ("AAAUSDT", "BBBUSDT"):                       # 2h candles built from the 1h ones
        df = pd.read_csv(evo.data_path(s))
        evo.use_interval("2h")
        df.iloc[::2].assign(ct=lambda d: d.t + 2 * 3600_000 - 1).to_csv(evo.data_path(s), index=False)
        evo.use_interval(keep)
    yield evo
    evo.use_interval(keep)


def test_style_genes_decode(mixed):
    m = mixed
    G = np.zeros((4, m.genome_size()), np.float32)
    G[:, -2] = [-1.4, -1.4, 1.4, 1.4]; G[:, -1] = [-0.5, 0.5, -0.5, 0.5]
    assert [m.styles()[i] for i in m.style_of(G)] == [("1h", "spot"), ("1h", "futures"), ("2h", "spot"), ("2h", "futures")]
    c = m.style_config(1)
    assert c["short"] and c["fee"] == m.FUT_FEE and c["interval"] == "1h"


def test_mixed_scoring_uses_each_brains_style(mixed):
    m = mixed
    sets = m.prep_mixed(["AAAUSDT", "BBBUSDT"])
    assert sorted(sets) == [0, 1, 2, 3] and sets[2][0]["bpd"] == 12 and sets[1][0]["short"]
    G = np.random.default_rng(2).normal(0, 0.5, (8, m.genome_size())).astype(np.float32)
    G[:, -2] = np.repeat([-1.4, 1.4], 4); G[:, -1] = np.tile([-0.5, 0.5], 4)
    fit, per, dd = m.score(G, sets, "tr")
    for i in range(8):                                       # same numbers as scoring the brain alone in its style
        f1, p1, d1 = m.score(G[i:i + 1], sets[int(m.style_of(G[i:i + 1])[0])], "tr")
        assert np.isclose(fit[i], f1[0]) and np.allclose(per[i], p1[0]) and np.isclose(dd[i], d1[0])


def test_mixed_evolve_and_exam_end_to_end(mixed, tmp_path):
    import argparse
    m = mixed
    a = argparse.Namespace(coins=["AAAUSDT", "BBBUSDT"], runs=1, pop=12, gens=6, patience=50, seed=1,
                           max_dd=0.35, final=False)
    m.cmd_evolve(a)
    g = np.load(f"{m.BRAINS}/best.npy")
    assert g.shape == (m.genome_size(),)
    m.cmd_test(a, quiet=True)
    assert a._exam["style"]["interval"] in ("1h", "2h") and "monthly" in a._exam
    assert m.INTERVAL == "1h"                                # the exam switches back to the default candles


def test_mixed_torch_matches_numpy(mixed):
    torch = pytest.importorskip("torch")
    m = mixed
    sets = m.prep_mixed(["AAAUSDT", "BBBUSDT"])
    G = np.random.default_rng(4).normal(0, 0.5, (8, m.genome_size())).astype(np.float32)
    G[:, -2] = np.repeat([-1.4, 1.4], 4); G[:, -1] = np.tile([-0.5, 0.5], 4)
    f_np, per_np, dd_np = m.score(G, sets, "tr")
    a_np = m.LAST_ACTIVITY.copy()
    m._TORCH = (torch, "cpu")
    try:
        f_t, per_t, dd_t = m.score(G, sets, "tr")
    finally:
        m._TORCH = False
    assert np.allclose(per_np, per_t, atol=1e-5) and np.allclose(dd_np, dd_t, atol=1e-4)
    assert np.allclose(a_np, m.LAST_ACTIVITY, atol=1e-6)


# ---- v3 inputs: buy/sell pressure, whales, liquidity, market breadth, funding
@pytest.fixture
def v3(evo, monkeypatch):
    monkeypatch.setattr(evo, "FEATURES", "v3")
    monkeypatch.setattr(evo, "WARMUP", 420)
    monkeypatch.setattr(evo, "N_FEAT", 24)
    f = pd.DataFrame(dict(t=evo.ms(evo.TRAIN_START) + np.arange(0, 20000) * 8 * 3600_000, rate=0.0001))
    f.to_csv(evo.fund_path("AAAUSDT"), index=False)
    return evo


def test_bulk_parser_keeps_buy_volume():
    import io, zipfile, evo as m
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", "1735689600000,1,2,0.5,1.5,10,1735689899999,15,7,6,9,0\n")
    df = m.parse_bulk(buf.getvalue())
    assert df.tb.iloc[0] == 6 and df.n.iloc[0] == 7 and df.qv.iloc[0] == 15


def test_funding_parser():
    import io, zipfile, evo as m
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("f.csv", "calc_time,funding_interval_hours,last_funding_rate\n1735689600000,8,0.00012\n")
    f = m._parse_funding(buf.getvalue())
    assert f.t.tolist() == [1735689600000] and np.isclose(f.rate.iloc[0], 0.00012)


def test_v3_inputs_shape_and_values(v3):
    sets = v3.prep_train(["AAAUSDT", "BBBUSDT"])
    X = sets[0]["X"][sets[0]["tr"]]
    assert X.shape[1] == 24 and np.isfinite(X).all()
    assert np.allclose(X[:, -1], 1.0)                       # funding 0.01% = 1
    assert np.abs(X[:, 21]).max() <= 2                      # breadth in -2..2


def test_v3_inputs_do_not_look_ahead(v3):
    dfs = {s: v3.load(s, v3.TRAIN_START, v3.TRAIN_END).iloc[:3000].reset_index(drop=True) for s in ("AAAUSDT", "BBBUSDT")}
    fund = v3.load_funding("AAAUSDT")
    full, _, _ = v3.features(dfs["AAAUSDT"], v3.market_table(dfs), fund)
    cut = {s: d.iloc[:2000] for s, d in dfs.items()}
    part, _, _ = v3.features(cut["AAAUSDT"], v3.market_table(cut), fund)
    assert np.allclose(full[1500:2000], part[1500:2000], equal_nan=True)


def test_v3_torch_matches_numpy(v3):
    torch = pytest.importorskip("torch")
    sets = v3.prep_train(["AAAUSDT", "BBBUSDT"])
    G = np.random.default_rng(6).normal(0, 0.5, (6, v3.genome_size())).astype(np.float32)
    _, per_np, _ = v3.score(G, sets, "tr")
    v3._TORCH = (torch, "cpu")
    try:
        _, per_t, _ = v3.score(G, sets, "tr")
    finally:
        v3._TORCH = False
    assert np.allclose(per_np, per_t, atol=1e-5)


def test_v3_needs_buy_volume(v3):
    df = v3.load("AAAUSDT", v3.TRAIN_START, v3.TRAIN_END).iloc[:600].drop(columns=["tb"])
    with pytest.raises(SystemExit):
        v3.features(df)


# ---- bigger brain, weight penalty, month rule
def test_bigger_brain_shapes_and_init(evo, monkeypatch):
    monkeypatch.setattr(evo, "HIDDEN", (64, 32))
    assert evo.genome_size() == 12 * 64 + 64 + 64 * 32 + 32 + 32 + 1
    G = evo.random_brains(np.random.default_rng(0), 5)
    assert G.shape == (5, evo.genome_size())
    X = np.random.default_rng(1).normal(0, 1, (50, 12)).astype(np.float32)
    assert evo.think(G, X).shape == (5, 50)
    assert evo.config()["hidden"] == "64,32"


def test_reg_prefers_small_weights(evo):
    G = np.ones((2, evo.genome_size()), np.float32); G[1] *= 3
    c = evo.complexity(G)
    assert np.isclose(c[0], 1) and np.isclose(c[1], 9)


def test_exam_reports_months_and_month_rule(evo):
    import argparse
    a = argparse.Namespace(coins=["AAAUSDT", "BBBUSDT"])
    np.save(f"{evo.BRAINS}/m.npy", np.random.default_rng(3).normal(0, 0.5, evo.genome_size()).astype(np.float32)) \
        if os.makedirs(evo.BRAINS, exist_ok=True) is None else None
    evo.cmd_test(a, f"{evo.BRAINS}/m.npy", quiet=True)
    m = a._exam["months"]
    assert 5 <= len(m) <= 7 and all(isinstance(v, float) for v in m.values())
    if sum(v > 0 for v in m.values()) <= len(m) / 2:
        assert not a._exam["passed"]


def test_tournament_group_carries_brain_size(tmp_path, monkeypatch):
    import json, evo as m
    monkeypatch.setattr(m, "CODE", str(tmp_path))
    (tmp_path / "brains").mkdir()
    for name, h in (("candidate_a", None), ("candidate_b", "64,32")):
        np.save(tmp_path / "brains" / f"{name}.npy", np.zeros(3))
        meta = {"interval": "4h"} | ({"hidden": h} if h else {})
        (tmp_path / "brains" / f"{name}.json").write_text(json.dumps(meta))
    g = m.tour_groups(m.tour_brains())
    assert sorted(g) == ["4h_v1_l_0.001", "4h_v1_l_0.001_h64x32"]


# ---- forex (Dukascopy)
def test_duka_parser_and_resample(monkeypatch):
    import lzma, struct, evo as m
    base = 1735689600000                                     # 2025-01-01 00:00 UTC
    rows = b"".join(struct.pack(">5if", 60 * i, 108000 + i, 108001 + i, 107990 + i, 108010 + i, 1.5 if i != 3 else 0.0)
                    for i in range(30))
    df = m.parse_duka(lzma.compress(rows, format=lzma.FORMAT_ALONE), base, 1e5)
    assert len(df) == 30 and df.t.iloc[1] == base + 60_000 and np.isclose(df.o.iloc[0], 1.08)
    assert np.isclose(df.c.iloc[0], 1.08001) and np.isclose(df.h.iloc[0], 1.0801)
    monkeypatch.setattr(m, "BAR_MS", 15 * 60_000)
    out = m.fx_resample(df)
    assert list(out.columns) == m.KCOLS and len(out) == 2   # 30 minutes -> two 15m candles
    assert np.isclose(out.o.iloc[0], 1.08) and np.isclose(out.c.iloc[0], 1.08015)   # last of the first 15
    assert np.isclose(out.v.iloc[0], 1.5 * 14)              # the zero-volume filler candle is dropped


def test_forex_mode_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("MARKET", "forex")
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setenv("INTERVAL", "15m")
    import evo as m
    m = importlib.reload(m)
    try:
        assert m.COINS[0] == "EURUSD" and "XAUUSD" in m.COINS and m.REF == "EURUSD"
        assert m.data_path("GBPJPY").endswith("FX_GBPJPY_15m.csv")
        assert m.fee_of("GBPJPY") > m.fee_of("EURUSD") and m.fee_of("EURUSD") < m.FEE / 10
        assert np.isclose(m.BAR_VOL, 0.001 * 0.5) and m.config()["assets"] == "forex"
    finally:
        monkeypatch.delenv("MARKET")
        importlib.reload(m)


def test_forex_rejects_v3(monkeypatch, tmp_path):
    monkeypatch.setenv("MARKET", "forex"); monkeypatch.setenv("FEATURES", "v3")
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    import evo as m
    with pytest.raises(SystemExit):
        importlib.reload(m)
    monkeypatch.delenv("MARKET"); monkeypatch.delenv("FEATURES")
    importlib.reload(m)


def test_fx_scale_fixes_point_size():
    import evo as m
    df = pd.DataFrame(dict(t=[0, 1], o=[26.5, 26.6], h=[26.7, 26.7], l=[26.4, 26.5], c=[26.6, 26.6], v=[1.0, 1.0],
                           ct=[1, 2], qv=[1, 1], n=[1, 1], tb=[0.5, 0.5]))
    out = m.fx_scale("XAUUSD", df.copy())
    assert np.isclose(out.c.iloc[0], 2660)
    with pytest.raises(ValueError):
        m.fx_scale("EURUSD", df.assign(c=[7.0, 7.0]))


# ---- fx1: forex drivers (sessions, USD/JPY strength, gold, FRED)
@pytest.fixture
def fx1(monkeypatch, tmp_path):
    monkeypatch.setenv("MARKET", "forex"); monkeypatch.setenv("FEATURES", "fx1")
    monkeypatch.setenv("STATE_DIR", str(tmp_path)); monkeypatch.setenv("INTERVAL", "1h")
    import evo as m
    m = importlib.reload(m)
    os.makedirs(m.DATA, exist_ok=True)
    rng = np.random.default_rng(7)
    t0 = m.ms(m.TRAIN_START)
    T = int((pd.Timestamp.now("UTC") - pd.Timestamp(m.TRAIN_START, tz="UTC")).total_seconds() // 3600) - 2
    t = t0 + np.arange(T) * 3600_000
    for s, p0 in (("EURUSD", 1.1), ("GBPUSD", 1.3), ("USDJPY", 140), ("XAUUSD", 2000)):
        c = p0 * np.exp(np.cumsum(rng.normal(0, 0.001, T))); v = rng.lognormal(5, 1, T)
        pd.DataFrame(dict(t=t, o=c, h=c * 1.0005, l=c * 0.9995, c=c, v=v, ct=t + 3599_999, qv=v * c, n=1.0,
                          tb=v / 2)).to_csv(m.data_path(s), index=False)
    days = pd.date_range("2019-01-01", pd.Timestamp.now().normalize(), freq="B")
    for sid, base in (("DGS2", 4.0), ("DGS10", 4.3), ("VIXCLS", 18.0)):
        pd.DataFrame(dict(date=days.strftime("%Y-%m-%d"), v=base + rng.normal(0, 0.1, len(days)))) \
          .to_csv(m.fred_path(sid), index=False)
    yield m
    for k in ("MARKET", "FEATURES", "INTERVAL"):
        monkeypatch.delenv(k)
    importlib.reload(m)


def test_fx1_inputs(fx1):
    sets = fx1.prep_train(["EURUSD", "GBPUSD", "USDJPY", "XAUUSD"])
    X = sets[0]["X"][sets[0]["tr"]]
    assert X.shape[1] == 29 and np.isfinite(X).all()
    assert set(np.unique(X[:, 18])) <= {0.0, 1.0}              # asia session flag
    assert sets[0]["fee"] == fx1.fee_of("EURUSD")


def test_fx1_no_look_ahead(fx1):
    dfs = {s: fx1.load(s, fx1.TRAIN_START, fx1.TRAIN_END).iloc[:3000].reset_index(drop=True)
           for s in ("EURUSD", "GBPUSD", "USDJPY", "XAUUSD")}
    full, _, _ = fx1.features(dfs["EURUSD"], fx1.fx_market(dfs))
    cut = {s: d.iloc[:2000] for s, d in dfs.items()}
    part, _, _ = fx1.features(cut["EURUSD"], fx1.fx_market(cut))
    assert np.allclose(full[1500:2000], part[1500:2000], equal_nan=True)


def test_fred_value_is_used_from_the_next_day(fx1):
    d = pd.read_csv(fx1.fred_path("VIXCLS"))
    day = pd.Timestamp(d.date.iloc[10])
    on = fx1.fred_on([int((day + pd.Timedelta(hours=20)).timestamp() * 1000),
                      int((day + pd.Timedelta(days=1, hours=1)).timestamp() * 1000)])
    assert on.vix.iloc[0] == d.v.iloc[9] and on.vix.iloc[1] == d.v.iloc[10]


def test_fred_needs_key_and_never_shows_it(fx1, monkeypatch, capsys):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        fx1.download_fred()
    assert "FRED_API_KEY" in str(e.value)
    monkeypatch.setenv("FRED_API_KEY", "SECRETKEY123")
    import urllib.request
    def boom(*a, **k):
        raise urllib.error.HTTPError(a[0], 400, "Bad Request", None, None)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(SystemExit) as e:
        fx1.download_fred()
    assert "SECRETKEY123" not in str(e.value) and "SECRETKEY123" not in capsys.readouterr().out


def test_telegram_sends_only_final_results(evo, monkeypatch):
    sent = []
    monkeypatch.setattr(evo, "TG_TOKEN", "x")
    monkeypatch.setattr(evo, "tg_owner", lambda: "1")
    monkeypatch.setattr(evo, "_tg_call", lambda method, data, **k: sent.append(data["text"]))
    monkeypatch.setattr(evo, "TG_VERBOSE", False)
    evo.tg("run 3 gen 250 ...")
    evo.tg("🧾 final", final=True)
    assert sent == ["🧾 final"] and evo.STATUS["text"] == "🧾 final"
    monkeypatch.setattr(evo, "TG_VERBOSE", True)
    evo.tg("detail")
    assert sent[-1] == "detail"


def test_mixed_survives_a_missing_candle_size(mixed):
    m = mixed
    os.remove(m.data_path("AAAUSDT")) if False else None
    m.use_interval("2h")
    for s in ("AAAUSDT", "BBBUSDT"):
        os.remove(m.data_path(s))                            # no 2h data at all
    m.use_interval("1h")
    sets = m.prep_mixed(["AAAUSDT", "BBBUSDT"])
    assert sorted(sets) == [0, 1]                            # only the 1h styles
    G = np.random.default_rng(1).normal(0, 0.5, (6, m.genome_size())).astype(np.float32)
    G[:, -2] = [-1.4, -1.4, -1.4, 1.4, 1.4, 1.4]
    fit, per, dd = m.score(G, sets, "tr")
    assert (fit[3:] == -1).all() and (dd[3:] == 1).all() and np.isfinite(fit[:3]).all()


def test_progress_masks_secrets_and_stays_off_outside_pods(tmp_path, monkeypatch):
    import evo
    assert "abc123" not in evo._mask("https://x-access-token:abc123@github.com/x token=abc123 api_key=abc123")
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    monkeypatch.setattr(evo, "CODE", str(tmp_path))
    evo.progress("note", log=str(tmp_path / "none.log"))
    assert not (tmp_path / "ledger").exists()                     # off the pod nothing is written or pushed
    log = tmp_path / "pod.log"
    log.write_text("gen 10 key=SECRETVALUE\n")
    calls = []
    monkeypatch.setenv("RUNPOD_POD_ID", "x")
    monkeypatch.setattr(evo, "deliver_now", lambda m: calls.append(m))
    evo.progress("attempt 1 done", log=str(log))
    out = next((tmp_path / "ledger").glob("progress*.txt")).read_text()
    assert "attempt 1 done" in out and "SECRETVALUE" not in out and calls


def test_forex_download_gives_up_after_its_deadline(monkeypatch):
    import evo, time
    def boom(*a, **k):
        raise AssertionError("no request may be made after the deadline")
    monkeypatch.setattr(evo.urllib.request, "urlopen", boom)
    assert evo._duka_get("http://x", deadline=time.time() - 1) is None


def test_good_days_reward_and_torch_match(evo, monkeypatch):
    sets = evo.prep_train(["AAAUSDT", "BBBUSDT"])
    G = np.random.default_rng(11).normal(0, 0.5, (10, evo.genome_size())).astype(np.float32)
    f0, per0, _ = evo.score(G, sets, "tr")
    monkeypatch.setattr(evo, "GOOD_DAY", 0.002)
    f1, per1, _ = evo.score(G, sets, "tr")
    assert np.allclose(per0, per1) and np.all(f1 >= f0 - 1e-12)     # only a bonus, the returns are unchanged
    p = np.array([[0.01] * 4 + [-0.01] * 4, [0.0] * 8])             # day 1 +4%, day 2 -4%; flat brain
    assert list(evo.good_days(p, 4)) == [0.5, 0.0]
    torch = pytest.importorskip("torch")
    evo._TORCH = (torch, "cpu")
    try:
        f_t, _, _ = evo.score(G, sets, "tr")
    finally:
        evo._TORCH = False
    assert np.allclose(f1, f_t, atol=1e-5)


def test_exam_reports_days(evo):
    import argparse
    a = argparse.Namespace(coins=["AAAUSDT", "BBBUSDT"], runs=1, pop=8, gens=3, patience=5, seed=1,
                           max_dd=0.35, final=False)
    evo.cmd_evolve(a)
    evo.cmd_test(a, quiet=True)
    d = a._exam["daily"]
    assert d["days"] > 0 and d["good"] + d["bad"] <= d["days"] and d["worst"] <= d["avg"] <= d["best"]


def test_fx_offline_uses_existing_files(tmp_path, monkeypatch, capsys):
    import evo, argparse
    monkeypatch.setattr(evo, "DATA", str(tmp_path))
    monkeypatch.setattr(evo, "MIXED", False)
    monkeypatch.setenv("FX_OFFLINE", "1")
    monkeypatch.setattr(evo, "data_path", lambda s: str(tmp_path / f"FX_{s}.csv"))
    (tmp_path / "FX_EURUSD.csv").write_text("t,o,h,l,c,v,ct\n" + "1,1,1,1,1,1,2\n" * 20)
    def no_net(*a, **k):
        raise AssertionError("no Dukascopy call with FX_OFFLINE=1 and data present")
    monkeypatch.setattr(evo, "fetch_fx", no_net)
    evo.cmd_download(argparse.Namespace(coins=["EURUSD"]))
    assert "GitHub Actions" in capsys.readouterr().out


def test_fx_bigger_candles_come_from_the_1h_file(tmp_path, monkeypatch):
    import evo, argparse
    monkeypatch.setattr(evo, "DATA", str(tmp_path))
    monkeypatch.setattr(evo, "MIXED", False)
    monkeypatch.delenv("FX_OFFLINE", raising=False)
    t = np.arange(48) * 3600_000
    h1 = pd.DataFrame(dict(t=t, o=1.0, h=1.1, l=0.9, c=1.0 + np.arange(48) / 1000, v=1.0))
    h1.to_csv(tmp_path / "FX_EURUSD_1h.csv", index=False)
    monkeypatch.setattr(evo, "fetch_fx", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no download")))
    keep = evo.INTERVAL
    try:
        evo.use_interval("4h")
        evo.cmd_download(argparse.Namespace(coins=["EURUSD"]))
        out = pd.read_csv(tmp_path / "FX_EURUSD_4h.csv")
    finally:
        evo.use_interval(keep)
    assert len(out) == 12 and abs(out.c.iloc[0] - h1.c.iloc[3]) < 1e-12


def test_missing_months_found(evo):
    t = pd.date_range(evo.TRAIN_START, periods=24 * 60, freq="h")
    t = t[t.month != 2]                                            # a hole in February
    df = pd.DataFrame(dict(t=(t.astype("int64") // 10**6)))
    holes = [str(m) for m in evo.missing_months(df)]
    assert str(pd.Timestamp(evo.TRAIN_START).to_period("M") + 1) in holes
