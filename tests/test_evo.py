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
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    import evo as m
    m = importlib.reload(m)
    os.makedirs(m.DATA)
    rng = np.random.default_rng(0)
    t0 = m.ms(m.TRAIN_START)
    T = int((pd.Timestamp.now("UTC") - pd.Timestamp(m.TRAIN_START, tz="UTC")).total_seconds() // 3600)
    for s in ("AAAUSDT", "BBBUSDT"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, T)))
        t = t0 + np.arange(T) * 3600_000
        pd.DataFrame(dict(t=t, o=c, h=c, l=c, c=c, v=rng.lognormal(5, 1, T), ct=t + 3599_999)) \
          .to_csv(f"{m.DATA}/{s}.csv", index=False)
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
