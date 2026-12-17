import importlib.util, io, os, sys, zipfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scan"))
spec = importlib.util.spec_from_file_location("memory", os.path.join(os.path.dirname(__file__), "..", "scan", "memory.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def z(text):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as zf:
        zf.writestr("x.csv", text)
    return b.getvalue()


def test_spot1m_parse_and_micros(monkeypatch):
    rows = "1704067200000,1,2,0.5,1.5,10,1704067259999,100,7,5,60,0\n"
    rows2 = "1735689600000000,2,3,1,2.5,10,1735689659999999,200,9,5,120,0\n"     # 2025 file: microseconds
    monkeypatch.setattr(M, "months", lambda: ["2024-01", "2025-01"])
    monkeypatch.setattr(M, "this_month_days", lambda: [])
    monkeypatch.setattr(M, "get", lambda u: z(rows) if "2024-01" in u else z(rows2))
    df = M.spot1m("ABCUSDT")
    assert list(df.t) == [1704067200000, 1735689600000] and list(df.tbq) == [60, 120] and df.n.dtype == np.int32


def test_perp_names():
    ums = {"PEPEUSDT", "1000SHIBUSDT"}
    assert M.perp_of("PEPEUSDT", ums) == "PEPEUSDT" and M.perp_of("SHIBUSDT", ums) == "1000SHIBUSDT"
    assert M.perp_of("XYZUSDT", ums) is None


def test_metrics_parse(monkeypatch):
    csv = ("create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
           "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
           "2024-01-01 00:05:00,ABCUSDT,10,100,1.2,1.1,0.9,1.05\n")
    monkeypatch.setattr(M, "START", "2024-01")
    monkeypatch.setattr(M, "get", lambda u: z(csv) if "2024-01-01" in u else b"")
    m = M.metrics("ABCUSDT")
    assert len(m) == 1 and m.t.iloc[0] == 1704067500000 and abs(m.taker_ls.iloc[0] - 1.05) < 1e-6
