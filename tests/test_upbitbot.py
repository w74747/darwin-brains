import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import upbitbot as U


def test_listing_titles_and_tickers():
    t1 = "비트텐서(TAO) 신규 거래지원 안내 (KRW, BTC, USDT 마켓)"
    t2 = "KRW 마켓 디지털 자산 추가 (AXS, STX, FLOW)"
    t3 = "덴트(DENT) 거래지원 종료 안내(3/30 15:00)"
    assert U.is_listing(t1) and U.is_listing(t2) and not U.is_listing(t3)
    assert U.tickers(t1) == ["TAO"]
    assert U.tickers(t2) == ["AXS", "STX", "FLOW"]
    assert U.tickers("낫코인(NOT), 이온(AEON) 신규 거래지원 안내") == ["NOT", "AEON"]


def test_buy_and_take_profit(tmp_path, monkeypatch):
    U.DIR = str(tmp_path)
    bot = U.Bot(str(tmp_path / "s.json"))
    prices = {"TAOUSDT": 110.0}
    monkeypatch.setattr(U, "price", lambda s: prices.get(s))
    monkeypatch.setattr(U, "price_at", lambda s, t: 100.0)
    a = {"id": 1, "title": "비트텐서(TAO) 신규 거래지원 안내 (KRW 마켓)", "listed_at": "2026-12-26T14:00:00+09:00"}
    now = U.ann_time(a) + 2000
    bot.on_listing(a, now)
    assert [p["sym"] for p in bot.s["open"]] == ["TAOUSDT"] and abs(bot.s["cash"] - 900) < 1e-9
    prices["TAOUSDT"] = 133.0                                    # +20.9% -> take profit
    bot.manage(now + 60_000)
    assert bot.s["open"] == [] and bot.s["closed"][0]["ret"] > 0.2 - 0.01
    assert "Upbit" in bot.status()
