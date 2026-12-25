import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import crashbot as C

M = C.MIN


def bars_crash(now, start=100.0, bottom=60.0, bounce=66.0):
    """3 hours of minutes: flat, a 40% fall, then a bounce"""
    out = []
    for k in range(180, 0, -1):
        t = now - k * M
        if k > 90:
            p = start
        elif k > 30:
            p = start - (start - bottom) * (90 - k) / 60
        else:
            p = bottom + (bounce - bottom) * (30 - k) / 30
        out.append((t, p, p, p))
    return out


def test_signal_fires_on_a_bounce_after_a_crash():
    now = 100_000 * M
    s = C.signal(bars_crash(now), now, now - 150 * M)
    assert s and s["drop"] <= -0.25 and s["off_low"] >= 0.05


def test_no_signal_without_a_bounce_or_without_a_crash():
    now = 100_000 * M
    assert C.signal(bars_crash(now, bounce=61.0), now, now - 150 * M) is None        # only +1.7% off the low
    assert C.signal(bars_crash(now, bottom=90.0, bounce=95.0), now, now - 150 * M) is None   # fell 10% only


def test_market_trigger_and_a_paper_trade(tmp_path):
    now = 100_000 * M
    bot = C.Bot(str(tmp_path / "s.json"))
    C.DIR = str(tmp_path)
    for b in C.INDEX[:20]:                                   # the market falls 10% in the last hour
        for k in range(180, 0, -1):
            p = 100.0 if k > 60 else 100.0 - 10.0 * (60 - k) / 59
            bot.bars.tick(f"{b}USDT", now - k * M + 500, p, 1e7)
    for t, hi, lo, c in bars_crash(now):
        bot.bars.tick("XUSDT", t + 500, c, 1e6)
    bot.minute(now)
    assert bot.s["trigger"] == now
    assert [p["sym"] for p in bot.s["open"]] == ["XUSDT"]
    assert abs(bot.s["cash"] - 900) < 1e-6
    bot.minute(now + 61 * M)                                 # an hour later it is sold
    assert bot.s["open"] == [] and len(bot.s["closed"]) == 1
    assert "بوت ارتداد الانهيار" in bot.status()
