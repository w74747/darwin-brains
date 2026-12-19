"""probe: how does Binance mark tokenized stocks in spot exchangeInfo?"""
import json, urllib.request
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "darwin-brains"}), timeout=30) as r:
        return json.loads(r.read())
info = get("https://data-api.binance.vision/api/v3/exchangeInfo?permissions=SPOT")
S = {s["symbol"]: s for s in info["symbols"]}
for sym in ["BTCUSDT", "EDENUSDT", "SOXLBUSDT", "CRWVBUSDT", "QNTBUSDT", "MUUBUSDT", "SNXXBUSDT", "ANTBUSDT", "QNTUSDT"]:
    s = S.get(sym)
    if not s:
        print(sym, "missing"); continue
    print(sym, json.dumps({k: v for k, v in s.items() if k not in ("filters", "orderTypes")})[:900])
keys = set()
for s in info["symbols"]:
    keys |= set(s)
print("all keys", sorted(keys))
usdt = [s for s in info["symbols"] if s["quoteAsset"] == "USDT" and s["status"] == "TRADING"]
from collections import Counter
print(Counter(tuple(sorted(sum(s.get("permissionSets", [[]]), []))) for s in usdt).most_common(12))
print(sorted(s["symbol"] for s in usdt if s["baseAsset"].endswith("B"))[:200])
