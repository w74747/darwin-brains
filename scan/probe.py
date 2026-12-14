"""probe: can GitHub's runners read the listing announcement feeds, and how far back do they go"""
import urllib.request
H = {"User-Agent": "Mozilla/5.0 (darwin-brains research)", "Accept": "application/json"}
def get(u):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=30) as r:
            return r.status, r.read()
    except Exception as e:
        return getattr(e, "code", str(e)), b""
for name, u in [
    ("binance p1", "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId=48&pageNo=1&pageSize=50"),
    ("binance p40", "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId=48&pageNo=40&pageSize=50"),
    ("upbit p1", "https://api-manager.upbit.com/api/v1/announcements?os=web&page=1&per_page=20&category=trade"),
    ("upbit p60", "https://api-manager.upbit.com/api/v1/announcements?os=web&page=60&per_page=20&category=trade"),
]:
    st, b = get(u)
    print("==", name, st, len(b))
    print(b[:1500].decode("utf-8", "replace"))
