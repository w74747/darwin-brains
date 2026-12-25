import json, urllib.request
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
        return r.read()
for u in ["https://api.bithumb.com/v1/notices?page=1", "https://api.bithumb.com/v1/notices?page=1&count=20",
          "https://www.okx.com/api/v5/support/announcements?annType=announcements-new-listings&page=2"]:
    try:
        b = get(u); print(u, len(b)); print(b[:1500].decode(errors="replace"))
    except Exception as e:
        print(u, "ERR", e)
