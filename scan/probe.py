import json, urllib.request, collections, time
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
        return json.loads(r.read())
cats = collections.Counter(); keep = []
for p in range(1, 120):
    d = get(f"https://api.bithumb.com/v1/notices?page={p}")
    for a in d:
        cats.update(a.get("categories") or [])
        if any(k in a["title"] for k in ("원화", "거래지원", "마켓 추가", "신규")):
            keep.append((a["published_at"], a.get("categories"), a["title"]))
    time.sleep(0.3)
print(cats.most_common(20))
for k in keep[:60]:
    print(k)
print(len(keep), "matching of", p * 5)
