"""Recorder (read-only, public data, no keys): saves what Binance does not archive for free, from now on.

  * liquidations (forced closes of leveraged positions): Binance USDT-M (all coins, websocket
    !forceOrder@arr) and OKX swaps (all coins, websocket channel liquidation-orders)
  * announcements of other exchanges: OKX, KuCoin, Bithumb, Upbit, Bybit (every 5 min), and new Coinbase
    markets (product list compared with the previous look)
Files in $STATE/reports/recorder/: liq/YYYY-MM-DD.csv (t, exch, sym, side, price, qty, usd; side SELL = a
long was liquidated), ann.csv (t, exch, id, title, url), coinbase_products.json.
Command: python -u recorder.py   (started by `evo.py tournament`; RECORDER=0 disables it)
"""
import base64, csv, json, os, socket, ssl, struct, threading, time, urllib.request, urllib.error
from urllib.parse import urlparse

STATE = os.environ.get("STATE_DIR", "./state")
DIR = os.path.join(STATE, "reports", "recorder")
LOCK = threading.Lock()
UA = {"User-Agent": "Mozilla/5.0 darwin-brains research", "Accept": "application/json,*/*"}


def log(msg):
    print(f"recorder {msg}", flush=True)


# ------------------------------------------------------------------ minimal websocket client (stdlib)
class WS:
    def __init__(self, url, timeout=90):
        u = urlparse(url)
        tls = u.scheme == "wss"
        host, port = u.hostname, u.port or (443 if tls else 80)
        raw = socket.create_connection((host, port), timeout=timeout)
        self.s = ssl.create_default_context().wrap_socket(raw, server_hostname=host) if tls else raw
        key = base64.b64encode(os.urandom(16)).decode()
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        self.s.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
                        f"User-Agent: darwin-brains\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            c = self.s.recv(1)
            if not c:
                raise ConnectionError("closed during handshake")
            head += c
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise ConnectionError(head.split(b"\r\n")[0].decode(errors="replace"))
        self.wlock = threading.Lock()

    def _exact(self, n, first=False):
        """n bytes; a timeout may only interrupt before the first byte of a frame (never mid-frame)"""
        b = b""
        while len(b) < n:
            try:
                c = self.s.recv(n - len(b))
            except socket.timeout:
                if first and not b:
                    raise
                continue
            if not c:
                raise ConnectionError("closed")
            b += c
        return b

    def _send(self, op, data):
        mask = os.urandom(4)
        n = len(data)
        hdr = bytes([0x80 | op])
        if n < 126:
            hdr += bytes([0x80 | n])
        elif n < 65536:
            hdr += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            hdr += bytes([0x80 | 127]) + struct.pack(">Q", n)
        body = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        with self.wlock:
            self.s.sendall(hdr + mask + body)

    def send(self, text):
        self._send(0x1, text.encode())

    def recv(self):
        """next text message (answers pings, raises on close)"""
        msg = b""
        while True:
            b0, b1 = self._exact(2, first=not msg)
            op, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._exact(8))[0]
            mask = self._exact(4) if b1 & 0x80 else None
            data = self._exact(n)
            if mask:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if op == 0x9:
                self._send(0xA, data)
                continue
            if op == 0xA:
                continue
            if op == 0x8:
                raise ConnectionError("server closed")
            msg += data
            if b0 & 0x80:
                return msg.decode(errors="replace")

    def close(self):
        try:
            self.s.close()
        except Exception:
            pass


# ------------------------------------------------------------------ storage
def save_liq(rows):
    if not rows:
        return
    day = time.strftime("%Y-%m-%d", time.gmtime(rows[0][0] / 1000))
    p = os.path.join(DIR, "liq", f"{day}.csv")
    with LOCK:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        new = not os.path.exists(p)
        with open(p, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["t", "exch", "sym", "side", "price", "qty", "usd"])
            w.writerows(rows)


STATS = {"liq_binance": 0, "liq_okx": 0, "ann": 0}


def binance_liquidations():
    while True:
        ws = None
        try:
            ws = WS("wss://fstream.binance.com/market/ws/!forceOrder@arr")
            log("binance liquidations: connected")
            t0 = time.time()
            while time.time() - t0 < 23 * 3600:                  # Binance drops connections after 24 h
                try:
                    m = json.loads(ws.recv())
                except socket.timeout:                           # a calm market: no liquidation for a while
                    continue
                o = m.get("o") or {}
                if not o:
                    continue
                px, q = float(o.get("ap") or o.get("p") or 0), float(o.get("z") or o.get("q") or 0)
                save_liq([(int(o.get("T") or m.get("E")), "binance", o.get("s"), o.get("S"), px, q, round(px * q, 2))])
                STATS["liq_binance"] += 1
        except Exception as e:
            log(f"binance liquidations error {e!r}")
            time.sleep(10)
        finally:
            if ws:
                ws.close()


def okx_liquidations():
    while True:
        ws = None
        try:
            ws = WS("wss://ws.okx.com:8443/ws/v5/public", timeout=40)
            ws.s.settimeout(5)                                   # wake up often enough to ping (OKX: 30 s)
            ws.send(json.dumps({"op": "subscribe", "args": [{"channel": "liquidation-orders", "instType": "SWAP"}]}))
            log("okx liquidations: connected")
            last_ping = time.time()
            while True:
                if time.time() - last_ping > 20:
                    ws.send("ping")
                    last_ping = time.time()
                try:
                    txt = ws.recv()
                except socket.timeout:
                    continue
                if txt == "pong" or not txt.startswith("{"):
                    continue
                m = json.loads(txt)
                rows = []
                for d in m.get("data") or []:
                    for x in d.get("details") or []:
                        px, q = float(x.get("bkPx") or 0), float(x.get("sz") or 0)
                        side = "SELL" if x.get("posSide") == "long" or x.get("side") == "sell" else "BUY"
                        rows.append((int(x.get("ts") or x.get("time")), "okx", d.get("instId") or d.get("uly"),
                                     side, px, q, None))          # sz is in contracts: $ needs the contract size
                save_liq(rows)
                STATS["liq_okx"] += len(rows)
        except Exception as e:
            log(f"okx liquidations error {e!r}")
            time.sleep(10)
        finally:
            if ws:
                ws.close()


# ------------------------------------------------------------------ announcements of other exchanges
def get_json(url):
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"_error": e.code}
    except Exception as e:
        return {"_error": repr(e)[:80]}


def ann_sources():
    """(exchange, url, parser) ; each parser returns [(t_ms, id, title, url)]"""
    def okx(d):
        return [(int(a["pTime"]), a.get("url"), a.get("title"), a.get("url"))
                for x in d.get("data") or [] for a in x.get("details") or []]

    def kucoin(d):
        items = (d.get("data") or {}).get("items") or []
        return [(int(a.get("cTime") or 0), str(a.get("annId")), a.get("annTitle"), a.get("annUrl")) for a in items]

    def bithumb(d):
        out = []
        for a in d if isinstance(d, list) else []:
            t = int(time.mktime(time.strptime(a["published_at"], "%Y-%m-%d %H:%M:%S")) * 1000) - 9 * 3600_000 \
                + int(-time.timezone * 1000)                       # KST -> UTC
            out.append((t, a.get("pc_url"), a.get("title"), a.get("pc_url")))
        return out

    def upbit(d):
        items = ((d.get("data") or {}).get("notices") or (d.get("data") or {}).get("list") or [])
        out = []
        for a in items:
            ts = a.get("listed_at") or a.get("first_listed_at") or a.get("created_at") or ""
            try:
                t = int(time.mktime(time.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S")) * 1000) + int(-time.timezone * 1000) \
                    - (9 * 3600_000 if "+09:00" in ts else 0)
            except Exception:
                t = int(time.time() * 1000)
            out.append((t, str(a.get("id")), a.get("title"), f"https://upbit.com/service_center/notice?id={a.get('id')}"))
        return out

    def bybit(d):
        items = ((d.get("result") or {}).get("list") or [])
        return [(int(a.get("dateTimestamp") or a.get("publishTime") or 0), a.get("url"), a.get("title"), a.get("url"))
                for a in items]

    return [
        ("okx", "https://www.okx.com/api/v5/support/announcements?annType=announcements-new-listings", okx),
        ("okx", "https://www.okx.com/api/v5/support/announcements?annType=announcements-delistings", okx),
        ("kucoin", "https://api.kucoin.com/api/v3/announcements?annType=new-listings&pageSize=20", kucoin),
        ("kucoin", "https://api.kucoin.com/api/v3/announcements?annType=delistings&pageSize=20", kucoin),
        ("bithumb", "https://api.bithumb.com/v1/notices?page=1", bithumb),
        ("upbit", "https://api-manager.upbit.com/api/v1/announcements?os=web&page=1&per_page=20&category=trade", upbit),
        ("bybit", "https://api.bybit.com/v5/announcements/index?locale=en-US&limit=20&type=new_crypto", bybit),
        ("bybit", "https://api.bybit.com/v5/announcements/index?locale=en-US&limit=20&type=delistings", bybit),
    ]


def announcements():
    p = os.path.join(DIR, "ann.csv")
    seen = set()
    if os.path.exists(p):
        with open(p) as fh:
            seen = {(r["exch"], r["id"]) for r in csv.DictReader(fh)}
    errs = {}
    cb_path = os.path.join(DIR, "coinbase_products.json")
    while True:
        rows = []
        for exch, url, parse in ann_sources():
            d = get_json(url)
            if isinstance(d, dict) and "_error" in d:
                if errs.get(url) != d["_error"]:
                    log(f"{exch} announcements unavailable: {d['_error']}")
                    errs[url] = d["_error"]
                continue
            errs.pop(url, None)
            try:
                for t, i, title, link in parse(d):
                    if (exch, str(i)) not in seen:
                        seen.add((exch, str(i)))
                        rows.append((t, exch, i, title, link))
            except Exception as e:
                log(f"{exch} parse error {e!r}")
            time.sleep(1)
        d = get_json("https://api.exchange.coinbase.com/products")         # new Coinbase markets
        if isinstance(d, list):
            now_ids = sorted(x["id"] for x in d)
            old = json.load(open(cb_path)) if os.path.exists(cb_path) else None
            if old is not None:
                for i in sorted(set(now_ids) - set(old)):
                    rows.append((int(time.time() * 1000), "coinbase", i, f"new Coinbase market {i}",
                                 "https://api.exchange.coinbase.com/products"))
            json.dump(now_ids, open(cb_path, "w"))
        if rows:
            with LOCK:
                new = not os.path.exists(p)
                with open(p, "a", newline="") as fh:
                    w = csv.writer(fh)
                    if new:
                        w.writerow(["t", "exch", "id", "title", "url"])
                    w.writerows(rows)
            STATS["ann"] += len(rows)
            log(f"{len(rows)} new announcements ({', '.join(sorted({r[1] for r in rows}))})")
        time.sleep(300)


def status():
    """one Arabic line for /status: what was recorded today"""
    day = time.strftime("%Y-%m-%d", time.gmtime())
    p = os.path.join(DIR, "liq", f"{day}.csv")
    n = usd = 0
    if os.path.exists(p):
        with open(p) as fh:
            for r in csv.DictReader(fh):
                n += 1
                usd += float(r["usd"] or 0)
    a = os.path.join(DIR, "ann.csv")
    na = sum(1 for _ in open(a)) - 1 if os.path.exists(a) else 0
    return f"📼 المسجّل: تصفيات اليوم {n:,} (Binance ${usd / 1e6:,.1f} مليون) | إعلانات بورصات أخرى {max(na, 0):,}"


def upbit_history():
    """once: every Upbit trade announcement back to 2022 (Upbit refuses US servers, so this runs here), saved
    to upbit_history.csv and written to the log (research: how fast do Upbit listings move Binance spot?)"""
    done = os.path.join(DIR, "upbit_history_v2.done")              # v1 stopped at page 2 on HTTP 429
    if os.path.exists(done):
        return
    rows, page, stop = [], 1, 1_640_995_200_000                   # 2022-01-01
    while page <= 400:
        for wait in (0, 30, 90, 300, 900):                         # Upbit answers 429 when asked too often
            time.sleep(wait)
            d = get_json(f"https://api-manager.upbit.com/api/v1/announcements?os=web&page={page}&per_page=20&category=trade")
            if not (isinstance(d, dict) and d.get("_error") == 429):
                break
        items = ((d.get("data") or {}).get("notices") or (d.get("data") or {}).get("list") or []) if isinstance(d, dict) else []
        if not items:
            if isinstance(d, dict) and d.get("_error"):
                log(f"upbit-history paused at page {page}: {d.get('_error')} (will retry after a restart)")
                return
            log(f"upbit-history stopped at page {page}: {d.get('_error') if isinstance(d, dict) else 'no items'}")
            break
        oldest = None
        for a in items:
            ts = a.get("listed_at") or a.get("first_listed_at") or a.get("created_at") or ""
            rows.append((ts, str(a.get("id")), a.get("title") or ""))
            log(f"upbit-history {ts} {a.get('id')} {a.get('title')}")
            try:
                oldest = pd_ts(ts)
            except Exception:
                pass
        if oldest is not None and oldest < stop:
            break
        page += 1
        time.sleep(6)
    with open(os.path.join(DIR, "upbit_history.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["listed_at", "id", "title"])
        w.writerows(rows)
    open(done, "w").write(str(len(rows)))
    log(f"upbit-history done: {len(rows)} announcements")


def pd_ts(ts):
    """'2024-05-01T10:00:00+09:00' -> ms since epoch (UTC)"""
    from datetime import datetime
    return int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000)


def main():
    os.makedirs(DIR, exist_ok=True)
    threading.Thread(target=upbit_history, daemon=True).start()
    for f in (binance_liquidations, okx_liquidations, announcements):
        threading.Thread(target=f, daemon=True).start()
    while True:
        time.sleep(3600)
        log(f"last hour: {json.dumps(STATS)}")


if __name__ == "__main__":
    main()
