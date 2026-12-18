import base64, hashlib, json, os, socket, struct, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import recorder as R


def frame(op, data, fin=True):
    n = len(data)
    hdr = bytes([(0x80 if fin else 0) | op]) + (bytes([n]) if n < 126 else bytes([126]) + struct.pack(">H", n))
    return hdr + data


def read_client_frame(c):
    b0, b1 = c.recv(2)
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack(">H", c.recv(2))[0]
    mask = c.recv(4)
    data = b""
    while len(data) < n:
        data += c.recv(n - len(data))
    return b0 & 0x0F, bytes(b ^ mask[i % 4] for i, b in enumerate(data))


def test_websocket_client_handshake_ping_fragments_and_send():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]
    got = {}

    def serve():
        c, _ = srv.accept()
        req = b""
        while b"\r\n\r\n" not in req:
            req += c.recv(1024)
        key = [l.split(b": ")[1] for l in req.split(b"\r\n") if l.lower().startswith(b"sec-websocket-key")][0]
        acc = base64.b64encode(hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC11B5B").digest())
        c.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  b"Sec-WebSocket-Accept: " + acc + b"\r\n\r\n")
        c.sendall(frame(0x9, b"hi"))                                   # ping -> the client must pong
        got["pong"] = read_client_frame(c)
        msg = json.dumps({"o": {"s": "BTCUSDT", "S": "SELL", "ap": "100", "z": "2", "T": 1}}).encode() * 10
        c.sendall(frame(0x1, msg[:300], fin=False) + frame(0x0, msg[300:]))   # fragmented, > 125 bytes
        got["sent"] = read_client_frame(c)
        c.sendall(frame(0x8, b""))
        c.close()

    th = threading.Thread(target=serve, daemon=True); th.start()
    ws = R.WS(f"ws://127.0.0.1:{port}/ws", timeout=5)
    txt = ws.recv()
    assert txt.startswith('{"o"') and len(txt) > 300
    ws.send("ping")
    try:
        ws.recv()
        assert False, "close frame must raise"
    except ConnectionError:
        pass
    th.join(2)
    assert got["pong"] == (0xA, b"hi") and got["sent"] == (0x1, b"ping")


def test_liquidation_file_and_status(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "DIR", str(tmp_path))
    import time
    t = int(time.time() * 1000)
    R.save_liq([(t, "binance", "BTCUSDT", "SELL", 100.0, 2.0, 200.0)])
    R.save_liq([(t, "okx", "BTC-USDT-SWAP", "BUY", 100.0, 5.0, None)])
    s = R.status()
    assert "تصفيات اليوم 2" in s


def test_timeout_between_frames_is_harmless():
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]
    import time

    def serve():
        c, _ = srv.accept()
        req = b""
        while b"\r\n\r\n" not in req:
            req += c.recv(1024)
        c.sendall(b"HTTP/1.1 101 Switching Protocols\r\n\r\n")
        f = frame(0x1, b"hello world")
        c.sendall(f[:3]); time.sleep(0.6); c.sendall(f[3:])            # a pause in the middle of a frame
        time.sleep(1); c.close()
    threading.Thread(target=serve, daemon=True).start()
    ws = R.WS(f"ws://127.0.0.1:{port}/", timeout=5)
    ws.s.settimeout(0.2)
    assert ws.recv() == "hello world"
    try:
        ws.recv()
    except (socket.timeout, ConnectionError):
        pass
