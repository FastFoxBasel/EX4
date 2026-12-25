"""Zero-dependency HTTP server for remote control of training/traffic_light.html.

Start the server::

    python training/traffic_light_server.py --port 8765
    python training/traffic_light_server.py --port 8765 --auto-sec 8

Open ``http://<lan-ip>:<port>/`` on the phone placed by the crosswalk and
``http://<lan-ip>:<port>/remote`` on a laptop or second phone.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

VALID_COLORS = ("red", "green", "yellow")
HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traffic_light.html")

REMOTE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Traffic Light Remote</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      min-height: 100vh;
      background: #101010;
      color: #f0f0f0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 16px;
      padding: 20px;
    }
    h1 { font-size: 20px; font-weight: 600; color: #ccc; }
    #badge {
      padding: 10px 24px;
      border-radius: 999px;
      font-size: 18px;
      font-weight: 700;
      letter-spacing: 1px;
      background: #333;
      text-transform: uppercase;
    }
    #badge.red { background: #c91818; }
    #badge.yellow { background: #c79a00; color: #111; }
    #badge.green { background: #0e9e3e; }
    .grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 14px;
      width: 100%;
      max-width: 360px;
    }
    button {
      border: 2px solid #333;
      border-radius: 14px;
      padding: 24px;
      font-size: 22px;
      font-weight: 700;
      color: #fff;
      cursor: pointer;
    }
    .b-red { background: #a81212; border-color: #ff4d4d; }
    .b-yellow { background: #a68200; border-color: #ffe066; color: #111; }
    .b-green { background: #0a7d31; border-color: #3df27b; }
    .b-auto { background: #262626; border-color: #666; font-size: 18px; padding: 18px; }
    .b-auto.on { background: #234b78; border-color: #66b2ff; }
    .row { display: flex; gap: 10px; }
    .row button { flex: 1; padding: 14px; font-size: 16px; }
  </style>
</head>
<body>
  <h1>Smart Road Traffic Light Remote</h1>
  <div id="badge" class="red">RED</div>
  <div class="grid">
    <button class="b-red" onclick="send({color:'red', auto:0})">RED</button>
    <button class="b-green" onclick="send({color:'green', auto:0})">GREEN</button>
    <button class="b-yellow" onclick="send({color:'yellow', auto:0})">YELLOW</button>
    <button class="b-auto" id="btnAuto" onclick="toggleAuto()">AUTO CYCLE</button>
    <div class="row">
      <button class="b-auto" onclick="setIntervalSec(5)">5s</button>
      <button class="b-auto" onclick="setIntervalSec(8)">8s</button>
      <button class="b-auto" onclick="setIntervalSec(12)">12s</button>
    </div>
  </div>
  <script>
    let cur = { color: "red", auto: false, interval: 8 };
    const badge = document.getElementById("badge");
    const btnAuto = document.getElementById("btnAuto");
    function render(s) {
      cur = s;
      badge.className = s.color;
      badge.textContent = s.color + (s.auto ? ` (AUTO ${s.interval}s)` : "");
      btnAuto.classList.toggle("on", !!s.auto);
      btnAuto.textContent = s.auto ? `AUTO: ON (${s.interval}s)` : `AUTO: OFF (${s.interval}s)`;
    }
    async function send(params) {
      const qs = new URLSearchParams(params).toString();
      const res = await fetch("/set?" + qs, { method: "POST" });
      if (res.ok) render(await res.json());
    }
    function toggleAuto() { send({ auto: cur.auto ? 0 : 1, interval: cur.interval }); }
    function setIntervalSec(sec) { send({ auto: 1, interval: sec }); }
    async function refresh() {
      const res = await fetch("/state", { cache: "no-store" });
      if (res.ok) render(await res.json());
    }
    refresh();
    setInterval(refresh, 500);
  </script>
</body>
</html>
"""


class LightState:
    """Thread-safe shared state for the traffic light."""

    def __init__(self, color: str = "red", auto: bool = False, interval: float = 8.0) -> None:
        self._lock = threading.Lock()
        self.color = color if color in VALID_COLORS else "red"
        self.auto = bool(auto)
        self.interval = max(1.0, float(interval))
        self.updated = time.time()

    def _tick_locked(self) -> None:
        if self.auto:
            now = time.time()
            if now - self.updated >= self.interval:
                self.color = "green" if self.color == "red" else "red"
                self.updated = now

    def get(self) -> dict:
        with self._lock:
            self._tick_locked()
            return {
                "color": self.color,
                "auto": self.auto,
                "interval": self.interval,
                "updated": round(self.updated, 3),
            }

    def update(
        self,
        color: str | None = None,
        auto: bool | None = None,
        interval: float | None = None,
    ) -> dict:
        with self._lock:
            if color is not None and color.lower() in VALID_COLORS:
                self.color = color.lower()
                self.updated = time.time()
            if interval is not None:
                self.interval = max(1.0, float(interval))
            if auto is not None:
                self.auto = bool(auto)
                self.updated = time.time()
            return {
                "color": self.color,
                "auto": self.auto,
                "interval": self.interval,
                "updated": round(self.updated, 3),
            }


def _parse_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return None


def make_server(
    host: str = "0.0.0.0",
    port: int = 8765,
    auto_sec: float | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance (also used for tests)."""
    state = LightState(
        color="red",
        auto=auto_sec is not None and auto_sec > 0,
        interval=auto_sec if (auto_sec is not None and auto_sec > 0) else 8.0,
    )

    class Handler(BaseHTTPRequestHandler):
        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: dict, code: int = 200) -> None:
            self._send_bytes(code, json.dumps(payload).encode("utf-8"), "application/json")

        def _handle_set(self, params: dict[str, list[str]]) -> None:
            color = params.get("color", [None])[0]
            auto = _parse_bool(params.get("auto", [None])[0])
            interval_raw = params.get("interval", [None])[0]
            interval = None
            if interval_raw is not None:
                try:
                    interval = float(interval_raw)
                except ValueError:
                    self._send_json({"error": "invalid interval"}, code=400)
                    return
            if color is not None and color.lower() not in VALID_COLORS:
                self._send_json({"error": f"invalid color: {color}"}, code=400)
                return
            self._send_json(state.update(color=color, auto=auto, interval=interval))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html", "/traffic_light.html"):
                try:
                    with open(HTML_PATH, "rb") as f:
                        data = f.read()
                except OSError as exc:
                    self._send_json({"error": str(exc)}, code=500)
                    return
                self._send_bytes(200, data, "text/html; charset=utf-8")
            elif path == "/remote":
                self._send_bytes(200, REMOTE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/state":
                self._send_json(state.get())
            elif path == "/set":
                self._handle_set(parse_qs(parsed.query))
            else:
                self._send_json({"error": "not found"}, code=404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/set":
                self._send_json({"error": "not found"}, code=404)
                return
            params = parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 0:
                body = self.rfile.read(length).decode("utf-8", errors="replace").strip()
                if body.startswith("{"):
                    try:
                        data = json.loads(body)
                        for k, v in data.items():
                            params[k] = [str(v)]
                    except json.JSONDecodeError:
                        self._send_json({"error": "invalid json"}, code=400)
                        return
                else:
                    for k, v in parse_qs(body).items():
                        params[k] = v
            self._handle_set(params)

        def log_message(self, fmt: str, *args) -> None:
            return  # Keep console output clean.

    server = ThreadingHTTPServer((host, port), Handler)
    server.light_state = state  # type: ignore[attr-defined]
    return server


def _local_ips() -> list[str]:
    ips: set[str] = set()
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ips.add(sock.getsockname()[0])
        sock.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass
    return sorted(ips) or ["127.0.0.1"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Remote control server for traffic_light.html")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    parser.add_argument("--auto-sec", type=float, default=None, help="Initial auto-cycle interval (seconds)")
    args = parser.parse_args()

    server = make_server(host=args.host, port=args.port, auto_sec=args.auto_sec)
    print(f"Traffic light server listening on {args.host}:{args.port}")
    for ip in _local_ips():
        print(f"  Phone display : http://{ip}:{args.port}/")
        print(f"  Remote control: http://{ip}:{args.port}/remote")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down traffic light server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
