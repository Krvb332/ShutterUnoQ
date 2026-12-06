"""App Lab side: a tiny HTTP -> Bridge relay for the shutter servos. Standard library only,
so App Lab installs nothing (no OpenCV/libGL problems in the container).

The vision script (native/vision.py, running on the board's Debian) calls
  GET http://127.0.0.1:8001/set?shutter=2&angle=90
and this forwards it to set_shutter() in sketch/sketch.ino.
"""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from arduino.app_utils import App, Bridge

PORT = 8001


class Relay(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        try:
            if url.path != "/set":
                raise ValueError("use /set?shutter=N&angle=A")
            shutter, angle = int(q["shutter"][0]), int(q["angle"][0])
            if not (0 <= shutter <= 3 and 0 <= angle <= 180):
                raise ValueError("shutter 0-3, angle 0-180")
        except (KeyError, ValueError) as e:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(str(e).encode())
            return
        Bridge.call("set_shutter", shutter, angle)
        print("->", shutter, angle, flush=True)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", PORT), Relay).serve_forever, daemon=True).start()
print(f"Releu servo pornit pe portul {PORT}", flush=True)
App.run()
