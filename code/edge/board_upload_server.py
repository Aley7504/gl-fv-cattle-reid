#!/usr/bin/env python3
# Minimal local-only upload/download server for E11-EDGE-P1.
# POST /upload?name=<basename>  raw bytes -> /root/e11_edge_p1/<name>
# GET  /files/<name>            download file
# GET  /ping                    identify board
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

ROOT = "/root/e11_edge_p1"


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code, body, ctype="text/plain"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/ping":
            info = {
                "uname_m": os.uname().machine,
                "nodename": os.uname().nodename,
                "python": sys.version.split()[0],
                "root": ROOT,
            }
            self._send(200, json.dumps(info), "application/json")
            return
        if u.path.startswith("/files/"):
            name = os.path.basename(unquote(u.path[len("/files/"):]))
            path = os.path.join(ROOT, name)
            if not os.path.isfile(path):
                self._send(404, "NOT_FOUND")
                return
            with open(path, "rb") as fh:
                body = fh.read()
            self._send(200, body, "application/octet-stream")
            return
        self._send(404, "NOT_FOUND")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/upload":
            self._send(404, "NOT_FOUND")
            return
        q = parse_qs(u.query)
        name = q.get("name", [""])[0]
        name = os.path.basename(name)
        if not name:
            self._send(400, "NO_NAME")
            return
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0 or n > 200 * 1024 * 1024:
            self._send(400, "BAD_LENGTH")
            return
        path = os.path.join(ROOT, name)
        with open(path, "wb") as fh:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                fh.write(chunk)
                left -= len(chunk)
        self._send(200, "OK %s %d" % (name, n))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8002
    os.makedirs(ROOT, exist_ok=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
