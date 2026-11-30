#!/usr/bin/env python3
# One-way file receiver: host connects, sends 'NAME SIZE\n' then raw bytes, closes.
# Board writes file and sends NOTHING back, avoiding blocked inbound TCP payload.
import os
import socket
import sys

ROOT = "/root/e11_edge_p1"


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8003
    os.makedirs(ROOT, exist_ok=True)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", port))
    s.listen(8)
    sys.stderr.write("recv server ready on %d\n" % port)
    while True:
        conn, _ = s.accept()
        try:
            f = conn.makefile("rb")
            line = f.readline().decode("ascii", "replace").strip()
            parts = line.split()
            if len(parts) != 2:
                continue
            name, size_s = parts
            name = os.path.basename(name)
            size = int(size_s)
            path = os.path.join(ROOT, name)
            left = size
            with open(path, "wb") as out:
                while left > 0:
                    chunk = conn.recv(min(1 << 20, left))
                    if not chunk:
                        break
                    out.write(chunk)
                    left -= len(chunk)
            sys.stderr.write("recv %s %d missing=%d\n" % (name, size, left))
        except Exception as ex:
            sys.stderr.write("recv error %s\n" % ex)
        finally:
            conn.close()


if __name__ == "__main__":
    main()
