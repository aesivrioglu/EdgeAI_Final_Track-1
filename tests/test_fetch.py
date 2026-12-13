"""Test of the resumable download with a local server that drops the connection."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from edgedet.utils.fetch import fetch

CONTENT = bytes(range(256)) * 400


class DroppingServer(BaseHTTPRequestHandler):
    """Promises the whole file but closes the connection after 40,000 bytes."""

    starts: list[int] = []

    def do_GET(self):
        start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
        self.starts.append(start)
        self.send_response(206)
        self.send_header("Content-Length", str(len(CONTENT) - start))
        self.end_headers()
        self.wfile.write(CONTENT[start : start + 40_000])

    def log_message(self, *args):
        pass


def test_download_continues_after_a_lost_connection(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), DroppingServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        path = fetch(f"http://127.0.0.1:{server.server_port}/file", tmp_path / "file.bin", pause=0)
    finally:
        server.shutdown()
    assert path.read_bytes() == CONTENT
    assert DroppingServer.starts == [0, 40_000, 80_000]
    assert not (tmp_path / "file.bin.part").exists()
