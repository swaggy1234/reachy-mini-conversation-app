#!/usr/bin/env python3
"""Serve tools/webrtc_stats.html plus the GstWebRTC API module on localhost.

Does not open a robot connection by itself; the browser page does when you click Connect
or when opened with ?autostart=1&seconds=120&out=label

  .venv/bin/python tools/serve_webrtc_stats.py --results-dir /tmp/reachy-cam-bench
  open 'http://127.0.0.1:8770/?autostart=1&host=192.168.1.141&seconds=120&out=testA'
"""

from __future__ import annotations
import json
import argparse
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
STATIC = ROOT.parent / "src" / "reachy_mini_conversation_app" / "static"
RESULTS_DIR = Path("/tmp/reachy-cam-bench")


class Handler(SimpleHTTPRequestHandler):
    """Static file handler for the WebRTC stats page that accepts result uploads."""

    def __init__(self, *args, **kwargs):
        """Serve files from the tool directory."""
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")

    def do_OPTIONS(self):  # noqa: N802
        """Answer CORS preflight requests."""
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_POST(self):  # noqa: N802
        """Save uploaded stats samples as JSONL with a metadata file."""
        parsed = urlparse(self.path)
        if parsed.path != "/upload-results":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self.send_error(400, "invalid json")
            return
        name = str(payload.get("name") or "webrtc-stats").replace("/", "_")[:80]
        RESULTS_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        out = RESULTS_DIR / f"{name}.jsonl"
        samples = payload.get("samples") or []
        with out.open("w", encoding="utf-8") as fh:
            for sample in samples:
                fh.write(json.dumps(sample) + "\n")
        meta = RESULTS_DIR / f"{name}.meta.json"
        meta.write_text(
            json.dumps(
                {
                    "name": name,
                    "count": len(samples),
                    "host": payload.get("host"),
                    "seconds": payload.get("seconds"),
                    "path": str(out),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        body = json.dumps({"ok": True, "path": str(out), "count": len(samples)}).encode()
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        print(f"saved {out} ({len(samples)} samples)", flush=True)

    def do_GET(self):  # noqa: N802
        """Serve app static assets under /static/, the stats page at the root and other files as usual."""
        parsed = urlparse(self.path)
        if parsed.path.startswith("/static/"):
            name = parsed.path.split("/static/", 1)[1]
            target = (STATIC / name).resolve()
            if not str(target).startswith(str(STATIC.resolve())) or not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            self.send_response(200)
            ctype = "application/javascript" if target.suffix == ".js" else "application/octet-stream"
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path in ("/", "/index.html", "/webrtc_stats.html"):
            self.path = "/webrtc_stats.html"
        return super().do_GET()


def main() -> None:
    """Serve the WebRTC stats page and upload endpoint until interrupted."""
    global RESULTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--results-dir", type=Path, default=Path("/tmp/reachy-cam-bench"))
    args = parser.parse_args()
    RESULTS_DIR = args.results_dir
    RESULTS_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"WebRTC stats page at http://127.0.0.1:{args.port}/")
    print(f"Results dir: {RESULTS_DIR}")
    print("Click Connect, or use ?autostart=1&seconds=120&out=label")
    server.serve_forever()


if __name__ == "__main__":
    main()
