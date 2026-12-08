"""Companion-Mac agent: Start in Reachy Mini Control starts the app here; Stop ends every process it started."""

import os
import sys
import json
import time
import threading
import subprocess
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler


AGENT = Path(__file__).resolve().parents[1] / "companion" / "face_insight_agent.py"


def _fake_daemon():
    state = {"status": None, "media": True, "acquires": 0}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            """Serve app status, or media status (released while a no_media launcher runs)."""
            if self.path.startswith("/api/media/status"):
                self._send({"available": state["media"], "released": not state["media"], "no_media": False})
            else:
                self._send(state["status"])

        def do_POST(self):  # noqa: N802
            """Re-acquire media."""
            if self.path.startswith("/api/media/acquire"):
                state["acquires"] += 1
                state["media"] = True
            self._send({"status": "ok"})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, state


def _wait(cond, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_agent_starts_on_start_and_stops_the_whole_process_group_on_stop(tmp_path):
    """Start → app (and its child) run; Stop → both are gone, then a second Start works again."""
    server, state = _fake_daemon()
    host = f"127.0.0.1:{server.server_address[1]}"
    pids = tmp_path / "pids"
    app = tmp_path / "fake_app.sh"
    app.write_text(f"#!/bin/bash\nsleep 300 & echo $$ $! >> {pids}\nwait\n")
    app.chmod(0o755)
    cfg = tmp_path / "agent.json"
    cfg.write_text(
        json.dumps(
            {
                "robot_host": host,
                "workdir": str(tmp_path),
                "app_command": [str(app)],
                "poll_s": 0.2,
                "log_dir": str(tmp_path / "logs"),
                "policy_log_dir": str(tmp_path),
            }
        )
    )
    # The agent builds http://{host}:8000/...; point it at the fake daemon instead.
    source = AGENT.read_text().replace("http://{host}:8000/", "http://{host}/")
    agent_py = tmp_path / "agent.py"
    agent_py.write_text(source)
    proc = subprocess.Popen([sys.executable, str(agent_py)], env={**os.environ, "FACE_INSIGHT_AGENT_CONFIG": str(cfg)})
    try:
        time.sleep(1.0)
        assert not pids.exists()  # Nothing runs until Control starts the launcher.
        for round_ in range(2):
            state["media"] = False  # The daemon releases media when the no_media launcher starts.
            state["status"] = {"info": {"name": "reachy_mini_multi_face_detection"}, "state": "running"}
            assert _wait(lambda: pids.exists() and len(pids.read_text().split()) == 2 * (round_ + 1))
            shell, child = map(int, pids.read_text().split()[-2:])
            assert _alive(shell) and _alive(child)
            assert state["media"] and state["acquires"] == round_ + 1  # Camera/audio taken back for the Mac.
            state["status"] = None  # Stop pressed in Control.
            assert _wait(lambda: not _alive(shell) and not _alive(child), timeout=40.0)  # SIGINT, then SIGTERM.
        state["status"] = {"info": {"name": "some_other_app"}, "state": "running"}
        time.sleep(1.0)
        assert len(pids.read_text().split()) == 4  # Another app does not start Face Insight.
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        server.shutdown()
