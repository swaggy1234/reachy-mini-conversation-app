#!/usr/bin/env python3
"""Reliable one-command startup for the multi-face InsightFace stack.

Usage (from this directory)::

    .venv/bin/python start_app.py --host 192.168.1.141

Defaults match the working production setup:
  - browser-only H.264 vision at http://127.0.0.1:8765/
  - YOLO track + InsightFace buffalo_l recognition
  - head face-follow ON
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_HOST = "192.168.1.141"

# Canonical env for the stack that centers faces + names with InsightFace.
PRODUCTION_ENV = {
    "REACHY_MINI_BROWSER_ONLY_VIDEO": "1",
    "REACHY_MINI_VISION_SOURCE": "browser",
    "REACHY_MINI_PREVIEW_MODE": "h264",
    "REACHY_MINI_FACE_BACKEND": "insightface",
    "REACHY_MINI_FACE_DETECTOR": "yolo",
    "REACHY_MINI_FACE_AUTO_CONFIRM": "1",
    "REACHY_MINI_FACE_IDENTITY": "1",
    "REACHY_MINI_YOLO_FACE_CONFIDENCE": "0.55",
    "REACHY_MINI_HEAD_TRACKING": "1",
}


def _pid_cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode()
    except Exception:
        try:
            out = subprocess.check_output(["ps", "-p", str(pid), "-o", "command="], text=True)
            return out.strip()
        except Exception:
            return ""


def stop_previous_app() -> None:
    """Stop any prior run.py for this checkout so the camera/motors are free."""
    try:
        out = subprocess.check_output(["pgrep", "-f", "run.py --prepared"], text=True)
    except subprocess.CalledProcessError:
        return
    for raw in out.split():
        try:
            pid = int(raw)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        cmd = _pid_cmdline(pid)
        if "run.py" not in cmd:
            continue
        print(f"Stopping previous app pid={pid}", flush=True)
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
    time.sleep(2.0)
    try:
        out = subprocess.check_output(["pgrep", "-f", "run.py --prepared"], text=True)
    except subprocess.CalledProcessError:
        return
    for raw in out.split():
        try:
            pid = int(raw)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def acquire_daemon_media(host: str) -> None:
    """Re-acquire daemon camera so the Face Insight tab can be the sole H.264 consumer."""
    url = f"http://{host}:8000/api/media/acquire"
    try:
        req = urllib.request.Request(url, method="POST", data=b"")
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()
        print(f"Daemon media acquire: {body or 'ok'}", flush=True)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"WARNING: media acquire failed ({exc}) — continuing", flush=True)


def python_bin() -> Path:
    venv = ROOT / ".venv" / "bin" / "python"
    if venv.is_file():
        return venv
    return Path(sys.executable)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("REACHY_MINI_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--keep-env",
        action="store_true",
        help="Do not overlay PRODUCTION_ENV (use only the caller environment)",
    )
    parser.add_argument(
        "--no-kill",
        action="store_true",
        help="Do not stop a previous run.py before starting",
    )
    args = parser.parse_args()

    if not args.no_kill:
        stop_previous_app()
    acquire_daemon_media(args.host)

    env = os.environ.copy()
    if not args.keep_env:
        for key, value in PRODUCTION_ENV.items():
            env[key] = value
    env.setdefault("REACHY_MINI_HOST", args.host)

    py = python_bin()
    cmd = [str(py), "-u", str(ROOT / "run.py"), "--prepared", "--host", args.host]
    print("Starting Reachy multi-face (InsightFace + browser H.264)", flush=True)
    print(f"  host={args.host}", flush=True)
    print("  Face Insight: http://127.0.0.1:8765/  (keep this tab open)", flush=True)
    print("  Dashboard:    http://127.0.0.1:8765/dashboard", flush=True)
    os.chdir(ROOT)
    os.execve(str(py), cmd, env)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
