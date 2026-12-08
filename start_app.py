#!/usr/bin/env python3
"""Reliable one-command startup for the multi-face InsightFace stack.

Usage (from this directory)::

    .venv/bin/python start_app.py --host 192.168.1.141

The default launch uses one SDK media session, Face Insight MJPEG, and gaze Off.
"""

from __future__ import annotations
import os
import sys
import time
import signal
import argparse
import subprocess
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_HOST = "192.168.1.141"

FACE_INSIGHT_ENV = {
    "REACHY_MINI_FACE_BACKEND": "insightface",
    "REACHY_MINI_FACE_DETECTOR": "yolo",
    "REACHY_MINI_FACE_IDENTITY": "1",
    "REACHY_MINI_YOLO_FACE_CONFIDENCE": "0.55",
}
SDK_MEDIA_ENV = {
    "REACHY_MINI_BROWSER_ONLY_VIDEO": "0",
    "REACHY_MINI_VISION_SOURCE": "sdk",
    "REACHY_MINI_PREVIEW_MODE": "mjpeg",
    "REACHY_MINI_ROBOT_AUDIO": "off",
}
LEGACY_MEDIA_ENV = {
    "REACHY_MINI_BROWSER_ONLY_VIDEO": "1",
    "REACHY_MINI_VISION_SOURCE": "browser",
    "REACHY_MINI_PREVIEW_MODE": "h264",
}

_BUNDLED_GSTREAMER_PATHS = (
    "GI_TYPELIB_PATH",
    "GST_PLUGIN_PATH_1_0",
    "GST_PLUGIN_SYSTEM_PATH_1_0",
    "GST_PLUGIN_SCANNER_1_0",
    "GST_PYTHONPATH_1_0",
    "GST_REGISTRY_1_0",
)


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
    expected = f"{ROOT / 'run.py'} --prepared"
    matching = [int(pid) for pid in out.split() if pid.isdecimal() and expected in _pid_cmdline(int(pid))]
    if not matching:
        return
    for pid in matching:
        print(f"Stopping previous app pid={pid}", flush=True)
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
    time.sleep(2.0)
    for pid in matching:
        if expected not in _pid_cmdline(pid):
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def acquire_daemon_media(host: str) -> None:
    """Reacquire daemon media before starting the selected camera consumer."""
    url = f"http://{host}:8000/api/media/acquire"
    try:
        req = urllib.request.Request(url, method="POST", data=b"")
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()
        print(f"Daemon media acquire: {body or 'ok'}", flush=True)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"WARNING: media acquire failed ({exc}) — continuing", flush=True)


def python_bin() -> Path:
    """Return the repo virtualenv's Python, falling back to the current interpreter."""
    venv = ROOT / ".venv" / "bin" / "python"
    if venv.is_file():
        return venv
    return Path(sys.executable)


def main() -> int:
    """Parse launch options, set up the environment and start the app."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("REACHY_MINI_HOST", DEFAULT_HOST))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--keep-env",
        action="store_true",
        help="Preserve the caller's media and feature configuration",
    )
    mode.add_argument("--legacy-h264", action="store_true", help="Use browser H.264 without SDK conversation audio")
    parser.add_argument("--head-tracking", action="store_true", help="Enable ordinary face tracking at startup")
    parser.add_argument("--stationary", action="store_true", help="Run with all motion writes disabled")
    parser.add_argument("--no-startup-motion", action="store_true", help="Skip wake and settling; start with gaze Off")
    parser.add_argument(
        "--no-kill",
        action="store_true",
        help="Do not stop a previous run.py before starting",
    )
    args = parser.parse_args()
    if args.keep_env and args.head_tracking:
        parser.error("Set REACHY_MINI_HEAD_TRACKING in the environment with --keep-env")
    if args.stationary and args.head_tracking:
        parser.error("--stationary cannot enable head tracking")
    if args.no_startup_motion and args.head_tracking:
        parser.error("--no-startup-motion starts with gaze Off")

    if not args.no_kill:
        stop_previous_app()
    acquire_daemon_media(args.host)

    env = os.environ.copy()
    if not args.keep_env:
        env.update(FACE_INSIGHT_ENV)
        env.setdefault("REACHY_MINI_FACE_AUTO_CONFIRM", "1")
        env.update(LEGACY_MEDIA_ENV if args.legacy_h264 else SDK_MEDIA_ENV)
        env.update(
            {
                "REACHY_MINI_HEAD_TRACKING": "1" if args.head_tracking else "0",
                "REACHY_MINI_MULTIPARTY_ATTENTION": "0",
                "REACHY_MINI_SOCIAL_ATTENTION_MOTORS": "0",
                "REACHY_MINI_SPEECH_DIRECTION_MOTORS": "0",
                "REACHY_MINI_PARCS_SOCIAL_GAZE_MOTORS": "0",
            }
        )
        if not args.legacy_h264:
            env.update(
                {
                    "REACHY_MINI_PARCS_HOST": "1",
                    "REACHY_MINI_SOCIAL_ATTENTION_SHADOW": "1",
                    "REACHY_MINI_SPEECH_DIRECTION": "1",
                }
            )
            env.setdefault("REACHY_MINI_VOICE_ATTENTION", "1")
            env.setdefault("REACHY_MINI_SOCIAL_GLANCES", "1")
    env["REACHY_MINI_HOST"] = args.host

    py = python_bin()
    if py == ROOT / ".venv" / "bin" / "python":
        # The venv's gstreamer_bundle.pth injects these paths on every Python
        # startup. Let it regenerate them so the scanner and registry each
        # receive a single filename on restarts, as in the SDK app launcher.
        for key in _BUNDLED_GSTREAMER_PATHS:
            env.pop(key, None)
    cmd = [str(py), "-u", str(ROOT / "run.py"), "--prepared", "--host", args.host]
    if args.stationary:
        cmd.append("--stationary")
    if args.no_startup_motion:
        cmd.append("--no-startup-motion")
    print("Starting Reachy Mini Face Insight", flush=True)
    print(f"  host={args.host}", flush=True)
    print("  Face Insight: http://127.0.0.1:8765/", flush=True)
    os.chdir(ROOT)
    os.execve(str(py), cmd, env)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
