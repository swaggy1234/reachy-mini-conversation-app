#!/usr/bin/env python3
"""Open the WebRTC stats page in system Chrome and wait for autostart upload.

Avoids Playwright (its bundled Node requires a newer macOS than this host).

  .venv/bin/python tools/collect_browser_webrtc_stats.py \
      --host 192.168.1.141 --seconds 120 --out testA
"""

from __future__ import annotations
import os
import time
import signal
import argparse
import subprocess
from pathlib import Path


def _chrome_path() -> Path:
    candidates = [
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit("Google Chrome / Chromium not found")


def main() -> None:
    """Open the stats page in Chrome for one WebRTC session and collect the uploaded results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="192.168.1.141")
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--out", default="testA")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--results-dir", type=Path, default=Path("/tmp/reachy-cam-bench"))
    parser.add_argument("--headed", action="store_true", help="Show a Chrome window (more reliable for WebRTC)")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}/?autostart=1&host={args.host}&seconds={int(args.seconds)}&out={args.out}"
    expected = args.results_dir / f"{args.out}.jsonl"
    meta = args.results_dir / f"{args.out}.meta.json"
    for path in (expected, meta):
        if path.exists():
            path.unlink()

    profile = Path(f"/tmp/reachy-chrome-{args.out}")
    profile.mkdir(parents=True, exist_ok=True)
    chrome = _chrome_path()
    cmd = [
        str(chrome),
        f"--user-data-dir={profile}",
        "--autoplay-policy=no-user-gesture-required",
        "--disable-features=TranslateUI",
        "--no-first-run",
        "--disable-default-apps",
        "--use-fake-ui-for-media-stream",
        url,
    ]
    if not args.headed:
        # new headless supports WebRTC better than old --headless
        cmd[1:1] = ["--headless=new", "--disable-gpu"]

    print(f"launching Chrome for {args.seconds:.0f}s → {expected}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + args.seconds + 40
    try:
        while time.time() < deadline:
            if expected.exists() and expected.stat().st_size > 0 and meta.exists():
                # Give the server a moment to finish writing.
                time.sleep(0.5)
                print(f"OK {expected} ({expected.stat().st_size} bytes)", flush=True)
                return
            if proc.poll() is not None and time.time() > time.time() - args.seconds + 5:
                # Chrome exited early before results — keep waiting a bit for upload race.
                pass
            time.sleep(1.0)
        raise SystemExit(f"timed out waiting for {expected}")
    finally:
        if proc.poll() is None:
            try:
                os.kill(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
