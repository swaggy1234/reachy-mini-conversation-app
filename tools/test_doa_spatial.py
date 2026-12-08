#!/usr/bin/env python3
"""Live DoA spatial / speech monitor (no motors, no video change).

Usage (conversation-app venv)::

    .venv/bin/python tools/test_doa_spatial.py
    .venv/bin/python tools/test_doa_spatial.py --host 192.168.1.141

Stand in front of the robot. Speak from LEFT, CENTER, then RIGHT.
Watch ``bin`` and ``speech`` flip. Face Insight :8765 shows DoA? tags when faces are tracked.
"""

from __future__ import annotations
import sys
import json
import math
import time
import argparse
import urllib.error
import urllib.request


def bin_label(angle_rad: float | None) -> str:
    """Map robot/head-relative DoA to a coarse spatial bin.

    Reachy ReSpeaker convention (daemon): 0≈left … π/2≈front … π≈right.
    """
    if angle_rad is None or not math.isfinite(angle_rad):
        return "?"
    # Normalize to [0, π]
    a = float(angle_rad)
    if a < 0:
        a = abs(a)
    if a < (math.pi / 2) - 0.35:
        return "LEFT"
    if a > (math.pi / 2) + 0.35:
        return "RIGHT"
    return "CENTER"


def fetch_doa(url: str, timeout_s: float) -> tuple[dict | None, float, str | None]:
    """Fetch one DoA reading and return it with its latency and any error."""
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(raw, dict):
            return None, ms, "not_object"
        return raw, ms, None
    except Exception as exc:  # noqa: BLE001
        ms = (time.perf_counter() - t0) * 1000.0
        return None, ms, str(exc)


def main() -> int:
    """Poll the robot DoA and print each reading's speech flag, bin and angle until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="192.168.1.141")
    parser.add_argument("--timeout", type=float, default=0.8)
    parser.add_argument("--hz", type=float, default=2.0)
    args = parser.parse_args()
    url = f"http://{args.host}:8000/api/state/doa"
    interval = 1.0 / max(0.5, args.hz)

    print(f"DoA spatial monitor → {url}")
    print("Speak LEFT / CENTER / RIGHT. Ctrl+C to stop.\n")
    print(f"{'speech':>6}  {'bin':>6}  {'deg':>7}  {'ms':>6}  note")
    try:
        while True:
            data, ms, err = fetch_doa(url, args.timeout)
            if err or not data:
                print(f"{'—':>6}  {'—':>6}  {'—':>7}  {ms:6.0f}  FAIL {err}")
            else:
                speech = bool(data.get("speech_detected"))
                angle = data.get("angle")
                try:
                    angle_f = float(angle) if angle is not None else None
                except (TypeError, ValueError):
                    angle_f = None
                deg = math.degrees(angle_f) if angle_f is not None else float("nan")
                label = bin_label(angle_f)
                flag = "SPEAK" if speech else "quiet"
                note = "" if speech else "(bin only meaningful while speaking)"
                print(f"{flag:>6}  {label:>6}  {deg:7.1f}  {ms:6.0f}  {note}".rstrip())
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nstopped")
        return 0


if __name__ == "__main__":
    sys.exit(main())
