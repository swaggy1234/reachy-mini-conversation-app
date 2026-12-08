#!/usr/bin/env python3
"""Read-only Reachy Mini Wireless health probe (HTTP only — no WebRTC session).

Fetches supported daemon endpoints. Does not open camera consumers, move motors,
or change configuration.

Example:
  .venv/bin/python tools/probe_robot_health.py --host 192.168.1.141

"""

from __future__ import annotations
import sys
import json
import argparse
import urllib.error
import urllib.request
from typing import Any


ENDPOINTS = (
    "/api/daemon/status",
    "/api/daemon/robot-app-lock-status",
    "/api/camera/specs",
    "/api/media/status",
    "/api/apps/current-app-status",
    "/api/motors/status",
    "/wifi/status",
    "/api/state/full",
)


def fetch(host: str, path: str, timeout: float = 5.0) -> tuple[int, Any]:
    """GET a daemon endpoint and return its status code and decoded body."""
    url = f"http://{host}:8000{path}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            code = getattr(resp, "status", 200)
            try:
                return code, json.loads(body.decode("utf-8"))
            except Exception:
                return code, body.decode("utf-8", errors="replace")[:500]
    except urllib.error.HTTPError as exc:
        return exc.code, (exc.read() or b"").decode("utf-8", errors="replace")[:300]
    except Exception as exc:
        return 0, str(exc)


def main() -> None:
    """Probe the robot daemon's health endpoints and print a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report: dict[str, Any] = {"host": args.host, "endpoints": {}, "unavailable": []}
    # Document what this probe cannot see through supported HTTP APIs.
    report["not_exposed_via_supported_http"] = [
        "Robot CPU utilization percentage",
        "Robot RAM / memory utilization",
        "SoC / camera temperature and thermal throttling flags",
        "Video encoder utilization / bitrate telemetry",
        "Wi-Fi RSSI / noise / retransmission counters (status only reports SSID mode)",
        "Active WebRTC peer list / ICE candidate pairs",
        "Per-process onboard process table (no SSH assumed)",
    ]

    for path in ENDPOINTS:
        code, payload = fetch(args.host, path)
        report["endpoints"][path] = {"http": code, "body": payload}
        if code in (0, 404):
            report["unavailable"].append(path)

    status = report["endpoints"].get("/api/daemon/status", {}).get("body") or {}
    wifi = report["endpoints"].get("/wifi/status", {}).get("body") or {}
    media = report["endpoints"].get("/api/media/status", {}).get("body") or {}
    cams = report["endpoints"].get("/api/camera/specs", {}).get("body") or {}

    summary = {
        "daemon_version": status.get("version") if isinstance(status, dict) else None,
        "wireless_version": status.get("wireless_version") if isinstance(status, dict) else None,
        "camera_specs_name": status.get("camera_specs_name") if isinstance(status, dict) else None,
        "default_resolution": (cams.get("default_resolution") if isinstance(cams, dict) else None),
        "wlan_ip_field": status.get("wlan_ip") if isinstance(status, dict) else None,
        "wifi_mode": wifi.get("mode") if isinstance(wifi, dict) else None,
        "wifi_connected_network": wifi.get("connected_network") if isinstance(wifi, dict) else None,
        "media_available": media.get("available") if isinstance(media, dict) else None,
        "media_released": media.get("released") if isinstance(media, dict) else None,
        "motor_control_mode": (
            (status.get("backend_status") or {}).get("motor_control_mode") if isinstance(status, dict) else None
        ),
        "control_loop_hz": (
            ((status.get("backend_status") or {}).get("control_loop_stats") or {}).get("mean_control_loop_frequency")
            if isinstance(status, dict)
            else None
        ),
    }
    report["summary"] = summary

    if args.json:
        json.dump(report, sys.stdout, indent=2)
        print()
        return

    print("Reachy Mini health probe (HTTP only)")
    print(json.dumps(summary, indent=2))
    print("\nNot available via supported HTTP APIs:")
    for item in report["not_exposed_via_supported_http"]:
        print(f"  - {item}")
    if report["unavailable"]:
        print("\nUnavailable endpoints:")
        for path in report["unavailable"]:
            print(f"  - {path}")


if __name__ == "__main__":
    main()
