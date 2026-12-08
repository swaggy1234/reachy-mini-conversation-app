#!/usr/bin/env python3
"""Read-only DoA calibration capture using the running daemon and Face Insight."""

from __future__ import annotations
import json
import math
import time
import argparse
import statistics
from typing import Any
from pathlib import Path
from urllib.request import urlopen


CONDITIONS = ("silence", "front", "left", "right", "moving", "robot_only")
EXPECTED = {"left": 0.0, "front": 90.0, "right": 180.0}


def read(url: str) -> tuple[dict[str, Any], float, str | None]:
    """Read a single HTTP snapshot, returning latency even on failure."""
    start = time.monotonic()
    try:
        with urlopen(url, timeout=0.6) as reply:
            value = json.load(reply)
        return (value if isinstance(value, dict) else {}), time.monotonic() - start, None
    except (OSError, ValueError) as error:
        return {}, time.monotonic() - start, str(error)


def summary(rows: list[dict[str, Any]], condition: str, references: dict[str, float] | None = None) -> dict[str, Any]:
    """Measure firmware flag coverage and angle statistics, keeping unknown age explicit."""
    valid = [row for row in rows if row["angle_deg"] is not None and type(row["speech_detected"]) is bool]
    hits = [row["angle_deg"] for row in valid if row["speech_detected"]]
    med = statistics.median(hits) if hits else None
    expected = (EXPECTED if references is None else references).get(condition)
    gaps = [b["received_mono"] - a["received_mono"] for a, b in zip(rows, rows[1:])]
    return {
        "samples": len(rows),
        "median_poll_gap_ms": statistics.median(gaps) * 1000 if gaps else None,
        "max_poll_gap_ms": max(gaps) * 1000 if gaps else None,
        "valid": len(valid),
        "missing_or_invalid": len(rows) - len(valid),
        "firmware_speech_percent": 100 * len(hits) / len(valid) if valid else None,
        "flagged_median_deg": med,
        "flagged_spread_deg": max(hits) - min(hits) if hits else None,
        "median_error_deg": abs(med - expected) if med is not None and expected is not None else None,
        "stale_overlay_snapshots": sum(row["context"]["doa_status"] == "STALE" for row in rows),
        "firmware_stale_samples": None,
        "short_speech_intervals": [
            {
                "start": start,
                "end": end,
                "polls": sum(start <= r["received_mono"] <= end for r in rows),
                "flagged_polls": sum(
                    start <= r["received_mono"] <= end and r["speech_detected"] is True for r in rows
                ),
            }
            for start, end in sorted(
                {
                    (r["context"]["speech_start_mono"], r["context"]["speech_end_mono"])
                    for r in rows
                    if isinstance(r["context"]["speech_start_mono"], (int, float))
                    and isinstance(r["context"]["speech_end_mono"], (int, float))
                    and 0 < r["context"]["speech_end_mono"] - r["context"]["speech_start_mono"] <= 0.75
                }
            )
            if rows and rows[0]["received_mono"] <= start <= end <= rows[-1]["received_mono"]
        ],
    }


def main() -> None:
    """Capture one controlled condition or the full labeled sequence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--overlay", default="http://127.0.0.1:8765/overlay.json")
    parser.add_argument(
        "--condition", choices=(*CONDITIONS, "offscreen", "two_visitors", "all", "uncontrolled"), default="all"
    )
    parser.add_argument("--left-deg", type=float, default=0, help="Known left position in array degrees")
    parser.add_argument("--right-deg", type=float, default=180, help="Known right position in array degrees")
    parser.add_argument("--hz", type=float, default=8)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-prompt", action="store_true")
    args = parser.parse_args()
    if not (0 < args.hz <= 10 and 0 < args.seconds <= 120):
        parser.error("Use 0 < hz <= 10 and 0 < seconds <= 120.")
    if not 0 <= args.left_deg <= 60 or not 120 <= args.right_deg <= 180:
        parser.error("Left reference must be 0–60°, right reference 120–180°.")
    references = {"left": args.left_deg, "front": 90.0, "right": args.right_deg}
    base = f"http://{args.host}:8000"
    output = {}
    conditions = CONDITIONS if args.condition == "all" else (args.condition,)
    for condition in conditions:
        if not args.no_prompt:
            input(f"{condition}: set up the documented condition, then press Enter. ")
        rows = []
        start = time.monotonic()
        context = {}
        context_at = float("-inf")
        while time.monotonic() - start < args.seconds:
            tick = time.monotonic()
            if tick - context_at >= 0.5:
                overlay, _, overlay_error = read(args.overlay)
                asd = overlay.get("asd") or {}
                voice = asd.get("voice_attention") or {}
                doa = asd.get("doa") or {}
                pose, _, pose_error = read(base + "/api/state/full?with_doa=false&use_pose_matrix=true")
                head_pose = pose.get("head_pose")
                matrix = head_pose.get("m") if isinstance(head_pose, dict) else head_pose
                head_yaw = None
                if isinstance(matrix, list) and len(matrix) == 16:
                    head_yaw = math.atan2(matrix[4], matrix[0])
                elif isinstance(matrix, list) and len(matrix) == 4 and isinstance(matrix[0], list):
                    head_yaw = math.atan2(matrix[1][0], matrix[0][0])
                context_at = time.monotonic()
                context = {
                    "monotonic": context_at,
                    "head_pose": head_pose,
                    "head_yaw": head_yaw,
                    "body_yaw": pose.get("body_yaw"),
                    "vad": asd.get("vad_speech"),
                    "assistant_speaking": asd.get("assistant_speaking"),
                    "speech_start_mono": voice.get("speech_start_mono"),
                    "speech_end_mono": voice.get("speech_end_mono"),
                    "face_bearings_deg": {
                        str(t.get("id")): t.get("face_bearing_deg")
                        for t in overlay.get("tracks", [])
                        if t.get("face_bearing_deg") is not None
                    },
                    "doa_status": doa.get("status"),
                    "poll_age_s": doa.get("observation_age_s"),
                    "overlay_error": overlay_error,
                    "pose_error": pose_error,
                }
            requested = time.monotonic()
            data, latency, error = read(base + "/api/state/doa")
            angle = data.get("angle")
            valid_angle = (
                isinstance(angle, (int, float)) and not isinstance(angle, bool) and 0 <= angle <= math.pi + 1e-6
            )
            rows.append(
                {
                    "request_mono": requested,
                    "received_mono": time.monotonic(),
                    "latency_ms": 1000 * latency,
                    "angle_rad": angle if valid_angle else None,
                    "angle_deg": math.degrees(angle) if valid_angle else None,
                    "speech_detected": data.get("speech_detected"),
                    "source_age_s": None,
                    "error": error
                    or (
                        "null_or_invalid_payload"
                        if not valid_angle or type(data.get("speech_detected")) is not bool
                        else None
                    ),
                    "context": context,
                }
            )
            time.sleep(max(0.0, tick + 1 / args.hz - time.monotonic()))
        output[condition] = {"summary": summary(rows, condition, references), "samples": rows}
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
        print(condition, output[condition]["summary"])


if __name__ == "__main__":
    main()
