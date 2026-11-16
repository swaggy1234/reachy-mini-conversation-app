#!/usr/bin/env python3
"""Summarize webrtc_stats JSONL into freeze / FPS / bitrate metrics."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    vals = sorted(vals)
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] if f == c else vals[f] + (vals[c] - vals[f]) * (k - f)


def summarize(path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if len(rows) < 2:
        return {"error": "too few samples", "count": len(rows), "path": str(path)}

    # Prefer presented FPS; fall back to decoded/received rates.
    fps_key = "presentedFps"
    fps_vals = [float(r[fps_key]) for r in rows if r.get(fps_key) is not None]
    if not fps_vals:
        fps_key = "framesDecodedPerSec"
        fps_vals = [float(r[fps_key]) for r in rows if r.get(fps_key) is not None]
    recv_vals = [float(r["framesReceivedPerSec"]) for r in rows if r.get("framesReceivedPerSec") is not None]
    dec_vals = [float(r["framesDecodedPerSec"]) for r in rows if r.get("framesDecodedPerSec") is not None]
    bitrate = [float(r["incomingBitrateBps"]) for r in rows if r.get("incomingBitrateBps") is not None]
    jitter = [float(r["jitter"]) for r in rows if r.get("jitter") is not None]
    jb = [float(r["jitterBufferAvgDelaySec"]) for r in rows if r.get("jitterBufferAvgDelaySec") is not None]
    loss = [float(r["packetsLostPerSec"]) for r in rows if r.get("packetsLostPerSec") is not None]
    decode_dt = [float(r["totalDecodeTimeDelta"]) for r in rows if r.get("totalDecodeTimeDelta") is not None]
    decoded = [float(r["framesDecodedPerSec"]) for r in rows if r.get("framesDecodedPerSec") is not None]

    # Approximate frame intervals from FPS samples: interval_ms ≈ 1000/fps when fps>0.
    intervals = [1000.0 / f for f in fps_vals if f and f > 0.05]
    # Freeze windows: presented/decoded FPS near 0 for a 1s sample.
    freeze_samples = [r for r in rows if (r.get(fps_key) is not None and float(r[fps_key]) < 0.5)]
    # Longest contiguous freeze in samples (1s bins).
    longest = 0
    cur = 0
    for r in rows:
        v = r.get(fps_key)
        if v is not None and float(v) < 0.5:
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0
    freezes_over_500ms = sum(1 for r in rows if r.get(fps_key) is not None and float(r[fps_key]) < 0.5)

    # Decode time per frame ≈ ΔtotalDecodeTime / ΔdecodedFrames in that second.
    decode_per_frame = []
    for r in rows:
        dt = r.get("totalDecodeTimeDelta")
        dps = r.get("framesDecodedPerSec")
        if dt is not None and dps is not None and float(dps) > 0.05:
            decode_per_frame.append(float(dt) / float(dps))

    wall = float(rows[-1]["t"] - rows[0]["t"]) if rows[0].get("t") is not None else float(len(rows))
    frozen_s = float(len(freeze_samples))  # ~1s bins
    return {
        "path": str(path),
        "samples": len(rows),
        "wall_s": wall,
        "fps_metric": fps_key,
        "avg_fps": statistics.fmean(fps_vals) if fps_vals else float("nan"),
        "avg_frames_received_per_s": statistics.fmean(recv_vals) if recv_vals else float("nan"),
        "avg_frames_decoded_per_s": statistics.fmean(dec_vals) if dec_vals else float("nan"),
        "interval_ms_median": _pct(intervals, 50),
        "interval_ms_p95": _pct(intervals, 95),
        "interval_ms_max": max(intervals) if intervals else float("nan"),
        "longest_freeze_s": float(longest),
        "frozen_fraction": frozen_s / max(1.0, float(len(rows))),
        "freezes_over_500ms": freezes_over_500ms,
        "incoming_bitrate_bps_avg": statistics.fmean(bitrate) if bitrate else float("nan"),
        "packets_lost_per_s_avg": statistics.fmean(loss) if loss else float("nan"),
        "jitter_s_avg": statistics.fmean(jitter) if jitter else float("nan"),
        "jitter_buffer_avg_delay_s": statistics.fmean(jb) if jb else float("nan"),
        "decode_s_per_frame_avg": statistics.fmean(decode_per_frame) if decode_per_frame else float("nan"),
        "simultaneous_packet_vs_present": {
            "avg_recv_during_present_freeze": statistics.fmean(
                [
                    float(r["framesReceivedPerSec"])
                    for r in freeze_samples
                    if r.get("framesReceivedPerSec") is not None
                ]
            )
            if any(r.get("framesReceivedPerSec") is not None for r in freeze_samples)
            else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    summary = summarize(args.jsonl)
    if args.json:
        json.dump(summary, sys.stdout, indent=2)
        print()
    else:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
