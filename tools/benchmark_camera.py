#!/usr/bin/env python3
"""Camera-only Wireless WebRTC / SDK get_frame() benchmark.

Measures unique-frame delivery from robot.media.get_frame() without YOLO,
ArcFace, conversation UI, dashboard, or motor commands.

Important:
---------
This opens an SDK WebRTC consumer. Do **not** run it while the conversation
app (or another Control / preview session) already holds a media session
unless you intentionally want a multi-consumer test.

Examples:
--------
  # Stop the conversation app first, then:
  .venv/bin/python tools/benchmark_camera.py --host 192.168.1.141 --seconds 60

  # Three repetitions for the matrix:
  .venv/bin/python tools/benchmark_camera.py --host 192.168.1.141 --seconds 60 --reps 3

  # JSON report only:
  .venv/bin/python tools/benchmark_camera.py --host 192.168.1.141 --seconds 60 --json out.json

"""

from __future__ import annotations
import os
import sys
import json
import time
import argparse
import resource
import statistics
from typing import Any
from pathlib import Path
from dataclasses import field, asdict, dataclass

import numpy as np


@dataclass
class FrameSample:
    """One polled get_frame result and its timing."""

    t_mono: float
    get_frame_ms: float
    width: int
    height: int
    signature: tuple[int, ...]
    is_duplicate: bool
    gap_after_miss_s: float | None = None


@dataclass
class BenchmarkResult:
    """Aggregate frame-rate and gap statistics for one benchmark run."""

    host: str
    seconds: float
    sdk_version: str
    camera_specs_name: str
    resolution: tuple[int, int] | None
    get_frame_calls: int
    unique_frames: int
    duplicate_frames: int
    none_returns: int
    unique_fps: float
    call_fps: float
    intervals_ms: dict[str, float]
    get_frame_ms: dict[str, float]
    gap_events: int
    max_gap_s: float
    total_gap_s: float
    gap_fraction: float
    freezes_over_500ms: int
    cpu_user_s: float
    cpu_system_s: float
    cpu_percent_approx: float
    max_rss_mb: float
    notes: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def _summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "count": 0,
            "median": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
        }
    ordered = sorted(values)
    return {
        "count": float(len(ordered)),
        "median": _percentile(ordered, 50),
        "p95": _percentile(ordered, 95),
        "p99": _percentile(ordered, 99),
        "max": ordered[-1],
        "mean": statistics.fmean(ordered),
    }


def _frame_signature(image: np.ndarray) -> tuple[int, ...]:
    """Lightweight content fingerprint for duplicate detection.

    Downsamples to 16x16 grayscale and packs mean/std + a few grid means.
    Limitation: a perfectly static scene can look like duplicates even when
    the sensor is delivering new exposures. Prefer a moving scene (hand wave)
    for duplicate/missing analysis.
    """
    gray = image
    if image.ndim == 3:
        # BGR → rough luma without a colorspace convert dependency.
        gray = (0.114 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.299 * image[:, :, 2]).astype(np.float32)
    small = gray[:: max(1, gray.shape[0] // 16), :: max(1, gray.shape[1] // 16)]
    small = small[:16, :16]
    mean = float(small.mean())
    std = float(small.std())
    tiles = []
    h, w = small.shape
    for y0, y1 in ((0, h // 2), (h // 2, h)):
        for x0, x1 in ((0, w // 2), (w // 2, w)):
            tiles.append(float(small[y0:y1, x0:x1].mean()))
    # Quantize to reduce noise-only churn on true unique frames.
    return tuple(int(round(v * 10)) for v in (mean, std, *tiles))


def _connect(host: str) -> Any:
    from reachy_mini import ReachyMini
    from reachy_mini.media.media_manager import MediaManager

    # Force LAN signalling host (same fix as run.py) so SoftAP 10.42.0.1 is not used.
    original_init = MediaManager.__init__

    def _init_lan(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["signalling_host"] = host
        return original_init(self, *args, **kwargs)

    MediaManager.__init__ = _init_lan  # type: ignore[method-assign]
    os.environ["REACHY_MINI_CAMERA_HOST"] = host
    last_error: BaseException | None = None
    for attempt in range(1, 6):
        try:
            return ReachyMini(connection_mode="network", host=host, media_backend="webrtc")
        except (TimeoutError, OSError, KeyError, ConnectionError) as exc:
            last_error = exc
            print(f"connect attempt {attempt}/5 failed: {exc}", flush=True)
            time.sleep(2.0 * attempt)
    raise SystemExit(f"Could not connect WebRTC on {host}: {last_error}")


def run_once(host: str, seconds: float, poll_hz: float) -> BenchmarkResult:
    """Poll the robot camera for a fixed duration and return the benchmark statistics."""
    import importlib.metadata

    try:
        sdk_version = importlib.metadata.version("reachy-mini")
    except importlib.metadata.PackageNotFoundError:
        sdk_version = "unknown"

    robot = _connect(host)
    period = 1.0 / max(1.0, poll_hz)
    samples: list[FrameSample] = []
    none_returns = 0
    gap_events = 0
    max_gap_s = 0.0
    total_gap_s = 0.0
    gap_started: float | None = None
    gap_durations: list[float] = []
    last_unique_sig: tuple[int, ...] | None = None
    resolution: tuple[int, int] | None = None
    specs_name = "unknown"
    try:
        stop_tracking = getattr(robot, "stop_head_tracking", None)
        if callable(stop_tracking):
            stop_tracking()
    except Exception:
        pass
    try:
        cam = getattr(robot.media, "camera", None)
        specs = getattr(cam, "camera_specs", None)
        specs_name = getattr(specs, "name", "unknown")
    except Exception:
        pass

    limitations = [
        "SDK get_frame() has no public frame-id/timestamp; uniqueness uses a content signature.",
        "Static scenes inflate duplicate_frames; use a moving target for uniqueness tests.",
        "get_frame() pulls appsink with max-buffers=1 + drop=true and a 20ms try_pull timeout — "
        "None means no newer buffer within 20ms, not necessarily a multi-second producer stall.",
        "This process is itself a WebRTC consumer competing with any other open session.",
    ]
    notes: list[str] = [
        f"poll_hz={poll_hz}",
        "no YOLO / ArcFace / dashboard / motors",
        "Conversation app polls get_frame at ~20 Hz; this benchmark defaults to 30 Hz "
        "to measure producer capacity. Compare --poll-hz 20 vs 30 when interpreting FPS.",
    ]

    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t_end = time.monotonic() + seconds
    # Warm first pull (ICE / decoder may need a moment).
    warm_deadline = time.monotonic() + 8.0
    while time.monotonic() < warm_deadline:
        frame = robot.media.get_frame()
        if frame is not None:
            break
        time.sleep(0.05)

    while time.monotonic() < t_end:
        loop_start = time.monotonic()
        t0 = time.monotonic()
        frame = robot.media.get_frame()
        get_ms = (time.monotonic() - t0) * 1000.0
        now = time.monotonic()
        if frame is None:
            none_returns += 1
            if gap_started is None:
                gap_started = now
                gap_events += 1
            else:
                max_gap_s = max(max_gap_s, now - gap_started)
            time.sleep(max(0.0, period - (time.monotonic() - loop_start)))
            continue

        image = np.asarray(frame)
        if image.ndim != 3 or image.size == 0:
            none_returns += 1
            time.sleep(max(0.0, period - (time.monotonic() - loop_start)))
            continue

        if gap_started is not None:
            gap = now - gap_started
            max_gap_s = max(max_gap_s, gap)
            total_gap_s += gap
            gap_durations.append(gap)
            gap_started = None
        else:
            gap = None

        height, width = int(image.shape[0]), int(image.shape[1])
        resolution = (width, height)
        sig = _frame_signature(image)
        is_dup = last_unique_sig is not None and sig == last_unique_sig
        if not is_dup:
            last_unique_sig = sig
        samples.append(
            FrameSample(
                t_mono=now,
                get_frame_ms=get_ms,
                width=width,
                height=height,
                signature=sig,
                is_duplicate=is_dup,
                gap_after_miss_s=gap,
            )
        )
        elapsed = time.monotonic() - loop_start
        time.sleep(max(0.0, period - elapsed))

    if gap_started is not None:
        gap = time.monotonic() - gap_started
        max_gap_s = max(max_gap_s, gap)
        total_gap_s += gap
        gap_durations.append(gap)

    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    unique = [s for s in samples if not s.is_duplicate]
    intervals_ms = []
    for prev, cur in zip(unique, unique[1:]):
        intervals_ms.append((cur.t_mono - prev.t_mono) * 1000.0)
    get_ms_vals = [s.get_frame_ms for s in samples]
    wall = seconds
    unique_count = len(unique)
    call_count = len(samples) + none_returns
    # Freezes: None-gaps >500ms, or unique-frame intervals >500ms (missed deliveries).
    freezes_over_500ms = sum(1 for g in gap_durations if g > 0.5) + sum(1 for iv in intervals_ms if iv > 500.0)

    try:
        robot.media.close()
    except Exception:
        pass
    try:
        # Avoid holding motors/control longer than needed.
        disable = getattr(robot, "disable_motors", None)
        if callable(disable):
            disable()
    except Exception:
        pass

    cpu_total = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    return BenchmarkResult(
        host=host,
        seconds=wall,
        sdk_version=sdk_version,
        camera_specs_name=str(specs_name),
        resolution=resolution,
        get_frame_calls=call_count,
        unique_frames=unique_count,
        duplicate_frames=sum(1 for s in samples if s.is_duplicate),
        none_returns=none_returns,
        unique_fps=unique_count / wall if wall else 0.0,
        call_fps=len(samples) / wall if wall else 0.0,
        intervals_ms=_summarize(intervals_ms),
        get_frame_ms=_summarize(get_ms_vals),
        gap_events=gap_events,
        max_gap_s=max_gap_s,
        total_gap_s=total_gap_s,
        gap_fraction=total_gap_s / wall if wall else 0.0,
        freezes_over_500ms=freezes_over_500ms,
        cpu_user_s=ru1.ru_utime - ru0.ru_utime,
        cpu_system_s=ru1.ru_stime - ru0.ru_stime,
        cpu_percent_approx=(100.0 * cpu_total / wall) if wall else 0.0,
        max_rss_mb=(ru1.ru_maxrss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru1.ru_maxrss / 1024.0),
        notes=notes,
        limitations=limitations,
    )


def _print_result(result: BenchmarkResult, rep: int | None = None) -> None:
    prefix = f"[rep {rep}] " if rep is not None else ""
    print(f"\n{prefix}SDK {result.sdk_version}  specs={result.camera_specs_name}  res={result.resolution}")
    print(
        f"{prefix}unique_fps={result.unique_fps:.2f}  "
        f"nonnull_call_fps={result.call_fps:.2f}  "
        f"unique={result.unique_frames}  dup={result.duplicate_frames}  none={result.none_returns}"
    )
    iv = result.intervals_ms
    print(
        f"{prefix}unique_interval_ms median={iv['median']:.1f}  "
        f"p95={iv['p95']:.1f}  p99={iv['p99']:.1f}  max={iv['max']:.1f}"
    )
    gf = result.get_frame_ms
    print(f"{prefix}get_frame_ms median={gf['median']:.2f}  p95={gf['p95']:.2f}  max={gf['max']:.2f}")
    print(
        f"{prefix}gaps events={result.gap_events}  max={result.max_gap_s:.2f}s  "
        f"total={result.total_gap_s:.2f}s  frac={result.gap_fraction:.2f}  "
        f"freezes>500ms={result.freezes_over_500ms}"
    )
    print(
        f"{prefix}cpu user={result.cpu_user_s:.2f}s sys={result.cpu_system_s:.2f}s  "
        f"approx={result.cpu_percent_approx:.1f}%  max_rss={result.max_rss_mb:.1f}MB"
    )


def main() -> None:
    """Run the camera benchmark repetitions and report the results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", required=True, help="Robot LAN IP / hostname (e.g. 192.168.1.141)")
    parser.add_argument("--seconds", type=float, default=60.0, help="Duration per repetition")
    parser.add_argument("--reps", type=int, default=1, help="Number of back-to-back repetitions")
    parser.add_argument(
        "--poll-hz",
        type=float,
        default=30.0,
        help=(
            "get_frame poll rate (default 30 to approach the robot's 30 FPS target). "
            "The conversation app people-camera loop uses ~20 Hz (_CAMERA_PERIOD=1/20), "
            "so production unique-frame observations can be capped near 20 even if the "
            "producer delivers 30 FPS. Use --poll-hz 20 to mimic the app."
        ),
    )
    parser.add_argument("--json", type=Path, help="Write full JSON report to this path")
    parser.add_argument(
        "--allow-with-other-consumers",
        action="store_true",
        help="Skip the advisory check for other local run.py processes",
    )
    args = parser.parse_args()

    if not args.allow_with_other_consumers:
        # Advisory only — does not scan the robot for Control-app peers.
        try:
            import subprocess

            out = subprocess.check_output(["pgrep", "-fl", "run.py --prepared"], text=True)
            if out.strip():
                print(
                    "WARNING: local conversation app appears running:\n"
                    f"{out}\n"
                    "Stop it first for a camera-only baseline, or pass "
                    "--allow-with-other-consumers for an intentional multi-consumer test.",
                    file=sys.stderr,
                )
                raise SystemExit(2)
        except subprocess.CalledProcessError:
            pass

    results = []
    for rep in range(1, args.reps + 1):
        print(f"Starting camera-only benchmark rep {rep}/{args.reps} for {args.seconds:.0f}s…", flush=True)
        result = run_once(args.host, args.seconds, args.poll_hz)
        results.append(result)
        _print_result(result, rep if args.reps > 1 else None)
        if rep < args.reps:
            time.sleep(2.0)

    payload = {
        "results": [asdict(r) for r in results],
        "aggregate": {
            "unique_fps_mean": statistics.fmean(r.unique_fps for r in results),
            "gap_fraction_mean": statistics.fmean(r.gap_fraction for r in results),
            "max_gap_s_max": max(r.max_gap_s for r in results),
        },
    }
    if args.json:
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json}")
    else:
        print("\nJSON summary:")
        print(json.dumps(payload["aggregate"], indent=2))


if __name__ == "__main__":
    main()
