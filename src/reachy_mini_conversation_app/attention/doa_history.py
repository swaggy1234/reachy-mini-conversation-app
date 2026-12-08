"""Timestamped DoA ring buffer for delayed transcript ↔ speech-interval correlation.

HF final transcripts often arrive after the person finishes speaking. Matching
only ``transcript_arrival_time`` against the latest DoA age is wrong. Buffer
DoA polls during the utterance and look up samples in the speech interval.
"""

from __future__ import annotations
import math
import time
import threading
from typing import Any, Sequence, cast
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class DoASample:
    """One DoA poll: monotonic time, angle (None when unavailable), speech flag and status."""

    mono_ts: float
    angle_rad: float | None
    speech_detected: bool
    status: str


class DoAHistoryBuffer:
    """Bounded ring of DoA samples (monotonic timestamps)."""

    def __init__(self, *, capacity: int = 240, horizon_s: float = 8.0) -> None:
        """Create an empty buffer bounded by ``capacity`` samples and ``horizon_s`` seconds."""
        self._capacity = max(16, int(capacity))
        self._horizon_s = max(1.0, float(horizon_s))
        self._lock = threading.RLock()
        self._samples: deque[DoASample] = deque(maxlen=self._capacity)

    def push(
        self,
        *,
        angle_rad: float | None,
        speech_detected: bool,
        status: str,
        mono_ts: float | None = None,
    ) -> None:
        """Append a sample (stamped now unless ``mono_ts`` is given) and drop ones older than the horizon."""
        now = time.monotonic() if mono_ts is None else float(mono_ts)
        sample = DoASample(
            mono_ts=now,
            angle_rad=float(angle_rad) if angle_rad is not None else None,
            speech_detected=bool(speech_detected),
            status=str(status),
        )
        with self._lock:
            self._samples.append(sample)
            cutoff = now - self._horizon_s
            while self._samples and self._samples[0].mono_ts < cutoff:
                self._samples.popleft()

    def samples_in_window(self, t0: float, t1: float) -> list[DoASample]:
        """Return buffered samples with ``mono_ts`` between ``t0`` and ``t1`` inclusive, either order."""
        lo = min(float(t0), float(t1))
        hi = max(float(t0), float(t1))
        with self._lock:
            return [s for s in self._samples if lo <= s.mono_ts <= hi]

    def clear(self) -> None:
        """Remove all buffered samples."""
        with self._lock:
            self._samples.clear()

    def __len__(self) -> int:
        """Return the number of buffered samples."""
        with self._lock:
            return len(self._samples)


# Operator-approved 2026-12-06: a room echo/noise source (~108° on this setup) adds stray speech-flagged polls.
# When at least 3 speech-flagged polls exist, a clear majority agreeing within this window is the bearing.
MAJORITY_WINDOW_RAD = math.radians(10)


def majority_cluster(flagged: list[Any]) -> list[Any]:
    """Drop stray speech-flagged polls when a strict majority (at least 2) agrees within 10°."""
    if len(flagged) < 3:
        return flagged
    best: list[Any] = []
    for anchor in flagged:
        cluster = [s for s in flagged if 0 <= float(s.angle_rad) - float(anchor.angle_rad) <= MAJORITY_WINDOW_RAD]
        if len(cluster) > len(best):
            best = cluster
    return best if len(best) >= 2 and 2 * len(best) > len(flagged) else flagged


def correlate_doa_for_speech_interval(
    history: DoAHistoryBuffer,
    *,
    speech_start_mono: float | None,
    speech_end_mono: float | None,
    transcript_mono: float,
    max_lookback_s: float = 3.5,
    pad_before_s: float = 0.15,
    pad_after_s: float = 0.35,
    require_vad_marks: bool = False,
) -> dict[str, object]:
    """Pick a DoA angle from samples overlapping the utterance, not arrival time.

    Returns a dict with ``ok``, ``angle_rad``, ``reason``, ``sample_count``, etc.
    Prefers samples with ``speech_detected`` inside the speech window.

    Without VAD start/stop marks, only a short arrival-time window is used so
    delayed-transcript lookback cannot resurrect unrelated stale DoA.
    """
    has_vad = speech_start_mono is not None and speech_end_mono is not None
    if require_vad_marks and not has_vad:
        return {
            "ok": False,
            "angle_rad": None,
            "speech_detected": False,
            "reason": "missing_speech_interval_marks",
            "sample_count": 0,
            "speech_sample_count": 0,
            "window_start_mono": None,
            "window_end_mono": None,
            "transcript_lag_s": None,
        }
    end = float(cast(float, speech_end_mono)) if has_vad else float(transcript_mono)
    start = float(cast(float, speech_start_mono)) if has_vad else end - min(0.75, max_lookback_s)
    now = float(transcript_mono)
    if not (start <= end <= now and end >= now - max_lookback_s):
        return {
            "ok": False,
            "reason": "expired_or_invalid_speech_interval",
            "sample_count": 0,
            "speech_sample_count": 0,
        }
    start = max(start, now - max_lookback_s)
    window = history.samples_in_window(start - pad_before_s, min(now, end + pad_after_s))
    speech_samples = [
        s
        for s in window
        if s.status == "LIVE"
        and start <= s.mono_ts <= end
        and s.speech_detected
        and s.angle_rad is not None
        and 0 <= s.angle_rad <= math.pi
    ]
    speech_samples = majority_cluster(speech_samples)
    if not speech_samples:
        # Fall back: any LIVE angle in window (still from the utterance span).
        live_angles = [
            s
            for s in window
            if s.status == "LIVE"
            and start <= s.mono_ts <= end
            and s.angle_rad is not None
            and 0 <= s.angle_rad <= math.pi
        ]
        if not live_angles:
            return {
                "ok": False,
                "angle_rad": None,
                "speech_detected": False,
                "reason": "no_doa_samples_in_speech_interval",
                "sample_count": len(window),
                "speech_sample_count": 0,
                "window_start_mono": start - pad_before_s,
                "window_end_mono": end + pad_after_s,
                "transcript_lag_s": (
                    None if speech_end_mono is None else max(0.0, float(transcript_mono) - float(speech_end_mono))
                ),
            }
        angles = [float(s.angle_rad) for s in live_angles if s.angle_rad is not None]
        median = float(sorted(angles)[len(angles) // 2])
        return {
            "ok": True,
            "angle_rad": median,
            "speech_detected": False,
            "reason": "doa_angle_in_interval_without_speech_flag",
            "sample_count": len(window),
            "speech_sample_count": 0,
            "angle_span_rad": (max(angles) - min(angles)) if angles else None,
            "window_start_mono": start - pad_before_s,
            "window_end_mono": end + pad_after_s,
            "transcript_lag_s": (
                None if speech_end_mono is None else max(0.0, float(transcript_mono) - float(speech_end_mono))
            ),
            "weak": True,
        }
    angles = [float(s.angle_rad) for s in speech_samples if s.angle_rad is not None]
    median = float(sorted(angles)[len(angles) // 2])
    return {
        "ok": True,
        "angle_rad": median,
        "speech_detected": True,
        "reason": "doa_matched_speech_interval",
        "sample_count": len(window),
        "speech_sample_count": len(speech_samples),
        "angle_span_rad": (max(angles) - min(angles)) if angles else None,
        "window_start_mono": start - pad_before_s,
        "window_end_mono": end + pad_after_s,
        "transcript_lag_s": (
            None if speech_end_mono is None else max(0.0, float(transcript_mono) - float(speech_end_mono))
        ),
        "weak": False,
    }


_HISTORY: DoAHistoryBuffer | None = None
_HISTORY_LOCK = threading.Lock()


def get_doa_history() -> DoAHistoryBuffer:
    """Return the process-wide DoA history buffer, creating it on first use."""
    global _HISTORY
    with _HISTORY_LOCK:
        if _HISTORY is None:
            _HISTORY = DoAHistoryBuffer()
        return _HISTORY


def reset_doa_history_for_tests() -> None:
    """Replace the process-wide DoA history buffer with an empty one."""
    global _HISTORY
    with _HISTORY_LOCK:
        _HISTORY = DoAHistoryBuffer()


def median_angle(samples: Sequence[DoASample]) -> float | None:
    """Return the upper median of the finite sample angles, or None if there are none."""
    angles = [float(s.angle_rad) for s in samples if s.angle_rad is not None and math.isfinite(float(s.angle_rad))]
    if not angles:
        return None
    return float(sorted(angles)[len(angles) // 2])
